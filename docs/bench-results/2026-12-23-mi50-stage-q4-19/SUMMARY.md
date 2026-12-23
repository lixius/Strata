# Stage Q4-19 — 上游稳定性、HIP/TTM/VMM/Cache 加固与 Serve 精选移植（`v0.2.37..v0.2.40`）

- **日期**: 2026-12-23
- **分支 / 基线**: `exp/q4-19` → `mi50`（基线 `7a67f1127` / `strata.last_good` @ Stage Q4-18 `78a0e35d8`）
- **硬件 / 环境**: AMD Instinct MI50 32 GiB (`gfx906`), ROCm 7.14 (`strata714`)

## 1. 移植清单（精准剔除 NemoChonk / Muse-Glimmer / DeepSeek-V4.1）

### 引擎 / HIP / 缓存 / 构建
- **#10938 Linux HIP VMM 修复**: `vmm.hpp` / `vmm.cpp` / `generate.cpp` — 新增 `hip_kv_trim_keep_mapped`（Linux HIP 保留弹性 KV 映射防 KFD 死锁，可通过 `STRATA_Q4_ELASTIC_KEEP=0` 关闭）与逐 granule `hipMemSetAccess`（按 MI50 宏规则守卫 `STRATA_USE_HIP || STRATA_HIP_GFX906`）。
- **#10733 + #10603 Linux AMDGPU TTM 安全天花板 & 早期设备自检**: `layer.cpp` / `generate.cpp` — 防止过量 KV 锁页触发 TTM OOM（`STRATA_HIP_TTM_GUARD=0` 可关闭），启动早期检测 HIP 设备可用性。
- **#10738 `kv_stream.cu` 越界守卫**: 增加 `b < 0 || b >= m.n_blocks` 边界保护。
- **#10735 DFlash2 流创建回退 & `discard_live()`**: `dflash2.hpp` / `dflash2.cpp` — `gfx906` 优先级流创建失败时自动回退标准 `CreateWithFlags`，新增 `discard_live()` 与清晰错误诊断。
- **#10775 致命 GPU 错误短语退场**: `generate.cpp` — `exit_if_gpu_fatal` 捕获致命 HIP/CUDA 错误短语安全退出，避免静默卡死。
- **#10560 + #10712 PLE 预热优化 & AVX 宏守卫**: `ngram.cpp` — 未锁页 `Q8_0`/`BF16` 原始行 gather 增加 `prefetch_raw_rows()`，`#if defined(__AVX__)` 保护 `<immintrin.h>`。
- **#10724 + #10780 Layer-Major 预填充安全计划**: 新增 `engine/include/strata/core/lm_stage_plan.hpp`，`prefill.cpp` 加固 `Stager::pass/wait` 边界与非驻留/空 `res_slot` 保护。
- **`STRATA_CKPT_COW=1` 零拷贝共享检查点（严格 opt-in，默认 OFF）**: 新增 `engine/include/strata/core/ckpt_cow.hpp`，接入 `conversation_cache.hpp` / `conversation_copy.hpp` / `conversation_file.cpp` / `conversation_state.cpp` / `generate.cpp`，并在 `BYIELD` 与并发槽提交路径零拷贝冻结共享检查点，同时完整保留 MI50 200 GiB 跨模型 SSD 共享池与 `df2_ring`。
- **`conversation_rewritten_tail_held` + #2255 多固定检查点逐出**: `conversation_cache.hpp` / `conversation_spill.hpp` — RAM 与 SSD 两级缓存均自动清理 <=25% 重写尾部的陈旧快照，多 `pinned` 场景允许逐出较旧 pin、保护最新 pin。
- **#9971 opt-in `STRATA_HIP_LTO_PARTITIONS`**: `engine/cmake/hip_backend.cmake` 支持按需配置 HIP LTO 分区加速链接。

### `terminal/serve/` 修复
- **#8535 Anthropic `/v1/messages` 非空思考签名**: `anthropic_api.py` + `server.py` — 新增 `THINKING_SIGNATURE = "strata"`，在 `content_block_start` 携带签名并在 `content_block_stop` 前发出 `signature_delta`（修复 pi-ai 等严格客户端丢弃思考块问题），同时 `anthropic_collect` 升级为 O(N) 拼接。
- **#10201 断连取消原因 / 时间戳与低显存提示**: `server.py` — `done:` 日志输出 `[request <id>, YYYY-MM-DD HH:MM:SS]` 与具体取消来源（0.5s 监控断连 vs 写套接字异常），排队 >=2s 显式打点，`narrate_start` 透传引擎低显存告警。
- **#7491 并行槽触顶解码耗时统计**: `server.py` — 槽在 `max_new` 截断结束时同步吸收 `BDONE` 解码耗时，修复 Prometheus `predicted_tokens_seconds` 归零。
- **`closing_tag_stub` 尾缀清理**: `frontend.py` — `OutputParser` 缓存并在自然结束时丢弃模型尾部残留的残缺闭合标签（如 `\n</`、`</tool`），不污染对话输出。

## 2. 质量门禁汇总

| 门禁 | 结果 |
| --- | --- |
| `q4_lite` + `flash_next` 双几何构建 | **PASS**（零错误） |
| `elf-audit-gfx906.py`（`q4_lite` + `flash_next`） | **44/44 组 PASS（0 B spill）** |
| C++20 单元测试（Linux 容器 + macOS） | `conversation_cache_test`: **14,428 / 18,012 checks PASS**；`conversation_spill_test`: **189/189 PASS** |
| Python `serve` 单元测试（`strata714`） | **82/82 PASS**（含新增 `test_closing_tag_stub`、`test_anthropic_thinking_signature`、`test_slot_decode_time`、`test_cancel_in_prefill_10201`） |
| GPU Parity (`mmvq_multi_parity` + `native_grouped_parity`) | **0 failures** |
| 实机 `:8089` `q5-prod` (`P=2`, `STRATA_CKPT_COW=1`, `CONV_SPILL_MIB=0`) | 启动 `1,011 MiB` 空闲、`STRATA_CKPT_COW=1 active`、`#8535` 非流式+流式 `signature="strata"` PASS、`P=2` 并发 PASS |

## 3. 隔离 `:8089` 配对 A/B（`q6-512k` BF16，`CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0`）

| 套件 | 基线 (`strata.last_good` Q4-18) | Stage Q4-19 (`exp/q4-19`) | Delta |
| --- | --- | --- | --- |
| **`short24`** (`24 reqs, 6,144 tok, temp=1.0, top_p=0.95`) | `201.69 tok/s` \| `12.541 ms/rnd` \| `acc 56.19%` \| `free 1,549 MiB` | **`208.23 tok/s`** \| `12.599 ms/rnd` \| `acc 58.43%` \| `free 1,553 MiB` | **`+3.24% tok/s`** \| `+0.46% ms/rnd` |
| **`suite7`** (`7 reqs, 3,306 tok, 含 30K Agent`) | `262.34 tok/s` \| `14.223 ms/rnd` \| `acc 69.54%` \| `pp 2,552.1` | **`263.74 tok/s`** \| `14.375 ms/rnd` \| `acc 68.12%` \| `pp 2,550.0` | **`+0.53% tok/s`** \| `+1.07% ms/rnd` |

完整 JSON 见同目录 `paired_summary.json`、`suite7_base.json`、`suite7_new.json`。
