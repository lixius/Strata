# Stage Q4-20 — 三大高杠杆显存/架构借镜突破：`gfx906` 0-ULP `E12` QSA Decode + `TileCert TC-3`/`PF_ALIAS` + DFlash2 `BATCH_DIRECT_SLOT`

- **日期**: 2026-12-23
- **分支 / 基线**: `exp/q4-20` → `mi50`（基线 `0ad5ed077` / `strata.last_good` @ `mi50-stage-q4-19`）
- **硬件 / 环境**: AMD Instinct MI50 32 GiB (`gfx906`), ROCm 7.14 (`strata714`), `Qwen4-35B-A3B` (`SC117` `UD-Q5_K_XL` / `UD-Q6_K_XL`) + `BF16` Engram + `QuantMind Uncensored-Agent` DFlash2 (`DF2_PROB=1, BV=1`)

---

## 1. 三大支柱落地清单（全部严格 opt-in，默认 OFF 零影响）

### Pillar A — `gfx906` Wave64 0-ULP `STRATA_E12_DECODE`（commit `fab17a8df`）
- **独立核文件**: `engine/src/kernels/cuda/gfx906_qsa_e12_decode.cuh` + `engine/include/strata/kernels/e12_decode_contract.hpp` + `engine/src/core/e12_decode_test.cpp`
- **架构**: 为 `gfx906` Wave64 落地 3-Kernel 精确选块器（`bound_hist` → `threshold` → `refine`）：
  - `STRATA_E12_DECODE=2`：FP16 压缩影子（`260 B/blk` = `128×FP16 + 4 B` 范数，较 FP32 `512 B/blk` 省约一半显存）
  - `STRATA_E12_DECODE=1`：INT8 压缩影子（`132 B/blk`）
  - `STRATA_E12_DECODE_HOST_FP32=1`：将冷态完整 FP32 `idx_pooled` 下沉至主存，热路径仅保留 VRAM 压缩影子与边界精确重算
- **收益**: 单会话省 **`+306–308 MiB` VRAM**（`P=2` 省 **`+615 MiB`**），**46/46 组 ELF `0 B` spill**（新增 2 组 19 核：`Q4-20 E12 Decode 3-Kernel` 15 核 `17–63 VGPR`、`Q4-20 E12 Shadow Quant` 4 核 `12–35 VGPR`），`e12_decode_test` **229/229 PASS**。

### Pillar B.1 — `TileCert TC-3` + 非 GDN `STRATA_PF_ALIAS=1`（commit `fcea78267`）
- **核心文件**: `engine/include/strata/prefill/pf_alias.hpp`、`engine/include/strata/kernels/qsa_select_tilecert.hpp`、`engine/src/prefill/prefill.cpp`、`engine/src/core/verify.cpp`、`engine/tests/core/pf_alias_test.cpp`
- **架构**:
  - 预填充 QSA/PLE 缓冲与几何 GEMM 暂存零 ULP 原位复用（`STRATA_PF_ALIAS=1`），并在 `prefill.cpp` 对异步 `m.ple_copy` 加护 `(compact_fmt != 0 || m.ple_emb != m.bo)` 杜绝异步流竞争
  - `Verifier` 词表头共享联合暂存（`head_union=1`, arena 缩至 `68.9 MiB`，省 `+8 MiB`）
  - `TileCert TC-3`（`STRATA_TILECERT_QSA=1`）紧致块界证书
- **收益**: 预填充专家借槽量直降 **`-2.08 GiB`**（`q5-prod`: `4,340 → 3,372` 槽；`q6-512k`: `4,093 → 3,229` 槽），实测 18K/30K Prefill 稳定提速 **`+0.79% ~ +1.43%`**，且 `pf_alias_test` **789/789 PASS**。

### Pillar B.2 — `STRATA_BATCH_DIRECT_SLOT=1` 适配 MI50 DFlash2 + `DF2_PROB=1` + `--preset q6-p2-512k`（commit `2443ce9f3`）
- **核心文件**: `engine/include/strata/program/batch_direct_slot.hpp`、`engine/include/strata/core/slot_drafter_fit.hpp`、`engine/src/core/verify.cpp`、`engine/src/program/generate.cpp`、`engine/tests/core/batch_direct_slot_test.cpp`、`deploy/mi50/strata-qwen4-35b.sh`
- **架构**:
  - 在 `P>=2` 并发模式下消除独立主会话 `ss`（改为 `meta_only=true`），单对话直接运行在批处理槽上（`ReuseSlotInPlace` / `CheckpointSlotInPlace` 零 KV 拷贝），并用 `hipGraphExecUpdate` 实现单槽可复用 HIP Graph（`S=1..8` 跨槽共享 O(1) 图实例）
  - **突破上游限制**：扩展 `Verifier::sample_rows()` 支持单槽连续窗口的 `spec_q_`（`sample_tokens_spec` / `sample_tokens_proposal` + `block_verify=1`），并在 `batch_direct_slot && use_df2` 时启用 `ver.set_batch_taps(true)` 与对称 `slot_df2 <-> df2` 环同步，首次将 `STRATA_BATCH_DIRECT_SLOT=1` 与 **DFlash2 + `STRATA_DF2_PROB=1`** 完整打通
  - 修复 `batch_direct_slot=1` 下 `KV streaming` 统计聚合全部槽位 `bslot_ss[0]` 计数，避免误报 `0 block reads`
  - 新增 **`--preset q6-p2-512k`**（默认开启 Q4-20 三件套，解锁单卡 MI50 **`UD-Q6_K_XL` `P=2×512K` 100% 专家驻显存**）
- **收益**: `q5-prod` (`P=2×512K` 48K) 省 **`+2,436 MiB` (`+2.38 GiB`) VRAM**（`1,011 → 3,447 MiB` 空闲）+ **`-10.0 GiB` 锁页内存**（`30 → 20 GiB`），同时解锁 **`q5-prod` `KV_RESIDENT=98304`（96K/路零缺页 FP16 KV，10,240/10,240 全驻留余 `1,523 MiB`）** 与 **`UD-Q6_K_XL` `P=2×512K`（10,240/10,240 全驻留余 `1,271 MiB`）**！

---

## 2. 质量门禁汇总

| 门禁 | 结果 |
| --- | --- |
| `q4_lite` + `flash_next` 双几何构建 | **PASS**（零错误） |
| `elf-audit-gfx906.py`（`q4_lite` + `flash_next`） | **46/46 组 PASS（`0 B` spill）** |
| C++ 单元测试（`strata714` Linux） | `e12_decode_test`: **229/229**；`pf_alias_test`: **789/789**；`batch_direct_slot_test`: **830/830**；`conversation_cache_test`: **14,428 checks PASS** |
| GPU Parity | `mmvq_multi_parity`: **PASS**；`native_grouped_parity`: **0 failures** |
| 6 次重复确定性对照（`:8089` `q5-prod`） | 贪心 3/3 **100% 逐字节一致**；`temp=1.0, top_p=0.95` `q5_on` 6 次中 5 次一致（基线 `q5_off` 6 次出现 4 变体） |

---

## 3. 隔离 `:8089` 6 臂配对 A/B 基准汇总（`CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0 EXACT_REPLY_CACHE=0`）

> 全部运行 `BF16` Engram + `QuantMind selq4` DFlash2 (`DF2_PROB=1, BV=1`)，全部臂 **10,240/10,240 专家 100% 显存常驻**、`0` KV 缺页。

| 测试臂 | 配置 / 开关 | 空闲 VRAM | 锁页 RAM | Prefill 借槽 | `short24` (`24×256, T=1.0`) | `long8` (`8×18K, T=1.0`) | `suite7` (`7 req, 含 30K Agent`) | 预热 `P=2` 并发 (`4×2×256, T=1.0`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`q5_p2_base`** | `last_good` (Q4-19), `q5-prod`, 默认关 | `1,011 MiB` | `30.0 GiB` | `4,340` (`9.84 GiB`) | `201.87 tok/s` (`12.179 ms/r`, `57.14%`) | `199.57 tok/s` (`13.224 ms/r`, `59.83%`, `pp 2,546.3`) | `265.27 tok/s` (`14.211 ms/r`, `68.10%`, `pp 2,571.7`) | **`202.41 tok/s`** (`101.20/路`) |
| **`q5_p2_new_off`** | `exp/q4-20`, `q5-prod`, 默认关（回归门禁） | `1,011 MiB` | `30.0 GiB` | `4,340` (`9.84 GiB`) | **`202.60 tok/s`** (`+0.36%`, `57.13%`) | — | **`271.21 tok/s`** (`+2.24%`, `68.08%`, `pp 2,571.3`) | — |
| **`q5_p2_q420`** | `exp/q4-20`, `q5-prod`, **Q4-20 全开** | **`3,447 MiB` (`+2,436`)** | **`20.0 GiB` (`-10 GiB`)** | **`3,372` (`7.76 GiB`)** | `192.98 tok/s` (`12.958 ms/r`, `58.51%`) | `188.58 tok/s` (`14.676 ms/r`, `59.97%`, **`pp 2,566.3`**) | `236.41 tok/s` (`14.972 ms/r`, `66.85%`, **`pp 2,600.2`**) | `191.26 tok/s` (`95.63/路`) |
| **`q5_p2_96k`** *(实机验证)* | `exp/q4-20`, `q5-prod` + `KV_RESIDENT=98304`, **Q4-20 全开** | **`1,523 MiB`** *(原不可能)* | **`20.0 GiB`** | **`3,372` (`7.76 GiB`)** | — | — | — | `96K/路` 零缺页 FP16 双路全常驻 PASS |
| **`q6_p2_q420`** | **`--preset q6-p2-512k`** (`UD-Q6_K_XL` `P=2×512K`, **新解锁**) | **`1,271 MiB`** *(原不可能)* | **`20.0 GiB`** | **`3,229` (`7.76 GiB`)** | **`194.74 tok/s`** (`13.357 ms/r`, `57.36%`) | **`182.06 tok/s`** (`14.743 ms/r`, `58.14%`, `pp 2,522.5`) | **`251.58 tok/s`** (`15.890 ms/r`, `68.39%`, `pp 2,557.4`, `keys=T/T/T`) | **`179.67 tok/s`** (`89.83/路`) |
| **`q6_p1_base`** | `last_good` (Q4-19), `q6-512k` (`P=1, 96K`), 默认关 | `1,553 MiB` | `10.0 GiB` | `4,093` (`9.84 GiB`) | `201.32 tok/s` (`12.365 ms/r`, `56.69%`) | `201.63 tok/s` (`13.489 ms/r`, `60.34%`, `pp 2,499.0`) | `274.08 tok/s` (`14.873 ms/r`, `68.64%`, `pp 2,520.6`) | — |
| **`q6_p1_q420`** | `exp/q4-20`, `q6-512k`, `E12+PF_ALIAS+TC3` | **`1,867 MiB` (`+314`)** | `10.0 GiB` | **`3,229` (`7.76 GiB`)** | `200.75 tok/s` (`12.621 ms/r`, `56.56%`) | `196.32 tok/s` (`14.369 ms/r`, `60.15%`, **`pp 2,522.8`**) | `263.13 tok/s` (`15.083 ms/r`, `69.82%`, **`pp 2,556.6`**) | — |

### 工程选型与代价拆解
1. **默认关零回归**：`q5_p2_new_off` 对比 `q5_p2_base`：`+0 B` 显存变化、`short24 +0.36%`、`suite7 +2.24%`，100% 安全。
2. **显存/容量 vs 单步延迟透明权衡**：
   - `STRATA_E12_DECODE=2` + `HOST_FP32=1` 单会话省 `+306 MiB` VRAM，在短上下文 (`short24`) 仅 `+0.26 ms/rnd`（`-0.28%` 几乎持平），在 18K (`281` 块) 增加 `+0.88 ms/rnd`（3-Kernel 选块器主要面向 `>=32K–512K` 内存带宽墙场景）；
   - `STRATA_BATCH_DIRECT_SLOT=1` 为 `P=2` 省去整个主会话（`+1,493 MiB` ~ `+2,455 MiB` VRAM 与 `-10 GiB` 锁页 RAM），单对话走 `run_slot_rows`（跳过单路专属 `qsa_dec_fused_kv_post` / `fuse_convab` 与异步 commit 重叠），总代价约 `+0.78 ms/rnd`（`-4.4%`）；
   - `STRATA_PF_ALIAS=1` + `TC-3` 属于纯正收益（借槽 `-2.08 GiB` + 长文本 Prefill 稳定 **`+0.79% ~ +1.43%`**）。
3. **结论**：保持既有 `q5-prod` / `q6-512k` 默认开关关闭以保留极限单路延迟，同时将 Q4-20 三件套固化到 **`--preset q6-p2-512k`**（解锁单卡 `UD-Q6_K_XL` `P=2×512K` 全专家常驻！）并支持在 `q5-prod` 上随时按需开启以解锁 `96K/路` 零缺页 FP16 KV 或额外 `+2.38 GiB` 显存余量。

完整数据见同目录：`paired_q420_summary.json`、`suite7_*.json`、`conc_p2_*.json`、`bench_conc_p2.py`。
