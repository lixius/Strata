# AMD Instinct MI50 32GB (`gfx906`) × Strata 0.1.70+ 全栈极限调优总结报告

> **平台**：`192.168.98.111` — 单卡 AMD Instinct MI50 32GB (`gfx906`, VBIOS `113-D1631711-100`) + Intel Xeon E5-2673 v4 (20C/40T) + 128 GB 四通道 DDR4 ECC + Ubuntu 26.04.1 LTS (Kernel `7.0.0-44`) + ROCm 7.14 容器  
> **模型**：`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`（256K 上下文，**`--kv fp16` 32K 显存驻留 + 6.00 GiB 锁页内存**，PLE 26.8 GiB 全驻内存，47.3 GiB 静态 2MB `hugetlb` 专家池，**`13,121` 常驻专家槽 / 53.4%**，`779 MiB` 空闲显存 + CPU 原生 AVX2 图像识别 + 32 GiB RAM / 200 GiB 持久化 NVMe 两级会话缓存 + `STRATA_EXACT_REPLY_CACHE=1` 多轮精确缓存）  
> **代码分支与标签**：[`lixius/Strata@mi50`](https://github.com/lixius/Strata/tree/mi50) — 最新提交含 **Stage 13 零浪费多槽投机批处理 (`STRATA_BATCH_DF2=1`, 融合瘦块 DFlash2 单图草稿 + 异步批量 Commit + `win_cap=8`/`MAX_NACT=4`, `C=2` 暴涨 `+33%～+39%` 彻底消灭倒挂、`C=4` 冲 `152.8 tok/s`、`C=8` 冲 `177.4 tok/s`)**、Stage 12（多并发批处理去浪费 + 真·半容 GDN + 原生 16 行宽窗口 `201.5 tok/s`）与 Stage 11（`S11.1`–`S11.7`）（历史里程碑：Stage 10 `40599ba6d` / `mi50-v0.2.23-algo` / `mi50-v0.2.23-ultra` / `mi50-v0.2.23-dflash2`）

---

## 一、最终成果总览

在一张 **2018 年发布的单卡 MI50 32GB** 上，经过 **13 个阶段（Stage 0–11）、75 项软硬件、底层 GPU/CPU 算法重构、原地权重重排与双轨精度审计升级**，在坚守 **`--kv fp16` 零 KV 量化损、全套 Parity 零失败、6 组 RAS ECC 全 `0` 错、`13,121` 专家槽 / `779 MiB` 空闲显存（+0 MiB 显存膨胀）** 的前提下，Stage 11 通过 7 项深度重写将 **6 题（含 Turn 1→2→3 多轮缓存复用）平均 KL 压低至 `0.000049–0.000066`（较 Stage 10 `0.000571` 再降 ~10×，6/6 Top-1、零滚雪球漂移）**，同时把 `248K Q6_K lm_head` 带宽推顶至 **`704 GB/s` (80.3% HBM2 物理峰)**、DFlash2 草稿压至 **`2.30–2.58 ms/窗`**、单行 `T=1` 解码压至 **`17.5–17.8 ms`**、短/中增量 TTFT 暴降 **`-9.6%～-31.0%`**（`103t: 600→542 ms`, `376–1713t: -24%～-31%`）、18.3K/43.7K/114.5K 零损 FP16-KV 预填充推升至 **`1,150.8 / 1,154.7 / 1,110.2 tok/s`**，并在 **43.7K & 114.5K 跨流式 NIAH** 实现 **100% 精确召回（114.5K 解码 `97.9 tok/s`, +15.2%）**；同时补齐 **`--kv k8t4` 原生 `gfx906` 预填充+解码注意力核**，一举消除 Stage 10 的 `-11%` 预填充回退（114.5K 追平 Stage 10 FP16 达 `1,085.4 tok/s`，省 61% KV RAM + `+247` 专家槽，43.7K/114.5K NIAH 均 100% PASS）：

| 指标 | 上游 `0.1.70` 纯默认 | Stage 9.7 零损默认 | Stage 10 零损默认 (`40599ba6d`) | **Stage 11 第一轨默认主线 (`mi50` 最新)** | **Stage 11.7 Opt-In `--kv k8t4`** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **短 / 中增量 TTFT (`103t / 376–1713t`)** | — | `1,270 ms` (`103t`) | `600 ms` (`103t`) / `2.0–3.0 s` | **`542 ms` (`103t`, `-9.6%`) · 中短/多轮增量 `-20.8%～-31.0%` (`CPU_SHARE=auto` 默认)** | **`692 ms` (`103t` 暖) / `1.37–2.26 s`** |
| **Prefill（12K–18.3K 代码）** | `519.4 tok/s` | `1,055–1,138` | `1,057–1,138` (`18.3K: 1,104`) | **`1,112–1,150.8 tok/s`** *(原生 `v_dot2` HC 双核净省 `-476 ms @ 18.3K`)* | **`1,095–1,114.5 tok/s`** *(仅 `-2.4%～-3.1%` vs S11 FP16!)* |
| **43.7K / 114.5K 跨流式 NIAH** | — | 38.5K `1,112 / 98.6` | 38.5K `1,106 / 110.9` · 108.6K `1,083 / 85.0` | **43.7K `1,136–1,155 / 86–92.5` · 114.5K `1,110.2 / 97.9 (+15.2%)` (100% PASS)** | **43.7K `1,103–1,135 / 97–108.7` · 114.5K `1,085.4 / 86.5–90.2` (100% PASS)** |
| **编程 / 多轮解码 (`103t / 12K T1–T3`)** | `65.6 tok/s` | `100.9 / 128.5` | `101.5–107.7` / 多轮 `127.0` | **`code_256 108–112.6` · `12K T1 118.6` · `T2 108–113.0` · `T3 104–105.2 t/s`** | **`code_256 104.1` · `12K T1 115.5` · `T2/T3 90–93.7 t/s`** |
| **实测 `T=1` 单窗 / DFlash2 草稿 / `stdprof T=8`** | `T=1: 31 ms` | `T=1: 23 / T=8: 44 ms` | `T=1: 20 / DF2: 3.17–3.87 / std T=8: 45 ms` | **`T=1 实跑 17.5–17.8 ms` · `DF2 2.30–2.58 ms` · `std T=8 42 ms (-6.7%)`** | **`learned T=8: 47 → 41 ms (-12.8%)`** |
| **6 题+多轮平均 KL / Top-1 (vs `BIT_EXACT`)** | `0` | `0.001042` (`100%`) | `0.000571` (`100%`) | **`0.000049–0.000066` (`~10×` 改善! `6/6` Top-1, T1→T3 `0.000104→0.000008`)** | **`0.000087–0.000090` (`6/6` Top-1, 零滚雪球)** |
| **KV 精度 / 专家槽 / 空闲显存 / 大页** | `int8` / `12,888` | `fp16` / `13,119` | `fp16 (6.0G)` / `13,119` / `777 MiB` | **`fp16 (6.00 GiB)` / `13,121` (+2 槽) / `779 MiB` (+0 MiB) / `47.3G hugetlb`** | **`k8t4 (2.32 GiB, -61%)` / `13,368` (+247 槽) / `777 MiB`** |

### 端到端阶段演进图

```mermaid
xychart-beta
    title "长文 Prefill 吞吐演进 (18K–43.7K, tok/s)"
    x-axis ["0.1.70默认", "Stage0", "Stage2+3", "Stage5c", "Stage9.6(纯F32)", "Stage9.7(F16)", "Stage10(F16)", "Stage11(F16)"]
    y-axis "tok/s" 400 --> 1300
    bar [519.4, 916.5, 1091.6, 1179.7, 565.0, 1112.4, 1106.0, 1154.7]
```

```mermaid
xychart-beta
    title "Verify T=8 / 单窗关键延迟演进 (ms，越低越快)"
    x-axis ["0.1.70(T=6)", "Stage4(T=8)", "Stage5c", "Stage6-7", "Stage8(I8)", "Stage9.7(F16)", "Stage10(std)", "Stage11(std)"]
    y-axis "ms" 25 --> 65
    bar [58, 59, 57, 50, 43, 44, 45, 42]
```

---

## 二、逐项调优明细与单项提升百分比（全 75 项）

> 表格中**「单项微基准 / 阶段提升」**均来自同机受控 A/B 实测或隔离微基准；**「精度属性」**分为三档：
> - **逐比特一致**：与参考核输出逐 bit 0 差异（通过 `mmvq_multi_parity` / `gdn_parity` / `gr_parity` / `native_grouped_parity` / `iq_avx2_parity` / `dflash2_gemm_bench` 校验）；
> - **数学无损**：投机草稿器或硬件系统级优化，所有输出 token 均经主模型严格验证；
> - **舍入/量化级**：极小数值误差（`2e-6 ~ 1e-2`），全部可通过启动参数 `BIT_EXACT=1` 一键回退至 100% 逐比特模式。

---

### Stage 0：上游 0.1.70 适配与 `gfx906` 核心算子奠基（Tag `mi50-v0.2.23`）

*端到端跃升：4K Prefill `475.5 → 782.6 tok/s (+64.6%)`，16K Prefill `519.4 → 916.5 tok/s (+76.5%)`，Short Decode `50.2 → 53.0 tok/s (+5.6%)`。*

| # | 优化项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 1 | **HIP P2P 兼容 + rocBLAS 实机调优表** | `strata_hip.h`, `gfx906-rocblas-*.txt` | 补齐 P2P 宏并实机校准 112 个 GEMM 形状（84/112 胜出，0 回退） | 主力 GEMM 最高 **+135% (`2.35×`)**；4K Dense FP16 **-17.2%** | FP16 同精度 |
| 2 | **`V_DOT2+` QSA INT8 注意力内核** | `qsa_decode_attn.cu` (`ATTN_DOT2=2`) | 转置 `sph_t` 合并 12×`b32`→3×`b128` + 流水化 V，48 VGPR / 5 waves/SIMD | `attn_chunk_bench`：`37.54 → 25.67 ms` (**-31.6%**) | INT8/FP16 点积级 |
| 3 | **`i8b64_kernel` 50% 占用率 MoE Prefill** | `i8_expert.cuh`, `iq_kernels.cu` | 3-op `v_dot4_i32_i8` + 单缓冲 `128×64` Tile（2 blocks/CU） | `prefill_expert_paths_bench` **+26% ～ +80% (`1.26×–1.80×`)** | **100% 逐比特一致** |
| 4 | **Wave64 突发加载 MMVQ (`__launch_bounds__`)** | `native_mmvq.cu` | `__launch_bounds__(256, 2)` 破除 24-VGPR 串行悬崖 + 多行突发加载 | `Q8_0` **+75%～+112%**；`Q6_K/Q4_K/IQ4` **+16%～+44%** | **100% 逐比特一致** |
| 5 | **混合 `EXP_MODE=8` + `--ple-io ram`** | `iq_kernels.cu`, `--ple-io ram` | 融合路由专家 `gate+up+SwiGLU+q8_1`；26.8 GiB PLE 常驻大内存 | `IQ3_XXS/IQ3_S/IQ4_XS` **-14%～-39%**；消除长文磁盘停顿 | **100% 逐比特一致** |

---

### Stage 1：Decode 逐比特内核冲刺 + CPU 调频修复（`1dba07b16`）

*端到端跃升：Short Decode `53.0 → 66.2 tok/s (+24.9%)`，Fib1024 `65.9 → 80.2 tok/s (+21.7%)`，`T=4: 41→35 ms (-14.6%)`。*

| # | 优化项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 6 | **1 周期硬件洗牌 `strata_shfl_xor`** | `strata_hip.h`, `native_mmvq.cu`, `router_top10.cu` | Vega 20 原生 DPP `quad_perm` + `ds_swizzle` 替代 `ds_bpermute_b32` | 消除 wave64 洗牌 LDS 往返延迟 | **100% 逐比特一致** |
| 7 | **全 48 层融合 `IQ2_S` + 无借位符号 + `iq_mul24`** | `iq_kernels.cu` | `nib_mask` 无进位 1-`dp4a` + `row_dot2_40_sub8` + 1 周期 24-bit 乘 | `IQ2_S T=4` **-24.4%** (`gu -31.4%`)；`IQ4_NL down` **-7.1%** | **100% 逐比特一致** |
| 8 | **`Q6_K` `sub32_bytes` 预计算 + `IQ4_XS` 提外缩放** | `native_mmvq.cu` | 消除内层循环软件模拟 `__vsubss4` | `gdn qkv Q6_K` 再降 **-15.1%**（累计 **-40.1%**） | **100% 逐比特一致** |
| 9 | **`native_bf16` 修复 `T=1..3` 调度停顿** | `native_bf16.cu` | `RPB=2` + `mmvf_rows()` | `router BF16 T=1`：**`49.8 → 12.8 us (-74.3%)`** | **100% 逐比特一致** |
| 10 | **`fused_gr` BF16 重写** | `fused_gr.cu` (`GR_SPLIT=1`, `GR_DOWN_ROWS=1`) | `GR_UP_OCC` + `gr_up_fast` + `gr_down_rows` (`wave_sum64_dpp`) | `fused_gr_bench T=4`：**`77.7 → 49.4 us (-36.4%)`** | 浮点归约级 |
| 11 | **8 路流水化采样 + Xeon `performance` + `IQ_MT_MIN=1`** | `sampler.cu`, `perf-max` | 解除 `schedutil` 1.4–2.2 GHz 降频，全核锁 3.43 GHz | `per-layer host` **-26.3%**、`waitCPU` **-41.2%** | **100% 逐比特一致** |

---

### Stage 2：W8A8 `sdot4` INT8 Prefill 突破 1,100+ tok/s（`ec42b213d`）

*端到端跃升：4K `788.9 → 902.3 tok/s (+14.4%)`，16K `925.7 → 1,091.6 tok/s (+17.9%)`。*

| # | 优化项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 12 | **移植 W8A8 `sdot4` `dense_i8` + `BK=32` 2-blk/CU** | `dense_i8.{h,cu}` (`STRATA_DENSE_I8=1`) | 释放 56.8 TOPS `v_dot4_i32_i8`；缩 LDS 进 32 KB 实现 2 blk/CU | 16K `977 → 1,045 (+7.0%)`，`gdn -38.6%`、`hc up -49.4%` | W8A8 (`BIT_EXACT=1` 可退) |
| 13 | **`quant_rows_v2` DPP/`ds_swizzle` Hadamard 旋转** | `dense_i8.cu` (`QV2=1`) | 零 LDS 寄存器旋转与量化（21–34 VGPR, 0 spill） | 48 组逐字节 0 差异 | **100% 逐字节一致** |
| 14 | **`SLICE_MIB=64` + `ROT_BLOCK=256` 切片调校** | `STRATA_DENSE_I8_*` | 消除 16K 下权重重复读 3 遍 + 覆盖 `K=6144` | `SLICE_MIB=64`: 16K **+2.8%**；`ROT_BLOCK=256`: 省 **235 ms** | W8A8 量化级 |

---

### Stage 3：Broadwell AVX2 甜点与显存槽位扩容（`61bf07d5a`）

*端到端跃升：Fib1024 `80.2 → 81.9 tok/s` (`spec6: 85.6`)，`T=1: 24 ms / T=4: 34 ms`。*

| # | 优化项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 15 | **Broadwell 16-YMM `A=2` + `iq4nl_rows` + `GATHER=0`** | `iq_avx2_rows.inl`, `IQ256_GATHER=0` | 打破 8 级依赖链不溢 YMM + 消除 204K 次重复 `h2f` + 避开慢 `vpgatherdd` | `kq_cpu_bench` 18T：**+3.1% ～ +6.3%** (40.2 GB/s) | **100% 逐比特一致** |
| 16 | **显存预留压缩 (`--vram-reserve-mib 1024 → 512`)** | `strata-714-upstream.sh` | 释放 512 MiB 扩至 `13,156` 槽 | 缓存命中率升至 **96.8%–98.3%** | **数学无损** |

---

### Stage 4：DFlash2 并行块扩散草稿器 `gfx906` 适配（Tag `mi50-v0.2.23-dflash2`）

*端到端跃升：原厂频率下 Fib1024 `81.9 → 91.4 tok/s (+11.6%)`，Short `62.2 → 66.2–70.5`，槽位增至 `13,277`。*

| # | 优化项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 17 | **`df2_q4_auto` `gfx906` wave64 调优 (`v20/v42`)** | `dflash2.cu` | 实测全 8 形状 × 38 变体，换用 `v42`/`v20` | 全草稿 Q4 GEMM **+19% ～ +79% (`1.20×–1.79×`)** | **100% 逐比特一致** |
| 18 | **修复 `gfx906` + DFlash2 `SH_STREAM` +16 ms Bug** | `strata-714-upstream.sh` (`SH_STREAM=0`) | 消除多流分叉 HIP Graph 停顿 | `T=4: 49→34 (-30.6%)`、`T=8: 77→59 (-23.4%)`；`s8` **+24.5%** | **数学无损** |
| 19 | **升级 Strata 量化微调版 `strata1.q4_0-selq4.pack`** | `SPEC=8`, `DRAFT_CONF=0.50` | 625 MiB VRAM 替代 837 MiB MTP，8-tok 接受率高达 82%–91% | `fib1024` 再涨 **+7.2%** + 多出 121 专家槽 | **数学无损** |

---

### Stage 5：全宿主减阻 + MI50 `pp_table` 降压超频（Tag `mi50-v0.2.23-ultra`）

*端到端跃升：4K `902.6 → 973.0 (+7.8%)`，16K `1,096 → 1,173.7 (+7.1%)`，32K `1,212.2`，Fib1024 `91.4 → 95.3–99.4`。*

| # | 优化项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 20 | **补齐 `FUSE_HITS` + `FUSE_WAIT` + `DF2_FORK=0`** | `verify.cpp`, 启动脚本 | 合并 48 次 `moe_hit_add` 启动 + 单流 DFlash2 捕获 + HIP 防死锁 | 总窗口热身 `1,211 → 721 ms (-40.5%)` | **100% 逐比特一致** |
| 21 | **CPU Core 0/19 隔离 + `amdgpu` IRQ 55 绑核** | `--aux-cpus 19,39`, `IRQ→19,39` | 消除与主线程及 worker 核的超线程争抢 | `ih2 ring buffer overflow` 归零 | **数学无损** |
| 22 | **PCIe ASPM 全关 + `MRRS=4096` + `mitigations=off` + THP + `FCLK=1278`** | GRUB + `perf-max` | 消除 64 µs L1 唤醒与 KPTI/MDS 核态开销，解锁 FCLK +18.3% | PCIe DMA **+4.0%** (`12.49 GB/s`)；Short **+7.1%**、Prefill **+1.1%** | **数学无损** |
| 23 | **MI50 `pp_table` 软改 HBM2 `1000 → 1175 MHz`** | `mi50-pptable.py` (`--profile ultra`) | 运行期内存改写 `pp_table`（免刷 VBIOS），压至 SMU 最高稳频 | 512 MB D2D **`750.9 → 876.7 GB/s (+16.8%)`**，0 ECC 错 | **100% 逐比特一致** |
| 24 | **MI50 核心降压超频 (`1850 MHz`, `275 W`, `1050 mV`)** | `mi50-pptable.py` | 解除 225 W 降频墙并降压至 `1050 mV` 控温 | 叠加 HBM2：4K **+6.6%**、16K **+5.9%**、`T=1/4/8` **-5%～-8%** | **100% 逐比特一致** |

---

### Stage 6：底层 GPU 算法与 Vega 20 HIP 内核全面重构（Tag `mi50-v0.2.23-algo`）

*端到端二次跨越（在 `ultra` 硬件满频极限之上）：4K **`973.0 → 1,089.5 (+12.0%, 峰 1,092.3)`**、16K **`1,173.7 → 1,311.8 (+11.8%, 峰 1,314.2)`**、32K **`1,212.2 → 1,330.2 (+9.7%)`**、104.4K **`1,307.6`**、Short **`72.3 → 82.1–85.5 (+13.6%～+20.0%)`**、ZH 答案段 **`118.7 → 149.3 (+25.8%)`**、Math **`73.4 → 93.8–100.7 (+28%～+37%)`**、Fib1024 **`95.3 → 98.7–105.3 (+3.6%～+10.5%)`**、`T=8` **`57 → 50 ms (-12.3%)`**、专家槽 **`13,277 → 13,495 (+218 槽)`**！*

| # | 优化项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 25 | **MMVQ `NCOLS=5..8` 4 列突发分块（消除宽窗口溢出）** | `native_mmvq.cu` | 4 列突发分块 + `R=2/4`，根治 `T=5..8` 寄存器溢出 | `b6_mmvq_bench col=5/8`：**-6.0% ～ -25.5%** | **100% 逐比特一致** |
| 26 | **`gdn_ab_multi_gfx906` + 跳过死 PCIe 启动** | `verify_kernels.cu`, `verify.cpp`, `generate.cpp` | `gdn_ab_multi` 摊满 60 CU；解耦 `no_pcie_off` 在 `--pcie-frac 0` 时跳过无效启动 | `gdn_parity` T=1..8 逐比特通过；消除多余 kernel 启动开销 | **100% 逐比特一致** |
| 27 | **DFlash2 `attn_part_gfx906_kernel` (`3.08×`)** | `dflash2.cu` | 针对 Vega 20 重写 DFlash2 注意力分区归约（127 VGPR / 0 spill） | DFlash2 注意力 **`282.6 → 91.7 us (3.08×)`**；整块草稿 `4.15 → 3.24 ms` | **100% 逐比特一致** |
| 28 | **Wave64 `sdot4` Q8_0 `fused_gr`（逆转 `HC_Q8` 为核心大赢！）** | `fused_gr.cu` (`STRATA_HC_Q8=1`) | 4 核 Wave64 `sdot4` Q8_0 流水线，权重带宽减半并省出 0.62 GiB VRAM | `fused_gr_bench T=8` 冷态 **`80.1 → 51.9 us (-35.2%)`**；释放 **+218 专家槽**，`T=8` 再降 **-4 ms**、`Fib1024` **+7.7%** (`97.8→105.3`) | Q8_0 权重级 (`BIT_EXACT=1` 可退) |
| 29 | **Decode 显存路由专家深度压榨 (`NT=8` / `Q2_0` / `v_perm`)** | `iq_kernels.cu` (`STRATA_EXP_NT8`) | `Split<22>` 64-bit `uint2`、`Split<42>` `v_perm_b32`、`row_dot2_20_sub8`、8 激活复用 + DPP、`NT=8` 融合核（全 0 spill） | `native_expert_bench 12×8` **-6.9%～-20.3%**、`gu` **-28%～-31%**、`Q2_0 down` **-32.5%～-44.1%** | **100% 逐比特一致** |
| 30 | **单遍 Flash QSA 提示词注意力 (`v_dot2_f32_f16` + 融合 `gate_attn`)** | `qsa_prompt_attn.cu` (`STRATA_PA_FAST=1`) | `prompt_attn_gfx906_kernel`（82 VGPR / 0 spill / 3 blk/CU），消除 Split-K `part_acc` HBM 读写与独立 `attn_reduce`/`gate_attn` | `qsa_prompt_attn_parity`：精确模式 **`1.54×`** (`2.2e-6`)，`PA_FAST=1` **`2.08×`**；16K `qsa attn` **`4,100 → 1,880 ms (-54%)`**，40K 省 `1.68 s` | FP16 注意力级 (`PA_FAST=0` `2.2e-6`) |
| 31 | **零额外显存 WY Chunked GDN 扫描 (`G906_CH=32`)** | `prefill/kernels.cu` (`STRATA_GDN_CHUNKED=1`) | `prep`（FP32 Gram + 32 KB XOR-swizzle LDS 2 blk/CU，复用 `y` 0 额外显存）+ `scan`（512T 原地 `v_dot2` Phase 3 + 动态缩放 + DPP RMSNorm） | `T=16384: 23.35 → 12.16 ms (1.92×)`；`T=32768: 47.11 → 24.22 ms (1.95×)`；16K 端到端省 **~403 ms** | FP16/FP32 混合级 (`y_rms 8.8e-5`) |
| 32 | **零填充 XOR-Swizzle `BK=64` `dense_i8` (32 KB = 2 blk/CU) + `MIN_N=256`** | `prefill/dense_i8.cu` (`DENSE_I8_MIN_N=256`) | `r ^ ((k & 12) << 1)` 去掉 `kLdsPad=4` 的 1 KB 溢出，让 `BK=64` 恰好 32,768 B（0 bank conflict, 2 blk/CU, 0 spill）+ 单遍 `k320` 量化 + 窄 N 核 | `hc_up` **-17.1%**；`hc_read` 压至 `1.605 ms` 逆转 `MIN_N=256` 为正收益（16K 净省 **116 ms / +1.25%**） | W8A8 量化级 (`rel_l2 1.4e-3~8.5e-3`) |
| 33 | **`i8b64_kernel` V4 双缓冲 + Wave64 无冲突广播软流水 (`26.8 TOPS`)** | `i8_expert.cuh` | `v_perm_b32` 查表、`global_load_dwordx4`、双缓冲转置 `s_w` + 17-`uint4` 波组填充消除 Wave64 广播 bank conflict、预折叠缩放、拆分半子块软流水（全 13 格式 0 spill） | `IQ3_S/IQ4_NL` **`18.82 → 15.27 ms (-18.9%, 26.37 TOPS)`**、`IQ3_XXS` **-19.2% (`26.80 TOPS`)**、`IQ4_XS` **`20.00 → 15.06 ms (-24.7%)`** | `native_i8` 量化级 (`tm=6` 0 失败) |

---

### Stage 7：DFlash2 选择器无损拒绝采样 + 248K 原生草稿头 + 生产级扩展（`631f5fdbb`）

*端到端跃升：`T=1.0` 日常采样均速 `61.4 → 68.1 tok/s (+10.9%)`（`py_code +20.0%`、`zh_qa +19.3%`），`Fib1024` 贪婪 **`105.3–106.3 → 117.1 tok/s (+10.2%)`**，专家槽 **`13,535`**（空闲显存 `765 MiB`），窗口总热身刷新至 **`669 ms`**。*

| # | 优化项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 34 | **DFlash2 选择器无损拒绝采样 (`STRATA_DF2_PROB=1`)** | `dflash2.{hpp,cpp,cu}`, `window_rule.hpp`, `generate.cpp` | 扩展 48-word `d_meta_`（仅 +64 B 显存、零重捕 HIP Graph），`select_kernel` 对 top-16 前驱条件化打分做 Philox 采样并输出 `SpecQ`，接通 `sample_tokens_spec` 执行 Leviathan 2023 最大耦合拒绝采样；门控用抽样前 `T=1.0` 原始置信度（100% 无偏） | `T=1.0` 四题均速 **`61.4 → 68.1 tok/s (+10.9%)`**（`zh_qa +19.3%`, `py_code +20.0%`，接受率 `49.8% → 60.8%`）；20K 次 GPU 校验 `TV < 0.01` | **100% 数学无损**（严格同分布） |
| 35 | **248K 原生全词表草稿头 (`STRATA_DF2_HEAD=native`) + `MIN_T=2` + `LOOKUP_SKIP=8`** | `window_rule.hpp`, `strata-714-upstream.sh` | 省掉 213 MiB 裁剪头副本直接复用主模型 248K 词表头，配 `STRATA_DF2_MIN_T=2`（保底吃满 0 成本 `T=2` 窗口）与 `STRATA_DF2_LOOKUP_SKIP=8` | **+109 显存专家槽至 `13,535`**（即使 `reserve=640`）；全题接受率 `+3.6%～+4.3%`；**`Fib1024` 飙至 `117.1 tok/s (+10.2%)`** | **100% 数学无损** |
| 36 | **0 显存 CPU 图像识别 (`strata-vision` 18T AVX2)** | `strata-714-upstream.sh`, `--vision` | 编译 Broadwell AVX2 原生 `strata-vision` + BF16 `mmproj`，完全在 CPU 侧编码图像 | `2560×1440` (`max_tokens=1024`) 编码 `6.9 s`；**0 MiB 显存占用**、0 文字解码减速 | **原版 BF16 视觉精度** |
| 37 | **32G RAM + 200G 持久化 NVMe 会话缓存 & 生产防抖加固** | `strata-714-upstream.sh` | 48 槽两级持久化会话缓存 + `#1053` `reasoning_close_retry: true`（防长思考未闭合 `</think>` 吐 EOS 空答）+ 默认 `temperature: 0.6` + `--vram-reserve-mib 640` | 多会话秒复用且重启不丢；空闲显存 `639 → 765 MiB` 根治长上下文显存告警 | **生产稳定性增强** |

---

### Stage 8：解码带宽与延迟终极突破（512T LDS-`x` MMVQ + 2-Kernel/KS=8 `fused_gr` + 零显存无损开关组）

*端到端三次跨越（零额外显存占用，`765 MiB` 空闲不变）：Verify 窗口从 `23/23/26/30/35/41/44/50` 压至 **`21–22/20/23/26/30–31/35/38–39/43 ms`**（`T=2/4/8` 再降 **`-13%～-14%`**，总热身 **`624–628 ms`**）；`Fib1024` 冷 **`90.4 → 105.7–109.7 tok/s (+17%～+21%)`** / 暖 **`117.4 → 121.3–124.5 tok/s (+6.0%)`**；日常 4 题 **`T=0.6: 72.4 → 76.7–79.0 tok/s (+9.1%)`**（`logic 98.5`, `py_code 90.5`）、**`T=1.0: 68.5 → 75.6–77.3 tok/s (+12.8%)`**（`logic 96.1`）；16K 解码 **`93.1 → 110.5–111.3 tok/s (+19.5%)`**！*

| # | 优化项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 38 | **512T XOR-Swizzle 零冲突 LDS-`x` + 8-Lane/Block `gfx906` MMVQ** | `native_mmvq.cu` (`STRATA_MMVQ_FAST=1`) | 面向原版未打包 GGUF（+0 MiB 显存）重写 `Q6_K`/`Q4_K`/`Q5_K`/`IQ4_XS` 的 512T 尾打包 `2560_tp` 与 `k8` 核；`IQ4_XS` 3-`v_perm_b32` 常量查表；`Q5_K` `R=1` 严控 ≤62 VGPR 锁 4 waves/SIMD；`Q4_K`/`Q5_K` LDS 预载阶段 `sdot4(0x01010101, u)` 算精确 `d8*sumu` 消除 3× 误差放大；`ncols=1..8` 共核规约 | 冷 L2 `b6_mmvq_bench`：`gdn qkv` **`1.06×–2.40×`**、`qsa q col=8` **`1.78×–2.12×`**、`gdn out` **`1.44×–1.69×`**、`head Q5_K col=8` **`3.110→1.393 ms (2.23×)`** | **`ncols=T` vs `T×1` 100% 逐比特一致**（`BIT_EXACT=1` 关） |
| 39 | **2-Kernel (`T<=2`) + 向量化 `KS=8` (`T>=3`) 零-`s_w` Q8_0 `fused_gr`** | `fused_gr.cu` (`STRATA_HC_Q8=1`) | `T<=2` 全融合 2-kernel 彻底消除 `gr_norm_quant` 与 `gr_mid` 启动（**-192 launches/窗口**）；`T>=3` 零-`s_w` `KS=8` `RPW=2` + `inject` 前移至 `rg==0` 四波 `uint2` 向量化（消去 14 µs 尾停顿）；`gr_up` 4 lanes/block + 单次 `dpp_sum8`，+0 MiB 显存 | `fused_gr_bench 200 1 8 16`（较 Stage 6 Q8_0）：**`T=1: 33.0→20.7 µs (1.59×)`**、**`T=2: 36.9→28.0 µs (1.32×)`**、**`T=4: 40.4→32.2 µs (1.25×)`**、**`T=8: 49.3→38.0 µs (1.30×, 较 FP32 4.0×)`** | Q8_0 权重级（`0 differing` / `gr_multi` 32/32；`BIT_EXACT=1` 可退） |
| 40 | **零显存逐比特无损开关组 + `#477` 持久化热专家画像** | `strata-714-upstream.sh` (`EXPERT_PROFILE_SAVE=1`) | 隔离筛除占 45 MiB 的 `PLE_COMPACT` 与退化项 `GDN_SPLIT`/`ADAPT_MID=0`，启用 12 项零显存无损开关；开启 `--expert-profile-save` 跨重启热启动 | 零显存叠加 Stage 8 核：暖态 `Fib1024` 推至 `124.5 tok/s`、`T=1.0` `77.3 tok/s` | **100% 逐比特无损** |

---

### Stage 9 & Stage 9.5：“降智”根因彻查修复 + GPU/CPU 异构与大页池压榨（`333e59642`）

*核心成果：(1) 彻底根治 Stage 6/8 多轮会话 HC Q8_0 激活量化累积漂移与 `ssm_out K=6144` 单缩放压扁弱头问题（4 题全均 KL **`0.002598 → 0.000809 (-68.9%)`**，Top-1 `191/192`）；(2) INT8-KV 下 `Fib1024` 破 **`130.1 tok/s`**、窗口总热身压至 **`353 ms`** (`T=1: 19 ms`)、冷未命中 CPU 解码 **`91.6 → 97.1 tok/s (+6.0%)`**！*

| # | 优化 / 修复项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 / 精度收益 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 41 | **零激活量化 `fdot2` Q8_0 `fused_gr` + 融合 `gr_q8_tail_n<4>`** | `fused_gr.cu` (`HC_Q8_GFX906=1`, `QFUSE=1`) | 彻底取消 `xs` 与 `SiLU(lo)` 的 Q8_0 激活量化，用分块-4 展开预归一 `v_dot2_f32_f16` + 320-CTA `UP8_BLOCKS` 饱和 240 硬件槽位 + 融合下层 Q8_1 量化（**-97 launches/窗口**） | `max \|dR,dinject\|` 降 **37×–48×**（`0.0342→0.00071`）；多轮缓存 KL 降 **-90.9%**；冷态 `23.3..54.9 µs`（较 BF16 快 **1.8×–2.6×**） | FP16 激活×Q8_0 权重 (`BIT_EXACT=1` 关) |
| 42 | **合并 `qwen4exp` 官方采样卡与概率草稿 `explore_window` 防护** | `strata-714-upstream.sh`, `generate.cpp` | 显式声明 `"arch": "qwen4exp"` 合并官方精准编程 `0.6/0.95/20`（非思考自动合并 `0.7/0.8/20/presence=1.5`）；修复 `--serve` 学习拉伸在 `df2.prob()` 下污染窗口宽度 `T` | 消除缺 `top_p/top_k` 复读并避免 `df2_prob` 窗口抖动 | **100% 数学无损** |
| 43 | **异构双矩阵融合 `native_mmvq_pair2` + `small_640_tp` + 0-`ds_bpermute` DPP** | `native_mmvq.{hpp,cu}`, `shared_expert.cu` | 针对 GSQ-RCO 32/48 层异构 `gate_shexp != up_shexp` 与 12 层 QSA `wk+wv` 新增 `pair2`（**-60 launches/窗口**）；新增 47 层 `IQ4_NL` + 1 层 `Q8_0` `small_640_tp`；全核用 `0x128/0x124` + SGPR `readlane` 彻底清零 `ds_bpermute` | `pair2` 提速 **`1.69×–1.90×`**（`17.8→9.4 µs`）；`small_640` `Q8_0` **`1.65×`**、`IQ4_NL` **`1.18×`** | **100% 逐比特一致** |
| 44 | **多块 248K 词表 `argmax_rows` & 无屏障 `row_top_prob_split`** | `verify_kernels.cu` | 为 `STRATA_HIP_GFX906` 开启 61-CTA Wave64 DPP `argmax_rows` 与 16×64T 无屏障 `row_top_prob_split` | `V=248,320`：`argmax_rows` **`3.03×–4.56×`**（`35.4→7.8 µs`）；`row_top_prob_split` **`3.01×–3.82×`**（`88.1→23.1 µs`） | **100% 逐比特一致** |
| 45 | **融合 `NORM_ROPE=1` + 批量 `DF_PLE=1`** | `native_rope.cu`, `verify.cpp` | 融合 QSA Q/K RMSNorm + 部分 RoPE（省 **48 launches + 12 次拷贝/窗口**）；开启单遍批量 PLE 后处理 `STRATA_DF_PLE=1` | `rope_parity` 147,456/147,456 0 误差；`verify_batch_parity` 逐比特通过；`T=1` 破 **19–20 ms** | **100% 逐比特一致** |
| 46 | **`s26_tsum` / `dflash2` Wave64 寄存器 DPP 归约** | `s26_tsum.cuh`, `dflash2.cu` | 用 1 周期 `0xb1/0x4e/0x128/0x124` 寄存器旋转替换草稿器与路由专家 `ds_bpermute`（削减 **80%，5→1 条**） | `dflash2_q4_parity` 40/40、`native_expert_bench` 全格式逐比特一致 | **100% 逐比特一致** |
| 47 | **Broadwell 16-YMM 混合门控 `vpgatherdd` (`nt<=4`) + 单遍位平面 `Q2_0`** | `iq_avx2.cpp`, `iq_avx2_rows.inl`, `q2_avx2.{cpp,inl}` | 按 `(type, nt)` 精细门控：`IQ3_S` `nt=1..4` 跑 8-lane `vpgatherdd`、`nt>=5` 回退标量避开 16-YMM 溢出；补齐 `nt=5..8` 单遍循环与无溢出位平面 `Q2_0` | `IQ3_S` 单核 **`1.10×–1.27×`**；`Q2_0 down` **`2.02×–2.45×`**（`0.219→0.091 ms`）；冷态 CPU 未命中解码 **`+6.0%`** | `IQ` 逐比特 / `Q2` `1.6e-7` (`BIT_EXACT=1` 关) |
| 48 | **47.3 GiB 静态 2 MiB `hugetlb` 大页池承载 CPU 专家池** | `vm.nr_hugepages=24200`, `perf-max` | 预留 24,200 个 2 MiB 物理连续大页（持久化 `/etc/sysctl.d/99-strata-hugepages.conf`）使 `pinned.cu` 直接走 `MAP_HUGETLB`，并设 `ARENA_RAM_WAIT_S=0` 免除 20s 伪等待 | 彻底清零每个 2.2 MB CPU 专家 ~550 次 4KB dTLB 未命中；加载省 **-20 s** | **数学无损** |
| 49 | **原生 BF16 HC 融合核 `GR_GFX906_BF16=1` (`HC_Q8=0`)** | `fused_gr.cu` (`GR_GFX906_BF16=1`, `HC_Q8=0`) | 恢复 96 个残差混合 HC 原版 BF16 权重，以 `×64 + v_cvt_pkrtz_f16_f32` 无损 `fdot2` + 全精度 FP32 `gr_up` + `gr_q8_tail_n<4>` 同时加速尾层 BF16 Mixer | `max \|dR,dinject\| = 0`；冷 L2 提速 **`1.20×–1.56×`**；窗口压至 **`19/20/26/38 ms (353 ms)`**，`Fib1024` 破 **`130.1 tok/s`** | **BF16 权重 0 截断** |
| 50 | **单遍 `H128` MXINT8 分块缩放预填充 + `qwen4exp` 编程采样** | `dense_i8.cu` (`BLK=128`, `MIN_N=512`, `PA_FAST=0`), `DEFAULT_TEMP=0.6` | 单遍每 128 元素独立缩放（`119 VGPR, 0 spill`）解决 48 头 `ssm_out` 跨头压制，HC 保持 FP16，叠加 `0.6/0.95/20` 精准编程采样 | `ssm_out` 峰值误差降 **4.8×**；4 题全均 KL **`-68.9%` (`0.00081`)**，Top-1 **`191/192`**；`T=0.6` 均速 **`95.30 tok/s`** | MXINT8-128 (`BIT_EXACT=1` 关) |

---

### Stage 9.6 & Stage 9.7：256K FP16-KV 零损解码核 + 纯 FP32 BF16 HC + 满速预填充与多轮精确缓存（`6c6928e3c` / `14c3c83df` 最新线上默认）

*核心成果：在 Stage 9.6 先确立 `--kv fp16` + `BIT_EXACT` 满血参考基准并落地 `STRATA_EXACT_REPLY_CACHE=1` 后，Stage 9.7 专为 `gfx906` 补齐 3 个零损/纯 FP32 GPU 核并恢复满速预填充——在**零 KV 量化**下将 10K–17K 预填充拉回 **`1,055–1,138+ tok/s`（较 Stage 9.6 `>2.0×`）**、12K–17K 编程解码达 **`100.2–103.0 tok/s`（作答段 `124–125.6`）**、37.2K 跨流式解码 **`80.2–85.8 tok/s`**、多轮精确缓存命中 **`11,422/11,423` (`254 ms` TTFT)**，且相对 `BIT_EXACT=1` 首词 KL 仅 **`0.000100`**、**Top-1 `96/96 (100.0%)` 完全一致**！*

| # | 优化 / 修复项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 / 精度收益 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 51 | **256K `--kv fp16` 零损 KV 默认 + `g_wave_off=false` 防死锁** | `strata-714-upstream.sh`, `native_mmvq.cu` | 默认 KV 从 `int8` 切为 `fp16`（32K 显存驻留 + `6.00 GiB` 锁页内存，`13,119` 专家槽 / `779 MiB` 空闲）；`gfx906` 永久锁死 `g_wave_off=false` 杜绝 Wave32 核在 Wave64 死锁 | 彻底消除长上下文 KV 量化损，10.6K DFlash2 接受率由 `58.2%` 恢复至 **`70.1%+`** | **100% 零 KV 量化损** |
| 52 | **`STRATA_EXACT_REPLY_CACHE=1` 多轮精确生成 token 缓存** | `terminal/serve/server.py` | 按 `(prev_prompt, plain, canonical(reasoning, content, tool_calls))` 缓存助手生成至 `<\|im_end\|>` 的精确 token IDs 并多轮链式复用，同时处理多图 `<\|image_pad\|>` 别名与防重展开 | 消除 `chat_template` 空白规整与 BPE 重编码触发的 GDN 重读：Turn 2 精确复用 **`11,422 / 11,423` token (`254 ms` TTFT)** | **100% 精确 token 复用** |
| 53 | **100% 逐比特零损 FP16-KV QSA 解码核 `attn_chunk_f16_gfx906_kernel`** | `qsa_decode_attn.cu` (`STRATA_GFX906_ATTN_F16=1`) | XOR-swizzle `sq[G][HD]` 消除 96 次 Q 读 2-way LDS bank conflict + 2 级软流水 `uint4` K 读 + 16 步 DPP `reduce12_gfx906` + `spt[CHUNK][G]` 广播 + 4 路软流水 V 读（`43 VGPR / 0 spill / 4 CTAs/CU`） | `verify_attn_f16_exact` **`0 diff / memcmp=0`**，整模型隔离 KL **`0.000000000`**；32K 注意力 **`1.46×–1.59×`**，37.2K 解码回升至 **`80.2–85.8 tok/s`** | **100% 逐比特一致** |
| 54 | **FP16-KV 单遍 Flash QSA 提示词注意力核 (`KV_FP16=true`)** | `qsa_prompt_attn.cu` (`GFX906_PROMPT_ATTN=1`, `PA_FAST=0`) | 原生直读 FP16 `k_pool`/`v_pool` 并在 `SPLIT=true` 下用 `16384` 安全缩放保留 ~22-bit 精度，`sph` LDS 缩减 75%（`69 VGPR / 0 spill / 3 CTAs/CU`），叠加 `H128` MXINT8 + `GDN_CHUNKED` | `PROMPT_ATTN_FP16_KV` **`rel = 9.38e-7`** (`1.63×`)；10.6K–37.2K 预填充由 Stage 9.6 `~550` 飙升至 **`1,055–1,138+ tok/s (>2.0×)`** | 22-bit 拆位 FP16 (`BIT_EXACT=1` 关) |
| 55 | **100% 纯 FP32 激活零溢出 BF16 HC `gr_down_bf16_f32_gfx906_kernel`** | `fused_gr.cu` (`STRATA_GR_GFX906_BF16=2`) | 彻底去除 Stage 9.5 `fdot2` 的 `×64` FP16 激活截断，在 `2×640`-float LDS 内保持全程 32-bit FP32 激活 + 精确 BF16→FP32 权重，全 `T=1..8` **`spill=0, priv=0`** | `T=1: 26.1 µs` / `T=4: 40.2 µs` / `T=8: 76.5 µs`（较旧 FP32 基线 **`2.0×–2.5×`**）；单遍 KL 仅 **`3.2e-6`**，`gr_multi_parity` 32/32 0 失败 | **纯 FP32 激活×原生 BF16** |

---

### Stage 10：社区前沿零损融合 + `gfx906`/Broadwell 底层算子全栈极限重构（`b1d09feca`..`16b85974c`，最新线上默认）

*核心成果：在严格坚守 **`--kv fp16` 零 KV 量化损**、**纯 FP32 激活 × 原生 BF16 HC**、**+0 MiB 永久显存占用 (`13,119` 槽 / `777 MiB` 空闲)** 与 **禁止任何降智路由/丢专家黑名单开关** 的红线下，完成 13 轮零损提交（`S10.1`–`S10.13`）与 4 项严格 opt-in 对拍实验（`EXP-A–D`）。每 Verify 窗口净削减 **`>228` 次 kernel 启动**，将 FP16-KV 窗口热身压至 **`1:20 2:18 3:21 4:22 5:26 6:28 7:32 8:33 ms (554 ms)`**（`T=8` 直降 **`-25.0%`**，甚至快过 Stage 9.5 INT8-KV 的 `38 ms`！），短提示词 TTFT **`-52.7%`**（`1,270 → 600 ms`），38.5K 跨流式解码飙至 **`110.9 tok/s (+12.4%)`**，108.6K 跨流式 FP16-KV NIAH 稳跑 **`1,083.2 / 85.0 tok/s` (100% PASS)**！*

| # | 优化 / 移植项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 / 精度收益 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 56 | **S10.1：尾层 `FUSE_HEAD_GR=1` + `SHORT_READ=128` + 上游稳定性/确定性移植** | `verify.cpp`, `ple_reader.cpp`, `conversation_cache.cpp`, `kv_stream.cu`, `verify_kernels.cu` | 打通 Layer 47 `w_inject==nullptr && apply==true` 融合（省独立 `gr_write_multi` + 320 KB `R_` 往返）；`vm.swappiness=1`；移植 `--deterministic`、`#5530` 原子 `ConversationCache::put`、`#5273` `kv_stream` 越界保护、`T-576` `gdn_gate` 覆盖修复 | 消除 Layer 47 尾层启动与宿主机换页抖动；`ple_reader_test`/`kv_stream_parity` 100% PASS | **100% 逐比特一致** |
| 57 | **S10.2：Prefill 分块环调优 (`#7713` / `#7712` / `MMQ_TIER_SORT`)** | `prefill/prefill.cpp`, `copy_events.hpp` | 移植 `#7713` `PREFILL_STAGE_GRP=256`、`#7712` `PREFILL_STAGED_SPARSE_EV=1` 并扩展至 `i8_l`；为 OWN-I8 分块步进解锁 `MMQ_TIER_SORT=1` | 消除小粒度 PCIe 事件同步气泡，`copy_events_test` / `mmq_resident_sort_test` PASS | **100% 逐比特一致** |
| 58 | **S10.3：零冲突 XOR-Swizzle 纯 FP32 BF16 `fused_gr` (`GR_GFX906_BF16=3`)** | `fused_gr.cu` | 借鉴 `#7709` 思想并适配 Vega 20：16 KB `j^4` XOR-swizzle 零 bank-conflict LDS + 双累加 `ds_read_b128` 向量化读（`38–54 VGPR, 0 spill`） | `T=8`: **`76.6 → 51.6 µs (-32.6%)`**（每窗抢回 `~2.4 ms`）；64/64 FP64 `gr_multi_parity` PASS | **纯 FP32 激活×原生 BF16** |
| 59 | **S10.4：解锁部分驻留 `dev_hits` 下的逐比特 `STRATA_LFUSE=1`** | `verify.cpp`, `iq_kernels.cu` | 解除 `lfuse_on` 对 `ar_on()` 的死限制，扩展 `combine_k10_vec4_hits` 原生兼容 `sg_gated_` | 每窗口直省 **-96 次启动**（48× 门控投影 + 48× 缩放）；`native_multi_parity` PASS | **100% 逐比特一致** |
| 60 | **S10.5：批量向量化 `kv_append_fp16_steps`** | `verify.cpp`, `qsa.cu` | 替代 `--kv fp16` 下 `for` 循环逐 token 启动 2-CTA 微核与标量写锁页 host 镜像；16B 合并写显存+锁页主机镜像（`14 VGPR, 0 spill`） | 每窗口直省 **-84 次启动**；`kv_steps_parity` 169/169 逐比特 PASS | **100% 逐比特一致** |
| 61 | **S10.6：`gfx906` Wave64 窄 Tile `i8b16/i8b32` 增量 Prefill MoE (`#7009`)** | `i8_expert.cuh`, `iq_kernels.cu` | 针对 `64 <= B <= 256` 增量预填充设计 0-spill `BM=16/32` 窄列核（`tm=9/7`），消除 `BM=128` 大量空算 padding 0 | `448-tok` MoE **`-35.6%`**；103-tok 短提示词 TTFT **`1,270 → 600 ms (-52.7%)`**；`native_i8_parity` PASS | **100% 逐比特一致** |
| 62 | **S10.7：QSA `wik+wiq` 融合 + 多 CTA `qsa_block_topk_split` + `kv_stream` 预取** | `native_bf16.cu`, `qsa_select.cu`, `kv_stream.cu` | 融合同输入 `wik+wiq` BF16 投影（**-12 launches/窗**）；重写 HIP 多 CTA `qsa_block_topk_split` (`TOPK_SPLIT=1`)；`kv_stream` 跨 token 印记去重与成对预取 | `qsa_block_topk_split` **`2.22×` @ 104K / `3.14×` @ 256K**；38.5K 解码推升至 **`110.9 tok/s (+12.4%)`** | **100% 逐比特一致** |
| 63 | **S10.8：36 层 GDN `(wqkv, wg)` 异构双融合 + 3 屏障双缓冲 GDN 递归** | `native_mmvq.cu`, `verify_kernels.cu`, `verify.cpp` | 新增 `native_mmvq_pair2_nm` + `gfx906_hetero_pair_2560_512_tp_kernel<1..8>` 覆盖全 36 层 GDN（`56–64 VGPR, 0 spill`, **-36 launches/窗**）；双缓冲 `gdn_step_norm_multi_kernel` 保留 2-launch `COMMIT_BATCH=1` | GDN `(wqkv, wg)` **`1.15×`**（每窗 `-0.46 ms`）；`gdn_step_norm` `28.30 → 27.78 µs`；`gdn_parity` PASS | **100% 逐比特一致** |
| 64 | **S10.9：精确移植 `#7676` 无损自适应专家套件（严拒降智开关）** | `idle_drain.hpp`, `kmiss_tier.hpp`, `prompt_tail.hpp`, `generate.cpp` | 移植 `IDLE_ADAPT_DRAIN=1`（避开 CPU 专家流争抢 DDR4）、`ADAPT_KMISS=2,4`（防冷专家冲刷热槽）、`PROMPT_TAIL=1`（尾 64-tok 预热显存槽），实机校准 `--adapt-every 8 --adapt-swaps 48` | 消除 PCIe 换槽与 CPU 专家争抢内存带宽 33%–43% 互拖；3 项独立单测全 PASS | **100% 数学无损** |
| 65 | **S10.10：解锁 9 层 `Q2_0` 无屏障 `dep_task` + Broadwell 16-YMM 深度重写** | `pool.cpp`, `iq_avx2_rows.inl`, `iq_avx2.cpp` | 为全部 9 层 `Q2_0` down 解锁 Mode 7 无屏障 `dep_task`；重写 17 层 `IQ3_XXS` (`Fmt32<118>`) 并校准 `iq256_variant_for`；256b `vpshufb` 向量化 `iq4nl_rows` + 6.7× 预取修复 + `act_quant_q8_1_avx2` | `pool_tasks_test` / `iq_avx2_parity` / `q2_bitplane_parity` 全 PASS，消除 `Q2_0` 同步长尾 | **100% 逐比特一致** |
| 66 | **S10.12：DFlash2 有符号 2-insn nibble 解码 + `v48/v49` LDS GEMM + 0-spill 选择器** | `dflash2.cu` | `df2_q4_to_s8` 2 指令有符号解码（清零 `xsum` dp4a）；`gemm4_lds_kernel` 分层调度 `v48` (`78 VGPR`, 3 CTAs/CU, `<=4096` 行) 与 `v49` (`60 VGPR`, 4 CTAs/CU, `>=6144` 行)，0 spill；`select_kernel` 溢出 `23 → 0` | `gate+up 77.5→63.0 µs`、`down 52.6→33.4 µs`、`fc 85.3→51.2 µs`；草稿 **`-0.17 ms/窗`**；`dflash2_q4_parity` 40/40 PASS | **100% 逐比特一致** |
| 67 | **S10.13：`IQ4_NL` 5-wave `multi_down` 路由 + `Q2_0` `addrspace(1)` `global_load`** | `iq_kernels.cu` | 将 39/48 层 `IQ4_NL` (`d_type=20`) 从 `83-VGPR` LDS 核路由至 `49-VGPR` (5 waves/SIMD) `native_down_multi_kernel<20>`；9/48 层 `Q2_0` 权重指针显式强转 `addrspace(1)` 发射 `global_load` 替代 `flat_load` | `IQ4_NL T=1: 45.8→39.8 µs (-13%)`、`Q2_0 T=8: 73.0→71.0 µs`；受控 A/B 显存命中专家 **`-0.15 ms/窗`**，SHA-256 完全一致 | **100% 逐比特一致** |
| 68 | **EXP-A（严格 opt-in）：移植 `#7707` `--kv k8t4` / `--kv turbo4` 到 `gfx906` HIP** | `kv_q4.cu`, `qsa_decode_attn.cu`, `kv_stream.cu` 等 16 文件 | Signed FWHT-256 + 128 维 Lloyd-Max 4-bit KV（含 Wave32 显式宽度与 HIP 提示词回退保护，**默认 `--kv fp16` 零改动**），HSACO 仅 `17–23 VGPR, 0 spill` | `k8t4` 省 **61% KV RAM (`6.0→2.32 GiB`) + +241 专家槽**，38.5K & 108.6K NIAH 全 PASS（详见下表） | 有损 KV（**严格 opt-in**） |

#### 显式 Opt-In 对拍实验矩阵（`EXP-A`–`EXP-D`，默认主线均保持关闭）

| 实验项 | 启用方式 | 实测速度 / 资源收益 | 精度 / 10K KL / 38.5K–108.6K NIAH | 最终定论 |
| :--- | :--- | :--- | :--- | :--- |
| **`EXP-A1` (`--kv k8t4`)** | `KV_TYPE=k8t4` | KV 锁页 RAM **`6.00 → 2.32 GiB (-61%)`**，专家槽 **`+241` (`13,316`)**；38.5K/108.6K 预填充 `-11%`（HIP 提示词核回退）、解码 `93.0 / 78.8 t/s` | 10K KL `0.00079` (`top1_ok=True`)；**38.5K & 108.6K NIAH 均 100% PASS** | **推荐作为 128K–256K 省内存极限档 opt-in** |
| **`EXP-A2` (`--kv turbo4`)** | `KV_TYPE=turbo4` | KV RAM **`1.55 GiB (-74%)`**，专家槽 **`+292` (`13,367`)**；108.6K 解码 **`94.0 t/s (+10.6%)`** | 10K KL `0.00043`；**38.5K NIAH 失败 (`ok=False`)** | **严禁替代默认 `--kv fp16`**（4-bit K 存在长文召回风险） |
| **`EXP-B1` (`LOOKUP_CHAIN=8`)** | `LOOKUP_CHAIN=8` | 自由代码持平（`93.6→93.4`）；**代码重构/编辑 (`edit_384`) `+1.7%` (`92.08 → 93.67 t/s`)** | **100% 相同 SHA-256（逐比特零损）** | **代码编辑场景可选 opt-in** |
| **`EXP-B2`（激进宽窗口）** | `DF2_PROB_CONF=0.45 DF2_MIN_T=4` | **`code_256` 退化 `-9.1%` (`93.6→85.1`)、`algo_512` 退化 `-2.2%`**（多余废草稿额外触发 CPU 专家未命中） | 100% 相同 SHA-256 | **实测证伪，维持 `0.60 / MIN_T=2` 默认** |
| **`EXP-C` (`PA_FAST=1 + MIN_N=256`)** | `PA_FAST=1` *(不建议配 `MIN_N=256`)* | 8.7K/10.8K/38.5K 预填充 **`+4.7%～+4.9%`**（`1,042→1,091`、`1,109→1,162 t/s`）；但 `MIN_N=256` 拖慢 353-tok 冷请求 `1,906→2,990 ms` | 10K KL `0.00024` (`top1_ok=True`)；38.5K NIAH PASS | 仅长文吞吐优先时单开 **`PA_FAST=1`** |
| **`EXP-D` (`PREFILL_CPU_SHARE=auto`)** | `PREFILL_CPU_SHARE=auto` | **中短增量预填充暴涨**：`353t` `1,906→1,559 ms (-18.2%)`、**`521t` `2,001→1,378 ms (-31.1%, +45.2% t/s)`**、`1,363t` `2,782→2,219 ms (-20.2%)`；8.7K/38.5K 仅 `-0.4%/-0.7%` | **10K KL 与基线逐比特完全相同 (`0.00053275 == 0.00053275`)**；38.5K NIAH PASS | **Stage 11.6 全面复核后已晋升为默认开启！** |

---

### Stage 11：深度算法重构与物理极限突破（解放算法自由度 + 双轨精度门禁，`S11.1`–`S11.7` + 第二轨激进实验室）

*核心成果：在双轨科学精度门禁（第一轨对标 FP64 真值、端到端多题+多轮平均 KL `<= 0.001` 且 43.7K/114.5K 跨流式 NIAH 100% 召回；第二轨默认 OFF 给出完整速度-智商对照账单；保留 `BIT_EXACT=1` 一键回退）下，彻底放开底层重写自由度，完成 7 项核心重构（`S11.1`–`S11.7`）与 2 项第二轨激进实验（`EXP-S11-GDN`、`EXP-S11-HC320`）。在保持 **`--kv fp16`、`13,121` 槽 (+2)、`779 MiB` 空闲显存 (+2 MiB) 与全核 `0 spill`** 下，将 6 题+多轮平均 KL 压低至 **`0.000049–0.000066`（较 Stage 10 再降 ~10×）**，同时把 `248K Q6_K lm_head` 推至 **`704 GB/s` (80.3% HBM2 峰)**、DFlash2 草稿压至 **`2.30–2.58 ms`**、单行 `T=1` 压至 **`17.5–17.8 ms`**、中短/多轮增量 TTFT 直降 **`-20.8%～-31.0%`**、18.3K/43.7K/114.5K 预填充推升至 **`1,150.8 / 1,154.7 / 1,110.2 tok/s`**，并补齐 `--kv k8t4` 原生 `gfx906` 解码+预填充注意力核！*

| # | 优化 / 重构项目 | 涉及文件 / 参数 | 核心原理与 HSACO 寄存器纪律 | 单项实测提升 / 端到端收益 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 69 | **S11.1：扫除 `verify.cpp` 全部 8 处 `n > 1` 单行退化** | `verify.cpp`, `native_bf16.cu`, `gr.cu`, `mmvf_rows_parity.cpp` | 将第 `1554/1738/1784/2102/2733/2960/3039/3074` 行的 `n > 1` 限制放宽至 `n >= 1`，消除单 token 窗口与拆组尾行退回未融合慢路径多出的 200+ 次核启动 | 彻底消除 `T=1 > T=2` 倒挂；实跑 `T=1` 压至 **`17.49–17.81 ms`** (`GPU-reach 14.02 ms`)，`learned` 画像 `T=1` 热身 `24→21 ms (-12.5%)` | **100% 逐比特一致** |
| 70 | **S11.2：`248K Q6_K / Q5_K lm_head` 加载期原地 64 行 SoA Tile 重排 (`+0 B` VRAM)** | `native_mmvq.{hpp,cu}`, `native_head.cpp`, `dflash2.cpp`, `mtp.cpp`, `b6_mmvq_bench.cpp` (`STRATA_HEAD_SOA=1`) | 加载期原地对只读 `head_w_` 做 64-Row SoA Tile 重排（`+0 B` 额外显存），重写 Wave64 DPP 突发宽加载归约核（全部 16 核 **`35–63 VGPR, 0 spill`**），一次双杀 Verify 与 DFlash2 248K 头 | `Q6_K (521 MB, cols=7/8)` 实测 **`0.741 ms` (`704 GB/s` = 80.3% HBM2 物理峰!)**，单步 Verify+DFlash2 双杀净省 **`-0.703 ms/步`**；`b6_mmvq_bench --soa 40` PASS | **FP64 级同精度（默认 ON，`BIT_EXACT=1` 回退）** |
| 71 | **S11.3：DFlash2 全链路 Wave64 DPP 重写** | `dflash2.{hpp,cpp,cu}` | 用 Wave64 单遍寄存器 + DPP Top-16 重写 `topk_part/merge`（`400+ → 0` 条 `ds_bpermute`，LDS **`16 KB → 64 B`**）；特化 `conv_*_quant<8>` 消除 480 指令软件除法；融合末层 `head_xq` 与选择器复用 | 非捕获 `3.869 → 3.175 ms`，实跑图捕获 **`draft = 2.30–2.58 ms/窗`**（较 Stage 10 `3.17–3.87 ms` 再省 `0.7–1.3 ms`）；`dflash2_q4_parity 40/40` PASS | **FP64 级同精度** |
| 72 | **S11.4：36 层 GDN `RG=8` 锁步融合递归 & 批量 Commit** | `verify_kernels.cu` (`STRATA_GDN_RG8=1`) | 将每 CTA 行组从 `RG=4 (RPG=32)` 翻倍至 `RG=8 (RPG=16)` 减半 FMA 依赖链；Wave32-in-Wave64 DPP 零 `ds_bpermute` 归约 + `oc_s` LDS 延迟尾处理（2 屏障/tok）；`commit_layers_rg8` **`48 VGPR (5w/SIMD)`**、`verify_fast` **`62–64 VGPR (4w/SIMD)`**，全 23 核 **`0 spill`** | 36L GDN Commit **`-15.4%`**（保留 2-launch `COMMIT_BATCH=1`），36L Verify **`-8.2%`**；`STRATA_BIT_EXACT=1 gdn_parity` 0 失败 | **FP64 级同精度（默认 ON，`BIT_EXACT=1` 回退）** |
| 73 | **S11.5：Broadwell AVX2 专家微调 + 跳过纯 GPU token `act_quant`** | `iq_avx2.cpp`, `iq_avx2_rows.inl`, `expert_source.cpp` | 优化 `IQ3_S` `nt=1..4` AVX2 内核微架构调度；当某 token 当层无 CPU 路由专家时直接跳过 `act_quant_q8_1_avx2` | `iq3_s` `nt=1/2/3/4` **`+8.1% / +12.4% / +16.0% / +6.7%`**；实跑 `actq` 耗时从 `0.56–0.67` 压至 **`0.03–0.20 ms/窗 (-70%)`**；`iq_avx2_parity` PASS | **100% 逐比特一致** |
| 74 | **S11.6：`PREFILL_CPU_SHARE=auto` 晋升默认 + 原生 `gfx906` `v_dot2` Prefill HC 双核** | `prefill/kernels.{hpp,cu}`, `prefill/prefill.cpp`, `prefill/gr_upmix_parity.cu`, `strata-714-upstream.sh` (`HC_UPMIX=1`, `HC_DOWN_FUSE=1`) | ① 补测 `376/658/1713/12K` + Turn 2/3 全量 KL 复核后将 `PREFILL_CPU_SHARE=auto` 晋升默认开启；② 编写统一 `128×128` (`8×8` 线程瓦片, 5 指令无分支 `bf16→f16`, XOR-swizzle `32 KB` LDS = 2 blk/CU, **`116 VGPR (2w), 0 spill`**) 的 `gr_upmix_gfx906_kernel` 与 `gr_down_silu_inj_gfx906_kernel` (`T>=2048`) | ① 中短/多轮增量 TTFT 直降 **`-20.8%～-31.0%`**（`103t: 600→542 ms`, `376t: -31%`, `658t: -29%`, `1713t: -24%`）；② `gr_upmix` **`1.42×–1.83×`**（精度较 rocBLAS 提 **`687×`**）、`gr_down_silu_inj` **`1.04×–1.17×`**（精度提 **`168×`**），18.3K GPU 时间线 **`15,489 → 15,013 ms (-476 ms, 1,150.8 t/s)`**，43.7K 达 **`1,154.7 t/s`**，34/34 `gr_upmix_parity` PASS | **FP64 级同精度（精度反超 rocBLAS `168×–687×`，默认 ON）** |
| 75 | **S11.7（Opt-In 支线）：`--kv k8t4` 原生 `gfx906` 解码与预填充注意力核** | `qsa_decode_attn.cu`, `qsa_prompt_attn.cu`, `kv_hybrid_parity.cpp` (`KV_TYPE=k8t4`) | 补齐 `attn_chunk_kernel_gfx906_opt<false, true>` (**`47 VGPR (5w/SIMD), 11,264 B LDS, 0 spill`**) 与 `prompt_attn_gfx906_kernel<SPLIT, false, 2>` (`KV_KIND=2`, INT8 K + `_Float16` 质心 LUT Turbo4 V, **`82 VGPR (3w/SIMD), 0 spill`**) | 消除 Stage 10 的 `-11%` 预填充慢核回退：18.3K/43.7K/114.5K 预填充恢复至 **`1,114.5 / 1,103–1,135 / 1,085.4 t/s`**（仅 `-2.4%` vs S11 FP16，反超 S10 FP16!）；`T=8` 热身 `47→41 ms (-12.8%)`，省 **61% KV RAM (`2.32 GiB`) + +247 槽 (`13,368`)**；`kv_hybrid_parity 6/6` PASS | 有损 V（**严格 Opt-In**，KL `0.000087`, 43.7K/114.5K NIAH 全 PASS） |

#### 【⚠️ 激进加速实验报告：速度 vs 智商权衡】（Stage 11 第二轨 Opt-In 实验室，默认均关闭）

所有第二轨激进实验均独立封装在默认关闭的开关下，与第一轨默认基线在完全锁定频率（`1850 / 1175 / 1278 MHz`）和同一套 6 题+多轮 KL / 43.7K / 114.5K 跨流式 NIAH 套件上完成端到端实测对账：

| 实验项（默认均 OFF） | 启用开关 | 速度 / 显存 / 内存实测收益 | 智商代价：6 题+多轮 KL / Top-1 / DFlash2 接受率 / 43.7K & 114.5K NIAH | 潜在降智边界与启用建议 |
| :--- | :--- | :--- | :--- | :--- |
| **`EXP-S11-GDN`**<br>*(逐列动态缩放 FP16 GDN 状态压缩传输)* | `GDN_STATE_FP16=1`<br>(`STRATA_GDN_STATE_FP16=1`) | **隔离微基准**：36L GDN Commit 提速 **`-24.1%～-45.4%`**（`nk=1..8: 0.366–0.527 → 0.200–0.400 ms`，等效 **`1,130.7 GB/s`**；全核 `49–63 VGPR, 0 spill`）；**端到端实跑**：`p10k_t1` `118.7 vs 118.6`、`p10k_t3` `108.0 vs 105.2`、`code_256` `108.1 vs 108.3 t/s`（净省 `~0.16 ms/窗`），43.7K/114.5K 预填充因分块 pack/unpack 慢 `-0.4%`（`+1.52 MiB` 全局临时缓冲，关闭时 `+0 B`） | **6 题均值 KL = `0.000079` (`6/6` Top-1)**；Turn 1→2→3 KL **`0.000008 → 0.000011 → 0.000002`**（零滚雪球）；DFlash2 接受率 `72.3%–73.5%` 零下跌；**43.7K NIAH 100% PASS (`STRATA-MI50-S11-7492-ALPHA`)、114.5K NIAH 100% PASS (`VEGA20-HBM2-9183-OMEGA`)** | **实测智商几乎无损**（每列独立动态 `amax/65000` 缩放彻底规避 FP16 溢出/下溢），仅在极长连续生成（数千步反复 re-quantize）存在理论极微尾差；因第一轨无损 `RG=8` 已将 Commit 压至 `0.37–0.53 ms`，端到端净收益仅 `~0.5%`，故保持默认 OFF，可供超长生成带宽压测或未来扩展至减半多会话 GDN 状态内存时启用 |
| **`EXP-S11-HC320`**<br>*(窄矩阵 `N=320` INT8 Block-64 HC 读/融合)* | `HC_UPMIX=0 HC_DOWN_FUSE=0 DENSE_I8_MIN_N=320 DENSE_I8_ROT64=1 DENSE_I8_UPMIX=1` | **长文 GPU 时间线**：18.3K `15,013 → 14,880 ms (-133 ms, +0.9%)`、43.7K `37,281 → 36,978 ms (-303 ms, +0.8%)`（HC 总耗时 `1,552 → 1,336 ms`）；**但短/端到端反向吃亏**：`p256/p512` 慢 `+2.4%～+3.0%`（`1448/1455 vs 1406/1421 ms`），`p16k` 端到端墙钟 `16,043 vs 15,920 ms`（ROT64/量化开销抵消收益） | **6 题均值 KL = `0.000048` (`6/6` Top-1)**；Turn 1→2→3 KL `0.000024 → 0.000009 → 0.000003`；**43.7K NIAH 100% PASS (`STRATA-MI50-S11-7492-ALPHA`)** | 虽在单轮/3轮短测中 KL 表现极佳，但对 GSQ-RCO 未量化 BF16 HC 权重施加 block-64 INT8 量化存在潜在分布偏移风险，且**总速度已被第一轨完全无损的原生 `v_dot2_f32_f16` `gr_upmix` + `gr_down_silu_inj` 追平并在短提示词上反超**，**不建议开启** |
| **`S11.7` (`--kv k8t4` 升级版)**<br>*(INT8 K + Turbo4 V，原生 `gfx906` 解码+预填充核)* | `KV_TYPE=k8t4` | **资源大省**：KV 锁页 RAM **`6.00 → 2.32 GiB (-61%)`**，常驻专家槽 **`13,121 → 13,368 (+247 槽, +0.46 GiB VRAM)`**；**速度全面追平**：`T=8` 热身 `47→41 ms (-12.8%)`，43.7K/114.5K 预填充 **`1,103–1,135 / 1,085.4 t/s`**（相对 S11 FP16 仅 `-2.4%`），43.7K 解码 **`97–108.7 t/s`**，114.5K 解码 **`86.5–90.2 t/s`** | **6 题均值 KL = `0.000087–0.000090` (`6/6` Top-1)**，Turn 1→2→3 KL `0.000170 → 0.000024 → 0.000069`；**43.7K & 114.5K NIAH 均 100% PASS**；短/多轮小窗口草稿接受率略低于 FP16（`T2/T3: 55%–58%` vs FP16 `70%–73%`） | V 向量 4-bit Lloyd-Max 量化在精细代码重构/多轮细粒度对比中会轻微拉低草稿接受率与 `max|dl|`（`2.3–3.1`），但在 128K–256K 超长文与并发会话内存吃紧场景下**性价比极高，是唯一推荐的省内存 Opt-In 档位** |

### Stage 12：多并发批处理零浪费底层重构 + 真·半容 GDN 显存回哺 + 原生 16 行宽窗口冲破 `200+ tok/s`

在坚守 `solo`（`PARALLEL=1`, `--kv fp16, res=32K`, `13,119` 槽）单人性能与精度 **100% 零回退** 及 `BIT_EXACT=1` 逐比特参考链路完好的前提下，基于 Stage 12 Phase 1 的 `STRATA_BATCH_DF2=0 + STRATA_BATCH_SELF_COMMIT=1` 架构（`C=1` 自动走满血单槽 DFlash2、`C>=2` 走零 commit/零重捕自提交批处理），一次性打穿了多并发批处理路径的全部软件浪费与显存瓶颈，并将 `gfx906` 原生批处理窗口扩展至 **`STRATA_VERIFY_MAX_T=16`**：

| # | 优化项与修改文件 | 核心底层机制与 HSACO 实测（全部 `0 spill`） | 实测收益 |
| :---: | :--- | :--- | :--- |
| **S12.1** | **解开流式 KV 多槽合批 QSA 三重死锁** (`verify.cpp`, `kv_stream.cu`, `qsa_decode_attn.cu`, `qsa_select.cu`) | ① 默认在 `gfx906` 开启 `STRATA_BATCH_QSA_STREAM_OPT=1`；② 修复 `verify.cpp` 硬编码 `std::max(..., 1024)` 改为基于真实需求 `ntok * max_pages_per_q + 16` 并同步修复 `kv_stream.cu` `resolve_body` 的 `n_slots < 1024` 时钟扫描与 `KvCopyGroups` 紧凑排布（消除既有 96 B 溢出并砍 LDS `16384→2048 B`）；③ 扩展 Stage 9.7 `attn_chunk_f16_gfx906_slots_kernel`（**`41 VGPR, 0 spill`**）与 Stage 11.7 `attn_chunk_gfx906_opt_slots_kernel`（**`45–46 VGPR, 0 spill`**）接入 `qsa_decode_attn_slots` / `qsa_decode_attn_batch_rows` | 8 槽 5.5K 跨流式 KV 下全 12 层 QSA `scores+topk (1.11) + kv-resolve (0.42) + attention (1.42)` 仅 **`2.95 ms/窗`**；`res=4K/8K/16K/32K` 全畅通 |
| **S12.2** | **36 层多槽 GDN 升级 `RG=8` + 解锁 `QFUSE` + 真·半容 `GDN_STATE_FP16=1`** (`verify_kernels.{hpp,cu}`, `session.cpp`, `layer.cpp`, `conversation_state.cpp`, `prefill.cpp`, `generate.cpp`, `verify.cpp`) | 将 `gdn_step_norm_groups` 升级至 `RG=8` Wave64 DPP 核（`gdn_step_norm_groups_fast_kernel`，**`55–58 VGPR, 4w/SIMD, 0 spill`**）；修复 `#1139` 恢复 `batch_rec_` 下 `STRATA_QFUSE=1`（再省 **-36 次 `native_quantize_q8_1`/窗**）；将 `GDN_STATE_FP16=1` 改造为 `SessionState` 原生半容物理分配（每槽 GDN 状态 `108 → ~54.8 MiB`，预填充复用每卡 3 MiB 共享 FP32 临时缓冲，并在 `session_identity` 加入 `gdn_state_fp16` 防 SSD 持久化缓存冲突） | `P=8` 单槽显存 `0.60 → 0.54 GiB`，立省 **`+482 MiB` 显存 → 回哺 `+261` 常驻专家槽 (`10,999→11,260`)**；`P=4` 紧凑档达 **`12,298` 槽 (`+439` vs FP16)**；36L GDN 递归压至 **`2.31 ms/窗`** |
| **S12.3** | **多槽微核启动大合并：`gdn_conv_l2_groups` + `indexer_append_groups` + `kv_append_*_slots`** (`verify_kernels.cu`, `native_qsa_indexer.cu`, `qsa.cu`, `kv_q8.cu`, `kv_q4.cu`, `verify.cpp`) | 新增 `GdnConvGroups`（`12 VGPR, 0 spill`）将 36L×8 槽 **288 → 36 次**启动；新增 `QsaIndexerGroups`（`44–47 VGPR, 0 spill`，可选融合 `tail_snap`）与 `kv_append_fp16_slots` (`14 VGPR`) / `kv_append_k8t4_slots` (`20 VGPR`, 单 launch 融合 K INT8 + V Turbo4 + 锁页镜像写) / `kv_append_q8/q4/turbo4_slots`（全部 `0 spill`），将 12L KV+Indexer **288 → 36 次**启动 | 36L `GDN conv` 压至 **`0.34 ms/窗`**，12L `kv+idx append` 压至 **`0.27 ms/窗`**，每窗净砍 **`-504` 次微核启动** |
| **S12.4** | **解锁 `batch_rec_` `dev_hits` + `LFUSE` + 多槽 `DF_PLE`** (`verify.cpp`, `native_ple_postops.{hpp,cu}`) | 在 `--pcie-frac 0` 下解除 `batch_rec_` 对 `device_hits_plan` 与 `LFUSE`（48 层共省 **96 次**共享专家门控投影/缩放）的封锁；新增 `PleSlotGroups` 与 `native_ple_postops_slots_snap`（`conv_residual_slots_kernel` `16 VGPR`、`history_slots_snap_kernel` `23 VGPR`，消除 `0 spill`） | `plan+bell` 压至 **`0.91 ms`**，`shared+quant` 压至 **`3.12 ms`**，Layer 1 PLE 零逐槽循环 |
| **S12.5** | **HIP 原生 `16` 行宽窗口 (`kVerifyMaxT = 16`) + `T>8` 快路径分片修复** (`engine/CMakeLists.txt`, `native_mmvq.cu`, `native_bf16.cu`, `kv_stream.hpp`, `qsa_select.{hpp,cu}`, `qsa_decode_attn.hpp`) | 在 `STRATA_HIP_GFX906` 下启用 `STRATA_VERIFY_MAX_T=16`（保持 `PARALLEL=1` `max_t=8` 零开销），扩 `KvResolveGroups`/`QsaScoreGroups`/`QsaAttnSlotPools`/`GdnGroups`/`PleSlotGroups` 至 16 槽（全部 `sizeof <= 2048 B`）；修正 `native_mmvq.cu` `NCOLS>=13` `R=1` 消除 `Q6K`/`IQ4NL` 栈溢出；并在 `native_mmvq.cu` (`wave_launch_n`/`pair2`/`pair2_nm`) 与 `native_bf16.cu` (`multi`/`pair`) 将 `9..16` 行路由至 `8 + (T-8)` 的 `gfx906` LDS-staged / `launch_rows` 快核，一举砍掉 `T>8` 回退悬崖 **`-15.8 ~ -28.5 ms/窗`**！ | **`C=12` `77.04 → 61.22 ms/窗`**；**`C=16` `102.30 → 73.81 ms/窗` (`-28.5 ms`)**，单卡 MI50 冲破 **`182.68 tok/s` (`agg_dec~`) / `201.5 tok/s` 均稳态 / `216.8 tok/s` 峰值稳态**！ |
| **S12.6** | **服务层并发硬化 + 6 档一键预设** (`terminal/serve/server.py`, `deploy/mi50/strata-714-upstream.sh`) | 修复 `Service._ids_key` 仅采样首 8+尾 16 token 导致多子代理共享 10K+ 系统提示词且等长回复时 `_prepared_prompts` 哈希碰撞的隐患（改为全量 `hash(tuple(ids))`），按 `--batch` 扩容 `_reply_cache_keep`；在 `strata-714-upstream.sh` 封装 `solo`/`agent-fp16`/`agent-compact`/`swarm`/`swarm12`/`swarm16` 预设（默认启用 `CKPT_POOL=1`/`SLOT_CKPT_MOVE=1`/`SLOT_COPY_DIRECT=1`/`SLOT_COPY_BATCHSYNC=1`），`swarm12`/`swarm16` 默认 `CTX=131072` 压缩每槽显存至 **`0.32 GiB`**（`+1,480..+1,950` 专家槽！）并加固 `stop_srv` | 16 线程 10K 共享前缀并发压测 `0` 碰撞/`0` 串台；12.4K 多轮前缀复用 **`12,398/12,427` (`222 ms`)**，跨槽克隆 **`27.3–42.1 ms`** |

#### Stage 12 同机受控并发基准对比账单（`DECODE_TIMING=0`, 200 tok/路, `192.168.98.111`）

| 档位 / 版本 | 配置 (`KV / res / CTX / GDN_FP16`) | 常驻专家槽 (单槽 VRAM) | `C=1` (`agg_dec~`) | `C=2` (`agg_dec~` / 窗) | `C=4` (`agg_dec~` / 稳态 / 窗) | `C=8` (`agg_dec~` / 稳态 / 窗) | `C=12` (`agg_dec~` / 稳态 / 窗) | `C=16` (`agg_dec~` / 稳态 / 窗) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1 基线 (`solo`)** | `P=1, fp16, 32K, 256K, FP32` | `13,119` (`-`) | `88.34 t/s` (`per 88.47`) | — | — | — | — | — |
| **Stage 12 `solo` (默认)** | `P=1, fp16, 32K, 256K, FP32` | **`13,119`** (`777M` 空) | **`88.23 t/s`** *(零回退)* | — | — | — | — | — |
| **Phase 1 基线 (`P=8` 改前)** | `P=8, k8t4, 4K, 256K, FP32, OPT=0` | `10,999` (`0.60G`) | `84.09 t/s` | `77.47 t/s` | `107.93 t/s` | `130.14 t/s` (`e2e 119.16`, `51.47 ms`) | — | — |
| **Stage 12 `agent-fp16`** | `P=4, fp16, 8K, 256K, FP32` | **`11,859`** (`0.75G`) | **`87.48 t/s`** | **`83.19`** (`22.73 ms`) | **`122.87`** / **`136.1`** (`28.96 ms`) | — | — | — |
| **Stage 12 `agent-compact`** | `P=4, k8t4, 8K, 256K, FP16` | **`12,298`** (`0.58G`) | **`89.81 t/s`** | **`84.58`** (`22.41 ms`) | **`124.60`** / **`137.5`** (`28.66 ms`) | — | — | — |
| **Stage 12 `swarm` (`P=8`)** | `P=8, k8t4, 4K, 256K, FP16` | **`11,260`** (`0.54G`, **`+261` 槽**) | **`88.35 t/s`** (`+5.1%`) | **`84.10`** (`+8.6%`, `22.47 ms`) | **`122.38`** (`+13.4%`, `29.14 ms`) | **`154.79`** (`+18.9%`, `e2e 139.71`) / **`178.2`** (`43.33 ms`, **`-8.14 ms`**) | — | — |
| **Stage 12 `swarm12` (`P=12`)** | `P=12, k8t4, 4K, 128K, FP16` | **`11,591`** (`0.32G`) | **`90.11 t/s`** | — | `111.57` (`32.23 ms`) | `147.11` (`46.95 ms`) | **`166.92`** (`e2e 156.14`) / **`185.7`** *(峰 `196.0`, `61.22 ms`)* | — |
| **Stage 12 `swarm16` (`P=16`)** | `P=16, k8t4, 4K, 128K, FP16` | **`10,919`** (`0.32G`) | **`94.46 t/s`** | — | `121.09` (`29.40 ms`) | **`158.01`** / **`180.5`** (`42.99 ms`) | `161.32` (`62.93 ms`) | **`182.68`** (`e2e 169.63`) / **`201.5`** *(峰 **`216.8`**, `73.81 ms`)* |

> **关键发现**：① 5.5K 长文跨流式 KV 下（全部 8 槽同时超过 `res=4K` 触发实时 PCIe KV 流式置换），`swarm` `C=8` 的 QSA 三段合计仅 `2.95 ms/窗`，总 GPU 阶段仅比短提示词多 `+1.21 ms`（稳态 **`155.1 tok/s`**）！② `CTX=131072` 可将 QSA Indexer 显存减半，使每槽 VRAM 从 `0.54 GiB` 降至 **`0.32 GiB`**，从而在 `P=12`/`P=16` 下仍保住 **`11,591 / 10,919` 常驻专家槽**！③ 流式平顺度实测：Slot 0 流式输出（`p50=25.1 ms`）期间向 Slot 1 注入 10.6K 全新未缓存提示词，Slot 0 会在 Slot 1 单卡同步预填充（`10.1 s` @ `~1,050 tok/s`）完成后立即恢复平滑输出（`p50=25.8 ms`, `p95=45.5 ms`，Slot 1 10.6K NIAH 精确 PASS）；而命中 12.3K 共享前缀的子代理克隆仅需 **`27.3–42.1 ms`**，几乎无感知停顿！

### Stage 13：零浪费多槽投机批处理 (`STRATA_BATCH_DF2=1`, 融合瘦块单图 DFlash2 + 异步批量 Commit，彻底消灭 `C=2 < C=1` 倒挂)

Stage 12 采用 `STRATA_BATCH_DF2=0` 令 `C>=2` 全面关闭投机解码，导致 `C=2` 聚合吞吐反低于 `C=1`（`84.6 < 89.8 tok/s`）且 `C=4` 单路体感停留在 `~31 tok/s`。Stage 13 彻底重构了多槽投机验证、回滚提交与 DFlash2 并行草稿全链路，在坚守 `win_cap = 8` 单遍快核窗口（零 `8 + (T-8)` 双遍读权、回哺 `+48 MiB` VRAM）的前提下，把 `C=4` 投机软件开销砍去 **`-7.54 ms/窗`**（`commit: 2.61 → 0.07 ms (-97.3%)`, `emit: 7.28 → 3.58 ms (-50.8%)`, `deferred: 67 → 0`, 稳态 HIP Graph `25+ → 1`）：

| # | 优化项与修改文件 | 核心底层机制与 HSACO 实测（全部 `0 spill`） | 实测收益 |
| :---: | :--- | :--- | :--- |
| **S13.1** | **多槽 GDN/Indexer 批量 Commit 合核 + 修复既有 LDS 双缓冲竞态** (`verify_kernels.{hpp,cu}`, `native_qsa_indexer.{hpp,cu}`, `verify.{hpp,cpp}`) | 新增 `gdn_commit_layers_groups`（`gdn_conv_commit_layers_groups` `8 VGPR` + `gdn_step_commit_layers_groups_rg8<false/true>` `52/54 VGPR` + `BIT_EXACT=1` `92 VGPR`）将 36L×全槽 **288 → 2 次启动**；新增 `native_qsa_indexer_commit_groups`（`44/47 VGPR`）将 12L **288 → 12 次启动**；顺手修复 Stage 11.4 以来 `verify_kernels.cu` 5 处 `sk[2][S]` LDS 双缓冲在 `n_keep >= 3` 下的既有数据竞态（`gdn_parity` 默认 RG=8 16/16 逐比特全过！）；将 `commit_slot_prefixes` 拆为 `_async` + `_wait` 隐藏在 DFlash2 草稿背后异步重叠 | `C=4` `commit` 耗时 **`2.61 → 0.07 ms (-97.3%)`**；同步补齐多波次防溢流式 QSA（`max_pages_per_q = 514`），57.3K 超长文多槽投机 0 溢出 |
| **S13.2** | **消除多槽投机图重捕抖动、延迟提交与窗口溢出** (`generate.cpp`, `dflash2.{hpp,cpp}`) | 默认开启 `STRATA_BATCH_DF2_WIN_CAP=8`（严守 `<=8` 行单遍快核，`C=2: 2×3=6`, `C=3: 3+3+2=8`, `C=4: 4×2=8`，省回 `+48 MiB` VRAM）、`STRATA_BATCH_DF2_FIXED=1`（固定每槽草稿预算消除 `df2_conf` 动态变形导致的图重捕风暴与 defer 停顿）、`STRATA_BATCH_DF2_MAX_NACT=4`（`C>=5` 无缝自动降级 `SELF_COMMIT=1`，起落尾部自动切回融合投机）及 `nact <= win_cap` 升序规范槽序（消除轮转重复图）；按需立即 `fflush(stdout)` 提前流式输出 | `deferred/catch-up` **`67 → 0`**；稳态 HIP Graph **`25+ → 1`**；per-slot DFlash2 缓存升级 `exec_[kDrafts+1][kRows+1]` 防错长图复用 |
| **S13.3** | **融合瘦块多槽 DFlash2 单图草稿 (`draft_slots_batch` + `SLIM=1` + `df2_attention_slots`)** (`dflash2.{hpp,cu}`, `dflash2.{hpp,cpp}`, `generate.cpp`) | 剖析确认 `gemm4_lds_kernel` 在 `B=8` 即已达 3.8× VALU 算力受限（扩宽至 `B=32` 呈线性暴涨 4×）；引入 **`STRATA_DF2_BATCH_SLIM=1`**（默认 ON），按槽仅送 `B_s = 1 + nd_s` 瘦块（`C=4` `B_tot=8`, `C=2` `B_tot=6`，936 窗实测接受率 `70.4% vs 70.6%` 几乎零损！）并新增 3D 合批注意力核 `df2_attention_slots`（`attn_part_slots_gfx906` `127 VGPR` + `attn_merge_slots` `9 VGPR`, 跳过 `row >= n_blk` 无用计算, `0 spill`）+ 懒分配 `5.5 MiB` `BatchBuf`，将全槽 Phase 1 上下文更新 + Phase 2 5 层瘦块 + 单次 248K `Q6_K` 词表头 + `topk`/`select` 融为 **1 次 `hipGraphLaunch`** | `C=4` `emit` 耗时 **`7.28 → 3.58 ms (-50.8%)`**，`C=2` `emit` **`4.06 → 2.84 ms`**，总单窗 **`49.60 → 42.06 ms (-7.54 ms)`** |
| **S13.4** | **预设档位全面晋级 Stage 13** (`deploy/mi50/strata-714-upstream.sh`) | `agent-fp16`、`agent-compact`、`swarm`（及无预设直接传 `PARALLEL=2..8`）默认开启 `BATCH_DF2=1, BATCH_DF2_MAXX=2, BATCH_DF2_MAX_NACT=4`；`swarm12`/`swarm16` 维持 `BATCH_DF2=0` 零额外显存蜂群模式；`solo` 保持满血单槽零损默认 | `C=2` 暴涨 **`+33.3%～+38.7%`** 彻底消灭倒挂；`C=4` 冲上 **`152.78 tok/s (+22.6%)`**；`C=8` 借助起落尾段融合投机跃升 **`177.37 tok/s (+14.6%)`**！ |

#### Stage 12 (`BATCH_DF2=0`) vs Stage 13 (`BATCH_DF2=1 FUSED+SLIM`) 同机受控对比账单（`DECODE_TIMING=0`, 200 tok/路, `192.168.98.111`）

| 档位 (`--preset`) | 配置 (`KV / res / GDN_FP16 / 槽`) | `C=1` (`agg_dec~`) | `C=2` (`agg_dec~` / 单路) | `C=4` (`agg_dec~` / `e2e` / 单路) | `C=8` (`agg_dec~` / `e2e` / 稳态) | `C=12 / C=16` (`agg_dec~` / 稳态) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`solo` (默认)** | `P=1, fp16, 32K, FP32` (`13,119` 槽) | `88.23 →` **`94.78`** *(+7.4%, `e2e 92.08`)* | — | — | — | — |
| **`agent-fp16`** | `P=4, fp16, 8K, FP32` (`11,612` 槽) | `87.48 →` **`93.36`** *(+6.7%)* | `83.19 →` **`115.39`** *(**+38.7%**, 单路 `59.9`)* | `122.87 →` **`145.53`** *(**+18.4%**, `138.5`, 单路 `37.2`)* | — | — |
| **`agent-compact`** | `P=4, k8t4, 8K, FP16` (`12,053` 槽) | `89.81 →` **`92.79`** *(+3.3%)* | `84.58 →` **`112.77`** *(**+33.3%**, 单路 `56.9`)* | `124.60 →` **`152.78`** *(**+22.6%**, `146.6`, 单路 `39.0`, 稳态 `153.7`)* | — | — |
| **`swarm` (`P=8`)** | `P=8, k8t4, 4K, FP16` (`10,802` 槽, `MAX_NACT=4`) | `88.35 →` **`89.45`** *(+1.2%)* | `84.10 →` **`112.63`** *(**+33.9%**, 单路 `57.8`)* | `122.38 →` **`142.25`** *(**+16.2%**, 单路 `37.0`)* | `154.79 →` **`177.37`** *(**+14.6%**, `162.9`, 稳态 `180.6`, `43.2 ms`)* | — |
| **`swarm12 / 16`** | `P=12/16, k8t4, 4K, 128K, DF2=0` (`11,591/10,919`) | `90.11 / 94.46` | — | `111.57 / 121.09` | `147.11 / 158.01` | **`166.92 / 185.7`** · **`182.68 / 201.5`** *(峰 `216.8`)* |

> **400-tok 长生成复测 (`ab_s13.py`, `agent-compact`)**：`C=2` 从 `87.71 →` **`111.04 tok/s (+26.6%, 单路 58.53)`**，`C=4` 从 `128.93 →` **`139.92 tok/s (+8.5%, 稳态 153.6 rows/s, 单路 37.79)`**——彻底终结多并发低负载倒挂，`C=1 → C=2 → C=4 → C=8 → C=16` 全程单调攀升！


---

## 三、最终版功耗、温度与能效实测

在终极版（`ultra` 频率 `1850 / 1175 / 1278 MHz`, `275 W`, `1050 mV`）下的平台功耗基线（200 ms 间隔实测）：

| 阶段 | MI50 GPU PPT (均 / 中位 / 峰) | Xeon CPU 封装 (均 / 峰) | GPU + CPU 合计 | 估算整机墙插功耗 | 温度 (`Edge / 结温 / HBM2`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **待机 Idle** | `26.0 / 26.0 / 27 W` | `29.1 / 33.8 W` | `55.1 W` | ~`110 W` | `38 / 41 / 41 °C` |
| **16K 预填充 (`1,324.6 tok/s`)** | **`236 / 257 / 298 W`** | `58 / 67 W` | `294 W` | ~`360–390 W` | `52 / 83 (峰 90) / 55 (峰 61) °C` |
| **长解码 (`118–126 tok/s`)** | **`184 / 191 / 302 W`** | `78 / 86 W` | `262 W` | ~`330–350 W` | `54 / 80 (峰 84) / 59 (峰 61) °C` |

- **能效再创新高**：随着 16K 预填充刷新至 **`1,324.6 tok/s`**，MI50 预填充 GPU 能效突破 **`5.61 tok/s/W`**（较上游默认提升 **2.55×**）；HBM2 温度稳控在 `59–61 °C`。

---

## 四、全链路质量、KL 散度审计与硬件 ECC 门禁总表

| 验证项 | 结果 | 实测指标 |
| :--- | :---: | :--- |
| **Stage 13 全套 Parity + 13/13 异构强隔离/并发采样门禁 (`swarm`, `BATCH_DF2=1 FUSED+SLIM`)** | **PASS** | `stage12_multislot_parity`（含新增 `gdn_commit_layers_groups` + `indexer_commit_groups`）三模式（`FP32`/`FP16` 半容/`BIT_EXACT=1`）全 PASS；修复 LDS 双缓冲竞态后 `gdn_parity`（`BIT_EXACT=1` + 默认 `RG=8` `gdn_commit_layers` 16/16 逐比特）、`batch_rows_parity`、`kv_stream_parity` 全 PASS；全部新增/修改核 **HSACO `0 spill`**；`gate_s13.py` **13/13 全 PASS（0 串台/0 日志错误/0 溢出）**：4 路 `FUSED+SLIM`（57.3K 流式 NIAH `COBALT-94827` + 精确乘法 + Python + 16.7K 共享前缀）+ 8 路混跑（2× 57.3K 流式 NIAH `COBALT-94827`/`AMBER-31759` + 2× 精确乘法 + 2× 可执行 Python + 2× 16.7K 共享前缀，覆盖 `C=8` 自提交→尾段切回融合投机）+ 4 路并发采样（`temp=0.6, top_p=0.95`）；6 组 RAS ECC 全 **`ue: 0, ce: 0, de: 0`** |
| **Stage 12 全套 12/12 `T=16` Parity + 新增多槽单测 (`stage12_multislot_parity`)** | **PASS** | `stage12_multislot_parity` 68/68 项在 `FP32+DOT2=2`、`FP16半容GDN+canary护栏`、`STRATA_BIT_EXACT=1`（全 68 项 100% 逐比特）三模式全 PASS；全部新增/修改 `gfx906` 内核 **HSACO `0 spill`**；既有 `window_limits_test` (16行), `conversation_heap_test`, `conv_cache_test`, `kv_steps` (169/169), `kv_stream`, `kv_q4` (8/8), `kv_hybrid` (6/6), `qsa`, `verify_batch`, `gdn` (`BIT_EXACT`), `batch_rows` (`BIT_EXACT`) **12/12 零失败**；`server.py` 16 线程 10K 前缀 `EXACT_REPLY_CACHE` 压测 **0 碰撞/0 串台** |
| **Stage 12 4 路 & 8 路异构跨槽强隔离压测 (`swarm`, `P=8, k8t4, res=4K, GDN_FP16=1`)** | **PASS** | **4 路全过 (4/4)** + **8 路全过 (8/8)**：同时混跑 **2× 40.3K 跨流式 NIAH** (`AMBER-QUARTZ-7731` & `SILVER-HERON-5209`) + **2× 精确多位数乘法** (`9740801856` & `3688015653`) + **2× 可执行 Python 算法题** (`longest_pal` & `two_sum`, `exec()` 实测全过) + **2× 12.4K 共享前缀多轮续写** (`HELIOS-42` `12,398/12,427` 精确命中 `222 ms` & `ACK VORTEX-88` 跨槽克隆 `27.3 ms`)，**100% 精确无串台**；`BIT_EXACT=1` 单槽算术精确 PASS；6 组 RAS ECC 计数全部 **`ue: 0, ce: 0, de: 0`** |
| **Stage 11 全套 18/18 Parity & 硬件微基准套件** | **PASS** | `mmvf_rows` (`STRATA_MMVF_ROWS=1`, 432 cases / 3.35M values), `gr_multi`, `verify_batch`, `native_multi`, `b6_mmvq_bench --soa 40` (`Q6_K/Q5_K` SoA), `dflash2_q4` (40/40), `gdn` (`BIT_EXACT=1`), `iq_avx2`, `gr_upmix_parity` (34/34, FP64 精度 `1.13e-7`), `kv_hybrid` (6/6, `k8t4` decode+prompt), `qsa_prompt_attn` (`DOT2=0`, 0 failures), `kv_steps`, `kv_stream`, `native_i8`, `qsa_topk` (`--selftest`, 18/18), `q2_bitplane` (`STRATA_Q2_BITPLANE=1`), `rope`, `elementwise` **全套 18/18 零失败** |
| **Stage 11 双轨多题 + 多轮 KL 门禁 & 43.7K / 114.5K 跨流式 NIAH (`192.168.98.111:8081`)** | **PASS** | Track-1 默认档 6 题+多轮均 KL **`0.000049–0.000066`** (`6/6` Top-1，Turn 1→2→3 `0.000104→0.000041→0.000008` 零滚雪球)；**43.7K NIAH `1,136–1,155 / 86–92.5 t/s` (`CONTENT_OK=True`)**；**114.5K NIAH `1,110.2 / 97.9 t/s` (`CONTENT_OK=True`)**；Opt-In `--kv k8t4`（KL `0.000087`）与 `EXP-S11-GDN`（KL `0.000079`）**43.7K & 114.5K NIAH 均 100% PASS** |
| **Stage 10 全套 21/21 Parity 单测套件** | **PASS** | `elementwise`, `ple_reader`, `copy_events`, `mmq_resident_sort`, `native_multi`, `kv_steps` (169/169), `native_i8`, `mmvf_rows`, `qsa_topk`, `kv_stream`, `gdn`, `idle_drain`, `kmiss_tier`, `prompt_tail`, `iq_avx2`, `q2_bitplane`, `pool_tasks`, `dflash2_q4` (40/40), `kv_q4` (8/8), `kv_hybrid` (6/6), `gr_multi` (`BF16=3`, 64/64) **21/21 全部 0 失败** |
| **Stage 10 整模型 KL 门禁 (`DENSE_I8=0 DETERMINISTIC=1` & 默认档 vs `BIT_EXACT=1`)** | **PASS** | 确定性 FP16 预填充 10.8K 代码首词 KL **`0.000161 <= 0.0002`**（`top1_match=True`, `10k_exact=True`）；默认满速档 KL **`0.000571`**（较 Stage 9.7 同机基线 `0.001042` **再降 `-45.2%`**，`top1_match=True`） |
| **Stage 10 Live HTTP 全量对拍 (`192.168.98.111:8081`, 256K FP16-KV)** | **PASS** | Verify 窗口 **`1:20 2:18 3:21 4:22 5:26 6:28 7:32 8:33 ms (554 ms, T=8 -25.0%)`**；短提示词 TTFT **`1,270→600 ms (-52.7%)`**；多轮缓存 `8,077` token 精确复用 **`100% 逐词一致`** (`127.0 tok/s`)；**38.5K NIAH `1,106.0 / 110.9 tok/s (+12.4%)` (`100% exact`, PASS)**；**108.6K NIAH `1,083.2 / 85.0 tok/s` (PASS)** |
| **Stage 9.7 FP16-KV 零损解码核 & 提示词核 (`verify_attn_f16_exact` + `PROMPT_ATTN_FP16_KV`)** | **PASS** | `attn_chunk_f16_gfx906_kernel` (`43 VGPR / 0 spill`) **`0 diff / memcmp=0`**，32K 注意力 **`1.46×–1.59×`**；`prompt_attn_gfx906_kernel<..., KV_FP16=true>` (`69 VGPR / 0 spill`) **`rel = 9.38e-7`** (`1.63×`) |
| `mmvq_multi_parity` + `shared_expert_parity` + `pair2`/`small_640` 审计 | **PASS** | 全异构对 `(8/12/13/14/23)` 与 `IQ4_NL`/`Q8_0` `small_640` **100% 逐比特 0 差异** |
| `verify_parity --bench` + `rope_parity` + `verify_batch_parity` | **PASS** | `argmax_rows` / `row_top_prob_split` / `NORM_ROPE` (147,456/147,456) / `DF_PLE` 全部 **0 失败** |
| **`spec_verify_parity` + 20K GPU 无损同分布统计校验** | **PASS** | `1,296/1,296 (0 mismatches)`；`T=0.6 TV=0.00992`、`T=1.0 TV=0.01009`（严格同分布） |
| **全 6 组 RAS ECC 硬件计数** (`gfx/hdp/mmhub/pcie/sdma/umc`) | **PASS** | Stage 11 全套 Parity + 多轮 43.7K–114.5K 满载压测后全部 **`ue: 0, ce: 0, de: 0`**；日志 **0 Error / 0 NaN** |

---

## 五、关键经验与踩坑避雷清单

1. **Stage 11 `gfx906` `v_dot2_f32_f16` GEMM 与寄存器避坑铁律**：
   - **无分支 `bf16→f16` 转换**：在 `gr_upmix` 内循环用 `if (f > 65504 && !isinf(f))` 会让 LLVM 膨胀出 35 条指令 + 2 次发散 `s_cbranch_execz`（内核暴涨至 4,800 条指令）；改用 5 指令无分支 `__floats2half2_rn` 后吞吐直接从 `1.28×` 跃升至 **`1.42×–1.83×`**；
   - **`8×8` 线程瓦片 (`128×128, 256T, 32 KB LDS = 2 blk/CU, #pragma unroll 1`) 完胜 `8×4`**：`64 fdot2 / 4 ds_read_b128 = 16:1` 算访比（`116 VGPR, 0 spill`）在 `gr_down_silu_inj` 上跑出 `1.04×–1.17×` 反超调优 rocBLAS，而 `8×4` (`64×64`/`128×64`) 仅 `0.69×–0.87×`；外加切勿对 `kk=0..15` 盲目全展开（会触发 632 B 栈溢出暴慢 14×）；
   - **阻断跨循环 CSE 消除 16 B 溢出**：在 `gdn_step_norm_multi_fast_kernel<COMMIT=true, FP16_STATE=true>` 中，LLVM 将顶部加载与底部存储的同一 `state` 指针做 CSE 跨越整段 `for (t)` 循环导致 `64 VGPR` 悬崖溢出 16 B；在存储前加一行 `asm volatile("" : "+s"(st_out))` 立即清零全部溢出（`63 VGPR, 0 spill`）。
2. **多轮缓存与未量化 BF16 残差门控不可轻量化**：GSQ-RCO 原作者特意保持 96 个 Hyper-Connection 权重为 BF16；`HC_Q8=1` 与激活量化误差在多轮对话中会写入 GDN 状态 `S` 与 KV 缓存并放大 KL **3×–11×**；Stage 10/11 保持 `HC_Q8=0` + `GR_GFX906_BF16=3` + 原生无损 `v_dot2_f32_f16` Prefill HC 双核（`HC_UPMIX=1`, `HC_DOWN_FUSE=1`）配 `256K --kv fp16`，不仅将 6 题+多轮均 KL 压低至 **`0.000049`**，总速度还反超激进 `N=320` INT8 HC (`EXP-S11-HC320`)。
2. **`gfx906` 4-VGPR 精确占用率台阶铁律（Stage 10 多次实机验证）**：MI50 每 SIMD 256 VGPR，悬崖在 **`40 (6w) / 51 (5w) / 64 (4w) / 84 (3w) / 128 (2w)`**。S10.12 给 DFlash2 `gemm4_lds_kernel` 加双缓冲仅多出 7 VGPR（`78 → 85`）即跌破 84 线掉 1/3 占用率反慢 `65 → 85 µs`；S10.13 给 `native_down_lds_kernel` 做 SOA Split-LDS 涨至 `125 VGPR` 同样跌破 84 线退化；反之将 `IQ4_NL` 切至 `49 VGPR` (5w/SIMD) `native_down_multi_kernel<20>` 立刻获得稳定净加速。
3. **单卡 MI50 4 MiB L2 下联内预取 (`HIP_L2PF`) 无效**：实测 `S10.11` 在 `waitCPU` 期间向 4 MiB L2 预取下层 Dense 权重在冻结画像上完全持平（`2806/6015` vs `2814/6013 ms`, `±0.1%`），因紧随其后的 `combine+gr_write` 冲刷小容量 L2 且 `876.7 GB/s` HBM2 已能消化冷读；已干净回退。
4. **128 GB 宿主机内存预算与 `vm.swappiness=1`**：启用 `24,200×2 MiB` 静态 `hugetlb`（`47.3 GiB`）+ `PLE (26.8 GiB)` + `FP16 KV (6.0 GiB)` + 会话缓存（`32 GiB`）后总占用贴近 `112 / 123.4 GiB`，切勿继续调大 `CONV_CACHE_MIB`，Stage 10 默认设置 `vm.swappiness=1` 抑制换页毛刺。
5. **Broadwell 16-YMM AVX2 的 `(type, nt)` 门控黄金法则**：`IQ3_S` `nt=1..8`、`IQ3_XXS` `nt=1..4` 跑 gather，其余回退标量避开 `2*nt + 7 > 16` YMM 栈溢出；同时为 9 层 `Q2_0` 解锁 Mode 7 无屏障 `dep_task` 消除尾核同步。
6. **严拒社区“降智刺客”与实测负收益开关**：
   - 严禁启用 `#7676` 的 `STRATA_VERIFY_ECAP` / `STRATA_VERIFY_DEFER_CPU`、`ZeroWait` 的 `STRATA_ROUTE_RESIDENT` / `ROUTE_TAIL_SKIP` / `EH_CARS_DELTA` / `ROUTE_PRIOR`；
   - 严禁以 `--kv turbo4`（4-bit K，38.5K NIAH 召回失败）替代默认 `--kv fp16`；
   - 切勿开启 `EXP-B2` 激进宽窗口（`DF2_PROB_CONF=0.45 MIN_T=4` 致 `code_256 -9.1%`）、`SM86_DOWN_WS=1`、`FUSE_CONVAB=1`、`ATTN_DOT2=3`、`PLE_COMPACT=1`、`GDN_SPLIT=1`、`ADAPT_MID=0`、`SH_STREAM=1`（DFlash2 下 `+16 ms` 停顿）。

---

## 六、日常运维速查（宿主机 `192.168.98.111`）

- **开机自启**：`mi50-perf-max.service`（systemd）+ `/etc/sysctl.d/99-strata-hugepages.conf`（`24,200` 个 2MB 大页）+ `strata714`（`--restart unless-stopped`）+ `/etc/default/grub.d/99-mi50-perf.cfg`。
- **常用命令**：
  ```sh
  # 查看状态（GPU 频率、CPU 调频、2MB 静态大页、HBM2 ECC 与服务健康）
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh status

  # 启动单人满血零损默认版 (solo: P=1, 0.0.0.0:8081, KV=fp16, res=32K, 13,119 槽)
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d

  # Stage 13 并发预设一键切换（agent-fp16/agent-compact/swarm 默认启用 Stage 13 融合瘦块多槽投机 BATCH_DF2=1）：
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh --preset agent-fp16 -H 0.0.0.0 -d     # 4路纯零损 FP16 (C=2 115.4 / C=4 145.5 t/s)
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh --preset agent-compact -H 0.0.0.0 -d  # 4路紧凑高槽甜点 (C=2 112.8 / C=4 152.8 t/s)
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh --preset swarm -H 0.0.0.0 -d          # 8路蜂群 (C<=4 融合投机 / C>=5 自提交, C=8 177.4 t/s)
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh --preset swarm12 -H 0.0.0.0 -d        # 12路蜂群 (128K, DF2=0, C=12 166.9/稳态 185.7 t/s)
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh --preset swarm16 -H 0.0.0.0 -d        # 16路极限蜂群 (128K, DF2=0, C=16 182.7/稳态 201.5 峰 216.8 t/s)

  # 显式 opt-in 加速项（按场景组合，均独立可开关）：
  # 1) 128K-256K 省内存极限档（Stage 11.7 原生 gfx906 核: KV RAM 6.0->2.32 GiB, +247 专家槽, 预填充仅 -2.4%, 43.7K/114.5K NIAH PASS）：
  KV_TYPE=k8t4 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d
  # 2) Track-2 激进实验：动态缩放 FP16 GDN 状态压缩（36L Commit -24%~-45%, KL=0.000079, 114.5K NIAH PASS）：
  GDN_STATE_FP16=1 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d
  # 3) 代码重构编辑加速 +1.7%（100% 逐比特无损）：
  LOOKUP_CHAIN=8 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d
  # 4) 纯 FP16 预填充（KL=0.000161）或全链路 100% 逐比特参考回退：
  DENSE_I8=0 DETERMINISTIC=1 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d
  BIT_EXACT=1 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d

  # 切换低温均衡档（1800 / 1150 MHz, 260W）或恢复原厂频率（1725 / 1000 MHz, 225W）
  MI50_OC_PROFILE=balanced ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh perf-max
  MI50_OC_PROFILE=stock ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh perf-max
  ```
