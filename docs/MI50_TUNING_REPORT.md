# AMD Instinct MI50 32GB (`gfx906`) × Strata 0.1.70+ 全栈极限调优总结报告

> **平台**：`192.168.98.111` — 单卡 AMD Instinct MI50 32GB (`gfx906`, VBIOS `113-D1631711-100`) + Intel Xeon E5-2673 v4 (20C/40T) + 128 GB 四通道 DDR4 ECC + Ubuntu 26.04.1 LTS (Kernel `7.0.0-44`) + ROCm 7.14 容器  
> **模型**：`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`（256K 上下文，**`--kv fp16` 32K 显存驻留 + 6.00 GiB 锁页内存**，PLE 26.8 GiB 全驻内存，47.3 GiB 静态 2MB `hugetlb` 专家池，**`13,119` 常驻专家槽 / 53.4%**，`777 MiB` 空闲显存 + CPU 原生 AVX2 图像识别 + 32 GiB RAM / 200 GiB 持久化 NVMe 两级会话缓存 + `STRATA_EXACT_REPLY_CACHE=1` 多轮精确缓存）  
> **代码分支与标签**：[`lixius/Strata@mi50`](https://github.com/lixius/Strata/tree/mi50) — 最新提交含 **Stage 10 零损 FP16-KV 全栈底层重写 + 社区前沿无损吸收 (`S10.1`–`S10.13` + opt-in `EXP-A–D`)**（历史里程碑：`mi50-v0.2.23-algo` / `mi50-v0.2.23-ultra` / `mi50-v0.2.23-dflash2` / `mi50-v0.2.23-max` / `mi50-v0.2.23`）

---

## 一、最终成果总览

在一张 **2018 年发布的单卡 MI50 32GB** 上，经过 **12 个阶段（Stage 0–10）、68 项软硬件、底层 GPU/CPU 算子重写、社区前沿零损移植与精度修复升级**，在保持 **`--kv fp16` 零 KV 量化损、21/21 Parity 全通过、确定性 FP16 预填充 KL 仅 `0.000161`（默认档 `0.000571`，较 Stage 9.7 `0.001042` 再降 `-45.2%`）** 与 **+0 MiB 永久显存占用** 的前提下，Stage 10 将零损 FP16-KV 的 Verify 窗口 `T=8` 从 **`44 → 33 ms (-25.0%)`**（甚至反超 Stage 9.5 INT8-KV 的 `38 ms`！）、短提示词 TTFT 从 **`1,270 → 600 ms (-52.7%)`**、38.5K 跨流式长文解码推升至 **`110.9 tok/s (+12.4%)`**，并在 **108.6K 超长文 FP16-KV 跨流式 NIAH** 下稳跑 **`1,083.2 / 85.0 tok/s`（100% 精确召回）**：

| 指标 | 上游 `0.1.70` 纯默认 | Stage 8 (`442102f`) | Stage 9.5 (`KV=int8`) | Stage 9.7 零损默认 | **Stage 10 零损默认版 (`mi50` 最新)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **短提示词 TTFT (`103 tok`)** | — | — | — | `1,270 ms` (`81.1 t/s`) | **`600 ms` (`171.6 t/s`, `-52.7%`!)** *(opt-in `CPU_SHARE=auto` 353–1363t 再降 `-18%～-31%`)* |
| **Prefill（10K–17K 代码）** | `519.4 tok/s` | `1,299–1,314` | `1,103–1,109` *(峰 `1,324.6`)* | `1,055–1,138+` | **`1,057–1,138+ tok/s`** *(opt-in `PA_FAST=1`: `1,123–1,165`)* |
| **38.5K / 108.6K FP16-KV NIAH** | — | `1,330.2 / 79.6` *(INT8)* | `1,250+` *(INT8)* | 38.5K `1,112 / 98.6` | **38.5K `1,106.0 / 110.9` (`+12.4%`!) · 108.6K `1,083.2 / 85.0` (100% PASS)** |
| **长上下文 / 多轮编程解码** | `65.6 tok/s` | `105.7–124.5` | `121.1–130.1` *(INT8)* | `100.9 / 128.5` *(8K/多轮)* | **8K `101.5` · 多轮 `127.0` (`100%` 逐词一致) · 38.5K `110.9` · 1024t 代码 `107.7`** |
| **Verify 单窗口 (`T=1/2/4/6/8`, 热身)** | `31 / 33 / 43 / —` | `21 / 20 / 26 / — / 43` (`628 ms`) | `19 / 20 / 26 / 31 / 38` (`353 ms`, INT8) | `23 / 21 / 26 / 35 / 44` (`591 ms`) | **`20 / 18 / 22 / 28 / 33 ms` (`554 ms`, `T=8 -25.0%`, 全零损 FP16-KV!)** |
| **整模型 KL / Top-1 (vs `BIT_EXACT`)** | `0` | 均 `0.00260` | 均 `0.000809` | 默认 `0.001042` (`100%`) | **确定性 FP16 `0.000161` (`<=0.0002`) · 默认 `0.000571` (`-45.2%` vs S9.7, `100%` Top-1)** |
| **KV 精度 / 专家槽 / 空闲显存 / 大页** | `int8` / `12,888` | `int8` / `13,535` | `int8` / `13,306` | `fp16` / `13,119` / `779 MiB` | **`fp16 (6.0 GiB)` / `13,119` (53.4%) / `777 MiB` (+0 MiB) / `47.3 GiB hugetlb`** |

### 端到端阶段演进图

```mermaid
xychart-beta
    title "38.5K/16K 长文 Prefill 吞吐演进 (tok/s)"
    x-axis ["0.1.70默认", "Stage0", "Stage2+3", "Stage5c", "Stage6-8(I8)", "Stage9.6(纯F32)", "Stage9.7(FP16KV)", "Stage10(FP16KV)"]
    y-axis "tok/s" 400 --> 1400
    bar [519.4, 916.5, 1091.6, 1179.7, 1314.2, 565.0, 1112.4, 1106.0]
```

```mermaid
xychart-beta
    title "Verify T=8 窗口延迟演进 (ms，越低越快)"
    x-axis ["0.1.70默认(T=6)", "Stage4(T=8)", "Stage5c", "Stage6-7", "Stage8(I8)", "Stage9.5(I8)", "Stage9.7(F16)", "Stage10(F16)"]
    y-axis "ms" 25 --> 65
    bar [58, 59, 57, 50, 43, 38, 44, 33]
```

---

## 二、逐项调优明细与单项提升百分比（全 68 项）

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
| **`EXP-D` (`PREFILL_CPU_SHARE=auto`)** | `PREFILL_CPU_SHARE=auto` | **中短增量预填充暴涨**：`353t` `1,906→1,559 ms (-18.2%)`、**`521t` `2,001→1,378 ms (-31.1%, +45.2% t/s)`**、`1,363t` `2,782→2,219 ms (-20.2%)`；8.7K/38.5K 仅 `-0.4%/-0.7%` | **10K KL 与基线逐比特完全相同 (`0.00053275 == 0.00053275`)**；38.5K NIAH PASS | **强烈推荐给多轮 Agent 编程用户按需 opt-in！** |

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
| **Stage 10 全套 21/21 Parity 单测套件** | **PASS** | `elementwise`, `ple_reader`, `copy_events`, `mmq_resident_sort`, `native_multi`, `kv_steps` (169/169), `native_i8`, `mmvf_rows`, `qsa_topk`, `kv_stream`, `gdn`, `idle_drain`, `kmiss_tier`, `prompt_tail`, `iq_avx2`, `q2_bitplane`, `pool_tasks`, `dflash2_q4` (40/40), `kv_q4` (8/8), `kv_hybrid` (6/6), `gr_multi` (`BF16=3`, 64/64) **21/21 全部 0 失败** |
| **Stage 10 整模型 KL 门禁 (`DENSE_I8=0 DETERMINISTIC=1` & 默认档 vs `BIT_EXACT=1`)** | **PASS** | 确定性 FP16 预填充 10.8K 代码首词 KL **`0.000161 <= 0.0002`**（`top1_match=True`, `10k_exact=True`）；默认满速档 KL **`0.000571`**（较 Stage 9.7 同机基线 `0.001042` **再降 `-45.2%`**，`top1_match=True`） |
| **Stage 10 Live HTTP 全量对拍 (`192.168.98.111:8081`, 256K FP16-KV)** | **PASS** | Verify 窗口 **`1:20 2:18 3:21 4:22 5:26 6:28 7:32 8:33 ms (554 ms, T=8 -25.0%)`**；短提示词 TTFT **`1,270→600 ms (-52.7%)`**；多轮缓存 `8,077` token 精确复用 **`100% 逐词一致`** (`127.0 tok/s`)；**38.5K NIAH `1,106.0 / 110.9 tok/s (+12.4%)` (`100% exact`, PASS)**；**108.6K NIAH `1,083.2 / 85.0 tok/s` (PASS)** |
| **Stage 9.7 FP16-KV 零损解码核 & 提示词核 (`verify_attn_f16_exact` + `PROMPT_ATTN_FP16_KV`)** | **PASS** | `attn_chunk_f16_gfx906_kernel` (`43 VGPR / 0 spill`) **`0 diff / memcmp=0`**，32K 注意力 **`1.46×–1.59×`**；`prompt_attn_gfx906_kernel<..., KV_FP16=true>` (`69 VGPR / 0 spill`) **`rel = 9.38e-7`** (`1.63×`) |
| `mmvq_multi_parity` + `shared_expert_parity` + `pair2`/`small_640` 审计 | **PASS** | 全异构对 `(8/12/13/14/23)` 与 `IQ4_NL`/`Q8_0` `small_640` **100% 逐比特 0 差异** |
| `verify_parity --bench` + `rope_parity` + `verify_batch_parity` | **PASS** | `argmax_rows` / `row_top_prob_split` / `NORM_ROPE` (147,456/147,456) / `DF_PLE` 全部 **0 失败** |
| **`spec_verify_parity` + 20K GPU 无损同分布统计校验** | **PASS** | `1,296/1,296 (0 mismatches)`；`T=0.6 TV=0.00992`、`T=1.0 TV=0.01009`（严格同分布） |
| **全 6 组 RAS ECC 硬件计数** (`gfx/hdp/mmhub/pcie/sdma/umc`) | **PASS** | Stage 10 全套 21/21 Parity + 38.5K–108.6K 满载压测后全部 **`ue: 0, ce: 0, de: 0`**；日志 **0 Error / 0 NaN** |

---

## 五、关键经验与踩坑避雷清单

1. **多轮缓存与未量化 BF16 残差门控不可轻量化**：GSQ-RCO 原作者特意保持 96 个 Hyper-Connection 权重为 BF16；`HC_Q8=1` 与激活量化误差在多轮对话中会写入 GDN 状态 `S` 与 KV 缓存并放大 KL **3×–11×**；Stage 10 采用 `HC_Q8=0` + `GR_GFX906_BF16=3`（XOR-swizzle 零冲突纯 FP32 激活 × 原生 BF16 权重，`51.6 µs @ T=8`）配 `256K --kv fp16` 与逐比特 `GFX906_ATTN_F16=1`，在零损精度下仍实现 **`T=8: 33 ms`** 反超旧 INT8-KV 档。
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

  # 启动 Stage 10 零损 FP16-KV + 满速预填充默认版（0.0.0.0:8081, KV=fp16, GR_GFX906_BF16=3, LFUSE=1, FUSE_HEAD_GR=1, TOPK_SPLIT=1, IDLE_ADAPT_DRAIN=1, EXACT_REPLY_CACHE=1, 2MB hugetlb, T=0.6 精准编程）
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d

  # 显式 opt-in 加速项（按场景组合，均独立可开关）：
  # 1) 多轮 Agent 中短增量预填充再提速 18%-31%（100% 逐比特相同 KL）：
  PREFILL_CPU_SHARE=auto ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d
  # 2) 代码重构编辑加速 +1.7%（100% 逐比特无损）：
  LOOKUP_CHAIN=8 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d
  # 3) 128K-256K 省内存极限档（KV 锁页 RAM 6.0->2.32 GiB, +241 专家槽, 38.5K/108.6K NIAH PASS）：
  KV_TYPE=k8t4 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d
  # 4) 纯 FP16 预填充（KL=0.000161）或全链路 100% 逐比特参考回退：
  DENSE_I8=0 DETERMINISTIC=1 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d
  BIT_EXACT=1 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d

  # 切换低温均衡档（1800 / 1150 MHz, 260W）或恢复原厂频率（1725 / 1000 MHz, 225W）
  MI50_OC_PROFILE=balanced ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh perf-max
  MI50_OC_PROFILE=stock ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh perf-max
  ```
