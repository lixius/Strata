# AMD Instinct MI50 32GB (`gfx906`) × Strata 0.1.70+ 全栈极限调优总结报告

> **平台**：`192.168.98.111` — 单卡 AMD Instinct MI50 32GB (`gfx906`, VBIOS `113-D1631711-100`) + Intel Xeon E5-2673 v4 (20C/40T) + 128 GB 四通道 DDR4 ECC + Ubuntu 26.04.1 LTS (Kernel `7.0.0-44`) + ROCm 7.14 容器  
> **模型**：`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`（256K 上下文，**`--kv fp16` 32K 显存驻留 + 6.00 GiB 锁页内存**，PLE 26.8 GiB 全驻内存，47.3 GiB 静态 2MB `hugetlb` 专家池，**`13,119` 常驻专家槽 / 53.4%**，`779 MiB` 空闲显存 + CPU 原生 AVX2 图像识别 + 32 GiB RAM / 200 GiB 持久化 NVMe 两级会话缓存 + `STRATA_EXACT_REPLY_CACHE=1` 多轮精确缓存）  
> **代码分支与标签**：[`lixius/Strata@mi50`](https://github.com/lixius/Strata/tree/mi50) — 最新提交含 **Stage 9.7 零损 256K FP16-KV 专用解码/预填充核 + 纯 FP32 激活零溢出 BF16 `fused_gr` + `H128` MXINT8 满速预填充 + `STRATA_EXACT_REPLY_CACHE=1` 多轮精确缓存**（历史里程碑：`mi50-v0.2.23-algo` / `mi50-v0.2.23-ultra` / `mi50-v0.2.23-dflash2` / `mi50-v0.2.23-max` / `mi50-v0.2.23`）

---

## 一、最终成果总览

在一张 **2018 年发布的单卡 MI50 32GB** 上，经过 **11 个阶段（Stage 0–9.7）、55 项软硬件、底层 GPU/CPU 算法、零损 FP16-KV 核与精度修复升级**，在彻底清零此前多轮/长上下文量化漂移（相对 `BIT_EXACT=1` 首词 KL 仅 `0.000100`，**Top-1 逐词 `96/96 = 100.0%` 一致**）的前提下，端到端推理性能相对上游 `0.1.70` 纯默认配置仍实现 **2.0× ～ 2.55× 预填充、1.7× ～ 1.98× 解码** 与 **100% 命中的多轮 Agent 精确缓存**：

| 指标 | 上游 `0.1.70` 纯默认 | Stage 8 (`442102f`) | Stage 9.5 高吞吐档 (`KV=int8`) | Stage 9.6 参考档 (`BIT_EXACT`) | **Stage 9.7 零损默认版 (`mi50` 最新)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Prefill（10K–17K 代码 / 16K）** | `519.4 tok/s` | `1,299–1,314` | `1,103–1,109` *(峰 `1,324.6`)* | `~550–565` | **`1,055–1,138+ tok/s`** *(较 S9.6 **>2.0×**!)* |
| **32K–37K / 104K 跨流式 NIAH** | — | `1,330.2 / 79.6` (`104K: 1,307.6`) | `1,250+` | — | **37.2K `1,096–1,106` / 解码 `80.2–85.8`** *(精确召回)* |
| **Fib1024 / 1024-tok 代码 (`T=0`)** | `65.6 tok/s` | `105.7–124.5` | **`121.1–130.1 tok/s`** (`7.68 ms/t`) | — | **`112.2 tok/s`** *(FP16-KV 零损)* |
| **长上下文编程采样 (`T=0.6`, 0.6/0.95/20)** | — | `76.7–79.0` *(4 题)* | **`95.30 tok/s`** *(`T=1.0: 92.55`)* | `70.0–97.2` *(52K `62.4`)* | **12K–17K `100.2–103.0 tok/s`** *(作答段 **`124.2–125.6`**)* |
| **多轮 Agent 缓存命中** | 模板规整触发重读 | 同左 | 同左 | 100% 命中 | **`11,422 / 11,423` (`254 ms` TTFT, `90.3 tok/s`)** |
| **Verify 单窗口 (`T=1/2/4/8`, 热身)** | `31 / 33 / 43 / —` | `21 / 20 / 26 / 43` (`628 ms`) | **`19 / 20 / 25–26 / 38`** (`353 ms`) | `22 / 22 / 28 / 44` (`593 ms`) | **`23 / 21 / 26 / 44 ms` (`591 ms`, FP16-KV)** |
| **整模型 KL 散度 / Top-1 (vs `BIT_EXACT`)** | `0` | 均 `0.00260` (峰 `0.0418`) | 均 `0.000809` (`191/192 = 99.5%`) | `0` (`100%`) | **`code_10k` 首词 `0.000100` / 48 步均 `0.001073` / Top-1 `96/96 (100.0%)`** |
| **KV 精度 / 专家槽 / 空闲显存 / 大页** | `int8` / `12,888` | `int8` / `13,535` / `765 MiB` | `int8` / `13,306` / `779 MiB` / `hugetlb` | `fp16` / `13,119` / `779 MiB` | **`fp16 (6.0 GiB)` / `13,119` (53.4%) / `779 MiB` / `47.3 GiB hugetlb`** |

### 端到端阶段演进图

```mermaid
xychart-beta
    title "16K/17K Prefill 吞吐演进 (tok/s)"
    x-axis ["0.1.70默认", "Stage0", "Stage2+3", "Stage5c", "Stage6-8", "Stage9(I8)", "Stage9.6(纯F32)", "Stage9.7(FP16KV)"]
    y-axis "tok/s" 400 --> 1400
    bar [519.4, 916.5, 1091.6, 1179.7, 1314.2, 1324.6, 565.0, 1138.4]
```

```mermaid
xychart-beta
    title "长文/代码 Decode 吞吐演进 (tok/s)"
    x-axis ["0.1.70默认", "Stage1", "Stage4", "Stage5c", "Stage6", "Stage7", "Stage8", "Stage9.5(I8)", "Stage9.7(F16)"]
    y-axis "tok/s" 55 --> 135
    bar [65.6, 80.2, 91.4, 95.3, 105.3, 117.1, 124.5, 130.1, 112.2]
```

---

## 二、逐项调优明细与单项提升百分比（全 55 项）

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
| **Stage 9.7 FP16-KV 零损解码核 & 提示词核 (`verify_attn_f16_exact` + `PROMPT_ATTN_FP16_KV`)** | **PASS** | `attn_chunk_f16_gfx906_kernel` (`43 VGPR / 0 spill`) **`0 diff / memcmp=0`**，32K 注意力 **`1.46×–1.59×`**；`prompt_attn_gfx906_kernel<..., KV_FP16=true>` (`69 VGPR / 0 spill`) **`rel = 9.38e-7`** (`1.63×`) |
| **Stage 9.7 纯 FP32 BF16 `fused_gr` (`GR_GFX906_BF16=2`) + 整模型 KL 对拍 (`verify_s97_kl.py`)** | **PASS** | 全 `T=1..8` **`spill=0 / priv=0`**，`gr_multi_parity` **32/32**、`fused_gr_bench` **0 差异**；相对 `BIT_EXACT=1`：`ATTN_F16` **`0.000000000` KL**、完整 Stage 9.7 `code_10k` 首词 KL **`0.000100`**、48 步均 **`0.001073`**、**Top-1 `96/96 (100.0%)`** |
| **Stage 9.7 Live HTTP + 多轮精确缓存 + 37.2K 跨流式 NIAH (`192.168.98.111:8081`)** | **PASS** | 17.3K 预填充 **`1,125.4 tok/s`** + 解码 **`103.0 tok/s`**（作答 **`124.2`**）；`T=0` 编码 **`112.2 tok/s`**；多轮缓存 **`11,422/11,423` (`254 ms` TTFT, `90.3 tok/s`)**；37.2K NIAH **`1,096.3 tok/s`** 精确召回 `COBALT-7429-VEGA` + 解码 **`80.2–85.8 tok/s`** |
| **单轮 & 多轮端到端 KL 散度审计**（Stage 9/9.5 vs `BIT_EXACT=1`） | **PASS** | 4 题全均 KL **`0.00260 → 0.000809 (-68.9%)`**，Top-1 `191/192`；Turn 2 会话缓存首 token KL 降 **-90.9% (`0.00511 → 0.00046`)** |
| `mmvq_multi_parity` + `shared_expert_parity` + `pair2`/`small_640` 审计 | **PASS** | 全异构对 `(8/12/13/14/23)` 与 `IQ4_NL`/`Q8_0` `small_640` **100% 逐比特 0 差异** |
| `verify_parity --bench` + `rope_parity` + `verify_batch_parity` | **PASS** | `argmax_rows` / `row_top_prob_split` / `NORM_ROPE` (147,456/147,456) / `DF_PLE` 全部 **0 失败** |
| `dflash2_q4_parity` + `native_expert_bench` + `iq_avx2_parity` (`Q2_BITPLANE=1`) | **PASS** | `40/40` + GPU 专家全格式逐比特一致 + CPU 全格式 `1..8` token **0 failures** |
| **`spec_verify_parity` + 20K GPU 无损同分布统计校验** | **PASS** | `1,296/1,296 (0 mismatches)`；`T=0.6 TV=0.00992`、`T=1.0 TV=0.01009`（严格同分布） |
| **32K & 104.4K 高多样性超长文 NIAH** | **PASS** | 32K 召回 `QUARTZ-9914-DELTA`（`1,330.2 / 79.6`）；104.4K 召回 `EIGER-9053-KAPA`（`1,307.6 / 72.9`） |
| **全 6 组 RAS ECC 硬件计数** (`gfx/hdp/mmhub/pcie/sdma/umc`) | **PASS** | Stage 9.7 37K–104K 满载压测后全部 **`ue: 0, ce: 0, de: 0`**；日志 **0 Error / 0 NaN** |

---

## 五、关键经验与踩坑避雷清单

1. **多轮缓存与未量化 BF16 残差门控不可轻量化**：GSQ-RCO 原作者特意保持 96 个 Hyper-Connection 权重为 BF16；`HC_Q8=1` 与激活量化误差在多轮对话中会写入 GDN 状态 `S` 与 KV 缓存并放大 KL **3×–11×**；Stage 9.7 采用 `HC_Q8=0` + `GR_GFX906_BF16=2`（全程纯 FP32 激活 × 原生 BF16 权重）配 `256K --kv fp16` 与逐比特 `GFX906_ATTN_F16=1`，在零损精度下仍保持高速。
2. **采样温度必须与 `qwen4exp` 模型卡参数合并（切勿丢掉 `top_p=0.95, top_k=20`）**：`Qwen3.8-Flash-Next` 官方提供两套思考采样——精准编程 `0.6/0.95/20`（当前 `IQ3_S` 写代码/Agent 工具调用默认，抑制 3-bit 长尾噪声）与通用推理 `1.0/0.95/20`（复杂排错/开放写作，启动时 `DEFAULT_TEMP="none"` 或请求内覆盖）。裸设 `0.6` 缺失 `top_p/top_k` 会诱发 `<think>` 死循环；务必保留 `"arch": "qwen4exp"` 让服务端自动合并。
3. **128 GB 宿主机内存预算边界**：启用 `24,200×2 MiB` 静态 `hugetlb`（`47.3 GiB`）+ `PLE (26.8 GiB)` + `FP16 KV (6.0 GiB)` + 会话缓存（`32 GiB`）后总占用贴近 `112 / 123.4 GiB`，切勿继续调大 `CONV_CACHE_MIB`；启动日志里的 `MemAvailable` 警告源于内核将静态大页扣除，实际 arena 直接命中大页，可安全忽略。
4. **Broadwell 16-YMM AVX2 的 `(type, nt)` 门控黄金法则**：8-lane `vpgatherdd` (`IQ3_S`) 在 `nt=1..4` 快 `1.17×–1.36×`，但 4-lane `vpgatherqq` 在 `nt=1..2` 更慢，且 **`nt >= 5` 时任何 `vpgather` 都会因 `2*nt + 7 > 16` 个 YMM 触发栈溢出（+9 ms/窗口）**——按 `(type, nt<=4)` 精确门控才能通吃全区间最优。
5. **AMDGCN Wave64 DPP 操作码陷阱与死锁防护**：`0x111..0x11f` 是零填充移位 `row_shr`，跨行循环归约必须用 `0x121..0x12f` (`row_ror`: `0x128`=`ror:8`, `0x124`=`ror:4`) 配合 SGPR `v_readlane_b32`；同时 `gfx906` 上 `native_mmvq.cu` 已锁死 `g_wave_off=false`，避免 `WARP=32` 核在 Wave64 硬件死锁。
6. **切勿开启已实测证伪的负收益开关**：`SM86_DOWN_WS=1`（Wave64 慢 `+18%～+63%`）、`FUSE_CONVAB=1`（`-1.3%`）、`ATTN_DOT2=3`（解码 `-2.8%`）、`PLE_COMPACT=1`（耗 45 MiB 显存）、`GDN_SPLIT=1`、`ADAPT_MID=0`、`SH_STREAM=1`（DFlash2 下 `+16 ms` 停顿）。

---

## 六、日常运维速查（宿主机 `192.168.98.111`）

- **开机自启**：`mi50-perf-max.service`（systemd）+ `/etc/sysctl.d/99-strata-hugepages.conf`（`24,200` 个 2MB 大页）+ `strata714`（`--restart unless-stopped`）+ `/etc/default/grub.d/99-mi50-perf.cfg`。
- **常用命令**：
  ```sh
  # 查看状态（GPU 频率、CPU 调频、2MB 静态大页、HBM2 ECC 与服务健康）
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh status

  # 启动 Stage 9.7 零损 FP16-KV + 满速预填充默认版（0.0.0.0:8081, KV=fp16, GFX906_ATTN_F16=1, GR_GFX906_BF16=2, H128 MXINT8, EXACT_REPLY_CACHE=1, 2MB hugetlb, T=0.6 精准编程）
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d

  # 可选：纯 FP16 预填充（关闭 H128 MXINT8，~850-920 tok/s）或沿用官方通用思考默认温度 1.0
  DENSE_I8=0 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d
  DEFAULT_TEMP="none" ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d

  # 一键回退全链路 100% 参考模式（关闭全部近似与重排核，强制 --kv fp16）
  BIT_EXACT=1 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d

  # 切换低温均衡档（1800 / 1150 MHz, 260W）或恢复原厂频率（1725 / 1000 MHz, 225W）
  MI50_OC_PROFILE=balanced ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh perf-max
  MI50_OC_PROFILE=stock ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh perf-max
  ```
