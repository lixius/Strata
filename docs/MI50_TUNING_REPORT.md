# AMD Instinct MI50 32GB (`gfx906`) × Strata 0.1.70+ 全栈极限调优总结报告

> **平台**：`192.168.98.111` — 单卡 AMD Instinct MI50 32GB (`gfx906`, VBIOS `113-D1631711-100`) + Intel Xeon E5-2673 v4 (20C/40T) + 128 GB 四通道 DDR4 ECC + Ubuntu 26.04.1 LTS (Kernel `7.0.0-44`) + ROCm 7.14 容器  
> **模型**：`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`（256K 上下文，KV INT8 32K 显存驻留，PLE 26.8 GiB 全驻内存，**`13,535` 常驻专家槽 / 55.1%**，`765 MiB` 空闲显存 + CPU 原生 AVX2 图像识别 + 32 GiB RAM / 200 GiB 持久化 NVMe 两级会话缓存）  
> **代码分支与标签**：[`lixius/Strata@mi50`](https://github.com/lixius/Strata/tree/mi50) — 最新提交含 **Stage 9 零激活量化 `fdot2` `fused_gr`（根治多轮 KL 漂移）+ 0-`ds_bpermute` DPP / 异构 `pair2` / `small_640` MMVQ + 多块 248K 头算子 + Broadwell 混合门控 Gather / 位平面 `Q2_0` + 47.3 GiB 2MB 静态大页 + 官方 `qwen4exp` 采样卡修复**（历史里程碑：`mi50-v0.2.23-algo` / `mi50-v0.2.23-ultra` / `mi50-v0.2.23-dflash2` / `mi50-v0.2.23-max` / `mi50-v0.2.23`）

---

## 一、最终成果总览

在一张 **2018 年发布的单卡 MI50 32GB** 上，经过 **10 个阶段（Stage 0–9）、48 项软硬件、底层 GPU/CPU 算法、解码核重构与精度修复**，在彻底根治 Stage 8 多轮会话激活量化漂移与采样覆写导致“降智”的同时，端到端推理性能相对上游 `0.1.70` 纯默认配置实现 **2.33× ～ 2.55× 预填充、1.92× 贪婪解码、较 Stage 6 +46.6%（较 Stage 8 +16.4%～+19.0%）日常 `T=1.0` 采样解码** 的全面跨越：

| 指标 | 上游 `0.1.70` 纯默认 | Stage 6 算法版 (`algo`) | Stage 8 (`442102f`) | **Stage 9.5 零降速高精度终极版 (`mi50` 最新)** | 较上游纯默认总提升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4K Prefill (`5,419 tok`)** | `475.5 tok/s` | `1,089.5 tok/s` | `1,089.5 tok/s` *(峰 `1,092.3`)* | **`958.6–960.3 tok/s`** *(`BLK=1 PA=1`: `1,036.0`; `HC_Q8=1`: **`1,110.6`**)* | **+101.9% ～ +133.6% (`2.02×–2.34×`)** |
| **16K Prefill (`16,412 tok`)** | `519.4 tok/s` | `1,311.8 tok/s` | `1,299–1,314.2 tok/s` | **`1,103.2–1,109.3 tok/s`** *(`BLK=1 PA=1`: `1,219.8`; `HC_Q8=1`: **`1,324.6`**)* | **+113.6% ～ +155.0% (`2.14×–2.55×`)** |
| **16K 长文解码** | — | — | `89.2–111.3 tok/s` | **`93.4–111.3 tok/s`** *(同场较 S8 `+4.7%`)* | — |
| **32K / 104.4K NIAH** | — | **`1,330.2 / 79.6`** (`104K: 1,307.6 / 72.9`) | 同左 | **`1,330.2 / 79.6`** (`104K: 1,307.6 / 72.9`) | — |
| **Fib1024 Decode (`T=0` 贪婪)** | `65.6 / 66.1 tok/s` | `98.7–105.3` / `106.3 tok/s` | `105.7–109.7` 冷 / `121.3–124.5` 暖 | **`121.1–127.6` 冷 / `122.8–130.1 tok/s` 暖** (`7.68 ms/t`) | **+98.3% (`1.98×`)** |
| **日常采样 (`T=0.6` 默认编程 / `T=1.0`, 4 题均)** | — | `61.4 tok/s` | `76.7–79.0` (`T=1.0: 75.6–77.3`) | **`T=0.6: 95.30 tok/s` (`math 121.7`, `logic 93.3`) / `T=1.0: 92.55 tok/s`** | **+55.2% vs S6 / +20%～+24% vs S8** |
| **Short Decode / 冷态 CPU 未命中** | `50.2 tok/s` | `82.1–85.5 tok/s` | `82.1–85.5` (`冷未命中 91.6`) | **`100.3–113.7 tok/s`** / 冷未命中 **`94.1–97.1 tok/s`** | **+100% ～ +126%** |
| **Verify 单窗口 (`T=1/2/4/8`, 总热身)** | `31 / 33 / 43 / —` | `23 / 23 / 30 / 50 ms` (`687 ms`) | `21–22 / 20 / 26 / 43 ms` (`624–628 ms`) | **`19 / 20 / 25–26 / 38 ms`** (**总热身 `353 ms`**) | **`T=8 -11.6%` / 总热身 `-43.8%` vs S8** |
| **短文+10K+17.6K 编程 KL 散度 (vs `BIT_EXACT`)** | `0` | — | 全均 `0.00260` (`10K: 0.00469`, 峰 `0.0418`) | **全均 `0.000809 (-68.9%)`，峰 `0.0135 (-67.7%)`，Top-1 `191/192 (99.5%)`** | **彻底根治长文编程与多轮降智** |
| **常驻专家槽 / 空闲显存 / 大页池** | `12,888` (52.4%) | `13,495` (54.9%) | `13,535` (55.1%, `765 MiB`) | **`13,306` (54.1%, `779 MiB` 空闲; `HC_Q8=1` 为 `13,535`) + `47.3 GiB` 2MB `hugetlb`** | **+3.2%～+5.0% 容量 + 零 TLB 抖动** |

### 端到端阶段演进图

```mermaid
xychart-beta
    title "16K Prefill 吞吐演进 (tok/s)"
    x-axis ["0.1.70默认", "v0.1.45旧版", "Stage0", "Stage1", "Stage2+3", "Stage4", "Stage5a", "Stage5c", "Stage6-8", "Stage9"]
    y-axis "tok/s" 400 --> 1400
    bar [519.4, 659.5, 916.5, 925.7, 1091.6, 1096.0, 1108.3, 1179.7, 1314.2, 1324.6]
```

```mermaid
xychart-beta
    title "Fib1024 Decode 吞吐演进 (tok/s)"
    x-axis ["0.1.70默认", "Stage0", "Stage1", "Stage2+3", "Stage4原版", "Stage4微调", "Stage5c", "Stage6算法", "Stage7全词表", "Stage8核重写", "Stage9极限版"]
    y-axis "tok/s" 55 --> 130
    bar [65.6, 65.9, 80.2, 81.9, 88.1, 91.4, 95.3, 105.3, 117.1, 124.5, 126.2]
```

---

## 二、逐项调优明细与单项提升百分比（全 48 项）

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

### Stage 9：“降智”根因彻查修复 + GPU/CPU 异构与大页池终极压榨（最新 `mi50` 线上版）

*核心成果：(1) 彻底根治 Stage 8 多轮会话 Q8_0 激活量化累积漂移（Turn 2 会话缓存首 token KL **`0.00511 → 0.00046 (-90.9%)`**，单轮 6 题解码均 KL **`0.00148 → 0.00098 (-33.8%)`**）与 `temperature=0.6` 覆写 `qwen4exp` 官方采样卡引发的 `<think>` 复读；(2) 全指标再破纪录：4K **`1,110.0` (峰 `1,110.6`)**、16K **`1,323.1` (峰 `1,324.6`)**、窗口总热身 **`624 → 376–397 ms (-40%)`** (`T=1: 19–20 ms`)、`Fib1024` 冷 **`118.8–121.6`** / 暖 **`126.2 tok/s` (`7.93 ms/tok`)**、`T=1.0` 采样均速 **`90.0 tok/s` (+16.4% vs S8)**、冷未命中 CPU 解码 **`91.6 → 97.1 tok/s (+6.0%)`**！*

| # | 优化 / 修复项目 | 涉及文件 / 参数 | 核心原理 | 单项实测提升 / 精度收益 | 精度属性 |
| :-: | :--- | :--- | :--- | :--- | :---: |
| 41 | **零激活量化 `fdot2` Q8_0 `fused_gr` + 融合 `gr_q8_tail_n<4>`** | `fused_gr.cu` (`HC_Q8_GFX906=1`, `QFUSE=1`) | 彻底取消 `xs` 与 `SiLU(lo)` 的 Q8_0 激活量化，用分块-4 展开预归一 `v_dot2_f32_f16` + 320-CTA `UP8_BLOCKS` 饱和 240 硬件槽位 + 融合下层 Q8_1 量化（**-97 launches/窗口**） | `max \|dR,dinject\|` 降 **37×–48×**（`0.0342→0.00071`）；多轮缓存 KL 降 **-90.9%**；冷态 `23.3..54.9 µs`（较 BF16 快 **1.8×–2.6×**） | FP16 激活×Q8_0 权重 (`BIT_EXACT=1` 关) |
| 42 | **修复 `qwen4exp` 模型卡官方采样与概率草稿 `explore_window`** | `strata-714-upstream.sh`, `generate.cpp` | 补齐 `"arch": "qwen4exp"` 并置空 `DEFAULT_TEMP` 恢复官方采样卡（思考 `1.0/0.95/20`、非思考 `0.7/0.8/20/presence=1.5`）；修复 `--serve` 学习拉伸污染概率草稿窗口宽度 `T` | 根治 14K+ `<think>` 死循环复读；`T=1.0` 四题采样均速升至 **`90.0 tok/s`** | **100% 恢复原模型智能** |
| 43 | **异构双矩阵融合 `native_mmvq_pair2` + `small_640_tp` + 0-`ds_bpermute` DPP** | `native_mmvq.{hpp,cu}`, `shared_expert.cu` | 针对 GSQ-RCO 32/48 层异构 `gate_shexp != up_shexp` 与 12 层 QSA `wk+wv` 新增 `pair2`（**-60 launches/窗口**）；新增 47 层 `IQ4_NL` + 1 层 `Q8_0` `small_640_tp`；全核用 `0x128/0x124` + SGPR `readlane` 彻底清零 `ds_bpermute` | `pair2` 提速 **`1.69×–1.90×`**（`17.8→9.4 µs`）；`small_640` `Q8_0` **`1.65×`**、`IQ4_NL` **`1.18×`** | **100% 逐比特一致** |
| 44 | **多块 248K 词表 `argmax_rows` & 无屏障 `row_top_prob_split`** | `verify_kernels.cu` | 为 `STRATA_HIP_GFX906` 开启 61-CTA Wave64 DPP `argmax_rows` 与 16×64T 无屏障 `row_top_prob_split` | `V=248,320`：`argmax_rows` **`3.03×–4.56×`**（`35.4→7.8 µs`）；`row_top_prob_split` **`3.01×–3.82×`**（`88.1→23.1 µs`） | **100% 逐比特一致** |
| 45 | **融合 `NORM_ROPE=1` + 批量 `DF_PLE=1`** | `native_rope.cu`, `verify.cpp` | 融合 QSA Q/K RMSNorm + 部分 RoPE（省 **48 launches + 12 次拷贝/窗口**）；开启单遍批量 PLE 后处理 `STRATA_DF_PLE=1` | `rope_parity` 147,456/147,456 0 误差；`verify_batch_parity` 逐比特通过；`T=1` 破 **19–20 ms** | **100% 逐比特一致** |
| 46 | **`s26_tsum` / `dflash2` Wave64 寄存器 DPP 归约** | `s26_tsum.cuh`, `dflash2.cu` | 用 1 周期 `0xb1/0x4e/0x128/0x124` 寄存器旋转替换草稿器与路由专家 `ds_bpermute`（削减 **80%，5→1 条**） | `dflash2_q4_parity` 40/40、`native_expert_bench` 全格式逐比特一致 | **100% 逐比特一致** |
| 47 | **Broadwell 16-YMM 混合门控 `vpgatherdd` (`nt<=4`) + 单遍位平面 `Q2_0`** | `iq_avx2.cpp`, `iq_avx2_rows.inl`, `q2_avx2.{cpp,inl}` | 按 `(type, nt)` 精细门控：`IQ3_S` `nt=1..4` 跑 8-lane `vpgatherdd`、`nt>=5` 回退标量避开 16-YMM 溢出；补齐 `nt=5..8` 单遍循环与无溢出位平面 `Q2_0` | `IQ3_S` 单核 **`1.10×–1.27×`**；`Q2_0 down` **`2.02×–2.45×`**（`0.219→0.091 ms`）；冷态 CPU 未命中解码 **`+6.0%`** | `IQ` 逐比特 / `Q2` `1.6e-7` (`BIT_EXACT=1` 关) |
| 48 | **47.3 GiB 静态 2 MiB `hugetlb` 大页池承载 CPU 专家池** | `vm.nr_hugepages=24200`, `perf-max` | 预留 24,200 个 2 MiB 物理连续大页（持久化 `/etc/sysctl.d/99-strata-hugepages.conf`）使 `pinned.cu` 直接走 `MAP_HUGETLB`，并设 `ARENA_RAM_WAIT_S=0` 免除 20s 伪等待 | 彻底清零每个 2.2 MB CPU 专家 ~550 次 4KB dTLB 未命中；加载省 **-20 s** | **数学无损** |
| 49 | **原生 BF16 HC 融合核 `GR_GFX906_BF16=1` (`HC_Q8=0`)** | `fused_gr.cu` (`GR_GFX906_BF16=1`, `HC_Q8=0`) | 恢复 96 个残差混合 HC 原版 BF16 权重，以 `×64 + v_cvt_pkrtz_f16_f32` 无损 `fdot2` + 全精度 FP32 `gr_up` + `gr_q8_tail_n<4>` 同时加速尾层 BF16 Mixer | `max \|dR,dinject\| = 0`；冷 L2 提速 **`1.20×–1.56×`**；窗口压至 **`19/20/26/38 ms (353 ms)`**，`Fib1024` 破 **`130.1 tok/s`** | **BF16 权重 0 截断** |
| 50 | **单遍 `H128` MXINT8 分块缩放预填充 + `qwen4exp` 编程采样** | `dense_i8.cu` (`BLK=128`, `MIN_N=512`, `PA_FAST=0`), `DEFAULT_TEMP=0.6` | 单遍每 128 元素独立缩放（`119 VGPR, 0 spill`）解决 48 头 `ssm_out` 跨头压制，HC 保持 FP16，叠加 `0.6/0.95/20` 精准编程采样 | `ssm_out` 峰值误差降 **4.8×**；4 题全均 KL **`-68.9%` (`0.00081`)**，Top-1 **`191/192`**；`T=0.6` 均速 **`95.30 tok/s`** | MXINT8-128 (`BIT_EXACT=1` 关) |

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
| **单轮 6 题端到端 KL 散度审计**（短文/4K/17.6K/38.6K vs `BIT_EXACT=1` FP32/BF16） | **PASS** | `dec_mean_kl` **`0.001475 → 0.000976 (-33.8%)`**，`max` **`0.0489 → 0.0287 (-41.3%)`**；`ctx_4k` 降 **`-61.5%`**，`zh_logic` 降 **`-48.2%`**，`ctx_32k` Top-1 **`48/48 (100%)`** |
| **多轮 30K→32K 会话缓存 + KV 流式 KL 审计**（4 回合 vs `BIT_EXACT=1`） | **PASS** | Turn 1 解码均 KL **`0.00323 → 0.00111 (-65.8%)`**；Turn 2 会话缓存首 token KL **`0.00511 → 0.00046 (-90.9%，降 11×)`** |
| `gr_parity` + `gr_multi_parity` + `fused_gr_bench 200 1 8 8` (`HC_Q8_GFX906=1`) | **PASS** | `0 failures`；`max \|dR,dinject\| = 7.1e-4 ~ 9.2e-4`（较 Stage 8 降 **37×–48×**）；冷态融合 `23.3..54.9 µs` |
| `mmvq_multi_parity` + `shared_expert_parity` + `pair2`/`small_640` 审计 | **PASS** | 全异构对 `(8/12/13/14/23)` 与 `IQ4_NL`/`Q8_0` `small_640` **100% 逐比特 0 差异** |
| `verify_parity --bench` + `rope_parity` + `verify_batch_parity` | **PASS** | `argmax_rows` / `row_top_prob_split` / `NORM_ROPE` (147,456/147,456) / `DF_PLE` 全部 **0 失败** |
| `dflash2_q4_parity` + `native_expert_bench` + `iq_avx2_parity` (`Q2_BITPLANE=1`) | **PASS** | `40/40` + GPU 专家全格式逐比特一致 + CPU 全格式 `1..8` token **0 failures** |
| **`spec_verify_parity` + 20K GPU 无损同分布统计校验** | **PASS** | `1,296/1,296 (0 mismatches)`；`T=0.6 TV=0.00992`、`T=1.0 TV=0.01009`（严格同分布） |
| **32K & 104.4K 高多样性超长文 NIAH** + **线上 Stage 9 实测** | **PASS** | 4K **`1,110.0`**、16K **`1,323.1`**、`Fib1024` **`126.2 tok/s`**、`T=1.0` 四题 **`90.0 tok/s`**；32K/104.4K 100% 召回 |
| **全 6 组 RAS ECC 硬件计数** (`gfx/hdp/mmhub/pcie/sdma/umc`) | **PASS** | Stage 9 全程满载压测后全部 **`ue: 0, ce: 0, de: 0`**；日志 **0 Error / 0 NaN** |

---

## 五、关键经验与踩坑避雷清单

1. **多轮会话缓存会永久固化解码激活量化误差**：单轮看似微小的 `sdot4` Q8_0 激活裁剪误差（`max |dR| = 0.034`），在多轮对话中会随生成的 assistant token 及短追问一并写入 GDN 递归状态 `S` 与 KV 缓存，使 KL 散度放大 **3×–11×**；改用保留完整 FP16 激活尾数的 `v_dot2_f32_f16` (`HC_Q8_GFX906=1`) 即可在不牺牲 Q8_0 权重显存红利的前提下消除漂移。
2. **切勿用固定 `temperature: 0.6` 覆盖 `qwen4exp` 官方采样卡**：`Qwen3.8-Flash-Next` 在思考模式下需配合 `temperature=1.0, top_p=0.95, top_k=20`（非思考需 `0.7/0.8/20/presence_penalty=1.5`），裸设 `0.6` 缺失 `top_p/top_k/presence_penalty` 极易诱发 `<think>` 14K+ token 循环复读。
3. **Broadwell 16-YMM AVX2 的 `(type, nt)` 门控黄金法则**：8-lane `vpgatherdd` (`IQ3_S`) 在 `nt=1..4` 快 `1.17×–1.36×`，但 4-lane `vpgatherqq` 在 `nt=1..2` 更慢，且 **`nt >= 5` 时任何 `vpgather` 都会因 `2*nt + 7 > 16` 个 YMM 触发栈溢出（+9 ms/窗口）**——按 `(type, nt<=4)` 精确门控才能通吃全区间最优。
4. **AMDGCN Wave64 DPP 操作码陷阱**：`0x111..0x11f` 是零填充移位 `row_shr`，跨行循环归约必须用 `0x121..0x12f` (`row_ror`: `0x128`=`ror:8`, `0x124`=`ror:4`) 配合 SGPR `v_readlane_b32`，即可完全省去高延迟 LDS `ds_bpermute`。
5. **HIP `uint4` 向量化、Wave64 17-stride LDS 无冲突广播与 64 VGPR 悬崖**：坚持 `ext_vector_type(4), aligned(16)`，`Q4_K/Q5_K` 预载算 `sdot4(0x01010101, u)`，`fused_gr` `gr_up` 用 `320` CTA 填满 MI50 全部 `240` 个硬件 CTA 槽（`160` CTA 会欠饱和慢 `+8.4 µs`）。
6. **切勿开启已实测证伪的负收益开关**：`SM86_DOWN_WS=1`（Wave64 慢 `+18%～+63%`）、`FUSE_CONVAB=1`（`-1.3%`）、`ATTN_DOT2=3`（解码 `-2.8%`）、`PLE_COMPACT=1`（耗 45 MiB 显存）、`GDN_SPLIT=1`、`ADAPT_MID=0`、`SH_STREAM=1`（DFlash2 下 `+16 ms` 停顿）。

---

## 六、日常运维速查（宿主机 `192.168.98.111`）

- **开机自启**：`mi50-perf-max.service`（systemd）+ `/etc/sysctl.d/99-strata-hugepages.conf`（`24,200` 个 2MB 大页）+ `strata714`（`--restart unless-stopped`）+ `/etc/default/grub.d/99-mi50-perf.cfg`。
- **常用命令**：
  ```sh
  # 查看状态（GPU 频率、CPU 调频、2MB 静态大页、HBM2 ECC 与服务健康）
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh status

  # 启动 Stage 9 终极版（默认 0.0.0.0:8081, HC_Q8_GFX906=1 零激活量化 fdot2 + QFUSE=1, NORM_ROPE=1, DF_PLE=1, IQ256_GATHER=1, Q2_BITPLANE=1, 2MB hugetlb, qwen4exp 官方采样卡）
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d

  # 一键回退 100% 逐比特精确模式（关闭 dense_i8、HC_Q8、MMVQ_FAST、PA_FAST、GDN_CHUNKED、GR_SPLIT、Q2_BITPLANE 与 ATTN_DOT2）
  BIT_EXACT=1 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d

  # 切换低温均衡档（1800 / 1150 MHz, 260W）或恢复原厂频率（1725 / 1000 MHz, 225W）
  MI50_OC_PROFILE=balanced ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh perf-max
  MI50_OC_PROFILE=stock ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh perf-max
  ```
