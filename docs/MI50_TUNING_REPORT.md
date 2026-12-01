# AMD Instinct MI50 32GB (`gfx906`) × Strata 0.1.70+ 全栈极限调优总结报告

> **平台**：`192.168.98.111` — 单卡 AMD Instinct MI50 32GB (`gfx906`, VBIOS `113-D1631711-100`) + Intel Xeon E5-2673 v4 (20C/40T) + 128 GB 四通道 DDR4 ECC + Ubuntu 26.04.1 LTS (Kernel `7.0.0-44`) + ROCm 7.14 容器  
> **模型**：`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`（256K 上下文，KV INT8 32K 显存驻留，PLE 26.8 GiB 全驻内存，**`13,535` 常驻专家槽 / 55.1%**，`765 MiB` 空闲显存 + CPU 原生 AVX2 图像识别 + 32 GiB RAM / 200 GiB 持久化 NVMe 两级会话缓存）  
> **代码分支与标签**：[`lixius/Strata@mi50`](https://github.com/lixius/Strata/tree/mi50) — 最新提交含 **Stage 8 512T LDS-`x` MMVQ + 2-Kernel/KS=8 `fused_gr` + 零显存无损开关组与热专家持久化**（历史里程碑：`mi50-v0.2.23-algo` / `mi50-v0.2.23-ultra` / `mi50-v0.2.23-dflash2` / `mi50-v0.2.23-max` / `mi50-v0.2.23`）

---

## 一、最终成果总览

在一张 **2018 年发布的单卡 MI50 32GB** 上，经过 **9 个阶段（Stage 0–8）、40 项软硬件、底层 GPU 算法、解码核重构与无损投机采样协同优化**，端到端推理性能相对上游 `0.1.70` 纯默认配置实现 **2.3× ～ 2.5× 预填充、1.85× ～ 1.90× 贪婪解码、+25.9% 日常有温度解码** 的全面跨越：

| 指标 | 上游 `0.1.70` 纯默认 | Stage 6 算法版 (`algo`) | Stage 7 无损投机版 | **Stage 8 终极上线版 (`mi50` 最新)** | 较上游纯默认总提升 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **4K Prefill (`5,419 tok`)** | `475.5 tok/s` | **`1,089.5 tok/s`** *(峰 `1,092.3`)* | `1,089.5 tok/s` | **`1,089.5 tok/s`** *(峰 **`1,092.3`**)* | **+129.1% (`2.29×`)** |
| **16K Prefill (`16,401 tok`)** | `519.4 tok/s` | **`1,311.8 tok/s`** *(峰 `1,314.2`)* | `1,311.8 tok/s` | **`1,299–1,314.2 tok/s`** | **+152.6% (`2.53×`)** |
| **16K 长文解码** | — | — | `93.1 tok/s` | **`110.5–111.3 tok/s`** *(较 Stage 7 **`+19.5%`**!)* | — |
| **32K / 104.4K NIAH** | — | **`1,330.2 / 79.6`** (`104K: 1,307.6 / 72.9`) | 同左 | **`1,330.2 / 79.6`** (`104K: 1,307.6 / 72.9`) | — |
| **Fib1024 Decode (`T=0` 贪婪)** | `65.6 / 66.1 tok/s` | `98.7–105.3` / `106.3 tok/s` | `90.4` 冷 / `117.1–117.4` 暖 | **`105.7–109.7` 冷 / `121.3–124.5 tok/s` 暖** | **+89.8% (`1.90×`)** |
| **日常有温度采样 (`T=0.6`, 4 题均)** | — | `70.0 tok/s` | `72.4 tok/s` | **`76.7–79.0 tok/s`** *(`logic 98.5`, `py_code 90.5`)* | **0% 降智 (+9.1% vs S7)** |
| **日常有温度采样 (`T=1.0`, 4 题均)** | — | `61.4 tok/s` *(接受率 `49.8%`)* | `68.1–68.5 tok/s` | **`75.6–77.3 tok/s`** *(`logic 96.1`, `zh_qa 75.7`)* | **+25.9% vs S6 / +12.8% vs S7** |
| **Short / ZH / Math Decode** | `50.2 tok/s` | **`82.1–85.5`** / ZH **`81.7` (答 `149.3`)** / Math **`100.7`** | 同左 | **Math `97.5–100.7` / Short `82.1–85.5` / ZH 答 `149.3`** | **+63.5% ～ +70.3%** |
| **Verify 单窗口 (`T=1/2/4/8`, 总热身)** | `31 / 33 / 43 / —` | `23 / 23 / 30 / 50 ms` (`687 ms`) | `23 / 23 / 30 / 50 ms` (`669 ms`) | **`21–22 / 20 / 26 / 43 ms`** (**总热身 `624–628 ms`**) | **`-30%` / `-39.4%` / `-39.5%`** |
| **常驻专家槽 / 空闲显存** | `12,888` (52.4%) | `13,495` (54.9%, 639 MiB) | `13,535` (55.1%, `765 MiB`) | **`13,535` (55.1%, +647 槽, `765 MiB` 空闲, +0 MiB)** | **+5.0% 显存容量** |
| **生产扩展能力** | 仅文本 | 仅文本 | CPU 视觉 + 200G 会话缓存 + `#1053` | **+ `#477` 持久化热专家画像 (`--expert-profile-save`)** | 零性能损耗 |

### 端到端阶段演进图

```mermaid
xychart-beta
    title "16K Prefill 吞吐演进 (tok/s)"
    x-axis ["0.1.70默认", "v0.1.45旧版", "Stage0", "Stage1", "Stage2+3", "Stage4", "Stage5a", "Stage5c", "Stage6-8"]
    y-axis "tok/s" 400 --> 1400
    bar [519.4, 659.5, 916.5, 925.7, 1091.6, 1096.0, 1108.3, 1179.7, 1314.2]
```

```mermaid
xychart-beta
    title "Fib1024 Decode 吞吐演进 (tok/s)"
    x-axis ["0.1.70默认", "Stage0", "Stage1", "Stage2+3", "Stage4原版", "Stage4微调", "Stage5c", "Stage6算法", "Stage7全词表", "Stage8核重写"]
    y-axis "tok/s" 55 --> 130
    bar [65.6, 65.9, 80.2, 81.9, 88.1, 91.4, 95.3, 105.3, 117.1, 124.5]
```

---

## 二、逐项调优明细与单项提升百分比（全 40 项）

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
| 40 | **零显存逐比特无损开关组 + `#477` 持久化热专家画像** | `strata-714-upstream.sh` (`EXPERT_PROFILE_SAVE=1`) | 隔离筛除占 45 MiB 的 `PLE_COMPACT` 与退化项 `GDN_SPLIT`/`ADAPT_MID=0`，启用 12 项零显存无损开关（`LFUSE`, `VERIFY_QDEDUP`, `HEAD_MIX_MULTI`, `PLE_BATCH`, `TSUM`, `SMALL_UNR=3`, `ATTN_MERGE_V2`, `SCORES_THREAD`, `TOPK_SAMPLE`, `GDN_CONVL2/NOY`, `CVEC_FUSE`）；重扫确认 `DF2_PROB_CONF=0.60`/`MIN_T=2` 最优；开启 `--expert-profile-save` 跨重启热启动 | 零显存叠加 Stage 8 核：暖态 `Fib1024` 再推至 **`124.5 tok/s`**、`T=1.0` **`77.3 tok/s`**、16K 解码 **`111.3 tok/s`**；重启免冷态缓存换入停顿 | **100% 逐比特无损** |

---

## 三、最终版功耗、温度与能效实测

在终极版（`ultra` 频率 `1850 / 1175 / 1278 MHz`, `275 W`, `1050 mV`）下的平台功耗基线（200 ms 间隔实测）：

| 阶段 | MI50 GPU PPT (均 / 中位 / 峰) | Xeon CPU 封装 (均 / 峰) | GPU + CPU 合计 | 估算整机墙插功耗 | 温度 (`Edge / 结温 / HBM2`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **待机 Idle** | `26.0 / 26.0 / 27 W` | `29.1 / 33.8 W` | `55.1 W` | ~`110 W` | `38 / 41 / 41 °C` |
| **16K 预填充 (`1,314 tok/s`)** | **`236 / 257 / 298 W`** | `58 / 67 W` | `294 W` | ~`360–390 W` | `52 / 83 (峰 90) / 55 (峰 61) °C` |
| **长解码 (`99–106 tok/s`)** | **`184 / 191 / 302 W`** | `78 / 86 W` | `262 W` | ~`330–350 W` | `54 / 80 (峰 84) / 59 (峰 61) °C` |

- **能效再创新高**：随着 16K 预填充跃升至 **`1,314 tok/s`**，MI50 预填充 GPU 能效突破 **`5.56 tok/s/W`**（较上游默认提升 **2.5×+**，单 token 能耗缩减超 60%）；HBM2 温度稳控在 `59–61 °C`（距 `94 °C` 阈值余量充足）。

---

## 四、全链路质量、精度与硬件 ECC 门禁总表（12/12 底层 + 线上实测）

| 验证项 | 结果 | 实测指标 |
| :--- | :---: | :--- |
| `mmvq_multi_parity` (`FAST=1` & `0`) + `b6_mmvq_bench 100` + `native_dense_parity` | **PASS** | `148,480 / 148,480` 逐比特 0 差异，0 非有限值；`b6_mmvq_bench` 0 失败（`head Q5_K col=8: 1.39 ms`, `2.23×`）；`Q4_K`/`Q5_K`/`IQ4_XS` `decode rel = 5.48e-3` 0 失败 |
| `gdn_parity` + `gr_parity` + `gr_multi_parity` + `fused_gr_bench 200 1 8 16` | **PASS** | `0 failures`（32/32 `gr_multi`；`fused_gr_bench` `0 differing`，冷态 `T=1: 20.7 µs` / `T=8: 38.0 µs`） |
| `native_grouped_parity` (layers `0,2,17,47`) | **PASS** | `0 failures`，全 14 组格式含 `NT=8` / `Q2_0` 逐比特一致 |
| `native_i8_parity` (含 `tm=6` `i8b64` V4) | **PASS** | `all ok`（全 4 浪格式 × 82 次调用/组，0 失败） |
| `qsa_prompt_attn_parity` | **PASS** | `FAILURES: 0`（`SPLIT=true` `2.24e-6` vs FP64 `1.54×`；`PA_FAST=1` `2.08×`） |
| `gfx906_gdn_chunked` + `gfx906_gdn_rec_head` | **PASS** | `FAILURES: 0`（`y_rms = 8.83e-5`，CPU FP64 通过，16K `1.92×` / 32K `1.95×`） |
| `dflash2_q4_parity` + `iq_avx2_parity` | **PASS** | `40/40` (`6.7e-8..1.4e-7`) + `0 failures` |
| **`spec_verify_parity` + 20K GPU 无损同分布统计校验** | **PASS** | `1,296/1,296 (0 mismatches)`；`df2_select(mode=1) -> sample_tokens_spec` 20,000 次实测 **`T=0.6 TV=0.00992`**（接受率 `31.3% → 82.3%`）、**`T=1.0 TV=0.01009`**（`19.9% → 82.6%`，含 top-16 外冷门 token 精确补抽） |
| `STRATA_DENSE_I8_QV2=2` & `CHECK=32` | **PASS** | DPP 旋转逐字节 0 差异；含 `N=320, K=10240` 误差 `rel_l2 = 1.4e-3 ~ 8.5e-3`，`nonfinite = 0` |
| 线上多步算术 + 中文 + 代码 + 16K 解码（Live Stage 8 实测） | **PASS** | 算术 `43044` 精确输出（`97.5 tok/s`）；贪婪 `Fib1024` **`105.7–109.7` 冷 / `121.3–124.5 tok/s` 暖**；`T=0.6` 均速 **`76.7–79.0 tok/s`**（`logic 98.5`, `py_code 90.5`）；`T=1.0` 均速 **`75.6–77.3 tok/s`**（`logic 96.1`, `zh_qa 75.7`）；16K 解码 **`110.5–111.3 tok/s`**；CPU Vision `2560×1440` `6.9 s` 正确识图 |
| **32K & 104.4K 高多样性超长文 NIAH** (`32K / 104.4K tok`) | **PASS** | 32K 召回 `QUARTZ-9914-DELTA`（**`1,330.2 / 79.6 tok/s`**）；104.4K 召回 `EIGER-9053-KAPA`（**`1,307.6 / 72.9 tok/s`**），0 OOM / 0 NaN |
| **全 6 组 RAS ECC 硬件计数** (`gfx/hdp/mmhub/pcie/sdma/umc`) | **PASS** | 满载与 Stage 8 全部扫参及线上验证后全部 **`ue: 0, ce: 0, de: 0`**；日志 **0 Error / 0 NaN** |

---

## 五、关键经验与踩坑避雷清单

1. **HIP `uint4` 是 struct 而非向量**：在 ROCm 7.x 中对 `extern __shared__` 强转 `uint4*` 会退化成 `ds_read2_b32` 并触发 bank conflict；必须使用 `ext_vector_type(4), aligned(16)` + `__builtin_assume_aligned(..., 16)` 才能发射 128-bit `ds_read_b128`。
2. **Vega 20 Wave64 广播读也会有 2-way bank conflict**：64 线程波由两个 32-lane 逻辑 warp 组成，若两者同时广播读相距 `16` dwords 倍数的行，会命中完全相同的 4 个 bank；每 8-entry 波组填充 1 个 `uint4`（步长 17）即以仅 512 B 代价彻底清零冲突。
3. **Stage 8 `gfx906` 内核三大硬件陷阱**：
   - **`Q4_K`/`Q5_K` 切勿直接复用 `Q81Block::ds.y` (`sum(x)`)**：零均值权重下会破坏误差抵消、放大相对误差 3×（`1.07e-2 / 1.97e-2`）；必须在 LDS 预载阶段用 `sdot4(0x01010101, u)` 算精确 `d8 * float(sumu)`（0 内层开销，精确恢复 `5.48e-3`）。
   - **切勿用运行时变量下标访问按值传参的大结构体（如 `GrMulti` 928B）**：会触发 63–143 VGPR 溢出到 HBM 栈；必须 `#pragma unroll` 展开 token 循环，仅对 K 块循环加 `#pragma nounroll`。
   - **严守 64 VGPR 占用率悬崖**：`gfx906` ≤64 VGPR 可驻留 4 waves/SIMD（512T 下 2 blk/CU）；`Q5_K` `R=2` 升至 66–70 VGPR 跌到 3 waves/SIMD（1 blk/CU），改 `R=1`（≤62 VGPR）反提速 18%；`fused_gr` `inject` 块也必须放在 `rg == 0` 并用 4 波 `uint2` 向量化，避免尾块串行拖慢 14 µs。
4. **DFlash2 无损拒绝采样的两大门控陷阱（Stage 7–8）**：
   - **切勿用温度缩放后的 `qf[0]` 写回 `out_prob`**——在 `T=0.6` 下会让置信度虚高，导致窗口 `T` 暴涨 +43%；必须始终输出抽样前的原始 `T=1.0` softmax 置信度。
   - **即使 Stage 8 将窗口压平至 `20..43 ms`，`STRATA_DF2_PROB_CONF=0.60` + `STRATA_DF2_MIN_T=2` 仍为全局甜点**：重扫 `0.60→0.40` 与 `MIN_T=3` 确认低于 `0.60` 会令 `T=1.0` 与暖态 `Fib1024` 接受率/均速同步下滑。
5. **`MIN_N=256` 与 `STRATA_HC_Q8=1` 从负收益逆转为大赢**：经 Stage 6–8 重写后已全部逆转为核心收益，并支持通过 `BIT_EXACT=1`（同时关 `MMVQ_FAST=0`）一键关闭回退。
6. **切勿把 MI50 HBM2 设到 `1200 MHz`**：Vega 20 SMU 会触发安全回退至 `800 MHz`（`876.7 → 604.4 GB/s`），`1175 MHz` 是最高稳定真频。
7. **`gfx906` + DFlash2 必须设 `STRATA_SH_STREAM=0`（MTP 保持 `=1`）**，否则触发 `+15～+17 ms` HIP Graph 停顿。
8. **切勿盲目开启退化/耗显存开关**：实测证伪 `STRATA_PLE_COMPACT=1`（吃 45 MiB 显存）、`STRATA_GDN_SPLIT=1`（禁 36 层批量 commit，`T=0.6` 跌至 `75.2`）、`STRATA_ADAPT_MID=0`（暖态与 4 题全面退化）、`STRATA_ATTN_LANECELL=1`（覆盖 `ATTN_DOT2=2`）、`STRATA_EXPERT_V2=1`（Wave32 核在 `T=1..2` 更慢）、`STRATA_ADAPT_OVERLAP=1`、Broadwell `nt=1` 开 `A=4` 以及 `dense_i8` 内层分支预取。

---

## 六、日常运维速查（宿主机 `192.168.98.111`）

- **开机自启**：`mi50-perf-max.service`（systemd）+ `strata714`（`--restart unless-stopped`）+ `/etc/default/grub.d/99-mi50-perf.cfg`。
- **常用命令**：
  ```sh
  # 查看状态（频率、CPU 调频、HBM2 ECC 与服务健康）
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh status

  # 启动 Stage 8 终极版（默认 0.0.0.0:8081, MMVQ_FAST=1, HC_Q8=1, 零显存无损开关组, EXPERT_PROFILE_SAVE=1, DF2_PROB=1, DF2_HEAD=native, CPU Vision, 32G+200G 缓存, T=0.6, #1053）
  ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d

  # 一键回退 100% 逐比特精确模式（关闭 dense_i8、HC_Q8、MMVQ_FAST、PA_FAST、GDN_CHUNKED、GR_SPLIT；保留 100% 无损开关、DF2_PROB 与 native 头）
  BIT_EXACT=1 ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh -H 0.0.0.0 -d

  # 切换低温均衡档（1800 / 1150 MHz, 260W）或恢复原厂频率（1725 / 1000 MHz, 225W）
  MI50_OC_PROFILE=balanced ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh perf-max
  MI50_OC_PROFILE=stock ~/mi50-rocm/Strata/deploy/mi50/strata-714-upstream.sh perf-max
  ```
