# AMD Instinct MI50 (`gfx906`) × Qwen4-35B-A3B 实测评估与五大极限优化报告

> **硬件环境**：AMD Instinct MI50 32 GiB HBM2 (`gfx906`, `pp_table` 超频 `1850/1175 MHz`, 实测 D2D `876.7 GB/s`, `FCLK 1278 MHz`) + Dual Xeon E5-2680 v4 + 123.4 GiB RAM + ROCm 7.14 Docker (`strata714`)  
> **目标模型**：`unsloth/Qwen4-35B-A3B-GGUF`（**`UD-Q4_K_XL`** 与 **`UD-Q5_K_XL`**），**10,240 / 10,240 全权重常驻 32 GiB HBM2 显存（0% CPU 专家未命中）**，Engram（`per_layer_token_embd.weight`）常驻主机内存（`--ple-io ram`）。  
> **核心战绩（端到端 OpenAI HTTP Server 实测）**：
> - **`UD-Q4_K_XL`**：16K/32K 预填充 **`1,947.7` / `1,944.2 tok/s`**（chunk 峰值 **`2,059.1 tok/s`，2.01× 官方原版**），单路纯解码 **`108.2 tok/s`**，+ 内置 MTP (`--spec 3`) **`160.3` 均值 / `162.4 tok/s` 峰值（2.07× 官方原版单路、1.79× 官方原版 MTP）**，4 路并发 **`197.3 tok/s`**（单路 `52–60 tok/s`），8 路并发 **`237.8 tok/s`**（单路 `31–39 tok/s`）。
> - **`UD-Q5_K_XL`（推荐高精度甜点，`Q8_0` 词表头 + `Q5_K/Q6_K` 路由专家 + `Q6_K` MTP）**：16K/32K 预填充 **`1,920.1` / `1,911.1 tok/s`**（chunk **`2,018.6 tok/s`**），单路纯解码 **`107.0 tok/s`**，+ 内置 MTP (`--spec 3`) **`158.9` 均值 / `159.4 tok/s` 峰值**（64K FP16 KV 下仍余 **`4,127 MiB` 空闲显存**），4 路并发 (`k8t4`) **`179.7 tok/s`**。

---

## 1. 架构对齐与官方原版兼容性测试结论

### 1.1 主干架构与 `q4_lite` 100% 对齐
`Qwen4-35B-A3B` GGUF 声明 `general.architecture = qwen4exp`，其主干参数与 Strata 既有 `engine/include/strata/core/geometries/q4_lite.hpp` **逐项完全一致**：
- `n_embd = 2048`, `n_layers = 40`（`30 GDN + 10 QSA`, `qsa_interval = 4`）
- `n_head = 16`, `n_head_kv = 2`, `head_dim = 256`, `n_rot = 64`
- `ssm_state_size = 128`, `ssm_k_heads = 16`, `ssm_v_heads = 32`, `ssm_value_dim = 4096`, `ssm_conv_channels = 8192`
- `idx_q_heads = 4`, `idx_key_dim = 128`, `idx_block = 4`, `idx_top_k = 2048`
- `hc = 4`, `hc_lr = 256`, `n_expert = 256`, `n_expert_used = 8`, `n_ff = 512`, `n_ff_shexp = 512`
- `PLE_HEAD_DIM = 128` (`ple.layers = [1]`), `vocab = 248320`

### 1.2 官方原版无法直接运行的 5 处阻断
实测官方原版 Strata（`0.1.71`，确认上游 `v0.2.25` 同样未适配）直接加载会遇到 5 处阻断：
1. **Tokenizer 拒识**：`tokenizer.ggml.pre = "qwen4"` 触发 `UnknownPreTokenizer`（实际为 `qwen35` 正则 + `ignore_merges = True`）。
2. **内嵌 MTP 层（`blk.40.*`）**：`block_count = 41`、`nextn_predict_layers = 1`、`compress_ratios` 长度 41，原版 `read_geometry()` 未对 `qwen4exp` 剥离 MTP 层。
3. **4 组新合并张量**：GGUF 将同输入矩阵按行拼接为 `attn_qkv_gate`、`ssm_beta_alpha`（**beta 在前，alpha 在后**）、`hc_attn_down_inject`、`hc_ffn_down_inject`，原版 `iq_pack.py` 与 `NativeDense` 均不识别。
4. **ROCm 7.14 `gfx906` 编译缺宏**：原版 `strata_hip.h` 缺少 `cudaDevP2PAttrNativeAtomicSupported` / `cudaDeviceGetP2PAttribute` / `cudaDeviceGetPCIBusId` 三个宏别名。
5. **`qwen4_intake.py` 误报 `CASE C`**：未识别其已匹配 `q4_lite`。

施加最小零性能改动 GGUF 兼容补丁并以 `-DSTRATA_GEOMETRY=q4_lite` 编译后，官方原版可稳定运行，10,240/10,240 专家全驻显存，中英文与代码推理完全准确。

---

## 2. 显存占用与高精度量化（`UD-Q5_K_XL`）实测可行性

### 2.1 量化档位显存预算（MI50 32 GiB，64K FP16 KV，全显存常驻）

| 量化版本 | Shard 1 (GPU 含 `blk.40`) | Shard 2 Engram (RAM) | 专家缓存占用 (`10,240` 槽) | 词表头格式 | 64K FP16 空闲显存（无 MTP / +MTP） | 评估结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`UD-Q4_K_XL`** | `23.02 GiB` | `10.73 GiB` | `19.92 GiB` | `Q6_K` (`398 MiB`) | **`7,721 MiB`** / **`6,975 MiB`** | 最宽裕：支持 `P=4` FP16 或 `P=8` K8T4 |
| `UD-Q5_K_M` | `25.16 GiB` | `14.31 GiB` | `~21.8 GiB` | `Q6_K` | `~5.4 GiB` / `~4.5 GiB` | 充裕 |
| **`UD-Q5_K_XL`** | **`25.92 GiB`** | **`14.31 GiB`** | **`22.48 GiB`** | **`Q8_0` (`515 MiB`)** | **`4,975 MiB`** / **`4,127 MiB`** | **实测最佳高精度甜点**：速度几乎持平 Q4，画质显著跃升 |
| `UD-Q6_K` | `27.18 GiB` | `20.27 GiB` | `~23.8 GiB` | `Q6_K` | `~3.3 GiB` / `~2.3 GiB` | 可行（单路） |
| `UD-Q6_K_XL` | `28.36 GiB` | `20.27 GiB` | `~25.0 GiB` | `Q8_0` | `~2.1 GiB` / `~1.3 GiB` | 极限全显存，开 MTP 建议配 `--kv k8t4` |
| `UD-Q8_K_XL` | `37.75 GiB` | `20.27 GiB` | 超出 32 GiB | `Q8_0` | — | 需 75% GPU + 25% CPU 混合缓存 |

### 2.2 `UD-Q5_K_XL` 精确张量组成（实测拆解）
- **稠密投影 + Hyper-Connection (`hc_*`)**：100% 原生 **`Q8_0`**（250 个矩阵，原地 SoA 零拷贝）
- **输出词表头 (`output.weight`)**：原生 **`Q8_0` (`248320 × 2048`, `515.3 MiB`)** — Stage Q4-1 新增的 Stage 11.2 64-row SoA `Q8_0` 头专核实测 **`785.3 GB/s`（89.6% HBM2 峰值）**，`T=1` 仅 `0.688 ms`！
- **路由专家 (`10,240` 个)**：Gate/Up 为 `32 层 Q5_K + 8 层 Q6_K`，Down 为 **40 层全 `Q6_K`**
- **内嵌 MTP (`blk.40`)**：通过 `terminal/tools/extract_qwen4_mtp.py` 提取为 `630.0 MiB` 原生 **`Q6_K/Q6_K`** 专家 + `64.6 MiB` 稠密权重（总 `695 MiB`），100% 常驻显存。
- **Engram (`per_layer_token_embd.weight`)**：`Q5_1` (`14.31 GiB`)，`--ple-io ram` 全锁主机内存，单步延迟仅 `~1.5 ms`。

---

## 3. 五大高确定性优化突破全记录（Stage Q4-0 → Q4-5）

### 3.1 提交演进与工程细节

| 阶段 | Commit | 核心修改文件 | 关键突破与硬件指标 | 精度/回归验证 |
| :--- | :---: | :--- | :--- | :--- |
| **Q4-0** | `c3b2e0980` | `fused_gr.cu`, `prefill/kernels.cu`, `gguf_reader.cpp`, `native_dense.cpp`, `extract_qwen4_mtp.py`, `iq_pack.py` | 补齐 Qwen4-35B-A3B 5 项 GGUF 兼容、修复 `q4_lite` `LR=256` 预填充 NaN Bug、泛化 `fused_gr`、实现内嵌 `blk.40` MTP 零重打包提取器 | 官方原版 & 本地版中英代码零 NaN，100% 显存常驻 |
| **Q4-1** | `156b16a9c` | `native_mmvq.cu`, `dequant_bf16.cu`, `verify.cpp`, `mtp.cpp` | ① **原地 16×4 SoA `Q8_0` 稠密 MMVQ**（`2,176 B/tile`, `+0 B` 显存，2× `kt` 展开 + `sched_barrier` 消除 LLVM 加载串行化，`37–55 VGPR / 0 spills`）；② 融合 `pair2`/`pair2_nm`；③ **Stage 11.2 64-row SoA `Q8_0` `lm_head`**（`20–32 VGPR / 0 spills`，`UD-Q5_K_XL` 达 **`785.3 GB/s`**）；④ 解锁 `router_top8 (256, 8)` + `STRATA_LFUSE=1` | `mmvq_multi_parity` **100% PASS (`0` diff)**；Q4 `T1: 12.10 → 10.90 ms`，`T6: 21.37 → 19.37 ms` |
| **Q4-2** | `3703ff4be` | `i8_expert.cuh`, `iq_kernels.cu` | 解锁 `i8b64` V4 (`tm=6`) 与窄瓦片 `i8b32/16` (`tm=7/9`) 支持 **`Q4_K (12)` / `Q5_K (13)` / `Q6_K (14)` / `Q5_1 (7)`**；新增 `i8_min_type` 精确 `d_x * sum_a` 偏移补偿；`LDS = 31,504 B <= 32 KB`（2 blocks/CU），`kPrefetchW` 自适应防溢出（`83–128 VGPR / 0 spills / 0 scratch`） | `native_i8_parity` **全格式 100% PASS**；16K Prefill chunk **`1,668 → 2,059.1 tok/s (+23.4%)`**，Q5 达 **`2,018.6 tok/s`** |
| **Q4-3** | `7263f9572` | `native_bf16.cu`, `native_router.cu`, `iq_kernels.cu` | ① **Wave64 BF16 Router GEMV**（4B 对齐 `bf16_u32x4a4`，0 LDS，DPP 归约，**全 `NT=1..8` 0 spills**）；② **Wave64 寄存器 DPP `route_topk<256, 8>`**（`19 VGPR / 0 spills`）；③ **位精确 16-lane 双行 `Q4_K/Q5_K/Q6_K` 路由专家解码 + `NT=8`**（分离奇偶累加器与 `v1` 100% 位等，3-op 无进位 `Q6_K` 解包） | `native_grouped_parity` **全格式与 `v1` 100% 位等**；Router `1.55 → 1.05 ms`，VRAM hits `T6: 6.18 → 5.66 ms` |
| **Q4-4** | `1f04a38be` | `fused_gr.cu`, `fused_gr_bench.cpp` | **`STRATA_HC_Q8_GFX906=4` 纯 FP32 激活 × 原生 `Q8_0` 权重 Wave64 HCF 核**：复用 `gr_norm` 单次读 `R/bo/w_norm`，4B 对齐合并 `slc` 载荷 `gr906_ntload_q8_pair` + DPP 广播 scale，位精确 `fmaf(dw, u8, -128*dw)` 解包，双行 UP16 `gr_up_q8_hcf_r2` 融合 `gr_mid`（全 `T=1..8` 零 `gr_mid` 启动、`down 44–59 VGPR` / `up 32–55 VGPR` / **0 spills**） | `fused_gr_bench` **`0 differing`**，`max |dR, dinject| = 3.58e-7..9.54e-7`（较 `mode=1` 精度提升 **1,300×**，冷权重 `T=2..6` 全面反超 `mode=1`）；实测 Q4 `T4=15.28 / T6=18.78 ms`，Q5 `T4=15.70 / T6=19.22 ms` |
| **Q4-5** | 本次提交 | `deploy/mi50/strata-qwen4-35b.sh`, `docs/MI50_QWEN4_35B.md` | 内嵌 MTP (`blk.40`) 深度扫参（锁定 `--spec 3` 为双量化最优甜点，兼顾峰值速度与 100% 确定性 SHA；实测 `--batch-mtp` 在全显存 `P=4` 带宽饱和下不增益故关闭）+ 12 组全栈 HTTP 实测 + `flash_next` 零回归编译验证 + 一键生产部署脚本 | `flash_next`（Qwen3.8）174 目标零错误编译通过；HTTP 重复运行贪心 SHA 100% 一致 |

### 3.2 GPU 逐阶段 Decode 窗口延迟演进（`STRATA_VERIFY_PROFILE=1` 实测，ms/window）

| 阶段 / 量化 | `T=1` | `T=2` | `T=4` | `T=6` | 关键子阶段变化说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Q4-0 基线 (`UD-Q4_K_XL`, `hcq8_m1`) | `12.10` | `—` | `17.43` | `21.37` | 初始适配基线 |
| Q4-1 (`+SoA Q8_0 MMVQ / lm_head / LFUSE`) | `10.90` | `12.85` | `15.71` | `19.37` | `T1 -1.20 ms`, `T4 -1.72 ms`, `T6 -2.00 ms` |
| Q4-3 (`+Wave64 Router + 16-lane K-quant`) | **`10.73`** | `12.64` | `15.35` | `18.68` | Router `1.55→1.05 ms`，VRAM hits `T6 6.18→5.66 ms` |
| **Q4-4 (`UD-Q4_K_XL`, 纯 FP32 `hcq8_m4`)** | `11.20` | **`12.52`** | **`15.28`** | **`18.78`** | 纯 FP32 零激活量化损失（`9.5e-7`），`T4` 累计 **`-2.15 ms (-12.3%)`**，`T6` **`-2.59 ms (-12.1%)`** |
| **Q4-4 (`UD-Q5_K_XL`, 纯 FP32 `hcq8_m4`)** | `11.52` | **`12.91`** | **`15.70`** | **`19.22`** | 比 Q4 仅慢 `0.32–0.44 ms`（`+2.3%`），`Q8_0` 词表头仅 `0.69–0.79 ms` |

---

## 4. 端到端 HTTP Server 终极性能总表（`bench_qwen4.py` 实测）

> 全部测试经由 `serve.server` OpenAI `/v1/chat/completions` 接口（`temperature=0`），`64K` 上下文、`--ple-io ram`、100% 显存常驻。`q4_final_*` 与 `q5_final_*` 均启用 **纯 FP32 `Q8_0` HCF (`STRATA_HC_Q8_GFX906=4`)**。

### 4.1 单路 Prefill 与 Decode 对比（`P=1`, `64K FP16 KV`）

| 引擎 / 量化 / 配置 | 4K Prefill (`tok/s`) | 16K Prefill (`tok/s`) | 32K Prefill (`tok/s`) | Short Decode (`tok/s`) | Fib1024 Decode (`tok/s`) | 重复运行贪心 SHA | 窗口热身 `T=1..6` (ms) | 空闲显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 官方原版 `UD-Q4_K_XL`（无 MTP） | `1,008.5` | `1,024.8` | `986.2` | `75.15` | `78.35` | 一致 | `15/16/21/24/27/29` | `7,728 MiB` |
| 官方原版 `UD-Q4_K_XL` + MTP | `1,000.5` | `1,007.9` | `974.1` | `80.80` | `90.65` | 一致 | `15/16/21/24/27/29` | `6,974 MiB` |
| Stage Q4-0 `UD-Q4_K_XL` (`hcq8_m1`) | `1,564.6` | `1,641.2` | `1,627.7` | `92.50` | `93.70` | 一致 | `12/13/15/16/18/20` | `7,721 MiB` |
| Stage Q4-0 `UD-Q4_K_XL` + MTP (`spec=4`) | `1,575.0` | `1,632.3` | `1,621.2` | `111.65` | `131.85` | 一致 | `12/13/15/16/18/20` | `6,971 MiB` |
| **最终版 `UD-Q4_K_XL` 纯单路 (`hcq8_m4`)** | **`1,847.6`** (峰 `1,856.0`) | **`1,938.9`** (峰 `1,947.7`) | **`1,944.2`** | **`102.65`** (峰 `106.6`) | **`107.65`** (峰 `108.2`) | **100% 一致** (`4b7e1c22`) | `11/11/12/14/16/17` | `7,721 MiB` |
| **最终版 `UD-Q4_K_XL` + MTP (`spec=3`)** | *(同上)* | *(同上)* | *(同上)* | **`148.1`** (峰 **`157.2`**) | **`160.25`** (峰 **`162.4`**) | **100% 一致** (`64e9cd2a`) | `11/11/12/14/16` | `6,975 MiB` |
| 最终版 `UD-Q4_K_XL` + MTP (`spec=4`, `SPEC_COST=1`) | *(同上)* | *(同上)* | *(同上)* | **`152.7`** (峰 `156.9`) | `155.85` (峰 `159.5`) | 动态窗口 | `11/11/12/14/16/17` | `6,971 MiB` |
| **最终版 `UD-Q5_K_XL` 纯单路 (`hcq8_m4`)** | **`1,800.3`** (峰 `1,819.5`) | **`1,918.4`** (峰 `1,920.1`) | **`1,911.1`** | **`100.7`** (峰 `103.7`) | **`106.9`** (峰 `107.0`) | **100% 一致** (`0c25fac5`) | `12/12/13/14/16/17` | `4,975 MiB` |
| **最终版 `UD-Q5_K_XL` + MTP (`spec=3`, 推荐)** | *(同上)* | *(同上)* | *(同上)* | **`145.2`** (峰 **`153.3`**) | **`158.85`** (峰 **`159.4`**) | **100% 一致** (`80942618`) | `12/12/13/14/16` | **`4,127 MiB`** |

> **倍率总结（相对官方原版）**：
> - **16K / 32K Prefill**：`1,024.8 → 1,947.7 tok/s`（HTTP 端到端 **1.90×**；chunk 计算 **`2,059.1 tok/s`，2.01×**）；32K `986.2 → 1,944.2 tok/s`（**1.97×**）
> - **单路纯解码**：`78.35 → 108.2 tok/s`（**+38.1%**）
> - **单路 + MTP 实战解码**：`90.65 → 162.4 tok/s`（相对原版 MTP **1.79×**，相对原版纯单路 **2.07×**！）
> - **`UD-Q5_K_XL` 相对 `UD-Q4_K_XL` 的速度代价**：Prefill 仅 **-1.1%**，单路解码仅 **-0.7%**，+MTP 仅 **-0.9%**（`158.9` vs `160.3 tok/s`），但词表头升至 `Q8_0`、路由专家升至 `Q5_K/Q6_K`、MTP 升至全 `Q6_K`！

### 4.2 多路并发吞吐对比（`256 tok/req` 全并发）

| 配置（`64K` 上下文） | 并发数 `P` | KV 精度 | 聚合吞吐 (`tok/s`) | 单路速度区间 (`tok/s`) | 空闲显存 | 相对官方原版 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 官方原版 `UD-Q4_K_XL` | `P=4` | `fp16` | `106.93` | `29.0 – 32.2` | `~1.9 GiB` | `1.00×` |
| Stage Q4-0 `UD-Q4_K_XL` | `P=4` | `fp16` | `179.66` | `47.2 – 53.5` | `~1.9 GiB` | `1.68×` |
| **最终版 `UD-Q4_K_XL` (`q4-p4`)** | **`P=4`** | **`fp16`** | **`197.30`** | **`52.1 – 60.4`** | **`1,929 MiB`** | **`1.85×`** |
| 最终版 `UD-Q4_K_XL` + `--batch-mtp` | `P=4` | `fp16` | `171.59` | `44.9 – 62.1` | `789 MiB` | *(不推荐：全显存 `P=4` HBM2 已饱和)* |
| **最终版 `UD-Q5_K_XL` (`q5-p4`)** | **`P=4`** | **`k8t4`** | **`179.67`** | **`47.4 – 58.2`** | **`3,103 MiB`** | **`1.68×`（且为更高精度 Q5）** |
| Stage Q4-0 `UD-Q4_K_XL` | `P=8` | `k8t4` | `218.93` | `~27 – 32` | `3,473 MiB` | — |
| **最终版 `UD-Q4_K_XL` (`q4-p8`)** | **`P=8`** | **`k8t4`** | **`237.78`** | **`31.2 – 39.2`** | **`3,185 MiB`** | **单卡 8 路并发仍 >31 tok/s/路** |

---

## 5. 超长上下文（`256K / 512K / 1M`）与 RAM+SSD 两级会话缓存实测

Qwen4-35B-A3B GGUF 原生声明 `qwen4exp.context_length = 1,048,576`（1M 原生训练，`rope.freq_base = 10,000,000`，无需 YaRN 外推），且 40 层中仅 10 层为 QSA 注意力层（`n_head_kv = 2, head_dim = 256`），FP16 KV 仅 **`20 KiB/token`**。借助 Strata 原生 **流式 KV 缓存（`--kv-resident 32768`）**，仅将热点 32K FP16 KV（`640 MiB`）与全量索引池（`idx_pooled`）常驻显存，完整全量 FP16 KV 存放在锁页主机内存中按需经 PCIe 零拷贝流式拉取，**32 GiB MI50 无需牺牲 10,240/10,240 全专家驻留，即可零损 FP16 KV 开启 256K / 512K / 1M 原生上下文**。

### 5.1 新增 Q5 超长上下文预设与显存/锁页内存预算

| 预设名 | 上下文上限 | KV 精度 & 驻显存窗 | 锁页内存 (Pinned RAM) | 全专家驻留 | 空闲显存（实测 / 估算） | 短上下文基线 (384 tok) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`q5-256k`** | `262,144` (256K) | `fp16`, `--kv-resident 32768` | **`5.00 GiB`** (实测) | `10,240 / 10,240` | **`4,499 MiB`** (实测，加载后 `4,545 MiB`) | **`146.80 tok/s`** |
| **`q5-512k`** | `524,288` (512K) | `fp16`, `--kv-resident 32768` | **`10.00 GiB`** (实测) | `10,240 / 10,240` | **`4,109 MiB`** (实测，加载后 `4,155 MiB`) | **`146.94 tok/s`** |
| **`q5-1m`** | `1,048,576` (1M) | `fp16`, `--kv-resident 32768` | `20.00 GiB` (估算) | `10,240 / 10,240` | `~3,300 MiB` (估算) | 同 `q5-256k/512k` |

> **关键发现**：开启 `256K` / `512K` 流式 FP16 KV 后，剩余空闲显存（`4,499 / 4,109 MiB`）甚至与 64K 非流式档（`4,127 MiB`）持平或更宽裕，且短上下文解码速度零回退（`146.80` vs `146.94 tok/s`）。

### 5.2 `q5-256k` 实测：超长文本预填充、流式解码与大海捞针（NIAH）

> 测试构造为完全非重复的真实感运维日志（杜绝后缀投机作弊），口令针埋于 **25% 深度**（距结尾 `96K–184K` tokens，100% 已被逐出 32K 显存窗、必须由显存 `idx_pooled` 定位并经 PCIe 从锁页内存流式拉回），`temperature=0`、`enable_thinking=false`、生成 `256` tokens。

| 测试点 | 实际 `prompt_tokens` | 预填充速度 (引擎 / HTTP 端到端) | Prefill 耗时 / TTFT | 流式解码速度 | 显存块命中率 / PCIe 读量 | NIAH 召回 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **128K NIAH** | `128,085` | **`1,785.0`** / `1,780.5 tok/s` | `71.94 s` | **`107.73 tok/s`** (256 tok) | `91.58%` / `658.1 MiB` | **100% 精准命中** |
| **245K 满载 NIAH**（93.4% 256K） | `244,858` | **`1,741.2`** / `1,737.3 tok/s` | `140.94 s` | **`107.37 tok/s`** (252 tok) | `88.72%` / `809.6 MiB` | **100% 精准命中** |
| **245K 多轮追问（前缀复用）** | `245,147`（复用 `245,109`） | — | **`0.328 s`**（328 ms!） | **`129.51 tok/s`** (33 tok) | `89.42%` | **100% 精准复述口令+档案号** |

> 即使在 **245K** 深度上下文中，仅靠 `32K` 显存驻留窗就取得了 **`88.72%`** 的显存块命中率，流式解码仍稳居 **`107.4 tok/s`**，且 245K 多轮追问首字延迟直降至 **`0.328 秒`**！

### 5.3 RAM + NVMe SSD 两级会话缓存实测（独立隔离，不覆盖 Qwen3.8 缓存）

全预设默认开启两级会话缓存（均可通过环境变量覆盖）：
- **一级 RAM 缓存**：`CONV_CACHE_MIB=32768`（32 GiB 按需分配）、`CONV_CACHE_SLOTS=48`、`EXACT_REPLY_CACHE=1`
- **二级 NVMe SSD 持久化缓存**：`CONV_SPILL_MIB=204800`（200 GiB）、`CONV_SPILL_PERSIST=1`、目录按量化独立隔离至 `CONV_SPILL_DIR=/work/Strata-data/conversation-spill-qwen4/<quant>`（避免 `--conversation-spill-persist` 清理 Qwen3.8 的 `/work/Strata-data/conversation-spill/fp-*` 目录）

| 两级缓存场景（`q5-256k` 实测） | 会话长度 / 快照大小 | 写/换出耗时 | 恢复耗时 | 端到端 TTFT（对比冷读） | 精度验证 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RAM 换出（245K / 128K）** | `245,179` (`6.31 GB`) / `128,340` (`3.39 GB`) | `2.36 s` / `1.89 s` | — | 后台常驻内存 | — |
| **RAM 多会话切换恢复**（A→B→A） | `40,541 tok` (`1.16 GB`) | `599 ms` | **`143.5 ms`** | **`0.97 s`**（冷读 `23.72 s`，**提速 24.4×**） | **100% 准确** |
| **RAM→NVMe SSD 淘汰落盘 + 重启后冷盘恢复** | `40,541 tok` (`1,110 MiB`) | **`1.635 s`** (`679 MiB/s`) | **`1.013 s` 读盘** (`1,096 MiB/s`) + `450 ms` 状态恢复 | **`1.71 s`**（冷读 `21.07 s`，**重启后仍提速 12.3×**） | 启动自动 `1 conversation adopted`，**100% 准确** |

---

## 6. Strata MI50 本地优化版 vs llama.cpp 选型结论

对于 `Qwen4-35B-A3B` 在 MI50 (`gfx906`, 32 GiB) 上运行，**本地优化版 Strata 仍是无可替代的最优推理引擎**：
1. **原生架构契合度**：Qwen4-35B-A3B 包含 **4 路 Hyper-Connection + 30 层 GDN 线性注意力 + 10 层 QSA 稀疏索引注意力 + 160M 行 Engram RAM 表 + 内嵌 `blk.40` MTP**。Strata 针对 `gfx906` 编写了全链路零拷贝融合核（WY Chunked GDN、Flash QSA、纯 FP32 `Q8_0` HCF、`i8b64` V4 K-quant 预填充、`64-row SoA` `Q6_K/Q8_0` 词表头），`llama.cpp` 的通用 ROCm 后端在 `gfx906` 上既缺乏 MXINT8 `sdot4` 预填充（预填充慢 2–3×），也缺乏 `blk.40` 原生投机与 HC 融合核。
2. **零精度妥协**：全部 Stage Q4-1~Q4-4 优化均通过单元测试位精确/机器精度验证（`Q8_0` SoA `0` diff、`i8b64` 全格式 PASS、`16-lane` 专家解码与 `v1` 100% 位等、`HC_Q8_GFX906=4` 激活全程纯 FP32 `max |dR, dinject| <= 9.54e-7`），不引入任何额外量化失真。
3. **`flash_next`（Qwen3.8）零回归**：全部修改均采用编译期几何泛化与模板守卫，已验证 `-DSTRATA_GEOMETRY=flash_next` 174 目标干净编译通过，不影响原有 Qwen3.8 生产部署。

---

## 7. 一键生产部署指南

已提供生产级一键启停与构建脚本 [`deploy/mi50/strata-qwen4-35b.sh`](../deploy/mi50/strata-qwen4-35b.sh)（全档默认启用 RAM 32 GiB + NVMe SSD 200 GiB 持久化两级会话缓存与 `EXACT_REPLY_CACHE=1`）：

```bash
# 1. 推荐默认档（UD-Q5_K_XL + 内置 MTP spec=3，64K FP16 KV，~159 tok/s 解码 / ~1,918 tok/s 预填充，余 4.1 GiB 显存）
./deploy/mi50/strata-qwen4-35b.sh -d

# 2. UD-Q5_K_XL 超长上下文三档（零损 FP16 流式 KV --kv-resident 32768 + 内置 MTP，100% 全专家常驻显存）
./deploy/mi50/strata-qwen4-35b.sh --preset q5-256k -d   # 256K (5 GiB 锁页内存, 余 4.5 GiB 显存, 245K 解码 ~107 tok/s)
./deploy/mi50/strata-qwen4-35b.sh --preset q5-512k -d   # 512K (10 GiB 锁页内存, 余 4.1 GiB 显存)
./deploy/mi50/strata-qwen4-35b.sh --preset q5-1m -d     # 1M 原生满上下文 (20 GiB 锁页内存, 余 ~3.3 GiB 显存)

# 3. 自定义两级会话缓存配额示例（可选：如需关闭 SSD 持久化设 CONV_SPILL_PERSIST=0 或 CONV_SPILL_MIB=0）
CONV_CACHE_MIB=24576 CONV_SPILL_MIB=102400 ./deploy/mi50/strata-qwen4-35b.sh --preset q5-256k -d

# 4. UD-Q4_K_XL 极速单路档（~160–162 tok/s 解码 / ~1,948 tok/s 预填充，余 7.0 GiB 显存）
./deploy/mi50/strata-qwen4-35b.sh --preset q4-mtp -d

# 5. 4 路并发零损 FP16 档（UD-Q4_K_XL，~197 tok/s 聚合）或高精度 4 路档（UD-Q5_K_XL k8t4，~180 tok/s 聚合）
./deploy/mi50/strata-qwen4-35b.sh --preset q4-p4 -d
./deploy/mi50/strata-qwen4-35b.sh --preset q5-p4 -d

# 6. 8 路并发极速吞吐档（UD-Q4_K_XL k8t4，~238 tok/s 聚合）
./deploy/mi50/strata-qwen4-35b.sh --preset q4-p8 -d

# 7. 局域网监听 + 查看状态/日志/停止/重编译
API_KEY="your-secret" ./deploy/mi50/strata-qwen4-35b.sh -H 0.0.0.0 -p 8082 -d
./deploy/mi50/strata-qwen4-35b.sh status
./deploy/mi50/strata-qwen4-35b.sh logs engine
./deploy/mi50/strata-qwen4-35b.sh stop
./deploy/mi50/strata-qwen4-35b.sh build
```
