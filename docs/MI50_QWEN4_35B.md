# AMD Instinct MI50 (`gfx906`) × Qwen4-35B-A3B 实测评估与极限优化报告

> **硬件环境**：AMD Instinct MI50 32 GiB HBM2 (`gfx906`, `pp_table` 超频 `1850/1175 MHz`, 实测 D2D `876.7 GB/s`, `FCLK 1278 MHz`) + Dual Xeon E5-2680 v4 + 123.4 GiB RAM + ROCm 7.14 Docker (`strata714`)  
> **目标模型**：`unsloth/Qwen4-35B-A3B-GGUF`（`UD-Q4_K_XL` 与 `UD-Q5_K_XL`），全权重常驻 32 GiB 显存，Engram（`per_layer_token_embd.weight`）常驻主机内存（`--ple-io ram`）。

---

## 1. 架构对齐与官方原版兼容性测试结论

### 1.1 主干架构与 `q4_lite` 100% 对齐
`Qwen4-35B-A3B` GGUF 声明 `general.architecture = qwen4exp`，其主干参数与 Strata 既有的 `engine/include/strata/core/geometries/q4_lite.hpp` **逐项完全一致**：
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

施加最小零性能改动 GGUF 兼容补丁并以 `-DSTRATA_GEOMETRY=q4_lite` 编译后，官方原版可稳定运行，10,240/10,240 专家全驻显存，64K FP16 KV 下剩余 `7,728 MiB` 显存，中英文推理完全准确。

---

## 2. 本地 MI50 修改版（Stage 0–13）适配与特性评估

直接以 `-DSTRATA_GEOMETRY=q4_lite` 编译本地 `mi50` 分支（Stage 13）暴露出 2 处 Flash-Next (`N=2560, LR=320`) 硬编码点，修复后即全部编译通过且长短预填充零 NaN：
1. **`engine/src/kernels/cuda/fused_gr.cu`**：泛化 `N == 2048 || N == 2560`、`LR % 64 == 0 && LR >= 128`、`TAIL4 = SL / 4 - THREADS` 与 `TILE = SL / 2`。
2. **`engine/src/prefill/kernels.cu`**：`gr_down_silu_inj_gfx906_kernel` 补齐 `else if (col0 == LR)`，修复 `LR = 256` 时 `inj` 落在 `col0` 未被写入导致 `T >= 128` 长预填充 `non-finite logits` 的 bug。

### Stage 0–13 特性在 Qwen4-35B-A3B 上的有效性矩阵

| 状态 | 特性模块 | 实测结论与代码根因 |
| :--- | :--- | :--- |
| **开箱大幅提速** | Stage 2/6/9.5 `dense_i8` (`H128` MXINT8) | 53 TOPS `sdot4` 覆盖全部稠密预填充，16K/32K Prefill 核心提速主力 |
| **开箱大幅提速** | Stage 6/9.7 Flash QSA (`G=8`) + WY Chunked GDN (`VPK=2`) | 参数化自动生效，16K `qsa attn = 1.55 s`、`gdn recurrence = 0.35 s` |
| **开箱大幅提速** | Stage 11.2 `HEAD_SOA=1` + `GDN_RG8=1` + `n>=1` + `kv_append_fp16_steps` | 248K `Q6_K` 词表头原地 64 行 SoA（+0 B 显存），全部 `Q8_0` 稠密走 Wave64 核 |
| **开箱大幅提速** | Stage 11.7 (`--kv k8t4`) + Stage 12 (`P=4/8` 合批 + `GDN_STATE_FP16=1`) | `P=4` 提速 **+68.0%**，`P=8` 达 **`220.6 tok/s`** |
| **小改极强生效** | Stage 6/8/9.5/10.3 `fused_gr` + Stage 11.6 `gr_upmix` / `gr_down_silu_inj` | `UD-Q4_K_XL` 原生 HC 即为 `Q8_0`；**`HC_Q8=1 + HC_Q8_GFX906=1` 相对原 GGUF 无额外权重损且 100% 缓存一致**，`T=6` 延迟直降 **-31%~-34.5%** |
| **被守卫拦截<br>（重点攻坚）** | `native_mmvq.cu` (`pair2`/`small_640` 锁 `2560/640`)、`i8_expert.cuh:68` (`i8_tile8_type` 排除 `Q4_K/Q5_K/Q6_K`)、`iq_kernels.cu` (锁 `2560/640` 与 `IQ/Q2`)、`native_router` (锁 `512/10`)、`rocBLAS` 调优表 | **本次五大攻坚的核心红利来源**（见第 5 节） |
| **自然 N/A** | Stage 3/9/10 CPU AVX2 专家池、`hugetlb` 专家池、自适应换槽、`PREFILL_CPU_SHARE`、DFlash2 | 100% 显存常驻（0% CPU 未命中）；无 DFlash2 但**可用内嵌 `blk.40` MTP 替代** |

---

## 3. 显存占用与更高精度量化可行性（MI50 32 GiB）

| 量化版本 | Shard 1 (GPU 含 `blk.40`) | Shard 2 Engram (RAM) | 32 GiB 全显存评估（64K FP16 KV） |
| :--- | :---: | :---: | :--- |
| `UD-Q4_K_XL` | `23.02 GiB` | `10.73 GiB` | 宽松：余 `7.54 GiB`（+MTP 余 `6.81 GiB`，可跑 `P=4~8`） |
| `UD-Q5_K_M` | `25.16 GiB` | `14.31 GiB` | 充裕：余 `~5.4 GiB`（+MTP 余 `~4.5 GiB`） |
| **`UD-Q5_K_XL`** | **`25.93 GiB`** | **`14.31 GiB`** | **最佳高精度甜点**：余 `~4.6 GiB`（+MTP 余 `~3.7 GiB`，可跑 128K FP16） |
| `UD-Q6_K` | `27.18 GiB` | `20.27 GiB` | 可行：余 `~3.3 GiB`（+MTP 余 `~2.3 GiB`） |
| `UD-Q6_K_XL` | `28.36 GiB` | `20.27 GiB` | 极限全显存：无 MTP 余 `~2.1 GiB`，开 MTP 宜配 `--kv k8t4` 或 32K |
| `UD-Q8_K_XL` | `37.75 GiB` | `20.27 GiB` | 超出 32 GiB（约超 8 GiB），仅能 75% GPU + 25% CPU 混合缓存 |

---

## 4. 基线性能对比总表（`UD-Q4_K_XL` 初始适配阶段）

| 配置（MI50 32 GiB，ROCm 7.14，`--ple-io ram`） | 4K Prefill | 16K Prefill | 32K Prefill | Short Decode | Fib1024 Decode | 窗口 `T=1..6` (ms) | 空闲显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 官方原版 `q4_lite`（无 MTP） | `1,008.5` | `1,024.8` | `986.2` | `75.15` | `78.35` | `15/16/21/24/27/29` | `7,728 MiB` |
| MI50 `q4_lite` (`bf16hc`, `HC_Q8=0`) | `1,596.4` | `1,642.1` | `1,623.4` | `84.80` | `88.65` | `13/13/16/17/19/21` | `7,745 MiB` |
| MI50 `q4_lite` (`hcq8_m1`, 缓存一致推荐) | `1,564.6` | `1,641.2` | `1,627.7` | `92.50` | `93.70` | `12/13/15/16/18/20` | `7,721 MiB` |
| MI50 `q4_lite` (`hcq8_m2`, `sdot4` HC) | `1,598.9` | `1,642.5` | `1,635.7` | `95.50` | `97.35` | `12/12/15/16/18/19` | `7,721 MiB` |
| 官方原版 `q4_lite` + 内置 MTP (`blk.40`) | `1,000.5` | `1,007.9` | `974.1` | `80.80` | `90.65` | `15/16/21/24/27/29` | `6,974 MiB` |
| **MI50 `q4_lite` (`hcq8_m1`) + 内置 MTP** | **`1,575.0`** | **`1,632.3`** | **`1,621.2`** | **`111.65` (峰 `118.0`)** | **`131.85` (答案 `141.4`)** | `12/13/15/16/18/20` | `6,971 MiB` |

**多并发吞吐（`256 tok/req`）**：
- 官方原版 `P=4` (`fp16` 64K)：`106.93 tok/s`（单路 `29.0–32.2`）
- MI50 优化版 `P=4` (`fp16` 64K, `GDN_FP16=1`)：**`179.66 tok/s` (+68.0%，单路 `47.2–53.5`)**
- MI50 优化版 `P=8` (`k8t4` 64K / `fp16` 32K)：**`218.93` / `220.64 tok/s`**（空闲显存 `3,473` / `2,591 MiB`）

---

## 5. 五大高确定性优化突破路线与实时战报

> `UD-Q4_K_XL` 单 token 活跃权重仅 **`2,962 MiB`（`3.11 GB`）**，其中 **`Q8_0` 稠密占 `1,428 MiB`（48.2%）**、路由专家占 `638 MiB`（21.5%）、`Q6_K` 词表头占 `398 MiB`（13.4%）、`Q8_0` HC 占 `347 MiB`（11.7%）。以 MI50 `876.7 GB/s` HBM2 计，权重带宽理论极限仅 **`3.54 ms`**（含状态/KV 约 `4.2–4.6 ms`），而当前 `T=1` 为 `11.5–12.0 ms`，仍有极大榨干空间。

### 优化演进记录（持续更新）
- [x] **Stage Q4-0**：Qwen4-35B-A3B GGUF 兼容层 + `q4_lite` `fused_gr` / `gr_down_silu_inj` 泛化 + 内置 MTP 提取器合入本地 `mi50` 分支
- [ ] **Stage Q4-0b**：`UD-Q5_K_XL` 全显存基线实测 + Decode/Prefill 逐算子微基准剖析
- [ ] **Stage Q4-1 (P0)**：`Q8_0` 稠密层 `q4_lite` 专属 64-row SoA + `pair2` / `small_512` 融合 MMVQ 核
- [ ] **Stage Q4-2 (P0)**：`Q4_K` / `Q5_K` / `Q6_K` 路由专家解锁 `i8b64` V4 (`tm=6`) + 窄瓦片 `i8b16/32` 预填充核
- [ ] **Stage Q4-3 (P1)**：`2048×512` `Q4_K/Q5_K/Q6_K` 路由专家 `gfx906` 解码专核 + `router_top8 (256/8)`
- [ ] **Stage Q4-4 (P2)**：纯 FP32 激活 × 原生 `Q8_0` HC 核 (`HC_Q8_GFX906=3`) + `q4_lite` `rocBLAS` 调优表
- [ ] **Stage Q4-5 (P1)**：内置 MTP 深度调优（`--mtp-q4 proj`、`--spec 4..6`、`--batch-mtp`）+ 生产一键脚本与终极验收
