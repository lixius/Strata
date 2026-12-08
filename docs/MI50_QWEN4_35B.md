# AMD Instinct MI50 (`gfx906`) × Qwen4-35B-A3B 实测评估与五大极限优化报告

> **硬件环境**：AMD Instinct MI50 32 GiB HBM2 (`gfx906`, `pp_table` 超频 `1850/1175 MHz`, 实测 D2D `876.7 GB/s`, `FCLK 1278 MHz`) + Intel Xeon E5-2673 v4 @ 2.30GHz（单路 20 核 40 线程）+ 123 GiB RAM + ROCm 7.14 Docker (`strata714`)  
> **目标模型**：`unsloth/Qwen4-35B-A3B-GGUF`（**`UD-Q4_K_XL`** 与 **`UD-Q5_K_XL`**），**10,240 / 10,240 全权重常驻 32 GiB HBM2 显存（0% CPU 专家未命中）**，Engram（`per_layer_token_embd.weight`）常驻主机内存（`--ple-io ram`）。  
> **核心战绩（端到端 OpenAI HTTP Server 与 CLI 实测）**：
> - **`UD-Q5_K_XL` + `RadixArk/Qwen4-35B-A3B-Dflash2`（推荐高精度极速甜点，`Q8_0` 词表头 + `Q5_K/Q6_K` 路由专家 + `242 MiB` DFlash2 `q4_0-selq4`，Stage Q4-8 `v2` 最新实测）**：
>   - 30K 预填充 **`1,975.4 tok/s`**（16K/32K `1,920.1 / 1,911.1 tok/s`，chunk `2,018.6 tok/s`）
>   - **Stage Q4-8 `v2`（`faa648c30` + `80efe5201`）配对提速**：贪心 4 场景汇总 **`218.12 → 240.85 tok/s (+10.42%)`**（代码 `258.1` / JSON `269.1` / 数学 `262.3` / 30K 贪心 `194.9 tok/s`），全 7 场景单轮耗时 **`21.00 → 18.88 ms/round (-10.08%)`**；官方推荐 **`temp=1.0, top_p=0.95`** 32 题大样本配对（8,192 tok/臂）从 **`146.80 → 154.67 tok/s (+5.36%)`**（其中 18K 长对话复用 **`146.00 → 161.13 tok/s (+10.36%)`**，24 题短对话与全量 Head 达成 **`24/24` 零偏差接受一致**）。
>   - 端到端 HTTP 解码（`q5-512k`, `--spec 8 --draft-conf 0.30`, `STRATA_DF2_HEAD=native`, `STRATA_DF2_PROB=1`，Stage Q4-7 7 项全场景均速 **`227.6 tok/s`**，`q5-mtp` 64K 均速 **`228.7 tok/s`**）：
>     - **思考推理**：**`296.9 tok/s`**（`q5-mtp` **`299.9 tok/s`**，90.8% 接受率，AL `6.82`）
>     - **纯 JSON / API 结构化**：**`272.4 tok/s`**（`q5-mtp` **`274.8 tok/s`**，82.5% 接受率，AL `6.24`）
>     - **纯 Python 代码（LRU + pytest）**：**`243.9 tok/s`**（`q5-mtp` **`246.9 tok/s`**，76.3% 接受率，AL `5.28`）
>     - **纯 C++20 代码 / GSM8K 数学**：**`221.9` / `216.2 tok/s`**（AL `4.49 / 4.74`）
>     - **Fib512 / 中文开放散文**：**`180.7` / `161.3 tok/s`**（CLI `temp=0.7` Fib 达 **`193.6 tok/s`**，24K 深度解码 **`170.9 tok/s`**，二轮前缀复用 TTFT **`0.154 s`** / **`184.3 tok/s`**）
>   - 显存更宽裕：DFlash2 总显存仅 **`242 MiB`**（较 `695 MiB` 内置 MTP 净省 **`453 MiB`**），`512K FP16` 流式档加载全权重 + `T=1..8` 全部 Graph 后仍余 **`4,527 MiB` 空闲显存**！
> - **`UD-Q4_K_XL`**：16K/32K 预填充 **`1,947.7` / `1,944.2 tok/s`**（chunk 峰值 **`2,059.1 tok/s`，2.01× 官方原版**），单路纯解码 **`108.2 tok/s`**，+ 内置 MTP (`--spec 3`) **`160.3` 均值 / `162.4 tok/s` 峰值**，+ DFlash2 CLI Fib512 达 **`175.5 tok/s`**，4 路并发 **`197.3 tok/s`**（单路 `52–60 tok/s`），8 路并发 **`237.8 tok/s`**（单路 `31–39 tok/s`）。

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
| **Q4-5** | `16779cc37` | `deploy/mi50/strata-qwen4-35b.sh`, `docs/MI50_QWEN4_35B.md` | 内嵌 MTP (`blk.40`) 深度扫参 + 12 组全栈 HTTP 实测 + `q5-256k/512k/1m` 流式上下文与 RAM+SSD 两级会话缓存 + 一键生产部署脚本 | `flash_next` 零回归；245K NIAH 100% 召回；RAM/SSD 缓存重启冷盘恢复 100% 准确 |
| **Q4-6 (P1)** | `c60adacb2` | `native_router.cu`, `verify_kernels.{hpp,cu}`, `verify.cpp`, `qsa_pattn.cu`, `i8_expert.cuh`, `iq_kernels.cu`, `native_bf16.cu`, `layer.cpp`, `mtp.cpp`, `serve/{server,frontend}.py` | ① **Wave64 融合 `route_and_plan_256x8`（全显存零 doorbell 路径）**：1 个 Wave64 核内完成 softmax+Top-8 路由与专家分组计划（`T=1` 13 VGPR / `T=2..8` 16 VGPR / **0 spills / 0 scratch**），每层砍 1 次启动 + 全局往返；② `route_topk_w64_gfx906<256,8>` 纯寄存器升级（13 VGPR / 0 spills）；③ `qsa_pattn` Warp 蝶形规约 + `i8_expert` `STRATA_Q8_INPLACE_MIN_OUT` 可选优化；④ 吸收上游 `#7774` Qwen4 紧凑聊天模板与 `q4_lite` 精度/路由稳健性加固 | 7 组配置 `T=1`/MTP3/MTP4 全部 **256/256 位精确 PASS**；`lru_code` 纯 `T=1` `84.05→84.36`，MTP3 `141.57→142.64 tok/s` |
| **Q4-7 (P0)** | `9063f0896` 等 | `tap_plan.hpp`, `dflash2_attention_mode.hpp`, `dflash2_mask.hpp`, `dflash2.{hpp,cpp,cu}`, `verify.{hpp,cpp}`, `prefill.{hpp,cpp}`, `generate.cpp`, `dflash2_pack.py`, `drafting.py`, `server.py`, `strata-qwen4-35b.sh` | **全链路移植 `RadixArk/Qwen4-35B-A3B-Dflash2`（`q4_lite` 块扩散投机解码）**：① 泛化 DFlash2 几何至 `N=2048, NH=16, NKV=2, I=6144, conv_group=16`（含 `gfx906` FP16 `v_dot2_f32_f16` GQA 注意力与多槽批核，全部 **0 spills**）；② 实现 `--draft-tap block-input`（同时补全上游 `#7774` 遗漏的 `Prefill::run_impl` 与 `Prefill::lm_run` 预填充 `block-input` tap）；③ 支持 `causal` 块内掩码（`q4_lite` 默认开启，匹配 checkpoint `is_causal: true`）；④ 支持 `STRATA_DF2_HEAD=native`（0 额外显存复用目标 `Q8_0` 词表头）+ `STRATA_DF2_PROB=1`（非贪心无损概率拒收采样）+ 无损 EWMA 自动熔断与 ring 持久化 + `q4_0-selq4` 超轻打包（`213 MiB` 权重 / `242 MiB` 总显存，较 MTP 省 `453 MiB`） | `--spec 2..8 (conf=0)` 全部 **256/256 位精确 PASS**；`gfx906` FP16 注意力与 FP32 参考逐轮完全一致；`flash_next` 174 目标零错误编译 + 2 个 C++ 单测 PASS |
| **Q4-7.5 (上游吸收 + MTP-1207)** | `c4f47d6ca` ~ `ef271994f` | `strata-qwen4-35b.sh`, `generate.cpp`, `mtp.cpp`, `ple_ram`, `shadow_sam` 等 | ① 启动后释放 `26.89 GiB` 模型页缓存；② 移植上游 6 项稳定性/正确性修复（`#7648/#7699`, `#8275`, `#8183`, `#7929`, `#8318`, `#7930`）；③ 移植 PLE 小批 RAM 快速路径、ShadowSam JSON/diff 后缀投机与 MTP K/V 成对融合；④ 实测官方新 MTP-1207 头并新增单路 `DRAFTING=dual`（`--draft auto`）推理中自动切换 DFlash2/MTP | MTP-1207 相对旧 MTP-1204 7 场景均速 **`148.08 → 175.93 tok/s (+18.8%)`**；但 DFlash2 `spec=8` 仍以 **`195.06 tok/s (+10.9%)`** 领先且省 `453 MiB` 显存 |
| **Q4-8 (`gfx906` Wave64 深度榨干)** | `faa648c30` + `80efe5201` | `native_mmvq.{hpp,cu}`, `dequant_bf16.cu`, `iq_kernels.{hpp,cu}`, `verify.cpp`, `native_head.cpp`, `dflash2.cpp` | ① **OPT-1 (`STRATA_Q8_SOA64`)**：宽稠密 `Q8_0`（`n_out >= 4096`）原地 64 行 SoA + SMEM 标量广播（`24–34 VGPR / 0B spill`）+ prefill 配套反量化；② **OPT-2A/2B (`STRATA_MOE_SH9`)**：重写 `S27<12/13>` 与顺序 `pass16k` 实现全部 `Q4_K/Q5_K/Q6_K` 分组 MoE **0-spill**（`down 57–64 VGPR`, 4 blocks/CU）并把 `Q8_0` 共享专家折叠进 `blockIdx.y==0`（每步省 **120 次启动**, `+0 B` 显存）；③ **OPT-3 (`STRATA_HEAD_SPLIT4` v2)**：原位 Per-Tile Split-Nibble 64 行 SoA `Q8_0` 词表头（72 KB Plane A + 64 KB Plane B），全量 verify 0-ULP 零退化，DFlash2 两阶段 Top-16（`32 tiles + 0.04*rho`，全核 **0B spill**） | `mmvq_multi_parity` & `native_grouped_parity` **0 失败**；贪心 4 场景 **`218.12 → 240.85 tok/s (+10.42%)`**；全 7 场景 `ms/round` **`-10.08%`**；`temp=1.0` 32 题 **`146.80 → 154.67 tok/s (+5.36%)`**（18K 长对话 **`+10.36%`**，24/24 与 `SPLIT4=0` 零偏差）；`P=2` 并发 0 错误 |

### 3.2 GPU 逐阶段 Decode 窗口延迟演进（`STRATA_VERIFY_PROFILE=1` 实测，ms/window）

| 阶段 / 量化 | `T=1` | `T=2` | `T=4` | `T=6` | 关键子阶段变化说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Q4-0 基线 (`UD-Q4_K_XL`, `hcq8_m1`) | `12.10` | `—` | `17.43` | `21.37` | 初始适配基线 |
| Q4-1 (`+SoA Q8_0 MMVQ / lm_head / LFUSE`) | `10.90` | `12.85` | `15.71` | `19.37` | `T1 -1.20 ms`, `T4 -1.72 ms`, `T6 -2.00 ms` |
| Q4-3 (`+Wave64 Router + 16-lane K-quant`) | **`10.73`** | `12.64` | `15.35` | `18.68` | Router `1.55→1.05 ms`，VRAM hits `T6 6.18→5.66 ms` |
| **Q4-4 (`UD-Q4_K_XL`, 纯 FP32 `hcq8_m4`)** | `11.20` | **`12.52`** | **`15.28`** | **`18.78`** | 纯 FP32 零激活量化损失（`9.5e-7`），`T4` 累计 **`-2.15 ms (-12.3%)`**，`T6` **`-2.59 ms (-12.1%)`** |
| **Q4-4 (`UD-Q5_K_XL`, 纯 FP32 `hcq8_m4`)** | `11.52` | **`12.91`** | **`15.70`** | **`19.22`** | 比 Q4 仅慢 `0.32–0.44 ms`（`+2.3%`），`Q8_0` 词表头仅 `0.69–0.79 ms` |

### 3.3 Stage Q4-7 (P0) `RadixArk/Qwen4-35B-A3B-Dflash2` 实测对比

> 权重打包：`terminal/tools/dflash2_pack.py --q4_0 --q4_0-selector` 将 `RadixArk/Qwen4-35B-A3B-Dflash2`（5 层 GQA，`taps=[19,23,27,31,35]`，`is_causal=true`）压至 **`213 MiB`**（总显存 **`242 MiB`**，配合 `STRATA_DF2_HEAD=native` 复用目标词表头，较内置 `blk.40` MTP 的 `695 MiB` 净省 **`453 MiB` 显存**；单轮 drafting 仅 **`2.19–2.29 ms`**）。

#### CLI 多负载扫优（MI50 `UD-Q5_K_XL` vs `UD-Q4_K_XL`，100% 实测）

| 量化 / 配置 | `lru_code` (256 tok) | `fib` (512 tok) | 中文科普 (256 tok) | 贪心三项均值 | `fib` `temp=0.7` (`PROB=1`) | 投机模型显存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `UD-Q5_K_XL` 纯 `T=1`（无投机） | `84.36` | — | — | `~84.5` | — | `0 MiB` |
| `UD-Q5_K_XL` 内置 MTP (`--spec 3`) | `142.72` | `150.74` | `143.98` | **`145.81 tok/s`** | `141.30 tok/s` | `695 MiB` |
| `UD-Q5_K_XL` DFlash2 (`spec=4, conf=0`, 256/256 位等) | `160.20` | `166.87` | `157.66` | `161.58 tok/s` (`+10.8%`) | — | **`242 MiB`** |
| `UD-Q5_K_XL` DFlash2 (`spec=6, conf=0.30`) | **`163.86`** | `177.72` | **`165.84`** | **`169.14 tok/s (+16.0%)`** | `187.27 tok/s (+32.5%)` | **`242 MiB`** |
| **`UD-Q5_K_XL` DFlash2 (`spec=8, conf=0.30`, 默认)** | `163.37` | **`179.22`** | `163.78` | **`168.79 tok/s (+15.8%)`** | **`193.60 tok/s (+37.0%)`** | **`242 MiB`** |
| `UD-Q4_K_XL` 内置 MTP (`--spec 3`) | — | `147.67` | `95.93` | — | — | `695 MiB` |
| `UD-Q4_K_XL` DFlash2 (`spec=4, conf=0` / `spec=8, conf=0.30`) | — | **`175.47`** / `168.47` | `142.45` / `141.47` | — | `168.67 tok/s` | **`242 MiB`** |

> **关键发现**：
> 1. **`UD-Q5_K_XL` 在 DFlash2 下全面反超 `UD-Q4_K_XL`（`+11–24 tok/s`）**：由于 DFlash2 在全精度目标模型上训练，`UD-Q5_K_XL`（`Q8_0` 词表头 + `Q5_K/Q6_K` 专家）的隐状态与输出分布更贴近 BF16 目标，带来了更高的草稿接受率，实现了**更高精度 + 更快速度**双赢！
> 2. **`STRATA_DF2_PROB=1` 非贪心采样爆发**：在推荐对话采样（`temperature=0.7, top_p=0.95`）下，无损概率拒收采样将 Fib512 从 `171.1`（`PROB=0`）推至 **`193.60 tok/s`**（较内置 MTP3 的 `141.30 tok/s` **提升 +37.0%**）。
> 3. **严格位一致与精度**：固定窗口 `--spec 2..8 (conf=0)` 全部 7 档与 `T=1` 参考实现 **256/256 位精确 PASS**；`gfx906` FP16 `v_dot2_f32_f16` 注意力核与 FP32 参考核逐轮接受分布（`0:20 1:13 2:13 3:13 4:6 5:3 6:3 7:7`）完全一致，且单轮提速 `0.12 ms`。

#### 升级版生产 HTTP Server 全场景实测（`DFlash2 q4_0-selq4`, `spec=8, conf=0.30, PROB=1`）

| 测试场景（`UD-Q5_K_XL`, `0.0.0.0:8082`） | 生成 Tokens | `q5-512k` (`512K` 流式, `native`) | `q5-mtp` (`64K` 全显存, `native`) | `q5-512k` (`soa_144k` 裁剪对照) | 实测接受率 & `AL` (`q5-512k native`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 空闲显存（全权重 + `T=1..8` Graph） | — | **`4,527 MiB`** | **`4,573 MiB`** | `4,225 MiB` (`-302 MiB`) | 较旧 `q5-512k` MTP (`4,109`) **`+418 MiB`** |
| **思考模式算术推理** (`enable_thinking=true`) | `150` | **`296.90 tok/s`** | **`299.90 tok/s`** | `287.50 tok/s` | `128/141` (**90.8%**), AL **`6.82`** |
| **纯 JSON / API 结构化输出** | `512` | **`272.40 tok/s`** | **`274.80 tok/s`** | `274.40 tok/s` | `430/521` (**82.5%**), AL **`6.24`** |
| **纯 Python 代码（LRU Cache + pytest）** | `512` | **`243.90 tok/s`** | **`246.90 tok/s`** | `232.40 tok/s` | `415/544` (**76.3%**), AL **`5.28`**（超官方 HumanEval `4.93`） |
| **纯 C++20 无锁环形队列代码** | `512` | **`221.90 tok/s`** | `216.40 tok/s` | `216.80 tok/s` | `398/542` (**73.4%**), AL **`4.49`** |
| **GSM8K 数学推理 + Python 验证** | `512` | **`216.20 tok/s`** | **`218.20 tok/s`** | `215.80 tok/s` | `404/599` (**67.4%**), AL **`4.74`** |
| 思考模式复杂应用题 (`enable_thinking=true`) | `512` | **`194.40 tok/s`** | — | `191.60 tok/s` | `374/558` (**67.0%**), AL `3.71` |
| Fib512 算法分析 + 代码（greedy / `temp=0.7`） | `512` | **`180.70`** / `164.30` | **`182.20 tok/s`** | `163.70 tok/s` | `361/584` (`61.8%`), AL `3.39`（旧 MTP `158.9`） |
| 中文开放短答（MT-Bench 散文对照） | `256` | **`161.30 tok/s`** | **`162.60 tok/s`** | `158.80 tok/s` | `161/259` (`62.2%`), AL `2.69`（对齐官方 MT-Bench `3.01`） |
| **7 项常规场景综合均速** | — | **`227.61 tok/s`** | **`228.71 tok/s`** | `221.34 tok/s` | **`native` 7/8 胜出（`+6.3 tok/s` 且省 `302 MiB`）** |
| **24K 审计日志 Prefill + NIAH 解码** | `24,321 / 64` | **`1,931.6`** / **`170.90 tok/s`** | — | — | `47/75` + suffix `22/26`，精准召回针 |
| **24K 二轮追问（前缀复用 + DFlash2 环命中）** | `24,403`（复用 `24,384`） | TTFT **`0.154 s`** / **`184.30 tok/s`** | — | — | 精确复述 `Q4-DF2-7797` |

> **两项重要工程实测结论**：
> 1. **为何 `STRATA_DF2_HEAD=native`（全量 248K SoA）完胜裁剪词表 `soa_144k`**：已为 `gfx906` 实现 `native_head_soa_gather_to_soa` 64-row SoA→SoA 裁剪词表头直采核（`144K` 实测单轮 `native_mmvq` 降 `0.24 ms`，`df2` 从 `2.33→2.08 ms`），但 Qwen4 248K 词表在 `140K–248K` 扩展区间内新增了 **`35,568` 个高频英文/代码词元**，导致 `144K` 裁剪头在代码与长分析任务上多出拒绝轮次（7 项均速 `221.3` vs `native` **`227.6 tok/s`**，且多占 `302 MiB` 显存）。因此生产默认坚持 `DF2_HEAD=native`（0 额外显存、全量 248K 零漏词），`DF2_HEAD=pruned` 作为可选开关保留。
> 2. **`q5-512k` 流式 KV 几乎零损耗**：对比 `q5-mtp`（64K 非流式）与 `q5-512k`（512K 流式 `--kv-resident 32768`），短上下文 7 项综合均速仅差 **`0.5%`**（`228.7` vs `227.6 tok/s`），空闲显存仅差 `46 MiB`（`4,573` vs `4,527 MiB`），日常可直接常驻 `q5-512k`。

### 3.4 Stage Q4-7.5（MTP-1207 评测）与 Stage Q4-8（`gfx906` 三大内核优化）实测全记录

> 原始基准脚本、JSON 与精简引擎日志已完整归档至 [`docs/bench-results/2026-12-08-mi50-stage-q4-8/`](bench-results/2026-12-08-mi50-stage-q4-8/README.md)。

#### 3.4.1 官方 MTP-1207 新头 vs DFlash2 实测对比（`UD-Q5_K_XL`, `P=1`, 7 场景）

| 配置（预 Stage Q4-8 基线） | `code_py` | `json_edit` | `think_math` | `zh_prose (t=0.7)` | `agent_22k T1 (t=0.6)` | `agent_22k T2 复用` | `agent_22k T3 贪心` | **7 场景汇总** | **贪心 4 场景汇总** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 旧 MTP-1204 (`Q6_K, spec=3`) | `163.4` | `210.2` | `164.7` | `137.2` | `123.5` | `119.7` | `154.9` | **`148.08 tok/s`** | `169.53 tok/s` |
| **新 MTP-1207 (`Q6_K, spec=4, cost=1, prob=1`)** | `196.2` | `223.3` | `195.8` | `153.6` | `154.0` | `153.3` | `175.8` | **`175.93 tok/s (+18.8%)`** | `195.35 tok/s` |
| 新 MTP-1207 (`Q4_K, spec=4, min_p=0.35`) | `196.8` | `222.6` | `189.0` | `146.0` | `153.2` | `131.5` | `176.1` | `169.02 tok/s` | `193.66 tok/s` |
| **DFlash2 (`q4_0-selq4, spec=8, conf=0.30`)** | **`237.1`** | **`228.5`** | **`243.4`** | **`181.2`** | **`181.8`** | `149.3` | **`182.3`** | **`195.06 tok/s (+10.9%)`** | **`219.56 tok/s`** |

- **结论**：官方 MTP-1207 相对旧 MTP-1204 提升巨大（`+18.8%`），但在 MI50 `UD-Q5_K_XL` 上 **DFlash2 依然全面领先（`+10.9%` 且净省 `453 MiB` 显存，并支持 `P≥2` 批量投机）**；因此默认生产维持 `DFlash2`，同时在 `strata-qwen4-35b.sh` 中将 MTP 默认参数升级为 `spec=4, cost=1, prob=1` 并支持单路 `DRAFTING=dual`（`--draft auto`）运行中自动切换。

#### 3.4.2 Stage Q4-8 三大内核微基准与 ELF 寄存器审计（全部 `0B spill`）

| 优化模块 / 核函数 | VGPR | SGPR | Spill | LDS | MI50 微基准实测提升 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **OPT-1**：`gfx906_q80_soa64_kernel<1..8>` (`n_out >= 4096`) | `24–34` | `24–48` | **`0 B`** | `0 B` | `T=8`: `GDN qkv 12288×2048` **`1.982 → 1.729 ms (-12.8%)`**，`QSA q 8192×2048` **`0.731 → 0.642 ms (-12.2%)`**；窄矩阵 0 退化 |
| **OPT-2A/2B**：`native_gu_fused_kernel<12/13/14, 4/8, 0/1>` | `62–81` | `54–78` | **`0 B`** | `9–18 KB` | 消除 `172B` spill；16K verify `shared+quant + VRAM hits` 全窗口大降：`T1 -12.6%` / `T2 -18.6%` / `T4 -16.2%` / `T6 -16.3%` / **`T8 8.895 → 7.327 ms (-17.6%)`** |
| **OPT-2A/2B**：`native_down_lds_kernel<13/14, 4/8, 1>` (`SH9`) | **`57–64`** | `52–68` | **`0 B`** | `2–4.5 KB` | 全部 40 层达到 **4 blocks/CU (16 waves/CU)**；每步消除 **120 次**共享专家启动，复用 `sh_gate_` 实现 `+0 B` 显存 |
| **OPT-3 (`v2`)**：`gfx906_split4_{prep,stage1,filter,stage2,merge}` (`32 tiles, 0.04*rho`) | `14–44` | `15–100` | **`0 B`** | `0–3.2 KB` | 全量 verify `T=8` head **`0.824 → 0.807 ms`**（0-ULP 精确、零退化）；DFlash2 `native_mmvq + df2_topk` **`0.801 → 0.482 ms/round (-39.8%)`** |

#### 3.4.3 端到端配对 HTTP A/B（7 场景贪心/长上下文 + 32 题官方推荐 `temp=1.0` 大样本）

1. **7 场景配对 A/B（`q5-p2-512k`, `P=1`, `spec=8`, `strata.pre20261208.bak` vs Stage Q4-8 `faa648c30`）**：

| 场景 | Pre (`tok/s`) | Q4-8 (`tok/s`) | `tok/s` 变化 | Pre `ms/round` | Q4-8 `ms/round` | `ms/round` 变化 | Prefill (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `code_py_greedy` | `237.40` | **`258.10`** | **`+8.72%`** | `21.57` | **`20.04`** | **`-7.09%`** | `340.7 → 356.0` |
| `json_edit_greedy` | `223.10` | **`269.10`** | **`+20.62%`** | `24.18` | **`21.68`** | **`-10.31%`** | `647.3 → 645.1` |
| `think_math_greedy` | `243.70` | **`262.30`** | **`+7.63%`** | `21.22` | **`19.92`** | **`-6.14%`** | `333.7 → 348.1` |
| `zh_prose_t07` *(非固定种子)* | `137.30` | **`167.60`** | `+22.07%` | `17.92` | **`16.47`** | **`-8.13%`** | `333.7 → 348.1` |
| `agent_22k_t1_temp06` *(30K, 非固定)* | `201.30` | `166.30` | `-17.39%` | `22.92` | **`18.43`** | **`-19.58%`** | `1,974.2 → 1,975.4` |
| `agent_22k_t2_reuse` *(30K, 非固定)* | `165.40` | `156.50` | `-5.38%` | `19.85` | **`17.78`** | **`-10.40%`** | `301.9 → 316.7` |
| `agent_22k_t3_greedy` *(30K 贪心)* | `181.10` | **`194.90`** | **`+7.62%`** | `21.26` | **`19.90`** | **`-6.37%`** | `1,918.3 → 1,921.9` |
| **贪心 4 场景汇总 / 全 7 场景 `ms/round`** | **`218.12`** | **`240.85`** | **`+10.42%`** | **`21.00`** | **`18.88`** | **`-10.08%`** | **零回退（微升）** |

2. **官方推荐 `temp=1.0, top_p=0.95` 大样本固定种子配对验证（32 题 = 8,192 tok/臂，Split4 `v2` `80efe5201`）**：

| 测试集（固定种子配对） | 旧版基线 (`pre`) | Stage Q4-8 (`SPLIT4=0`) | Stage Q4-8 `v2` (`32 tiles, 0.04*rho`) | 吞吐变化 (vs `pre`) | 单轮耗时 `ms/round` | 草稿接受率 / 一致性 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **短对话 24 题**（12 主题×2 种子, 6,144 tok） | `147.07` | `150.54 (+2.36%)` | **`152.63 tok/s`** | **`+3.78%`** *(快于 `s4=0` `+1.39%`)* | `16.49 → 15.39 ms (-6.66%)` | **`24/24` 与 `SPLIT4=0` 逐题完全一致**（`3529/6318 == 3529/6318`） |
| **18K 长对话复用 8 题**（4 追问×2 种子, 2,048 tok） | `146.00` | — | **`161.13 tok/s`** | **`+10.36%`** | `18.46 → 17.90 ms (-3.01%)` | `62.07% → 62.70%`（`t/rnd 2.695 → 2.885`） |
| **全部 32 题合计**（8,192 tok/臂） | **`146.80`** | — | **`154.67 tok/s`** | **`+5.36%`** | — | 无系统性接受率损失 |

- **`P=2` 并发复验**：`q5-p2-512k` 双路同时发起代码+数学请求，批量 DFlash2（含 `sum_nd > 8` 递归 `native_head_split4_topk16`）与 `SH9` + `soa64` 全程 0 错误，稳态批量吞吐 **`251.1 rows/s`**（`23.54 ms/window`）。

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

### 4.2 多路并发吞吐与“批量模式下单对话 (`c=1`) 速度”实测（`256 tok/路` 全并发）

> Stage Q4-6 融合路由 + Stage Q4-7 多槽批量 DFlash2（`STRATA_BATCH_DF2`：`draft_slots_batch` + `attn_part_slots_gfx906_kernel`）全面刷新多路并发成绩；与此前 `--batch-mtp` 在 `P=4` 上负优化（`197→171 tok/s`）不同，批量 DFlash2 在 `P=2` 与 `P=4` 均取得 **87.0%–90.1%** 接受率与大幅正收益。

| 配置（`64K` 上下文，100% 全专家常驻） | 并发 `P` | KV 精度 | 投机模式 | 散文聚合 (`tok/s`) | 代码/JSON 聚合 (`tok/s`) | 单路并发速度 (`tok/s`) | 空闲显存 | 对比旧版 / 无投机 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 官方原版 `UD-Q4_K_XL` | `P=4` | `fp16` | off | `106.93` | — | `29.0 – 32.2` | `~1.9 GiB` | `1.00×` |
| `UD-Q5_K_XL` `P=2` 无投机 | `P=2` | `fp16` | off | `142.00` | `143.94` | `72.9 – 78.3` | `2,079 MiB` | 基线 |
| **`UD-Q5_K_XL` `q5-p2` + 批量 DFlash2 (`spec=8 / spec=6`)** | **`P=2`** | **`fp16`** | **DFlash2** | `179.08` / **`194.30`** | `181.43` / **`190.77`** | **`98 – 129`** | **`1,601 MiB`** | **较无投机 `+36.8%`，双路破百；`spec=8` 单对话零损！** |
| **`UD-Q5_K_XL` `q5-p2-512k`（`2×512K=1M` 流式 FP16 + DFlash2）** | **`P=2`** | **`fp16` (`res=32K`)** | **DFlash2** | **`168.03`** | **`167.47`** | **`92.5 – 136.8`** | **`1,475 MiB`** | **`20 GiB` 锁页内存 + 10,240 全专家驻留；单对话均速 `226.8`（仅差 `-1.8%`），24K 预填充 `1,886.6 tok/s`** |
| `UD-Q5_K_XL` `q5-p4` 无投机（Stage Q4-6） | `P=4` | `k8t4` | off | `203.62` | `203.73` | `52.3 – 59.9` | `3,103 MiB` | 旧 Q4-5 `179.7`（**`+13.3%`**） |
| **`UD-Q5_K_XL` `q5-p4` + 批量 DFlash2 (`spec=8 / spec=4`)** | **`P=4`** | **`k8t4`** | **DFlash2** | `217.35` / **`222.76`** | `224.77` / **`230.37`** | **`59 – 74`** | **`2,525 MiB`** | **较旧 `q5-p4` `+28.2%`，接受率 90.1%** |
| `UD-Q4_K_XL` `q4-p4` 无投机（Stage Q4-6） | `P=4` | `fp16` | off | `207.46` | `210.83` | `53.5 – 61.9` | `1,929 MiB` | 旧 Q4-5 `197.3`（`+5.2% ~ +6.9%`） |
| **`UD-Q4_K_XL` `q4-p4` + 批量 DFlash2 (`spec=4`)** | **`P=4`** | **`fp16`** | **DFlash2** | **`220.26`** | **`235.63`** | **`60.5 – 76.1`** | **`1,351 MiB`** | **官方原版 `P=4` 的 2.20×，接受率 87.0%** |
| **`UD-Q4_K_XL` `q4-p8` 无投机（Stage Q4-6）** | **`P=8`** | **`k8t4`** | off | **`241.85`** | **`257.78`** | **`31.5 – 40.2`** | **`3,185 MiB`** | **单卡 8 路并发仍 32–40 tok/s/路** |

#### 批量模式下的单对话（`c=1`）速度实测（回答“日常开批量是否拖慢单对话”）

| 单对话 `c=1` 场景（`UD-Q5_K_XL`） | `q5-512k` (`P=1, spec=8`) | **`q5-p2` (`P=2, spec=8`, 默认)** | `q5-p2` (`P=2, spec=6`) | **`q5-p4` (`P=4, spec=8`, 默认)** | `q5-p4` (`P=4, spec=4`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 中文短答 (`256`) | `161.30` | **`157.60`** | `156.90` | — | `140.50` |
| Fib512 (`512`) | `180.70` | **`181.00`** | `176.60` | — | `162.80` |
| 纯 Python 代码 (`512`) | `243.90` | **`246.60`** (`240.5`) | `227.20` | **`246.30`** | `210.40` |
| 纯 JSON (`512`) | `272.40` | **`273.60`** (`256.9`) | `239.10` | `238.30` | `212.30` |
| 思考算术 (`150`) | `296.90` | **`298.40`** | `244.40` | — | `224.70` |
| **5 项均速 / 结论** | **`231.04 tok/s`** | **`231.44 tok/s`（零损耗！）** | `208.84` (`-9.6%`) | **代码追平 `P=1`** | `190.14` (`-17.7%`) |

> **关键发现**：在 `q5-p2` / `q5-p4` 上保持默认 **`SPEC=8`** 时，仅 1 人对话时单个槽位独享完整 8-token 窗口，**单对话速度与 `P=1` 基本零损耗（`231.4` vs `231.0 tok/s`，代码 `246 tok/s`，思考 `298 tok/s`）**；多人同时请求时自动按剩余行预算切分窗口并发输出（`P=2` 达 `181 tok/s`，`P=4` 达 `225 tok/s`）。如需追求极致满并发聚合吞吐，可手动传 `SPEC=6`（`q5-p2` 达 `194.3 tok/s`）或 `SPEC=4`（`q5-p4` 达 `230.4 tok/s`）。

#### 真实长上下文多轮 2 并发压测与专项修复（`q5-p2-512k`，实测）

针对真实双 Agent 长上下文（`35K–63.6K` tokens）多轮交错并发场景中的 3 个瓶颈，已完成引擎源码修复与部署脚本补齐：
1. **DFlash2 批槽收尾/让渡 ring-log 补写**（`engine/src/program/generate.cpp`、`engine/src/core/dflash2.cpp`）：修复批槽在 `EOS`/`BSTOP` 结束时跳过最后窗口 `note_rows` + `context` 导致回切 solo 时全量清空 2,048 行上下文的问题，并在 `copy_log_state_from` 时保留 solo 先前对话到 `stash_`。
2. **流式 KV 零中转多线程拷贝 + 显存驻留迁移 + 并行核全开**（`engine/src/core/conversation_snapshot.cpp`、`deploy/mi50/strata-qwen4-35b.sh`）：为 `conversation_kv_copy` 增加 `parallel_host_memcpy` 通道（与 GPU 显存 D2D 驻留表迁移并发执行），并在部署脚本显式开启 `STRATA_SLOT_COPY_DIRECT/BATCHSYNC/CKPT_KV_DIRECT/KV_COPY_RESIDENT/PARK_HOST_MEMCPY/BATCH_GDN_GROUPS/BATCH_ATTN_ROWS/QSA_SLOTS`。
3. **Batch 单槽滞留动态置信度截断**（`engine/src/program/generate.cpp`）：在 `nact == 1`（长思考触发 `SOLO_AGAIN_MAX=2` 后单槽滞留 batch）时启用 `--draft-conf` 动态窗口长度（最多 8 张单槽图），`nact >= 2` 保持定长图零开销。

| 实测指标（`q5-p2-512k`，`35K + 23K` 双会话多轮交错） | 修复前（真实日志） | 修复后（实测） | 改善 |
| :--- | :---: | :---: | :---: |
| `DFlash2: 2046 context rows` 清空次数 | `37 次` | **`0 次`**（5/5 缓存恢复 `11.9–16.1 ms` 重建） | **彻底清零** |
| `KV streaming: 0.00% hit VRAM` 驻留丢失 | `4 次` | **`0 次`**（交接后即维持 `93.8%–99.7%`） | **彻底清零** |
| `slot gave back` 耗时（`25K–36K` / `40K–57K`） | `548 – 1,445 ms` | **`67 – 182 ms`**（35K 最快 `71.9 ms`） | **快 6–12×** |
| `slot takes` 拷贝耗时（`35K` / `50 tok`） | `596 – 962 ms` / `42–95 ms` | **`94 – 96 ms`** / **`4.1 ms`** | **快 6–20×** |
| `conversation cache: parked`（`25K–35K`） | `300 – 778 ms` | **`42 – 217 ms`** | **快 2.5–4×** |
| 单槽滞留 batch 长思考窗口耗时 (`nact == 1`) | `27.16 ms/win` (`118.9 tok/s`) | **`20.79 ms/win`** (`148.1 tok/s` 纯解码) | **`-23.5%` 延迟 / `+24.6%` 速率** |
| 批后恢复 solo / 缓存还原解码速度 (`temp=0.6`) | `84 – 133 tok/s` | **`153.0 – 213.8 tok/s`** | **显著回升** |

---

## 5. 超长上下文（`256K / 512K / 1M`）与 RAM+SSD 两级会话缓存实测

Qwen4-35B-A3B GGUF 原生声明 `qwen4exp.context_length = 1,048,576`（1M 原生训练，`rope.freq_base = 10,000,000`，无需 YaRN 外推），且 40 层中仅 10 层为 QSA 注意力层（`n_head_kv = 2, head_dim = 256`），FP16 KV 仅 **`20 KiB/token`**。借助 Strata 原生 **流式 KV 缓存（`--kv-resident 32768`）**，仅将热点 32K FP16 KV（`640 MiB`）与全量索引池（`idx_pooled`）常驻显存，完整全量 FP16 KV 存放在锁页主机内存中按需经 PCIe 零拷贝流式拉取，**32 GiB MI50 无需牺牲 10,240/10,240 全专家驻留，即可零损 FP16 KV 开启 256K / 512K / 1M 原生上下文**。

### 5.1 新增 Q5 超长上下文预设与显存/锁页内存预算

| 预设名 | 上下文上限 | KV 精度 & 驻显存窗 | 锁页内存 (Pinned RAM) | 全专家驻留 | 空闲显存（实测 / 估算） | 短上下文基线 (384 tok) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`q5-256k`** | `262,144` (256K) | `fp16`, `--kv-resident 32768` | **`5.00 GiB`** (实测) | `10,240 / 10,240` | **`4,499 MiB`** (实测，加载后 `4,545 MiB`) | **`146.80 tok/s`** |
| **`q5-512k`** | `524,288` (512K) | `fp16`, `--kv-resident 32768` | **`10.00 GiB`** (实测) | `10,240 / 10,240` | **`4,527 MiB`**（DFlash2，旧 MTP `4,109 MiB`） | **均速 `227.6 tok/s`**（代码 `222–244` / JSON `272` / 思考 `297`） |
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

已提供生产级一键启停与构建脚本 [`deploy/mi50/strata-qwen4-35b.sh`](../deploy/mi50/strata-qwen4-35b.sh)（单路档默认 `DRAFTING=auto`：当容器内存在 `/work/Strata-data/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack` 时自动启用 **DFlash2** `spec=8, conf=0.30, causal, STRATA_DF2_HEAD=native, STRATA_DF2_PROB=1`，缺失时平滑回退内置 `blk.40` MTP；全档默认启用 RAM 32 GiB + NVMe SSD 200 GiB 持久化两级会话缓存与 `EXACT_REPLY_CACHE=1`）：

```bash
# 1. 推荐默认档（UD-Q5_K_XL + DFlash2 spec=8 conf=0.30，64K FP16 KV，161–181+ tok/s 解码 / ~1,920 tok/s 预填充，余 ~4.6 GiB 显存）
./deploy/mi50/strata-qwen4-35b.sh -d

# 2. UD-Q5_K_XL 超长上下文三档（零损 FP16 流式 KV --kv-resident 32768 + DFlash2，100% 全专家常驻显存）
./deploy/mi50/strata-qwen4-35b.sh --preset q5-256k -d   # 256K (5 GiB 锁页内存, 余 ~4.9 GiB 显存)
./deploy/mi50/strata-qwen4-35b.sh --preset q5-512k -d   # 512K (10 GiB 锁页内存, 实测余 4,527 MiB 显存, Fib512 180.7 / 思考 296.9 tok/s)
./deploy/mi50/strata-qwen4-35b.sh --preset q5-1m -d     # 1M 原生满上下文 (20 GiB 锁页内存, 余 ~3.7 GiB 显存)

# 3. 切换投机模式或微调阈值（支持 auto | dflash2 | mtp | off）
DRAFTING=mtp ./deploy/mi50/strata-qwen4-35b.sh --preset q5-512k -d       # 强制回切内置 blk.40 MTP (spec=3)
SPEC=6 DRAFT_CONF=0.30 ./deploy/mi50/strata-qwen4-35b.sh --preset q5-512k -d  # DFlash2 6-token 窗口

# 4. 自定义两级会话缓存配额示例（可选：如需关闭 SSD 持久化设 CONV_SPILL_PERSIST=0 或 CONV_SPILL_MIB=0）
CONV_CACHE_MIB=24576 CONV_SPILL_MIB=102400 ./deploy/mi50/strata-qwen4-35b.sh --preset q5-256k -d

# 5. UD-Q4_K_XL 极速单路档（+DFlash2 余 >7.4 GiB 显存）
./deploy/mi50/strata-qwen4-35b.sh --preset q4-mtp -d

# 6. 多路并发档（q5-p2 / q5-p2-512k / q4-p4 / q5-p4 默认自动开启批量 DFlash2 spec=8，兼顾单对话零损与并发加速）
./deploy/mi50/strata-qwen4-35b.sh --preset q5-p2 -d       # UD-Q5_K_XL 2路×64K 零损 FP16 (单对话 231-298, 双路 181-194 聚合)
./deploy/mi50/strata-qwen4-35b.sh --preset q5-p2-512k -d  # UD-Q5_K_XL 2路×512K(合计1M) 零损 FP16 流式 (20 GiB 锁页, 余 1,475 MiB 显存, 单对话 227-295, 双路 168 聚合)
./deploy/mi50/strata-qwen4-35b.sh --preset q4-p4 -d       # UD-Q4_K_XL 4路×64K 零损 FP16 (四路 220-236 聚合)
./deploy/mi50/strata-qwen4-35b.sh --preset q5-p4 -d       # UD-Q5_K_XL 4路×64K k8t4 (单对话 246, 四路 217-230 聚合)

# 7. 8 路并发极速吞吐档（UD-Q4_K_XL k8t4，242-258 tok/s 聚合）
./deploy/mi50/strata-qwen4-35b.sh --preset q4-p8 -d

# 8. 局域网监听 + 查看状态/日志/停止/重编译
API_KEY="your-secret" ./deploy/mi50/strata-qwen4-35b.sh -H 0.0.0.0 -p 8082 -d
./deploy/mi50/strata-qwen4-35b.sh status
./deploy/mi50/strata-qwen4-35b.sh logs engine
./deploy/mi50/strata-qwen4-35b.sh stop
./deploy/mi50/strata-qwen4-35b.sh build
```

---

## 8. `gfx906` 内核调优踩坑清单、回归 SOP 与后续演进空间

### 8.1 实测踩坑与反直觉教训（后续调优必避）

1. **LLVM 模板死分支制造隐蔽巨额 Register Spill**：`native_gu_fused_kernel` 中原先未用 `if constexpr` 隔离的 `row_dot2_80_sub16` 分支在 `TG ∈ {12,13}` 时被编译期实例化 5 份（+5,000 条指令），硬生生把 `Q4_K/Q5_K` 推到 **`172B` spill**。凡改动 `.cu` 模板核，编译后必须用 `llvm-objcopy --dump-section .hip_fatbin` + `clang-offload-bundler --unbundle` + `llvm-readelf --notes` 检查每个目标核的 `vgpr_count / sgpr_count / private_segment_fixed_size == 0`。
2. **全张量 Split-Nibble 引发 2MB TLB 抖动，必须用 Per-Tile 同页布局**：最初将 515 MiB `Q8_0` 词表头拆为相距 273 MiB 的两大平面（整张 Plane A + 整张 Plane B），导致全量 verify 因跨页 TLB miss 反慢 `+0.095 ms/round`；改为**每个 64 行 tile（136 KB）内部 `[Plane A: 72 KB | Plane B: 64 KB]` 紧邻排布** + `nt_load` (`slc`) + `kb+1` 流水后，全量 verify 反而从 `0.824 → 0.807 ms`。
3. **2048D 严苛 Cauchy-Schwarz 上界（`2*B`）过松，而过大 `rho` 偏置会挤占 Top-16 尾部**：
   - 在 2048 维下 4-bit 残差真实标准差约 `B / sqrt(2048)`（比最坏上界紧 ~45×），用 `2*B` 会让 80–95% 的 tile 存活（反慢至 `4.70 ms`）；
   - 改为固定 Top-K tile 后，若叠加 `+0.15 * rho * ||x||_2` 且仅保留 `16` 个 tile，高范数词表行会在 `temp=1.0` DFlash2 拒绝采样中把真实 Top-2~16 挤出（24 题里仅 `9/24` 与全量 Head 接受数一致）；改为 **`kSplit4TopTiles = 32`（刚好 64 blocks 吃满 MI50 60 CU）+ `0.04 * rho`** 后，24 题达 **`24/24` 零偏差** 且单轮更快（`15.59 → 15.39 ms/round`）。
4. **`temp > 0` 基准不能看单样本**：非贪心采样下微小的 FP32 加法顺序（1-ULP）就可能在几十 token 后触发路径分叉，使单题接受率波动 `±10%`。非贪心回归必须使用 **固定 `seed` + 多题大样本**（如 `bench_16x_t1.py` 24 题 + `bench_long8_t1.py` 8 题），并同时核对 `agg tok/s`、`ms/round` 与 `acc/att`。
5. **隔离测试绝不污染线上 22.8 GiB SSD 对话缓存**：任何 `:8089` 压测必须显式传 `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0 CONV_CACHE_MIB=8192`；压测完毕后用标准生产参数恢复 `:8082`：
   ```bash
   CONV_CACHE_MIB=36864 CONV_CACHE_MIN_FREE_MIB=8192 CONV_CACHE_MIN_TOKENS=1024 \
     /home/ubuntu/mi50-rocm/Strata-mi50-q4/deploy/mi50/strata-qwen4-35b.sh --preset q5-p2-512k -H 0.0.0.0 -p 8082 -d
   ```
   并核对引擎日志出现 `123 conversations adopted`（或最新会话数）与 `/health` OK。

### 8.2 后续优化空间与外部参考评估（`jwyjohn/qwen4-35b-a3b-mi50` 拆解）

- **在保持 `UD-Q5_K_XL` + 零损 FP16 KV + 无损 DFlash2 不降精度下的剩余空间**：
  - 当前 `T=8` 单轮 `~19–20 ms`（`temp=1.0` 平均 `15.4–17.9 ms/round`），按 MI50 实测 `876.7 GB/s` D2D 带宽与逐阶段拆解，全链路仍可继续压榨约 **`3.5–4.5 ms/round`（`+15% ~ +25%`）**，即日常 `temp=1.0` 工程上限约 **`185–200 tok/s`**，高接受短贪心约 **`305–330 tok/s`**，Prefill 约 **`2,300–2,600 tok/s`**。
- **高 ROI 下一轮候选优化（吸收外部 `jwyjohn/qwen4-35b-a3b-mi50` 与 `llamacpp-gfx906-furnace` 的实在思路）**：
  1. **路由专家起始地址 128B 错位填充**（减少 Vega HBM2 通道/Bank 冲突，极低显存代价 `~2–3 MiB`）；
  2. **非末尾 Prefill Chunk 第 39 层早退**（无需 logits 时跳过第 39 层无用 `q/o/mlp/hc` 矩阵，直接降低长文 Prefill 耗时）；
  3. **目标残差流 FP16 存储（计算/归一化保持 FP32）**（直接减半 4 路 Hyper-Connection 残差 HBM 流量，实测前需严格验证 256-tok 精度无损）；
  4. **长上下文 QSA 索引打分查询/压缩键提前打包**（32K–320K 场景下可压低 QSA 选块耗时 ~15%）。
- **关于 `jwyjohn/qwen4-35b-a3b-mi50` Roofline 理论上限的评估**：
  - 该项目（W4A8 G32 + 4 层 FP16 + INT8 KV + NVMe Engram，Go/KFD 裸跑）实测短贪心 **`179.9–182.5 tok/s`**、320K 贪心 **`126.36 tok/s`**、Prefill **`2,134.9 tok/s`**（相对本方案 `UD-Q5_K_XL` 短贪心 `258–269 tok/s` 已领先约 45%）。
  - 其 `tools/qwen4/roofline.py` 算出的 320K 理论上限（Prefill `5,750.77` / Decode `418.91 tok/s` 及 80% 线 `335.13 tok/s`）存在 4 处去物理化假设：**每阶段边界白扣 `64 MiB` 假想缓存**（MI50 物理 L2 仅 8 MiB）、**未计入 GDN 30 层状态（~60 MiB/步）与 4 路 HC 残差及中间激活读写**、**忽略 `gfx906` 无 MFMA 的反量化 ALU 与不规则 MoE 分组尾效应**、以及假设 100% 峰值带宽与零启动开销。因此 **320K 下 `335 / 419 tok/s` 物理上几乎不可达**（单卡 MI50 320K 真实工程极限约 `200–240 tok/s`，短文高接受率才有机会触及 `310–350 tok/s`）。
