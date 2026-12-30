# AMD Instinct MI50 (`gfx906`) × Qwen4-35B-A3B 实测评估与五大极限优化报告

> **硬件环境**：AMD Instinct MI50 32 GiB HBM2 (`gfx906`, `pp_table` 超频 `1850/1175 MHz`, 实测 D2D `876.7 GB/s`, `FCLK 1278 MHz`) + Intel Xeon E5-2673 v4 @ 2.30GHz（单路 20 核 40 线程）+ 123 GiB RAM + ROCm 7.14 Docker (`strata714`)  
> **目标模型**：`unsloth/Qwen4-35B-A3B-GGUF`（**`UD-Q4_K_XL`** 与 **`UD-Q5_K_XL`**），**10,240 / 10,240 全权重常驻 32 GiB HBM2 显存（0% CPU 专家未命中）**，Engram（`per_layer_token_embd.weight`）常驻主机内存（`--ple-io ram`）。  
> **核心战绩（端到端 OpenAI HTTP Server 与 CLI 实测）**：
> - **`UD-Q5_K_XL` + `BF16` Engram (`40.96 GB` 全锁内存) + `QuantMind Uncensored-Agent DFlash2` + ICLR 2025 Block Verification + Stage Q4-15/16/17/18/19/20/21/22 全链路优化（生产默认 `q5-prod` `P=2×512K` + 单路最高精度 `UD-Q6_K_XL` 预设 `--preset q6-512k` / `--preset q6-512k-i8`）**：
>   - **Stage Q4-22（`mi50-stage-q4-22`，四支柱端到端全链路加速：Qwen4 多系统根缓存 + 零借用短预填充 + 原生 `gfx906` R23 VRAM Kernarg/L2 代码预取 + 零 LDS SGPR `Q8_0` 预填充 GEMM；双几何 `50/50` 组 `0 B` spill、14/14 Parity 零失败、`STRATA_BIT_EXACT=1` 逐字节一致、3/3 NIAH 100% 命中，全项预填充反超 `mi50-ruby Q6` 且解码领先至 `2.15×`！）**：
>     - **支柱 1 — Qwen4 双 `<|im_start|>system` 根检查点边界修复（`0c7290031`，`root_boundary.hpp`，`STRATA_PROMPT_CACHE_MULTI_SYS=1`）**：合并 Qwen4 `chat_template.jinja` 连续系统块（Turn 0 `effort+tools` + Turn 1 实际 `system`）并防止 `root_at > prompt_cache_every` 时周期点抢占 `checks[0]`；20K Agent 跨会话复用从 `3,700 → 19,929` tok，叠加支柱 3 后 `agent_next_s` 由 **`6.91 s → 0.42 s`（暴提 `16.5×`！）**；无工具 3K 系统提示由 `0` 复用（`1.61 s`）恢复至 `3,126` 复用（`0.37 s`）。
>     - **支柱 3 — 流式 KV 短预填充固定税消除（`912d80afa`，`stage_lazy_rule.hpp` + `prefill.{hpp,cpp}`，`STRATA_PF_STAGE_LAZY=1` + `STRATA_PF_SHORT_OWN=1`）**：根治 `take_stage()` 对所有短请求无条件划走 `1,024 MiB`（`426` 专家槽）的幽灵借用，并为 `q6-512k` 引入常驻空闲显存内的 `short_own`（`1,792` tok / `624 MiB`，`q5-prod P=2` 自动跳过保 `>= 800 MiB` 余量）与 `105K→10K` 回绕 `ensure_direct_kv_resident` 重热守卫；`440 tok` **`+59.7%` (`479 → 300 ms`, `0` 借槽)**、`1,651 tok` **`+40.8%` (`985 → 700 ms`)**、`prefill.py pp1k` 叠加支柱 4B 达 **`2,444.7 tok/s (+46.76%，反超 Ruby Q6 2,264.9 +7.94%！)`**。
>     - **支柱 2B — 原生 `gfx906` R23 VRAM Kernarg 字节环（`16.0 MiB`）+ L2 代码预取桩（`b75ce42bd`，`gfx906_launch_vram.{hpp,cpp}`，`STRATA_GFX906_R23_KARG=1` + `CODE=1`，无 `LD_PRELOAD`）**：以 64B 对齐 `4 MiB/队列` 紧致字节环 + `hsa_queue_create` 预热消除了 `ttm_bo_vm_fault`（治愈初版 `256 MiB` 窗口导致的 `dflash2 +2.1 ms` 抖动），原生拦截率 `n_vram=99.62%` / `n_stub=98.67%` / 解码 `ring_full=0`；隔离 `:8089` 配对 `short24` **`206.44 → 220.07 tok/s (+6.60%, 12.520 → 11.662 ms/r, -6.85%)`**、`long8` **`200.22 → 212.36 tok/s (+6.06%, -5.59% ms/r)`**、`suite7` **`15.080 → 13.583 ms/r (-9.93%)`**、`code.py` **`313.4 → 337.0 tok/s (+7.53%, 2.15× Ruby Q6)`**、`seeds.py` 五项全升 **`+5.2% ~ +10.6%`**。
>     - **支柱 4B — 零 LDS SGPR `Q8_0` `SoA64` 预填充 GEMM（`343ddafde`，`gfx906_dense_i8_sgpr_{asm.inc,gemm.cuh}`，`STRATA_GFX906_DENSE_Q8_SGPR=1`，`+0 B` VRAM）**：1,893 条纯 SGPR 广播内联汇编实现 **`27–84 VGPR / 32–100 SGPR / 0 B LDS / 0 B spill`**、`bit_diff=0`、`36.1 TOP/s (+20.9%)`；隔离 `:8089` 无计时配对 **`q6-512k` FP16 `41K 2,597.0 → 2,731.0 (+5.16%)` / `200K 2,472.2 → 2,585.0 tok/s (+4.56%, -3.54 s)`**、**`q6-512k-i8` INT8 `41K 2,679.2 → 2,810.7 (+4.91%)` / `200K 2,596.9 → 2,716.8 tok/s (+4.62%, -3.40 s)`**（`TURBO_PREFILL=1` 零回归 `3,144.9 / 3,068.3`；`340.2K` NIAH 以 `2,603.7 tok/s` 精准命中）。另有 3 项干净 No-Go 证伪完整记录于 §8.1.19（P2A `ROC_ACTIVE_WAIT_TIMEOUT`、P4A `gdn_rec_gfx906` vs `scan9`、P5 `Q6_K/HC` 解码天花板，见 §3.17）。
>   - **Stage Q4-21（`mi50-stage-q4-21`，跨仓库择优反哺 MI50 `gfx906` 两大预填充突破，`q4_lite` 49/49 组 & `flash_next` 全受保护热核 `0 B` spill，`+0 B` 默认显存，10/10 Parity 零失败，36/36 NIAH 100% 全命中，200K 预填充首次突破 `3,061–3,153 tok/s`！）**：
>     - **支柱 1B — `CH=64` 4-blk/CU 2-Half 向量化 INT8 QSA 预填充注意力 `i8_v2`（`gfx906_qsa_prompt_i8_v2.cuh`，`STRATA_GFX906_PA_I8_V2=1` + INT8 预设默认 `PA_FAST=1`）**：以 2-half 平衡累加、`uint16_t` 向量化 V 读取与 LDS 单调 `s_vmax_run` 消除 `tmp[G]` 寄存器压力，将 `q4_lite` 压至 **`58–61 VGPR / 0 B spill`（4 blk/CU）**、`flash_next G=12` 压至 **`62–63 VGPR / 0 B spill`**（微基准 `32K/2048q`：`q4_lite PA0 19.06 → 15.59 ms (+22.3%, 0 fail)`、`PA1 15.98 → 11.22 ms (1.43×, 反超 FP16 12.72 ms)`；`flash_next PA1 17.95 ms` 反超 FP16 `21.34 ms`）。实机 `q6-512k-i8`（`192K` INT8 KV）无计时配对 200K `qsa attn` 直降 **`-40.0%` (`17,364 → 10,415 ms`, `-6.95 s`)**，默认整段预填充 **41K `2,466.4 → 2,679.2 tok/s (+8.63%)` / 200K `2,384.5 → 2,596.9 tok/s (+8.91%, -6.87 s)`（默认无损即反超原 FP16 `2,456.1 tok/s`！）**，`32K+76K` KL 仅 `+0.0001`、NIAH **`9/9 (100.0%)`**。
>     - **支柱 2 — 可选 opt-in `FWHT-64 * D_64 + Q4_0_SOA64 + v_dot8_i32_i4`（`sdot8` W4A4）稠密+MoE 预填充（`gfx906_fwht_q40_common.cuh` + `gfx906_dense_w4a4_gemm.cuh` + `gfx906_moe_prefill_w4a4.cuh`，`TURBO_PREFILL=0|1|moe|max` / `--turbo-prefill`，默认 `0` 全无损/`+0 B` VRAM，解码始终 100% 无损）**：独创零 `ds_bpermute` 8×8 寄存器内 FWHT-64 原地重排（将 MoE 实时重排提速 `2.8×`），叠加 `40.5 TOP/s` `sdot8` 矩阵核（19 个新核全部 `0 B` spill，`gfx906_w4a4_prefill_parity 9/9 PASS`），隔离 `:8089` 无计时配对 **`q6-512k` FP16 200K 达 `2,877.9 tok/s (+17.17%, -11.96 s)`（`max`: `2,934.0`, `+19.46%`）**、**`q6-512k-i8` INT8 200K 达 `3,061.8 tok/s (+28.40%, -18.59 s)`（`max`: `3,153.4 tok/s`, `+32.25%, -20.49 s`, 41K `3,223.6 tok/s`！）**、**`UD-Q5_K_XL` 200K 达 `2,877.7` (FP16) / `3,059.5 tok/s` (INT8)**；全部 3 组 Turbo 配置通过 **`32K/128K/245K` NIAH `9/9 (100.0%)`**（`245K@15%` 仅 `85.79 / 80.54 / 78.21 s`），`short24/long8/suite7` 日常解码零回归且 `keys=True/True/True`。
>     - **支柱 1A 实测证伪（已回退记录于 §8.1.18）**：FP16 `W=4/8` 稀疏并集注意力虽在合成 100% 重合下胜出，但在 Qwen4-35B-A3B 真实 41K/200K（`47.5%/32.5%` 真实重叠率）反慢 **`+27% ~ +62%`**——根因是现有 `W=1` `4 blk/CU × 60 CU = 240` 并发 CTA 已由 MI50 8 MiB L2 免费完成硬件去重（见 §3.16 & §8.1.18）。
>   - **Stage Q4-18（`mi50-stage-q4-18`，零热核改动、`q4_lite` + `flash_next` 44/44 组 `0 B` spill、ROCm 7.x 会话拷贝防页错 + O(n) 后缀重设 + Qwen4 解析/多轮思考缓存修复 + `#10459` BF16 Selector 16 组全量实证）**：
>     - **C++ 通用引擎加固**：① 移植上游 **`#10402`**（`engine/src/core/conversation_copy.hpp`，`STRATA_HIP_CONV_BOUNCE=1` 默认开、可设 `=0` 回退）：针对 ROCm 7.x 对未注册分页内存与 GPU 间异步拷贝（尤其跨 2 MiB VMM 边界）触发 `SDMA1 PERMISSION_FAULTS` 的隐患，以线程本地池化 2 MiB 锁页缓冲按 2 MiB 设备边界切片中转（`hipHostMalloc(2 MiB)` 实测 **`0 KiB` 显存占用**，`conversation_copy_streams_test` 含 5 MiB 非对齐跨多边界回环 **`220/220 PASS`**，实机 `6,605` token / `281.2 MiB` 会话 park `39.8 ms` / restore `36.6 ms`，`0` HIP/SDMA 错误）；② 移植 **`#10043`**（`suffix_drafter.{hpp,cpp}`）：稀疏 `touched3_`/`touched6_` 跟踪实现 `O(n)` `SuffixDrafter::reset()`（`suffix_drafter_test` PASS）。
>     - **Qwen4 解析与通用 Serve 增强**：合入上游 **`v0.2.38 046799b28`**（修复思考末尾接代码块误判 + Qwen4 专用 `</think>` token `248069` 直通）、**`v0.2.35 #10174/#10195/min_p=0`**（思考内嵌 `<tool_call>`、反引号紧贴 `</think><tool_call>`、`min_p=0.0` 透传修复）与 **`v0.2.37 #10018`**（`STRATA_RESTORE_REASONING=1` 默认开，线程安全自动回补客户端剥离的 `reasoning_content` 并与 `STRATA_EXACT_REPLY_CACHE=1` 协同，实机剥离思考字段后多轮前缀复用达 **`6,605 / 6,627 = 99.67%`**）；容器内 Python serve 全套单测 **`141/141 PASS`**，`mmvq_multi_parity` / `native_grouped_parity` 零失败，隔离 `:8089` 配对零回归。
>     - **`#10459` QuantMind BF16 Selector vs `selq4` 16 组配对实测**：确认 BF16 selector（`+174 MiB`）在 `q5-prod` (`837 MiB` 余) / `q5-prod-i8` (`741 MiB` 余) / `q6-512k` (`1,383 MiB` 余) 显存均安全；速度呈现明确场景分化——`long8` 18K 代码/Agent 提速 **`+4.84%` (Q6) / `+6.14%` (Q5)**，但日常短文 `short24` `selq4` 反胜（Q6 ABBA **`207.37 vs 200.02 tok/s`, BF16 `-3.54%`**；Q5 `-1.04%`）。因此保持默认 `DF2_SEL_Q4=1`（`selq4`）并在 `strata-qwen4-35b.sh` 新增 **`DF2_SEL_Q4=0`** 按需切换开关（见 §3.13 & §8.1.15）。
>   - **Stage Q4-17（`mi50-stage-q4-17`，相对 Stage Q4-16 `3e12c50f9` 全隔离配对，`q4_lite` 与 `flash_next` 44/44 组热核全部 `0 B` spill，`+0 B` VRAM，11/11 Parity 零失败，同时加速 `UD-Q5_K_XL` 与 `UD-Q6_K_XL` 预填充突破 `2,520 tok/s @ 200K`）**：
>     - **支柱 A — `gfx906` 专用 `Q5_K`/`Q6_K` `SoA64`+Raw `64×128×64` `sdot4` MoE 预填充专核（`gfx906_moe_prefill_soa64.cuh` + `iq_kernels.cu`，`STRATA_GFX906_MOE_PF_SOA64=1`）**：根治原通用 `i8b64_kernel<13, true>` 隐蔽 `40 B` 溢出与 `11.8%` `dot4` 占比；采用四分之一波 `4×8`/线程、2 blk/CU、`pf_pin_v` LICM 钉扎与 `if constexpr (!GU)` `Q6_K h16` 展开（8 个内核 **`114–121 VGPR, 0 B spill`**，微基准 `Q5/Q6 SoA64` **`23.95 TOP/s`**、`Q6/Q6 SoA64` **`21.93 TOP/s`**，`60/60 PASS`）；实机 200K MoE `gemm gate/up` 直降 **`-27.1%` (`Q5`: `25,661 → 18,629 ms`, `-7.03 s`)** / **`-22.3%` (`Q6`: `25,756 → 20,014 ms`, `-5.74 s`)**。
>     - **支柱 B1 — 直接 `SoA64` `Q8_0` `sdot4` Hyper-Connection 预填充流水线（`gfx906_hc_prefill_i8.cuh` + `kernels.{hpp,cu}` + `prefill.cpp`，`STRATA_GFX906_HC_PF_I8=1`）**：消除全部 `80 次/chunk` `hc_bf16_view` 反量化，`write_norm_rs_inj_q8` 原地写入 `X_q8`，`down_silu_q8_64x64`（**`29.2 TOP/s`**）与 `upmix_q8_64x64`（`bn`-fast 互质轮转消除 `D=8192` `32 KB` HBM2 通道冲突，**`20.2 TOP/s`**，9 核 **`15–83 VGPR, 0 B spill`**）使实机 200K HC 总耗时直降 **`-24.9%` (`10,762 → 8,089 ms`, `-2.67 s`)**（`down+silu -45.0%`, `up -18.4%`）。
>     - **支柱 B2 — 数学无损 2-Pass 幂次缩放 `F16` (`v_dot2_f32_f16`) 10 层 QSA 预填充选块器（`gfx906_qsa_select_pf.cuh` + `qsa_select.cu`，`STRATA_GFX906_QSA_SEL_PF=1`）**：零显存增量复用 `m.attn`（`key_cap = n_blocks`），`b`-fast `score1_f16_128x128<true>`（**`115 VGPR, 0 B spill, 17.0 TFLOPS`**，根治 `max_blocks=131074` 下的 `512 KiB` L2/HBM2 写冲突）+ **每 256 块超块 `hdr[b>>8]`**（隔离注意力汇 block 0，99.5%+ 块保持紧致 `F_skip`）+ 上游 `block_scores_tail_kernel` + 0-ULP FP32 边界重算。实机 **`STRATA_SELECT_TWO_PASS_CHECK=1`** 覆盖 41K+200K 共 **`1,885,716` 查询 / `46.50 B` 块**实现 **`0` Top-K 差异 ID / `0` 重算 ULP 差异 / `0` 越界**、生成文本 100% 逐字节一致，实机 200K `qsa select` 直降 **`-21.1%` (`7,490 → 5,908 ms`, `-1.58 s`)**。
>     - **隔离 `:8089` 零计时综合配对与精度铁证（`strata.last_good 3e12c50f9` vs Stage Q4-17，`+0 B` VRAM）**：
>       - **`UD-Q5_K_XL` (`q5-prod` FP16 48K, `4,695 MiB` 空闲)**：**41K `2,351.5 → 2,643.9 tok/s (+12.43%, -1.95 s)`**、**200K `2,208.4 → 2,521.6 tok/s (+14.18%, -11.27 s)`**、`suite7` 30K pp **`2,304.2 → 2,592.5 tok/s (+12.51%, keys=True×3)`**、`long8` 4×18K pp **`2,244.4 → 2,506.5 tok/s (+11.67%, -3.33 s)`**（解码 `ms/r` 降 `-1.3% ~ -3.1%`，`short24` 零回归）。
>       - **`UD-Q6_K_XL` (`q6-512k` FP16 96K, `1,557 MiB` 空闲, 全 40L `Q6_K` 专家)**：**41K `2,353.5 → 2,596.9 tok/s (+10.34%, -1.65 s)`**、**200K `2,205.9 → 2,479.0 tok/s (+12.38%, -10.01 s)`**、`suite7` 30K pp **`2,302.0 → 2,547.9 tok/s (+10.68%, keys=True×3)`**。
>       - **量化精度门禁**：**NIAH `32K/128K/245K` × 3 深度 `9/9 (100.0%)` 全命中**（245K 预填充仅 `97.97 s`）；教师强制 `STRATA_FOLLOW_DIR` KL（`32K+76K`, 256 tok）**Top-1 `96.48%`（30K `97.66%` / 73K `95.31%`）、中位 KL `0.00174`（73K `0.00068`）、PPL 比值 `1.0097`**（严于 Stage Q4-14 INT8 KV 参考 `95.70% / 1.0175`，30K→73K 零累积漂移，见 §3.12）。
>   - **Stage Q4-16（`mi50-stage-q4-16`，`UD-Q6_K_XL` 单路最高精度预设实测评估，0 B `ngram` 重下载，全量 40 层 `Q6_K` 专家 `10,240/10,240` 100% 常驻显存）**：
>     - 仅拉取 `SC117` `UD-Q6_K_XL` 分片 1（`28.36 GiB`），复用现有 `BF16`/`Q8_0` Engram；40 层主干专家全部升级为 **`Q6_K` Gate/Up + `Q6_K` Down (`24.61 GiB`, `+2.13 GiB`)**，稠密/HC/词表头 100% 沿用 `Q8_0`（`1,770.7 MiB` Slab、`SoA64`、`Split4`、Direct `Q8_0` prefill 零回退），词嵌入升级 `Q8_0`。
>     - 实测 VRAM/驻留窗口扫描：`P=1` 下 **`--preset q6-512k`（`FP16 96K` 驻显存）** 实现 **`10,240/10,240` 全专家常驻 + `1,557 MiB` 空闲显存**（`96K` 零缺页窗为 `q5-prod` 的 `2×`）；**`--preset q6-512k-i8`（`INT8 192K` 驻显存）** 实现 **`10,240/10,240` 全专家常驻 + `1,491 MiB` 空闲显存 + 仅 `5.16 GiB` 锁页内存**（200K `99.64%` VRAM 命中，仅 `13.8 MiB` PCIe 读）；`P=2` 会逐出 `193–759` 专家并关闭 `MoE SoA64`（掉至 `48–65 tok/s`），证实 `UD-Q6_K_XL` 严格适合单路高质档。
>     - 隔离 `:8089` 实测（对比 Stage Q4-15 `UD-Q5_K_XL`）：`q6-512k`（FP16 96K）**41K 预填充 `2,353.8 tok/s` / 200K `2,207.9 tok/s`（反超 Q5！）**、`short24` **`204.74 tok/s`**（`12.65 ms/w`，仅比 Q5 多 `+0.24 ms/w`）、`long8` **`210.61 tok/s`**（`13.81 ms/w`, 18K pp `2,288.4 tok/s`）、`suite7` **`264.31 tok/s`**（`think_math 367.4`, 30K pp `2,302.6`, `keys=True/True/True`）；`q6-512k-i8`（INT8 192K）`suite7` **`272.44 tok/s`**、`41K/200K` 解码 **`197.23 tok/s`**（200K PCIe KV 读量直降 **`-96.4%`**，`388.6 → 13.8 MiB`）。线上默认仍保持 `q5-prod`（`P=2×512K`），单路追求极致精度一键切换 `--preset q6-512k` / `--preset q6-512k-i8`（自动独立 `qwen4-<model>-q6_k_xl*` SSD 分桶，见 §3.11）。
>   - **Stage Q4-15（`mi50-stage-q4-15`，相对 Stage Q4-14 `83d25a72b` 实测配对，`q4_lite` 与 `flash_next` 41/41 组热核全部 `0 B` spill，`+0 B` 权重显存，8/8 Parity 全通过）**：
>     - **方向四 — 预填充两大 `gfx906` 专核（`gfx906_dense_i8_gemm.cuh` + `gfx906_qsa_prompt_f16.cuh`）**：① **原地 `Q8_0`（`SoA64+SoA16`）W8A8 `v_dot4_i32_i8` 直算预填充 GEMM**（`64x128` + `64x64` 自动分发，`GROUP_M=8`，30.0 TOP/s，`0 B` spill，`STRATA_GFX906_DENSE_Q8_GEMM=1`），消除全部 250 个稠密 `Q8_0` 矩阵的 `Q8_0 -> FP16` 反量化与 rocBLAS HGEMM 往返（稠密 `Q8_0` 耗时直降 **`-16.9%`**）；② **4-blk/CU 专用 FP16-KV QSA Prompt 注意力 v2**（`pa906_pin_v` 抑制 LLVM LICM 溢出，锁定 **`VGPR=57–59, 0 B spill`**，`STRATA_GFX906_PA_F16_V2=1`），微基准 `32K/2048q` **`16.646 → 12.248 ms (-26.4%, 1.359×)`**（`flash_next G=12`: `26.508 → 21.384 ms, -19.3%`）。端到端零计时开销预填充（`pf_untimed`）：**41K `2,137.3 → 2,350.6 tok/s (+9.98%, -1.76 s)`**、**200K `2,032.4 → 2,203.5 tok/s (+8.42%, -7.65 s)`**、`long8` 18K 均值 **`2,080.8 → 2,283.3 tok/s (+9.73%)`**、`suite7` 30K **`2,101.4 → 2,302.6 tok/s (+9.57%)`**！
>     - **方向三证伪与无损解码深挖（`gfx906_moe_kquant_soa64.cuh` + `gfx906_q80_soa64_splitk.cuh` + `gfx906_dflash2.cuh` + `native_mmvq.cu`）**：在线反事实探针在 `short24`/`long8`/`suite7` 全量证伪 MI50 `T<=8` Tree8（`+1.10..+1.24 ms/row` 斜率下更新门槛 `0.174–0.405` 严格高于全部 `p1` 分桶次选回收 `0.1686–0.1970`，未合入探针代码，完整记录于 §8.1.13），转向高确定性无损解码优化：① 单遍 `SH9 T=5..8` MoE SoA64 + 均衡 `KS_BLK=4, NW=2` `Q8_0` Hier-SK（`STRATA_VERIFY_PROFILE=1` 实测 `T=5..8` 窗口净降 **`-0.20 ~ -0.36 ms/rnd`**，MoE VRAM hits **`-5.3% ~ -6.5%`**）；② DFlash2 `NW=8` 融合 `GU-SwiGLU+Quant`（`501.9–579.4 GB/s`）+ 融合 5 层 `ctx_kv`/`kv_ring_f16_multi`（`-57.9%` live）+ `vgpr=128` 2-occ `df2_attn` v2（ctx=2047 **`-16.8%`**）+ 0-ULP `Split4` 词表头（`AS4` `s_load` + `slc` 流水 + DPP argmax，`792.7 GB/s @ T1`），DFlash2 非捕获总耗时 `1.890 → 1.781 ms (-5.8%)`，`long8` 18K 满环草稿 **`1.628 → 1.553 ms (-4.6%, -75 µs)`**。
>     - **隔离 `:8089` 最终综合配对总榜（`83d25a72b` vs Stage Q4-15，`q5-prod` FP16 48K）**：**`pf_untimed` 41K `+9.98%` / 200K `+8.42%`**、**`suite7 273.43 → 284.49 tok/s (+4.04%, agent_t3 272.1 → 310.1 tok/s, json 388.9 tok/s)`**、**`short24` ABBA `204.58 → 204.89 tok/s (12.455 → 12.415 ms/w, 零回归)`**、**`long8` 18K pp `+9.73%` / draft `-4.6%`**、**`P=2` 并发贪心 `250.73 → 263.92 tok/s (+5.26%)`**（显存空闲完全不变 `4,695 / 1,011 MiB`，见 §3.10）。
>   - **Stage Q4-14（`mi50-stage-q4-14`，相对 Stage Q4-13 `5e098232f` 实测配对，38 组热核全部 `0 B` spill，`flash_next` 跨几何编译+GPU 校验全通过）**：
>     - **方向一 — `gfx906` 原生 2-limb `sdot4` INT8 KV Decode/Slots (`gfx906_qsa_attn_i8.cuh`) + 24-bit 3-limb Prompt 注意力 (`gfx906_qsa_prompt_i8.cuh`) + `--preset q5-prod-i8`（`96K/槽` 常驻）**：`q4_lite` 38/38 组（新增 5 组：`sdot4` Decode/Slots `VGPR=51`、Prompt `sdot4` `VGPR=78–83`，`flash_next G=12` `VGPR=49 / 80–82`）全部 **`0 B` spill**；`qsa_dec_fused_parity` 4 组开关全通过（`normal rel_rms=8.85e-05`、`12× outlier 1.53e-04`、`slots==batch` 0-ULP），`qsa_prompt_attn_parity` 0 失败（`q4_lite 32K/2048q 21.74 → 19.06 ms, 2.98e-06 vs FP64`；`flash_next 26.46 ms` 反超 FP16 `26.51 ms`）；**NIAH `32K/128K/245K` × 3 深度 `9/9 (100.0%)` 全命中**，teacher-forced KL 全面严于纯 FP32 INT8 KV（`32K med=0.00177 / ppl=0.9945`、`76K med=0.00169 / ppl=1.0079`，首 token `KL=0.00021`）。隔离 `:8089` 配对 A/B（`FP16 48K` vs `INT8 96K`）：默认 `q5-prod` FP16 0 回归（`short24 199.51 → 206.19 tok/s`）；`INT8 96K` 在 `P=1` `18K/79K/169K/245K` 聚合 **`185.12 → 191.84 tok/s (+3.63%)`**、总 PCIe KV 读量 **`5,079.1 → 1,307.6 MiB (-74.3%, 3.88× 降幅)`**（`79K` **`0` 缺页**、`169K T2 +29.8%`、`245K T2 +11.7%`）；`P=2×96K` 维持 **`10,240/10,240` 全专家常驻 + `915 MiB` 空闲显存**、锁页内存减半（**`20.00 → 10.32 GiB`, 释放 `+9.68 GiB`**）、双路 `82.6K` 并发 **`79,801 → 0` 缺页（`100.00%` VRAM 命中，尾槽解码 `+6.9%`）**；因 `<=18K` 短文 2-limb 存在 `+0.23–0.30 ms/r` 轻微代价，保持 `q5-prod`（FP16 48K）为默认档，提供 `--preset q5-prod-i8`（自动 `-kv-int8` 独立 SSD 分桶）按需选用（见 §3.9）。
>     - **方向二 — 整 Chunk 边界动态 `PREFILL_YIELD`（`STRATA_PREFILL_YIELD_MODE=chunk`，`prefill_yield.hpp` + `generate.cpp`）**：根治 `STRATA_ENABLE_CUDA=ON` 下默认 `32768` 借槽（`9.84 GiB` / `4340` 专家）导致的 `P=2` 长卡顿与 Stage Q4-13 子分块 `5.2×` 劣化；仅在存在活跃并发槽（`batch_on()`）时将借槽封顶 `4096`（保留 `>90%` 专家常驻），在整 chunk 边界让步 `2` 步（单路 `P=1` 仍满速 `32768` 块、`0` 次让步、`2,097.6 tok/s` 零开销）。同 prompt 配对 `bench_p2_yield.py`（`30,292` & `56,527` tok）：`w18k` 活跃解码最大 ITL **`14,474.81 → 2,141.68 ms (-85.20%, <=2.5 s)`**（TTFT `+12.43% < 15%`）；`w32k` 最大 ITL **`14,613.99 → 2,249.66 ms (-84.61%)`** 且写入者 TTFT 反快 **`-8.73%`**（`33.45 → 30.53 s`，并发解码 `54.85 → 24.16 ms/win`, VRAM 命中 `57.6% → 90.2%`）；`prefill_yield_test` 在 `q4_lite` / `flash_next` 全通过（见 §3.9.3）。
>   - **Stage Q4-13（`mi50-stage-q4-13`，相对 Stage Q4-12+BF16 Engram `e557aa4f3` 实测配对，33 组 332 核全部 `0 B` spill，`flash_next` 跨几何全量编译 `180/180` 通过）**：
>     - **连续 Dense + HC VRAM Slab（`STRATA_NATIVE_DENSE_ARENA=1`）+ `KV_RESIDENT=49152`（48K）升级**：492 个稠密+HC 权重矩阵打包进 1 个 256B 对齐连续 Slab（`1,770.7 MiB` / 实降 `1,772.0 MiB`），消除 ROCm 2 MiB 粒度碎片、**净省 `+572 MiB` 显存**（`P=2 @ 32K` 空闲显存 **`1,391 → 1,963 MiB`**，`P=1` **`4,443 → 5,015 MiB`**），直接解锁 `q5-prod`（`P=2×512K FP16`）将 `--kv-resident` 从 **`32768 → 49152`（+50% 零缺页驻留窗）**且维持 **10,240/10,240 专家 100% 驻显存 + `1,011 MiB` 空闲显存**；双路 46.3K 并发（`pair4_42k_t10`）从 `118.7 MiB` 主机内存读降至 **`0.0 MiB`（`100.00%` VRAM 命中，0 miss）**，解码提速 **`158.1 → 179.2 tok/s (+13.3%)`**！
>     - **0-ULP Wave64 融合 QSA Decode（`gfx906_qsa_dec_fused.cuh` + `gfx906_qsa_attn_f16.cuh`，`STRATA_QSA_DEC_FUSED=1`）**：融合 `qsa_dec_q_post`、`qsa_dec_kv_post` 与 `gfx906_attn_merge_v2_gated_q8_kernel<8>`（11 个新核 `VGPR=20–48, 0 B spill`；`qsa_dec_fused_parity` **38/38 0-ULP PASS**；`STRATA_BIT_EXACT=1` 端到端贪心 100% 逐字一致），独立 A/B `short24 +2.01% (-1.48% ms/r)`、`long8 -2.09% ms/r`、`suite7 +6.41%`。
>     - **无损预填充优化（`gfx906_prefill_hc.cuh`，`STRATA_PF_FUSE_HC_SILU=1` + 免 dead `m.mixed` + 16-bit DF2 Tap + PLE Layer-0 异步预传）**：6 个融合 HC 核（`VGPR=41–64, 0 B spill`）+ 2 个 16-bit DF2 Tap 核（`VGPR=13, 0 B spill`），`hip_gr_upmix_parity --max-t 8192` **0 failures**（`hc_write+down` `1.15× @ 4K` / `1.22× @ 8K`），端到端预填充 41.4K **`2,102.2 → 2,133.8 tok/s (+1.50%, hc down+silu -23.7%)`**、200.3K **`1,980.6 → 2,002.2 tok/s (+1.09%, -1.09 s, hc down+silu -24.3%)`**。
>     - **配对总榜（`strata.last_good e557aa4f3` vs Stage Q4-13，隔离 `:8089`）**：**`short24 200.46 → 205.56 tok/s (+2.54%, 12.77 → 12.53 ms/r)`**、**`long8 196.11 → 213.82 tok/s (+9.03%)`**、**`suite7 264.59 → 267.04 tok/s (14.82 → 14.45 ms/r, -2.54%, 30K pp 2,068.4 → 2,099.3 tok/s)`**、**`18K/79K/169K` 长文聚合解码 `178.25 → 186.42 (@32K, +4.58%) → 190.34 tok/s (@48K, +6.78%)`**（169K pp **`1,992.1 → 2,018.2 tok/s (-1.10 s)`**，169K 二轮纯解码 **`174.60 → 203.10 tok/s (+16.32%)`**）、**`P=2` 并发贪心 `212.69 → 218.70 tok/s (+2.83%)`**、双路 46.3K **`0` KV 缺页 / `+13.3%`** 解码。另含 `STRATA_SOLO_DF2_DEFER=1`（默认开）、Linux HIP 弹性 KV 修复（`--kv-grow` 实测 0 fault）与上游 serve 维护修复（38/38 unittest PASS）；实测负收益/权衡项（`STRATA_KV_EARLY_PF=0`、`STRATA_PREFILL_YIELD_TOKENS=0`、`STRATA_DF2_DINKELBACH=0`）均保留 opt-in 默认关闭（见 §3.8 & §8.1.11）。
>   - **Stage Q4-12（`mi50-stage-q4-12`，相对 Stage Q4-11 `0b32df1c1` 100% 数学无损提速，27 组热核全部 `0 B` spill，`+0 B` 模型显存）**：
>     - **方案 1 — ICLR 2025 无损最优 Block Verification（Sun et al. `arXiv:2403.10444`，`STRATA_DF2_BLOCK_VERIFY=1`）**：在 `spec_prob.hpp` 与 `sampler.cu`（两阶段 `spec_verify_dist_kernel` + `spec_block_verify_kernel`，仅 `19–32 VGPR / 0 B spill`）实现跨窗口联合验证与窗口互不相交 Philox 计数器（`spec_bv_draft_counter` / `spec_bv_accept_counter`），精确枚举误差 **`<= 5.55e-17`**、`spec_prob_test` **79/79**、`spec_verify_parity` 开关双测 **1,296/1,296 行 0 mismatch**。热均衡 `ABCCBA` 大样本（同 `quantmind_unc`, `DT=0.75`，每组 ~23,000 tok）纯 Block Verification 净提速：**`short24 +2.36%`（`+2.91% tok/rnd`）、`long8 +1.14%`（接受率 `+2.52pp`）、`suite7 +0.70%`（`+1.59% tok/rnd`）**。
>     - **方案 2 — 去审查对齐草稿模型 `quant-mind/Qwen4-35B-A3B-Dflash2-Uncensored-Agent`（`213 MiB` `q4_0-selq4`）+ `STRATA_DF2_PROB_DT=0.75`**：三方同台（`DT=1.0`）全线击败 `OceanZ`（`short24 +1.40%`、`long8 +7.55%`、`suite7 +3.32%`；`BlackwellBoy BE` 在 `short24` 与代码/JSON 落后）。配合 `DT=0.75` + `BV=1`，**热均衡 `ABCCBA` 2× 合并（每臂 48 题 `short24` + 16 题 18K `long8` + 14 题 `suite7`）全线胜出 Q4-11 基线**：**`short24 195.60 → 198.74 tok/s (+1.61%)`**、**`long8 190.18 → 197.98 tok/s (+4.10%, p1=198.01 / p2=197.95)`**、**`suite7 253.87 → 269.83 tok/s (+6.29%, 4.042 tok/rnd)`**；`P=2` 并发贪心 **`+4.43%`**、双路 42K **`+1.88%`**。
>   - **Stage Q4-11（`mi50-stage-q4-11`，相对 Stage Q4-10 `ef7e9bfe7` 配对提速，26 组 298 核全部 `0 B` spill，`+0 B` VRAM）**：
>     - **GPU `STRATA_VERIFY_PROFILE=1` 整步压榨（`T=8` verify 窗口）**：短文 `17.35 →` **`16.94 ms (-2.4%)`**（突破 `17 ms` 关口）、32K `18.88 →` **`17.90 ms (-5.2%, -0.98 ms)`**（突破 `18 ms` 关口）、**150K `23.25 → 20.52 ms (-11.74%, -2.73 ms)`**（墙钟 `25.05 → 22.10 ms/rnd, -11.78%`；其中 10 层 `QSA scores+topk` `2.972 → 1.281 ms (-56.9%)`，`QSA attention` `1.144 → 0.909 ms (-20.5%)`）
>     - **超长上下文预填充与 CLI 贪心解码（同 `OceanZ` 草稿包）**：32K Prefill `2,184.8 →` **`2,219.4 tok/s (+1.59%)`**、**150K Prefill `76.86 → 74.62 s (-2.24 s, 1,990.8 → 2,050.5 tok/s, +3.00%)`**；CLI 128-tok 贪心解码短文 `160.63 →` **`178.23 tok/s (+10.96%)`**、32K `149.45 →` **`171.70 tok/s (+14.89%)`**、150K `143.84 →` **`164.01 tok/s (+14.02%)`**（三档接受率均高于基线）
>     - **隔离 `:8089` HTTP 端到端配对（`q5-prod` 512K 流式配置）**：`short24` 单轮 **`12.47 → 12.07 ms/rnd (-3.23%)`**（24 题接受率 `12–12` 持平）、`long8` 18K **`14.12 → 13.24 ms/rnd (-6.23%)`**、`suite7` **`15.30 → 14.58 ms/rnd (-4.68%)`**（30K 预填充 `2,033.4 → 2,064.3 tok/s (+1.52%)`、`30K 贪心 233.4 → 273.7 tok/s (+17.3%)`）；**79K** 预填充 `-713 ms (+1.85%)` / 解码 `+2.36% (-4.02% ms/r)`、**169K** 预填充 **`-2.48 s (+2.91%)`** / 解码 **`144.44 → 156.02 tok/s (+8.02%, 二轮 +31.6%)`**；`P=2` 并发 `pair1` `+9.61%`、双路 42K `-6.08% ms/r`
>   - **Stage Q4-10（`mi50-stage-q4-10`，相对 Stage Q4-9 `ee6691459` 配对提速）**：
>     - **纯引擎端到端配对（同原版 `RadixArk` 草稿包，`temp=1.0, top_p=0.95` 32 题 8,192 tok/臂）**：**`170.81 → 190.76 tok/s (+11.68%)`** — 短对话 24 题 **`166.07 → 189.05 tok/s (+13.84%)`**（`14.44 → 12.87 ms/rnd, -10.87%`）、18K 长对话 8 题 **`186.83 → 196.07 tok/s (+4.95%)`**（`16.89 → 14.21 ms/rnd, -15.87%`，流式 KV 内存读量 **`155.9 MiB → 0.0 MiB`**, `100.00%` 显存命中）
>     - **纯引擎 `suite7` 7 场景配对（同原版 `RadixArk`，7/7 全胜）**：**`212.48 → 258.08 tok/s (+21.46%)`**，单轮 **`16.89 → 15.07 ms/rnd (-10.78%)`**（`code_py 332.7` / `think_math 336.8` / `30K agent T3 329.5 tok/s`）
>     - **叠加无损 `OceanZ` WiSE-FT 524K DFlash2（同 `213 MiB` 显存，`conf=0.30` 实测最优）**：日常 `temp=1.0` 32 题突破 **`202.09 tok/s`**（短 24 题 **`198.81 tok/s`** / 18K 长 8 题 **`212.62 tok/s`**，接受率 `59.65% / 66.46%`）；`suite7` 综合 **`266.08 tok/s (+25.23% vs Q4-9)`**（JSON **`344.0`** / 思考数学 **`333.2`** / Python **`324.3`** / 中文散文 **`237.9`** / 30K Agent T1 **`208.5`** / 30K 贪心 **`306.4 tok/s`**）；`P=2` 并发 **`175.41 → 194.42`（纯引擎 `+10.84%`）→ `206.48 agg tok/s`（+OceanZ `+17.71%`）**
>   - **Stage Q4-9（`mi50-stage-q4-9`，相对 Stage Q4-8 `v2` 配对提速）**：
>     - **30K HTTP 预填充**：`1,966.4 →` **`2,043.4 tok/s (+3.92%)`**（16K CLI chunk `2,059.3 →` **`2,145.3 tok/s (+4.18%)`**，TTFT `-315 ms`）
>     - **官方推荐 `temp=1.0, top_p=0.95` 32 题大样本配对（8,192 tok/臂）**：**`154.92 → 171.40 tok/s (+10.64%)`** — 其中短对话 24 题 **`152.90 → 170.89 tok/s (+11.77%)`**（`15.37 → 14.37 ms/rnd, -6.49%`）、18K 长对话复用 8 题 **`161.32 → 172.93 tok/s (+7.20%)`**（`17.88 → 16.61 ms/rnd, -7.10%`）
>     - **7 场景 `suite7` 配对（7/7 全胜零回退）**：全 7 场景汇总 **`202.85 → 217.13 tok/s (+7.04%)`**、单轮耗时 **`18.65 → 17.24 ms/round (-7.53%, -1.41 ms/rnd)`**；贪心 4 场景汇总 **`242.88 → 259.11 tok/s (+6.68%)`**（JSON **`298.4`** / 数学 **`292.2`** / Python **`273.9`** / 30K 贪心 **`203.0 tok/s`**）
>     - **`P=2` 并发配对（`temp=1.0`, 1,536 tok）**：**`194.08 → 206.93 agg tok/s (+6.62%)`**（批窗口 `24.49 → 22.55 ms/window, -7.92%`，批量 DFlash2 emit `2.37 → 1.82 ms, -23.2%`），DFlash2 FP16 Ring 净省 **`-9 MiB` (`P=1`) / `-18 MiB` (`P=2`)** 显存（`242 → 233 MiB`）
>   - **Stage Q4-8 `v2`（`faa648c30` + `80efe5201`）历史配对基线**：贪心 4 场景汇总 `218.12 → 240.85 tok/s (+10.42%)`，全 7 场景单轮 `21.00 → 18.88 ms/round (-10.08%)`，`temp=1.0` 32 题 `146.80 → 154.67 tok/s (+5.36%)`。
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
| **`UD-Q6_K_XL`** | **`28.36 GiB`** | 复用 `BF16` (`39 GiB`) / `Q8_0` (`21 GiB`) | **`24.61 GiB`** (`40L 全 Q6_K`) | **`Q8_0` (`515 MiB`)** | **`2,519 MiB` (`48K`) / `1,557 MiB` (`96K FP16`) / `1,491 MiB` (`192K INT8`)** | **单路最高精度甜点 (`--preset q6-512k` / `q6-512k-i8`)**：`P=1` 全 `10,240` 专家常驻，速度几乎持平 Q5（见 §3.11） |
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

### 3.5 Stage Q4-9：Verify + DFlash2 + Prefill + QSA 全链路深度优化（`mi50-stage-q4-9`，17 组 248 核全部 `0 B` spill）

在 Stage Q4-8 `v2` 基础上，Stage Q4-9 针对剩余热点进行了 5 项独立可关闭（全默认开启、`gfx906_*.cuh` 隔离）的底层优化（完整脚本与 JSON 归档于 `docs/bench-results/2026-12-08-mi50-stage-q4-9/`）：

#### 3.5.1 Stage Q4-9 核心内核突破与 17 组 ELF 0-Spill 审计

| 优化项 / 隔离 `.cuh` / 开关 | 保护核数 | VGPR | SGPR | Spill | MI50 实测收益与数值校验 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **OPT-2**：`gfx906_q80_soa64_splitk.cuh`<br>(`STRATA_Q8_SOA64_OUT=1`) | `12` | `24–34` | `32–60` | **`0 B`** | 中等行宽 `out-proj` (`2048×4096`) 启用 `KS=16 (T<=2) / KS=8 (T>=3)` Split-K；40L `out-proj` `T1 -5.3%` / `T4 -15.1%` / `T6 -27.7%` / **`T8 1.236 → 0.877 ms (-29.0%, -0.359 ms/win)`**；`mmvq_multi_parity` 0 失败 |
| **OPT-2B.1**：`gfx906_hc_q8_soa.cuh`<br>(`STRATA_HC_Q8_SOA64=1`) | `32` | `36–69` | `33–100` | **`0 B`** | 启动期原位 GPU 重排 162 个 HC `Q8_0` 矩阵（`344.2 MiB, +0 B` 显存），Wave 均匀双缓冲 `s_load_dwordx16` + 分层 Split-K；40L `hc_down+up` **`T1 -24.8% (-0.457 ms)` / `T4 -23.5%` / `T8 3.578 → 2.843 ms (-20.5%, -0.735 ms/win)`**；`fused_gr_bench` 0 差异，16K+48 tok 100% 逐 token 一致 |
| **OPT-2B.2**：`gfx906_bf16_router.cuh` + `verify_kernels.cu`<br>(`STRATA_BF16_W64_V2=1`) | `64 + 2` | `13–63` | `16–56` | **`0 B`** | 多 Wave Split-K Wave64 BF16 Router + O(1) 64-bit LDS 位图 & Wave64 DPP 扫描 `r906_route_and_plan_256x8`（0 `ds_bpermute`）；40L Router `T8 0.639 → 0.427 ms (-33.2%)`、10L Indexer `T8 -17.9%`、40L `route_and_plan` `T8 0.441 → 0.353 ms (-20.0%)`；FP64 误差 `1.58e-7`，160/160 plan 逐位一致 |
| **OPT-3A**：`gfx906_dflash2.cuh`<br>(`STRATA_DF2_Q4_SOA64=1`) | `37` | `21–41` | `23–97` | **`0 B`** | DFlash2 Q4_0 64-row SoA 多 Wave (`NW=8/4`) + 4 列批量 SMEM + 并行列 LDS/Split-K 归约；全 P1 GEMM 轮 **`0.800 → 0.536 ms (-33.0%)`**（`gp 12288×2048` `-43.2%`，`down` `-43.2%`，`gp P=2` `-42.3%`）；`dflash2_q4_parity` 40/40 PASS，固定窗 128/128 token 逐位一致 |
| **OPT-3B**：`gfx906_dflash2.cuh` + `dflash2.cpp`<br>(`STRATA_DF2_RING_FP16=1`, `STRATA_DF2_ATTN_CHUNK=64`) | `13` | `9–127` | `21–84` | **`0 B`** | FP16 KV Ring 存储（与原 `attn_part_gfx906` `ck=128` `0/16384` 严格逐位一致）+ `uint4` 128-bit 读取 + Wave 内 4×4 `bpermute`/`ds_write_b64` `Vt` 转置 + 64-key 分块（2.2 blocks/CU）；5L 注意力 `nctx=64..2047` **`-50% ~ -65%`**（`2047`: `0.453 → 0.226 ms`）；合并 OPT-3A+3B 实测 DFlash2 图化单轮 **`1.952 → 1.516 ms (-22.3%)`**（16K `2.069 → 1.617 ms, -21.8%`），净省 **`-9 MiB` (`P=1`) / `-18 MiB` (`P=2`)** 显存 |
| **OPT-4**：`prefill.cpp` + `generate.cpp`<br>(`STRATA_PF_LAST_KV_ONLY=1`) | — | — | — | — | 无需最终残差 `R`（无 MTP / dump）且末层为 QSA 时，`blk.39` 在完成 `kv_append` + `indexer_append` 后精确早退（数学 100% 逐位无损，保留 `block-input` tap）；16K 生产参数预填充 **`7,955.5 → 7,636.8 ms (+4.18%, 2,145.3 tok/s)`**，TTFT **`-315 ms`**；30K HTTP 预填充 **`1,966.4 → 2,043.4 tok/s (+3.92%)`** |
| **OPT-5**：`gfx906_qsa_select.cuh` + `prefill/kernels.cu`<br>(`STRATA_QSA_SCORES_GFX906=1`) | `4 + 1` | `33–38` / `123` | `35–48` / `70` | **`0 B`** | 消除 `block_scores_multi_kernel` `48 B` spill（拆分共享键/常索引解包 `QsaScoreRows` + 纯 ALU Wave64 DPP 归约 + `nt_load`），10L `32K nq=1/4/8` **`-42.9% / -29.1% / -22.1%`**（`0.661 → 0.515 ms`）；`gdn_chunk_scan_gfx906_kernel` 经 `readfirstlane(w)` + `ScalarBuf` + `kac/kbc` 拆分彻底清零 `40 B → 0 B` spill（`352 → 354 ms` 无退化）；`elf-audit-gfx906.py` 扩展至 **17 组 248 核全部 `0 B` spill 门禁** |

#### 3.5.2 Stage Q4-9 端到端配对 A/B（`strata.last_good` = Stage Q4-8 `v2` vs Stage Q4-9，隔离 `:8089`）

1. **官方推荐 `temp=1.0, top_p=0.95` 固定种子配对 + `P=2` 并发配对**：

| 套件 | `last_good` (Q4-8 `v2`) | **Stage Q4-9** | `tok/s` 变化 | 单轮 / 窗耗时变化 | 接受率 / 校验 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`short24`**（24 题, `temp=1.0`, 6,144 tok） | `152.90 tok/s` (`15.37 ms/r`) | **`170.89 tok/s` (`14.37 ms/r`)** | **`+11.77%`** | **`-6.49%` (`-1.00 ms/r`)** | `55.86% → 57.43%` |
| **`long8`**（18K 复用 8 题, `temp=1.0`, 2,048 tok） | `161.32 tok/s` (`17.88 ms/r`) | **`172.93 tok/s` (`16.61 ms/r`)** | **`+7.20%`** | **`-7.10%` (`-1.27 ms/r`)** | `62.70% → 62.04%` |
| **日常 `temp=1.0` 32 题合计**（8,192 tok/臂） | **`154.92 tok/s`** | **`171.40 tok/s`** | **`+10.64%`** | — | 零精度/接受率退化 |
| **`P=2` 双路并发**（`temp=1.0`, 2 对×2 路, 1,536 tok） | `194.08 agg tok/s` (`24.49 ms/win`) | **`206.93 agg tok/s` (`22.55 ms/win`)** | **`+6.62%`** | **`-7.92%` (`-1.94 ms/win`)** | DFlash2 emit `2.37 → 1.82 ms`，0 错误 |

2. **7 场景 `suite7` 配对 A/B（7/7 全项提速，无一退化）**：

| 场景 | Q4-8 `v2` (`tok/s`) | **Q4-9 (`tok/s`)** | `tok/s` 变化 | Q4-8 `v2` `ms/r` | **Q4-9 `ms/r`** | `ms/r` 变化 | 30K Prefill / 校验 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `code_py_greedy` | `259.80` | **`273.90`** | **`+5.43%`** | `19.91` | **`18.50`** | **`-7.05%`** | — |
| `json_edit_greedy` | `266.50` | **`298.40`** | **`+11.97%`** | `21.59` | **`20.11`** | **`-6.86%`** | — |
| `think_math_greedy` | `265.80` | **`292.20`** | **`+9.93%`** | `19.86` | **`18.45`** | **`-7.07%`** | — |
| `zh_prose_t07` | `168.50` | **`174.70`** | **`+3.68%`** | `16.66` | **`14.77`** | **`-11.31%`** | — |
| `agent_22k_t1_temp06` (30K) | `174.80` | **`193.40`** | **`+10.64%`** | `18.42` | **`17.19`** | **`-6.69%`** | **`1,966.4 → 2,043.4 tok/s (+3.92%)`**, `keys=True×3` |
| `agent_22k_t2_reuse` (30K) | `150.90` | **`161.30`** | **`+6.89%`** | `16.88` | **`15.80`** | **`-6.40%`** | — |
| `agent_22k_t3_greedy` (30K) | `198.20` | **`203.00`** | **`+2.42%`** | `19.87` | **`18.41`** | **`-7.35%`** | wall `18.41 → 17.77 s` |
| **7 场景汇总 / 贪心 4 场景汇总** | **`202.85` / `242.88`** | **`217.13` / `259.11`** | **`+7.04%` / `+6.68%`** | **`18.65`** | **`17.24`** | **`-7.53%`** | **`flash_next` 跨几何编译通过** |

### 3.6 Stage Q4-10：五大维度开放式深度突破（`mi50-stage-q4-10`，23 组 292 核全部 `0 B` spill）

在 Stage Q4-9（`ee6691459`）基础上，通过实测 `VERIFY_PROFILE`、HBM2 实测带宽核算与 `llvm-objdump` 反汇编，跨微架构 ISA / 零损数据布局 / 异步流水 / 无损投机模型 / 流式 KV 五大维度证伪 7 条死胡同后，成功落地 4 项引擎底层突破（全部独立 `gfx906_*.cuh` + 默认开启可关闭开关 + `+0 B` 显存）与 1 项新一代无损 DFlash2 草稿模型升级（完整归档于 [`docs/bench-results/2026-12-12-mi50-stage-q4-10/`](bench-results/2026-12-12-mi50-stage-q4-10/README.md)）：

#### 3.6.1 Stage Q4-10 核心内核突破与 ELF 0-Spill 审计（总计 23 组 292 核全部 `0 B` spill）

| 突破项 / 隔离 `.cuh` / 开关 | 保护核数 | VGPR | SGPR | Spill | MI50 实测收益与数值校验 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **B1**：`gfx906_moe_kquant_soa64.cuh`<br>(`STRATA_MOE_KQUANT_SOA64=1`, `+0 B` VRAM) | `8 + 2` | `54–64` / `23–25` | `78–100` / `14` | **`0 B`** | 启动期 GPU 原位将全部 10,240 个 `Q5_K`（32L GU）与 `Q6_K`（8L GU + 40L Down）专家重排为 64-row SoA 瓦片；微基准 `Q6_K` Down 达 **`833.7 GB/s`（95.1% HBM2 物理极限！）**、GU **`690.3 GB/s`**；实模 `T8` 整步 **`21.81 → 18.19 ms (-3.62 ms)`**；`native_grouped_parity` 0 失败，128/128 贪心逐 token 一致 |
| **B2**：`gfx906_q80_soa64_splitk.cuh`<br>(`STRATA_Q8_SOA64_WIDE_NW=1`, `STRATA_Q8_SOA64_OUT_HIER=1`) | `16 + 8` | `24–33` / `25–34` | `28–48` / `32–48` | **`0 B`** | 宽稠密 `Q8_0` (`GDN qkv`, `QSA q`) CTA 内 `NW=2` Split-K + `n_out=2048` `out-proj` 分层 Split-K (`AS1` + hoisted `AS4`)；微基准 `T8: 2.210 → 1.368 ms (716.8 GB/s)`；实模 `T8: 18.19 → 17.40 ms (-0.79 ms)`；`mmvq_multi_parity` 0 bits diff |
| **B3**：`gfx906_gdn_ab.cuh`<br>(`STRATA_GDN_AB_W64=1`) | `8` | `22–42` | `28–30` | **`0 B`** | 30L BF16 `gdn_ab` 改为 256T Wave64 单次非时序读 (`AS1 slc`) 跨 `T=1..8` 共享权重 + 纯 FP32 DPP 归约；30L `gdn_ab` `T1: 0.267 → 0.159 ms (-0.108 ms)`、`T8: 0.380 → 0.296 ms (-0.084 ms)`；`max|dg|=9.5e-6, max|db|=2.1e-6` |
| **B4**：`gfx906_kv_stream.cuh` + `kv_stream.cu` + `layer.cpp` + `conversation_snapshot.cpp`<br>(`STRATA_KV_IDENTITY_PREMAP=1`, `STRATA_KV_RESOLVE_FAST=1`, `STRATA_KV_RESTORE_PREWARM=1`) | `2` | **`21–21`** | `65–65` | **`0 B`** | 根除流式 KV (`--kv-resident 32768`) 在 `<=32K` 上下文因 `page_table=-1` 引发的全量 PCIe 冷缺页：恒等预映射（`ctl[1]=-1` 哨兵兼容 `copy_residency`）+ $O(1)$ 零表访存快路径 + 4B 对齐 `I32x4a4`（兼容 `cap=2051`）Wave64 DPP 完整回落扫描 + `<=32K` 会话恢复一次 `+14 ms` bulk DMA 预热。32K 流式 `kv-resolve` **`T1 0.603→0.089 ms (-6.8×)` / `T4 0.944→0.145 ms (-6.5×)` / `T8 1.798→0.210 ms (-8.6×, -1.59 ms)`**，`T8` 整步 `20.66→18.99 ms (-1.67 ms)`；`kv_stream_parity` 4 格式 1,224 批 0 失败、`kv_stream_resolve_groups` 8/8 逐位 PASS、32K 与 `32K>20K` 强逐出 80/80 贪心逐 token 一致 |
| **B5**：`OceanZ/Qwen4-35B-A3B-DFlash2`<br>(`DF2_MODEL=auto`, `DRAFT_CONF=0.30`) | — | — | — | — | 同为 `213 MiB q4_0-selq4` 与 100% 无损概率拒收采样（`STRATA_DF2_PROB=1`），在 `short24`、`long8`、`suite7` 与 `P=2` 上全面击败原版 `RadixArk`、`incoai` 与 `dari-ai/Agent` |

#### 3.6.2 Stage Q4-10 端到端配对 A/B（隔离 `:8089`, `CONV_SPILL_MIB=0`, `q5-prod` 512K 流式配置）

1. **纯引擎累计收益（`strata.last_good` = Q4-9 `ee6691459` vs Q4-10，严格固定同一原版 `RadixArk` 草稿包）**：

| 测试套件 | Stage Q4-9 (`RadixArk`) | **Stage Q4-10 (`RadixArk`)** | `tok/s` 变化 | `ms/round` 变化 | 显存 KV 命中率 / 校验 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`short24`**（24 题, `temp=1.0`, 6,144 tok） | `166.07 tok/s` (`14.44 ms/r`) | **`189.05 tok/s` (`12.87 ms/r`)** | **`+13.84%`** | **`-10.87%` (`-1.57 ms/r`)** | `99.77% → 100.00%` (`0.0 MiB` RAM) |
| **`long8`**（18K 复用 8 题, `temp=1.0`, 2,048 tok） | `186.83 tok/s` (`16.89 ms/r`) | **`196.07 tok/s` (`14.21 ms/r`)** | **`+4.95%`** | **`-15.87%` (`-2.68 ms/r`)** | **`97.65% → 100.00%` (`155.9 → 0.0 MiB`)** |
| **日常 `temp=1.0` 32 题合计**（8,192 tok/臂） | **`170.81 tok/s`** | **`190.76 tok/s`** | **`+11.68%`** | — | 零接受率退化 |
| **`suite7` 全 7 场景汇总**（3,306 tok） | `212.48 tok/s` (`16.89 ms/r`) | **`258.08 tok/s` (`15.07 ms/r`)** | **`+21.46%`** | **`-10.78%` (`-1.82 ms/r`)** | **7/7 全胜**（`code 332.7`, `math 336.8`, `30K T3 329.5`） |
| **`P=2` 双路并发**（`temp=1.0`, 4 路/2 对, 1,024 tok） | `175.41 agg tok/s` | **`194.42 agg tok/s`** | **`+10.84%`** | — | `100.00%` VRAM hit, 0 错误 |

2. **四款 DFlash2 草稿模型同引擎 (`strata.b4`) 无损横评与 `suite7` 终极成绩（`conf=0.30` 校准最优）**：

| DFlash2 草稿包（`213 MiB q4_0-selq4`） | `short24` (`temp=1.0` / acc / AL) | `long8` 18K (`temp=1.0` / acc / AL) | **32 题综合** | `suite7` 汇总（JSON / 散文 / 30K T1） | `P=2` 并发 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `RadixArk` 原版 (Dec 4) | `187.86` / `55.45%` / `2.38` | `191.87` / `59.82%` / `2.75` | `188.84` | `258.08` (`322.4` / `174.6` / `197.3`) | `194.42 agg` |
| `incoai` (Dec 8) | `187.11` / `48.28%` / `2.51` | `196.47` / `56.76%` / `2.94` | `189.37 (+0.28%)` | — | — |
| `dari-ai/Agent` (Dec 10) | `192.46` / `58.69%` / `2.45` | `193.63` / `62.89%` / `2.73` | `192.75 (+2.07%)` | — | — |
| **`OceanZ` (Dec 10, WiSE-FT 524K)** | **`198.81` / `59.65%` / `2.55`** | **`212.62` / `66.46%` / `3.11`** | **`202.09 (+7.02%)`** | **`266.08`** (**`344.0`** / **`237.9`** / **`208.5`**) | **`206.48 agg`** |

> **`OceanZ` 无损 `--draft-conf` 扫参验证**：`0.20`（`short24 191.96 / long8 197.82`）< **`0.30`（`198.81 / 212.62`，双项严格最优）** > `0.35`（`193.93 / 197.19`）；生产默认维持 `DRAFT_CONF=0.30`，并通过 `DF2_MODEL=auto|oceanz|radixark|dari|incoai` 自动优先 `OceanZ`（缺失平滑回退 `RadixArk`）。

### 3.7 Stage Q4-11：QSA 全链路（Top-K / Scorer / Native FP16 `v_dot2` 注意力）与 Layer-1 PLE 深度融合（`mi50-stage-q4-11`，26 组 298 核全部 `0 B` spill）

在 Stage Q4-10（`ef7e9bfe7`）基础上，借鉴 `engine-tuning-kit` 提出的“多阶段 ABBA 随机交错快筛 + AMDHSA ELF 审计自动化”方法论（落地为 [`deploy/mi50/kernel-iter-mi50.py`](../deploy/mi50/kernel-iter-mi50.py)），针对 QSA 长上下文瓶颈（`scores+topk`、`FP16` 解码注意力）与 Layer-1 PLE 零碎启动瓶颈，完成 4 项独立 `.cuh` 内核突破（全部默认开启、提供独立关闭环境变量、`+0 B` 显存、`flash_next` + 非 `gfx906` 跨目标编译通过），完整脚本与原始 JSON 归档于 [`docs/bench-results/2026-12-16-mi50-stage-q4-11/`](bench-results/2026-12-16-mi50-stage-q4-11/README.md)：

#### 3.7.1 Stage Q4-11 核心内核突破与 ELF 0-Spill 审计（总计 26 组 298 核全部 `0 B` spill）

| 突破项 / 隔离 `.cuh` / 开关 | 保护核数 | VGPR | SGPR | Spill | MI50 实测收益与数值校验 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Q4-11.1a**：`gfx906_qsa_topk.cuh`<br>(`STRATA_QSA_TOPK_GFX906=1`, 关: `=0` / `STRATA_TOPK_OLD=1`) | `1` | `42` | `100` | **`0 B`**<br>(`37.1 KB` LDS) | 单启动、零全局暂存、100% 逐位一致的自适应 Wave64 Top-K（取代 7 启动 70 launches/step 的 `split`）：Path 0 (`n_kv<=width`) 直接写恒等索引；Path 1 (`nb<=4096`) 单次 16B 合并读入 LDS + 4 路私有化基数 + DPP 有序输出；Path 2 (`nb>4096`) 2-pass BF16 采样下界 + 无屏障 4×`float4` 原生 FP32 `f > lb_f` 扫描 + Case 1/2/3 核内精确回落。10L ABBA **10/10 胜，`0.3568×` 几何均值**（`s38_q4 139→25 µs`、`k150_q8 921→364 µs`、`k500_q8 1602→648 µs`）；`qsa_topk_parity --selftest` **18/18 (54/54 分布) 100% 逐位 PASS**（解码 `3.7×–24.3×`、预填充 64q@524K **`33.1×`**） |
| **Q4-11.1b**：`gfx906_qsa_select.cuh`<br>(`STRATA_QSA_SCORES_GFX906=1`, 关: `=0` / `STRATA_BIT_EXACT=1`) | `4` | `36–47` | `40–48` | **`0 B`** | 全 4 路评分核（`multi` / `slots` / `slot_groups` / `rows`）升级为 **4-Head 纯 DPP Reduce-Scatter** + 单次 `shfl_xor(16)` + 并行 ReLU + 2-DPP 头求和、`512T × 120 CTAs`（`2 CTAs/CU = 16 Wave64/CU`，消除 Stage Q4-9 的 240-CTA 尾波）及无分支 2-block-at-a-time 非时序 (`slc`) 键复用。10L ABBA **9/9 胜，`0.4836×` 几何均值**（`k72_q4 578→255 µs`、`k150_q8 2077→814 µs`，`rms=4.4e-8`）；`qsa_select_bench` 150K 4q 达 **`48.3 µs (398 GB/s)`**（基线 `149.8 µs`） |
| **Q4-11.2**：`gfx906_qsa_attn_f16.cuh` + `qsa_decode_attn.cu`<br>(`STRATA_QSA_ATTN_F16_DOT2=1`, `STRATA_ATTN_MERGE_V2=1` 默认开启) | `2` | `50` | `45` | **`0 B`**<br>(`7.7 KB` LDS) | FP16 LDS `sqh[G][HD]` (4 KB) + 原生 `v_dot2_f32_f16` QK 评分 + DPP 优先 16 路 Reduce-Scatter（仅 1 次 `ds_bpermute` vs 8 次）+ 纯 DPP Softmax & `0xb1` 寄存器配对 `sph_t[CHUNK/2][G]` (`kProbScale=256.0f`) + 原始 `uint16_t` 打包 `v_dot2_f32_f16` V 累加（兼容 `G=8`/`G=12`），叠加 `attn_merge_v2` 默认开启（`0.8511×`, 逐位一致）。10L ABBA **8/8 胜，`0.6722×` 几何均值**（`s38_q4 278→173 µs`、`f2051_q4 815→564 µs`、`f2051_q8 1158→873 µs`，`rms<=1.74e-5`）；`stage12_multislot_parity` `slots fp16` 5/5 逐位 PASS，`DOT2=0` 下 `qsa_merge_daily_parity` 1172/1172 逐位 PASS |
| **Q4-11.3**：`gfx906_ple_postops.cuh` + `native_ple_postops.cu` + `verify.cpp`<br>(`STRATA_PLE_GFX906=1`, `STRATA_DF_PLE=1` 默认开启) | `3` | `28–32` | `20–46` | **`0 B`** | 融合 Layer-1 PLE 5 个门控/归一化核为 1 个 `gfx906_ple_gate_norm_kernel`（独立 4 槽 `s_wk/s_wq/s_wd/s_wg` 规约杜绝 LDS WAR 竞争）+ 融合膨胀卷积/SiLU/残差/9 步历史/快照为 1 个 `gfx906_ple_conv_hist_{batch,slots}` + 合并 BF16 `key/value` 投影为 `bf16_gemv_fp32_mmvf_multi_pair` 并默认开启 `STRATA_DF_PLE=1`。独立 ABBA **4/4 胜，`0.1382×` 几何均值**（`T=4 96→11.9 µs`、`T=8 195→17.4 µs`，`rms<=2.57e-8`）；`verify_batch_parity` 关核/逐位模式 PASS |

#### 3.7.2 GPU 逐阶段 Decode 窗口实测演进（`STRATA_VERIFY_PROFILE=1` + `STRATA_SPEC_T_CYCLE=1,4,8`，`UD-Q5_K_XL sc117`）

| 上下文长度 | 窗口宽度 | `QSA scores+topk` (ms) | `QSA attention` (ms) | `QSA kv-resolve` (ms) | **GPU Verify 整步 (ms)** | **墙钟窗口 (ms/rnd)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Short (`22` tok)** | `T=1` / `T=4` / `T=8` | `0.222→0.093` / `0.263→0.109` / **`0.334→0.130 (-61.1%)`** | `0.385→0.328` / `0.386→0.329` / **`0.413→0.334 (-19.1%)`** | `0.076→0.073` (`T8`) | `9.68→9.50` / `12.71→12.42` / **`17.35→16.94 (-2.4%)`** | `18.82 → 18.44` (`T8`) |
| **32K (`31,849` tok)** | `T=1` / `T=4` / `T=8` | `0.758→0.464` / `0.937→0.509` / **`1.295→0.597 (-53.9%)`** | `0.467→0.403` / `0.777→0.631` / **`1.123→0.891 (-20.7%)`** | `0.077→0.075` (`T8`) | `10.49→10.02` / `13.77→13.08` / **`18.88→17.90 (-5.2%)`** | `20.52 → 19.62` (`T8`) |
| **150K (`153,008` tok)** | `T=1` / `T=4` / `T=8` | `1.032→0.725` / `1.836→0.912` / **`2.972→1.281 (-56.9%)`** | `0.462→0.410` / `0.799→0.642` / **`1.144→0.909 (-20.5%)`** | `2.665→1.852` (`T8`, L2 附带收益) | `11.20→10.66` / `16.31→14.66` / **`23.25→20.52 (-11.74%)`** | **`25.05 → 22.10 (-11.78%)`** |

#### 3.7.3 端到端配对 A/B（Stage Q4-10 `ef7e9bfe7` vs Stage Q4-11，同 `SC117 UD-Q5_K_XL` + `OceanZ` DFlash2）

| 测试套件 | Stage Q4-10 (`last_good`) | **Stage Q4-11** | `tok/s` / Prefill 变化 | `ms/round` 变化 | 校验与备注 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **CLI 贪心 Short (`22` tok, 128 gen)** | `160.63 tok/s` (`55.9%`) | **`178.23 tok/s` (`59.2%`)** | **`+10.96%`** | — | `DOT2=0` 为 `171.45 tok/s (60.3%)` |
| **CLI 贪心 32K (`31,849` tok, 128 gen)** | `149.45 tok/s` (`59.2%`)<br>pp `2,184.8 tok/s` | **`171.70 tok/s` (`67.7%`)**<br>pp **`2,219.4 tok/s`** | **`+14.89%`** dec<br>**`+1.59%`** pp (`-228 ms`) | — | 44/128 前缀精确匹配（与 `DOT2=0` 相同） |
| **CLI 贪心 150K (`153,008` tok, 128 gen)** | `143.84 tok/s` (`63.5%`)<br>pp `1,990.8 tok/s (76.86s)` | **`164.01 tok/s` (`70.0%`)**<br>pp **`2,050.5 tok/s (74.62s)`** | **`+14.02%`** dec<br>**`+3.00%`** pp (**`-2.24 s`**) | — | 30/128 前缀精确匹配（与 `DOT2=0` 相同） |
| **HTTP `short24`** (`:8089`, 24 题 `temp=1.0`) | `190.85 tok/s` (`12.47 ms/r`) | `189.59 tok/s` (**`12.07 ms/r`**) | `-0.66%`（采样波动） | **`-3.23%`** | 单题接受率 `12–12` 精确持平 |
| **HTTP `long8`** (`:8089`, 8×18K `temp=1.0`) | `14.12 ms/r` / pp `2,036` | **`13.24 ms/r`** / pp **`2,046`** | pp 4/4 全胜 | **`-6.23%`** | `100.00%` 显存 KV 命中 |
| **HTTP `suite7`** (`:8089`, 7 场景 3,306 tok) | `15.30 ms/r` / 30K pp `2,033.4` | **`14.58 ms/r`** / pp **`2,064.3`** | pp **`+1.52%`** / 30K 贪心 **`+17.3%`** | **`-4.68%`** | `json 355.7` / `30K T3 273.7 tok/s` |
| **HTTP `79K` / `169K`** (`:8089`, 各 2 轮) | `144.40` / `144.44 tok/s`<br>169K pp `87.67 s` | **`147.81`** / **`156.02 tok/s`**<br>169K pp **`85.20 s`** | **`+2.36%`** / **`+8.02%`**<br>169K pp **`-2.48 s (+2.91%)`** | **`-4.02%`** / **`-3.72%`** | 169K 二轮纯解码 **`140.0 → 184.3 tok/s (+31.6%)`** |
| **HTTP `P=2` 并发** (`:8089`, 双路并发) | `pair1 182.43` / 42K `15.80 ms/r` | **`pair1 199.97`** / 42K **`14.84 ms/r`** | **`+9.61%`** (`pair1`) | **`-6.08%`** (双路 42K) | `+0 B` 显存，0 错误 |

### 3.8 Stage Q4-13：连续 Dense/HC VRAM Slab（+572 MiB → 48K 驻留 KV）、0-ULP 融合 QSA Decode、无损融合 HC Prefill 与并发/投机精细化门禁（`mi50-stage-q4-13`，33 组 332 核全部 `0 B` spill）

在 Stage Q4-12 + 无损 `BF16` Engram（`e557aa4f3`）基础上，分 5 条独立工作流完成系统级优化，每项均在 MI50 真机上逐项通过 **ELF `0 B` spill 门禁**、**GPU 0-ULP 逐位校验** 与 **隔离 `:8089` 配对 A/B**，仅将实测净赢家提升为默认开启（中性/负收益项保留 opt-in 默认关闭并记录完整数据），完整脚本与原始 JSON 归档于 [`docs/bench-results/2026-12-19-mi50-stage-q4-13/`](bench-results/2026-12-19-mi50-stage-q4-13/README.md)：

#### 3.8.1 Stage Q4-13 新增保护内核与 ELF 0-Spill 审计（总计 33 组 332 核全部 `0 B` spill）

| 突破项 / 文件 / 默认开关 | 保护核数 | VGPR | SGPR | Spill | MI50 真机实测结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **P0-1 Dense+HC VRAM Slab**<br>`native_dense.{hpp,cpp}` (`STRATA_NATIVE_DENSE_ARENA=1` 默认开) | — | — | — | — | 492 个矩阵打入 1 个 256B 对齐连续 Slab（`1,770.7 MiB` / 实降 `1,772.0 MiB`），**净省 `+572 MiB` 显存**（`P=2` `1,391→1,963 MiB`，`P=1` `4,443→5,015 MiB`）；162 个 HC Q8_0 SoA64 & 250 个稠密 Q8_0 原位重排全保留；`STRATA_BIT_EXACT=1` 100% 逐字一致；`flash_next` `native_dense_{price,ple_key}_test` 与 `native_dense_hc_default_test` 全通过；**直接解锁 `q5-prod` (`P=2×512K`) `--kv-resident 32768→49152`（维持 `10,240/10,240` 全常驻专家 + `1,011 MiB` 空闲显存）** |
| **P0-2 无损 Prefill + 融合 HC**<br>`gfx906_prefill_hc.cuh` + `prefill.cpp`<br>(`STRATA_PF_SKIP_DEAD_MIXED=1`, `STRATA_PF_DF2_TAP_BF16=1`, `STRATA_PLE_ASYNC_PREUPLOAD=1`, `STRATA_PF_FUSE_HC_SILU=1` 默认开) | `2` (Tap)<br>`6` (HC) | `13`<br>`41–64` | `29`<br>`32–40` | **`0 B`**<br>**`0 B`** | 跳过 `half==0` 死写 `m.mixed` + 直接 16-bit DFlash2 Tap + Layer-0 PLE 异步预传 + Wave64 融合 `write/norm+inject` & `norm+down+SiLU` 直读 Q8_0 SoA64（跳过死写 `xn16` 与 80 次/chunk `hc_bf16_view`）；`hip_gr_upmix_parity --max-t 8192` **0 fail**（`hc_write+down` `1.15× @ 4K` / `1.22× @ 8K`）；端到端 41.4K **`2,102.2→2,133.8 tok/s (+1.50%, hc down+silu -23.7%)`**，200.3K **`1,980.6→2,002.2 tok/s (+1.09%, -1.09 s, hc down+silu -24.3%)`** |
| **P2-1 0-ULP 融合 QSA Decode**<br>`gfx906_qsa_dec_fused.cuh` + `gfx906_qsa_attn_f16.cuh`<br>(`STRATA_QSA_DEC_FUSED=1` 默认开) | `10` (Q/KV)<br>`1` (Merge) | `21–48`<br>`20` | `33–86`<br>`61` | **`0 B`**<br>**`0 B`** | 融合 Q 提取+RMSNorm+RoPE+`q_idx`、K RMSNorm+RoPE+KV append+indexer、及 `attn_merge_v2`+SiLU 门控+Q8_1 量化（每轮少 60 次核启动并消除 `attn_` 显存往返）；`qsa_dec_fused_parity` **38/38 0-ULP PASS**（`DOT2=1/0` & `BIT_EXACT=1`），`verify_batch_parity` & 端到端 `BIT_EXACT=1` 100% 逐字一致；独立 A/B：`short24 +2.01% (-1.48% ms/r)`、`long8 -2.09% ms/r`、`suite7 +6.41%` |
| **P2-2 投机与并发治理**<br>`dflash2.cpp`, `layer.cpp`, `generate.cpp`, `prefill_yield.hpp`, `df2_dinkelbach.hpp` | — | — | — | — | `STRATA_SOLO_DF2_DEFER=1`（**默认开**：3/3 后缀编辑贪心一致、`407.21→409.71 tok/s (+0.61%)`、`suite7 -0.97% ms/r`）；`STRATA_HIP_ELASTIC_KV_FIX=1`（**默认开**：`--kv-grow` 4K→10.4K 实测 0 fault）；`STRATA_PREFILL_YIELD_TOKENS=0`（**opt-in**，`prefill_yield_test` PASS）；`STRATA_DF2_DINKELBACH=0`（**opt-in**，`df2_dinkelbach_test` PASS）；Serve 修复 `#9812/#9850/#9995/#9638`（**38/38** unittest PASS） |
| **P1 异步早期 KV 预取**<br>`gfx906_kv_stream.cuh` + `kv_stream.cu`<br>(`STRATA_KV_EARLY_PF=0` **`gfx906` 默认关闭 opt-in**) | `13` (W64)<br>`2` (Aux) | `21–42`<br>`9–14` | `20–64`<br>`14–27` | **`0 B`**<br>**`0 B`** | `kv_stream_parity` 全 4 格式 **0 fail**、`BIT_EXACT=1` 8K/79K 100% 逐字一致；但 MI50 PCIe 3.0 实测全长反慢（`<=32K +11.3%`、`79K/169K/245K +9.1%..+20.1% ms/r`，根因见 §8.1.11），故在 `gfx906` 默认关闭保留为 opt-in |

#### 3.8.2 Stage Q4-13 最终端到端配对 A/B（`strata.last_good e557aa4f3` vs Stage Q4-13，隔离 `:8089`，`PLE_MODE=bf16` + `QuantMind` + `BV=1, DT=0.75`）

| 测试套件 | `last_good` (`e557aa4f3`, 32K KV) | **Stage Q4-13** | `tok/s` / Prefill 变化 | `ms/round` 变化 | 显存 / KV 命中率备注 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **HTTP `short24`** (`P=1`, 24 题 `temp=1.0`) | `200.46 tok/s` (`12.77 ms/r`) | **`205.56 tok/s` (`12.53 ms/r`)** | **`+2.54%`** | **`-1.90%`** | `vram_free 4,443 → 5,015 MiB (+572)` |
| **HTTP `long8`** (`P=1`, 8×18K `temp=1.0`) | `196.11 tok/s` (`13.76 ms/r`) | **`213.82 tok/s` (`13.72 ms/r`)** | **`+9.03%`** | **`-0.27%`** | `acc 58.56% → 62.50%` |
| **HTTP `suite7`** (`P=1`, 7 场景 3,306 tok) | `264.59 tok/s` (`14.82 ms/r`)<br>30K pp `2,068.4 tok/s` | **`267.04 tok/s` (`14.45 ms/r`)**<br>30K pp **`2,099.3 tok/s`** | **`+0.93%`** dec<br>**`+1.49%`** pp | **`-2.54%`** | `think_math 361.8` / `zh_prose 261.1` |
| **HTTP `18K/79K/169K`** (`P=1`, 同 `32K` KV) | `178.25 tok/s` (`13.48 ms/r`)<br>79K/169K pp `2,065.8 / 1,992.1` | **`186.42 tok/s` (`13.33 ms/r`)**<br>pp **`2,094.7 / 2,017.3`** | **`+4.58%`** dec<br>**`+1.40% / +1.26%`** pp | **`-1.11%`** | 纯内核同口径收益 |
| **HTTP `18K/79K/169K`** (`P=1`, 升级 **`48K`** KV) | `178.25 tok/s`<br>169K T2 `174.60 tok/s` | **`190.34 tok/s`**<br>169K T2 **`203.10 tok/s`** | **`+6.78%`** agg<br>**`+16.32%`** 169K T2 | — | 79K 命中 **`99.05%`**（缺页 `-40.6%`），169K pp **`2,018.2 (-1.10 s)`** |
| **HTTP `P=2` 并发** (`base@32K` vs **`cand@48K`**) | `pair3_greedy 212.69`<br>`pair4_42k` dec `158.1` (`118.7 MiB` RAM) | **`pair3_greedy 218.70`**<br>**`pair4_42k` dec `179.2` (`0.0 MiB` RAM!)** | **`+2.83%`** greedy<br>**`+13.3%`** 46K dec | — | 双路 46.3K **`100.00%` VRAM 命中（0 miss）**，10,240 专家全驻留 + `1,011 MiB` 空闲 |

---

### 3.9 Stage Q4-14：`gfx906` 原生 `sdot4` INT8 KV 全链路（`96K` 常驻 `--preset q5-prod-i8`）与整 Chunk 边界动态 `PREFILL_YIELD`（`mi50-stage-q4-14`，38 组热核全部 `0 B` spill）

在 Stage Q4-13（`5e098232f`）基础上，完成路线图两大 P0 方向：**方向一**补齐 `gfx906` 原生 `sdot4` INT8 KV 全链路（单路/多槽 2-limb 16-bit Decode 注意力 + 24-bit 3-limb Prompt 注意力 + `P=2×96K` 驻留预设 `--preset q5-prod-i8`）；**方向二**实现整 Chunk 边界动态 `PREFILL_YIELD`（`STRATA_PREFILL_YIELD_MODE=chunk`），将 `P=2` 并发长 prefill 下的解码卡顿压降 `85%` 且保持全速预填充。全部脚本与原始 JSON 归档于 [`docs/bench-results/2026-12-19-mi50-stage-q4-14/`](bench-results/2026-12-19-mi50-stage-q4-14/SUMMARY.md)。

#### 3.9.1 ELF 0-Spill 审计（`q4_lite` 38/38 组 & `flash_next` 全部 `0 B` spill）与 Parity 门禁

| 新增保护核组 / 模块 / 默认开关 | 核数 | `q4_lite` VGPR / SGPR | `flash_next` (`G=12`) VGPR / SGPR | Spill | Parity 与微基准实测结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Q4-14 QSA INT8 sdot4 Attn`**<br>`gfx906_qsa_attn_i8.cuh` + `qsa_decode_attn.cu`<br>(`STRATA_QSA_ATTN_I8_SDOT4=1`, `STRATA_GFX906_QSA_SLOTS_I8=1`, `BIT_EXACT=1` 自动关闭) | `2` | `51` / `45–51` | `49` / `42–47` | **`0 B`** | 单路 + `P=2` 多槽 2-limb radix-254（16-bit Q）`v_dot4_i32_i8` + `v_dot2_f32_f16`（`__launch_bounds__(256,4)`，8.66 KB LDS）。`qsa_dec_fused_parity` 4 开关全通过：`normal rel_rms=8.85e-05`、`12× outlier 1.53e-04`（比旧 `dm=3` `1.52e-02` 严 **`100×`**）、`slots==batch` **0-ULP**；`qsa_slots_parity` 16/16、`stage12_multislot_parity` 18/18 INT8 逐位 PASS；`flash_next` `normal=9.64e-05 / outlier=1.60e-04` PASS |
| **`Q4-14 QSA Prompt Attn INT8 sdot4`**<br>`gfx906_qsa_prompt_i8.cuh` + `qsa_prompt_attn.cu`<br>(`STRATA_GFX906_PA_I8_SDOT4=1`, `BIT_EXACT=1` 自动关闭) | `4` | `78–83` / `71–79` | `80–82` / `67–75` | **`0 B`** | 3-limb radix-254 Horner FMA（24-bit FP32 精度）+ 消除 `sph` 16 路 LDS 银行冲突 + `ks[4][33]` 预载（`__launch_bounds__(256,3)`）。`qsa_prompt_attn_parity` **0 失败**：`q4_lite 32K/2048q 21.74 → 19.06 ms (-12.3%, 2.98e-06 vs FP64)`、`1500/1500q 6.00 → 5.27 ms (1.69e-06)`；`flash_next 32K/2048q 26.46 ms` 反超 FP16 (`26.51 ms`) |
| **`Q4-14 QSA INT8 Opt Legacy` / `Prompt Attn` / `KV Q8 Append`**<br>`elf-audit-gfx906.py` 新增 3 组基线护栏 | `6` / `10` / `4` | `41–47` / `74–84` / `8` | — | **`0 B`** | 全量纳入 `elf-audit-gfx906.py`（总计 **38/38 组全部 `Count > 0`, `0 B` spill**）；`kv_stream_parity` / `kv_q8_parity` / `mmvq_multi_parity` / `native_grouped_parity` 均 **0 失败** |
| **整 Chunk 边界动态 `PREFILL_YIELD`**<br>`prefill_yield.hpp` + `generate.cpp`<br>(`STRATA_PREFILL_YIELD_MODE=chunk|tokens|off`, 默认 `auto` 兼容旧开关) | — | — | — | — | `prefill_yield_test` 在 `q4_lite` 与 `flash_next` 均 **`ok`**（涵盖单路 0 开销、`loan_cap`、`MIN_WAIT_MS`、`at_end` 重填保护、`BSTOP` 立即退出与旧 `TOKENS` 兼容） |

#### 3.9.2 方向一精度门禁（NIAH 32K/128K/245K + Teacher-Forced KL）与隔离 `:8089` 配对 A/B（`FP16 48K` vs `INT8 96K`）

- **大海捞针（NIAH，`32K / 128K / 245K` × `15% / 50% / 85%` 深度 = 9 题）**：
  - `INT8 96K`：**`9/9 (100.0% PASS)`**（`272.57 tok/s | 16.46 ms/r`，245K 墙钟 `122.22 s`）
  - `FP16 48K`：**`9/9 (100.0% PASS)`**（`270.36 tok/s | 17.00 ms/r`，245K 墙钟 `122.06 s`）
- **Teacher-Forced KL（透明口径说明）**：
  - 同配置重复性：`FP16_run1 vs FP16_run2 = 0.000000`（`top1 = 100.0%`）。
  - Qwen4-35B-A3B 具有 40 层 256 专家 Top-8 MoE 路由 + 30 层 GDN 递推，纯 FP16 KV 下仅切换 Stage Q4-11 `STRATA_QSA_ATTN_F16_DOT2=0 vs 1`（`rms<=1.74e-5`）就会产生 `32K mean_kl=0.004721 (med=0.000724, top1=95.3%)` 的路由翻转底噪。
  - 在 `32K+76K` 256 token `STRATA_FOLLOW_LOGPOS`（`--no-draft, TOPK=256`）下：**`INT8_sdot4_v2` 全面严于纯 FP32 解码的 `INT8_fp32`**（`32K: top1 97.66%, mean_kl 0.008664 [vs 0.010360], med 0.001767, ppl_ratio 0.9945`；`76K: top1 95.31%, mean_kl 0.011506 [vs 0.012121], med 0.001693, ppl_ratio 1.0079`），中位 KL **`0.0017 < 0.005`**，首 token（GDN 级联前）KL 仅 **`0.00021`**；在 967 token 真实仓库代码/文档 `STRATA_LOGPOS`（49K/82K）下，`FP16_prod vs INT8_sdot4`（`top1 87.80%, mean_kl 0.3456`）同样优于 `FP16_exact vs FP16_prod(DOT2)`（`86.87%, 0.3951`）。

| 测试套件（隔离 `:8089`, `CONV_SPILL_MIB=0`） | `FP16 48K res` | **`INT8 96K res`** | `tok/s` / `ms/r` 变化 | 显存 / 锁页 RAM / KV 缺页实测 |
| :--- | ---: | ---: | ---: | :--- |
| **`short24` 回归校验** (`last_good` vs 新版 `FP16`) | `199.51` (`12.46 ms/r`) | **`206.19`** (`12.43 ms/r`) | **`+3.35%`** / **`-0.26%`** | 默认 `q5-prod` FP16 路径零回归 |
| **`short24`** (`P=1`, 24 题 `temp=1.0`) | `206.19` (`12.43 ms/r`) | `201.07` (`12.66 ms/r`) | `-2.49%` / `+1.91%` | 仍高于 `last_good 199.51 (+0.78%)`；短文 2-limb 增 `+0.23 ms/r` |
| **`long8`** (`P=1`, 8×18K `temp=1.0`) | `198.31` (`13.21 ms/r`)<br>pp `2,044.3` | `195.64` (`13.51 ms/r`)<br>pp **`2,050.3`** | `-1.35%` / `+2.28%`<br>pp **`+0.29%`** | 18K 预填充 INT8 反快；`acc 58.37% vs 58.10%` |
| **`suite7`** (`P=1`, 7 场景 3,306 tok) | `263.07` (`14.28 ms/r`)<br>pp `2,026.7` | **`266.50`** (`14.75 ms/r`)<br>pp **`2,028.5`** | **`+1.31%`** / `+3.28%`<br>pp **`+0.09%`** | `keys=True/True/True`，22K Agent 预填充持平 (`2,097.8` vs `2,101.1`) |
| **`P=1 Long` (`18K/79K/169K/245K`, 2,440 tok)** | `185.12` (`14.36 ms/r`)<br>`650,110` 缺页 (`5,079.1 MiB`) | **`191.84`** (`14.36 ms/r`)<br>**`324,605` 缺页 (`1,307.6 MiB`)** | **`+3.63%`** / `-0.01%`<br>PCIe **`-74.3%`** | 锁页 RAM **`10.00 → 5.16 GiB (-48.4%)`**；`79K` **`0` 缺页**（`t2` 复用 `+22%`）；**`169K T2 162.6→211.0 (+29.8%, -72.0% PCIe)`**；**`245K T2 173.8→194.1 (+11.7%, -63.9% PCIe)`** |
| **`P=2` 并发** (`short / greedy / 2×46K / 2×80K`) | `vram_free 1,011 MiB`<br>RAM `20.00 GiB`<br>`pair5 80K`: `79,801` 缺页 (`623.4 MiB`) | **`vram_free 915 MiB`**<br>RAM **`10.32 GiB`**<br>`pair5 80K`: **`0` 缺页 (`0.0 MiB`)** | `pair1` **`+7.20%`**<br>`pair3` **`+2.97%`**<br>`pair5` 尾槽 **`+6.9%`** | **`10,240/10,240` 全专家常驻**，省 **`+9.68 GiB`** 锁页 RAM；双路 `82.6K` **`100.00%` VRAM 命中（>2.0M 块读 0 miss）**，批窗口 `68.48 → 65.16 ms/win (-4.8%)` |

- **预设策略结论**：`<=48K` 短/中上下文下 FP16 48K 略快 `~0.23–0.30 ms/r`，因此**保留 `--preset q5-prod`（FP16 48K）为默认生产档**；对于经常超过 48K 长上下文、双路长文并发或希望释放 `~10 GiB` 锁页内存的场景，一键选用 **`--preset q5-prod-i8`**（`P=2×512K`, `KV_TYPE=int8`, `KV_RESIDENT=98304`，自动使用独立 `-kv-int8` SSD 缓存分桶，绝不与 FP16 缓存冲突）。

#### 3.9.3 方向二：整 Chunk 边界动态 `PREFILL_YIELD` 配对实测（`P=2`, 同 prompt `--tag p2_same`）

| 场景（`bench_p2_yield.py`, `:8089`, 同 prompt token 数） | `MODE=off` 解码最大 ITL | **`MODE=chunk` 解码最大 ITL** | `MODE=off` 写入者 TTFT | **`MODE=chunk` 写入者 TTFT** | 并发解码性能与 VRAM 命中 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`r_greedy_w_18k`** (`30,292` tok) | `14,474.81 ms` (`>1s: 1`) | **`2,141.68 ms (-85.20%)`** (`<=2.5 s PASS`) | `14,533.71 ms` (`2,107.1 t/s`) | **`16,340.90 ms (+12.43%, <15% PASS)`** (`1,871.6 t/s`) | 8 整块 / 8 次让步 (`364 ms`)，VRAM 命中 **`90.3%`** |
| **`r_t10_w_32k`** (`56,527` tok) | `14,613.99 ms` (`>1s: 1`) | **`2,249.66 ms (-84.61%)`** (`<=2.5 s PASS`) | `33,449.63 ms` (`1,698.8 t/s`) | **`30,529.23 ms (-8.73% 反快!)`** (`1,862.2 t/s`) | 14 整块 / 14 次让步 (`757 ms`)，并发解码 **`54.85 → 24.16 ms/win (2.27×)`**，VRAM 命中 **`57.6% → 90.2%`** |
| **`P=1` 单路零开销检验** (`26,430` tok, `MODE=chunk`) | — | — | — | `2,097.6 tok/s`，满速 `32768` 块，**`0` 次让步** | 无并发槽时完全不封顶、零开销 |

### 3.10 Stage Q4-15：预填充直算 `Q8_0 sdot4` GEMM + 4-blk/CU FP16 QSA 注意力 v2 + 无损解码深挖（`mi50-stage-q4-15`，41/41 组热核全部 `0 B` spill）

在 Stage Q4-14（`83d25a72b`）基础上，本轮先完成路线图**方向四**（直算 `Q8_0` 预填充 GEMM + 4-blk/CU FP16 QSA Prompt 注意力 v2，实现 `+8.4%~+10.0%` 全长度预填充跃升），再通过在线反事实探针定量证伪 MI50 `T<=8` Tree8（方向三及时止损，未合入探针代码，详见 §8.1.13），并将算力转向两大高确定性无损解码优化：**`T=5..8` Verify 悬崖削平**（单遍 `SH9 T=5..8` MoE SoA64 + 均衡 `KS_BLK=4` `Q8_0` Hier-SK）与 **DFlash2 + 0-ULP `Split4` 词表头深挖**（`NW=8` 融合 `GU-SwiGLU+Quant` + 融合 5 层 `ctx_kv`/`kv_ring_f16_multi` + `vgpr=128` `df2_attn` v2 + `AS4`/`slc`/DPP argmax）。全部脚本与原始 JSON 归档于 [`docs/bench-results/2026-12-19-mi50-stage-q4-15/`](bench-results/2026-12-19-mi50-stage-q4-15/SUMMARY.md)。

#### 3.10.1 新增/升级保护核组、ELF 0-Spill 审计（41/41 组）与 8/8 Parity 门禁

| 保护核组 / 模块 / 默认开关（均受 `STRATA_BIT_EXACT=1` 自动回退保护） | 核数 | `q4_lite` VGPR / SGPR | `flash_next` (`G=12`) VGPR / SGPR | Spill | Parity 与微基准实测结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`Q4-15 Direct Q8_0 Prefill`**<br>`gfx906_dense_i8_gemm.cuh` + `gemm.cu`<br>(`STRATA_GFX906_DENSE_Q8_GEMM=1`) | `5` | `30–124` / `20–41` | `30–124` / `20–41` | **`0 B`** | 直接消费原地 `SoA64`（110 矩阵, 89.5% FLOPs）与 `SoA16`（140 矩阵, 10.5% FLOPs）`Q8_0` 权重，`64x128`+`64x64` 自动分发 + `GROUP_M=8` + `v_dot4_i32_i8` 实测 **30.0 TOP/s**；`gfx906_dense_q8_gemm_parity` **32/32 PASS**（`exact_l2=2.6e-8..8.2e-8`） |
| **`Q4-15 QSA Prompt Attn FP16 v2`**<br>`gfx906_qsa_prompt_f16.cuh` + `qsa_prompt_attn.cu`<br>(`STRATA_GFX906_PA_F16_V2=1`) | `4` | **`57–59`** / `65–75` | **`57–58`** / `58–69` | **`0 B`** | 专用 4 blocks/CU (`__launch_bounds__(256, 4)`) `v_dot2_f32_f16` FP16-KV 核 + `pa906_pin_v` 抑制 LICM 溢出；`qsa_prompt_attn_parity` **0 失败**：`q4_lite 32K/2048q 16.646 → 12.248 ms (-26.4%, 1.359×, 2.72e-6 vs FP64)`，`flash_next 26.508 → 21.384 ms (-19.3%, 3.27e-6)`，`BIT_EXACT=1` 逐位一致 |
| **`Q4-10 MoE Q5K/Q6K SoA64` (`SH9 T=5..8`)**<br>`gfx906_moe_kquant_soa64.cuh`<br>(`STRATA_MOE_SOA64_SH9_T8=1`) | `8` | `57–64` / `78–100` | `57–64` / `78–100` | **`0 B`** | 单遍 `SH9 T=5..8` 消除 `T>=5` 两遍重读与尾波悬崖，`native_grouped_parity` **0 失败**；实机 `T=5..8` MoE VRAM hits **`-5.3% ~ -6.5%`** |
| **`Q4-10 Q8_0 SoA64 Hier-SK` (`KS_BLK=4`)**<br>`gfx906_q80_soa64_splitk.cuh`<br>(`STRATA_Q8_SOA64_HIER_KS4=1`) | `12` | `25–34` / `32–48` | `25–34` / `32–48` | **`0 B`** | `NCOLS=5..8` 均衡 `KS_BLK=4, NW=2` 层级规约，`mmvq_multi_parity` **148,480/148,480 位精确 PASS** |
| **`Q4-15 DFlash2 Fused GU+CtxKV`**<br>`gfx906_dflash2.cuh` + `dflash2.{hpp,cpp,cu}`<br>(`STRATA_DF2_GU_SWIGLU=1`, `STRATA_DF2_CTX_FUSE=1`) | `28` | `21–74` / `32–100` | `21–74` / `32–100` | **`0 B`** | `NW=8` 融合 `GU-SwiGLU+Quant`（`501.9–579.4 GB/s, max_qdiff=0`）+ 融合 5 层 `ctx_kv` & `kv_ring_f16_multi`（微基准 `-69.6%` / 实机 `-57.9%`，0 bitwise diff）；`dflash2_q4_parity` **123/123 PASS**（双几何） |
| **`Q4-9 DFlash2 FP16 Attn` (`v2`)**<br>`gfx906_dflash2.cuh` (`STRATA_DF2_ATTN_V2=1`) | `14` | `12–128` / `25–74` | `12–128` / `25–74` | **`0 B`** | 局部 `kreg[4]` + `sched_barrier` 压至 `vgpr=128` 解锁 **2 blocks/CU**；`dflash2_attn_bench` **8/8 PASS**（`q4_lite ctx=2047`: `44.28 → 36.84 µs, -16.8%`；`flash_next`: `82.06 → 69.66 µs, -15.1%`） |
| **`OPT-3 Split4 Full / Top16`**<br>`native_mmvq.cu` (`STRATA_HEAD_SPLIT4=1`) | `8` / `12` | `27–35` / `14–43` | `27–35` / `14–43` | **`0 B`** | `AS4` `s_load` 标量广播 + `AS1` `slc` 双缓冲流水 + DPP argmax，**0-ULP 全位精确**；`Split4 Full` 达 **`792.7 GB/s @ T=1`** / **`722.2 GB/s @ T=8`**，`Top16` 达 **`576.0 GB/s @ nc=7`**；`mmvq_multi_parity --split4-bench` 0 失败（双几何） |

> 其余 `prefill_yield_test`、`qsa_dec_fused_parity` 等全部 8 套 Parity 零失败；`deploy/mi50/strata-qwen4-35b.sh` 已透传全部 7 个 Stage Q4-15 特性开关（`STRATA_GFX906_DENSE_Q8_GEMM`、`STRATA_GFX906_PA_F16_V2`、`STRATA_MOE_SOA64_SH9_T8`、`STRATA_Q8_SOA64_HIER_KS4`、`STRATA_DF2_GU_SWIGLU`、`STRATA_DF2_CTX_FUSE`、`STRATA_DF2_ATTN_V2`，均默认 `1` 且支持 `=0` 一键回退）。

#### 3.10.2 确定性 GPU 硬件阶段剖析（`STRATA_VERIFY_PROFILE=1` / `STRATA_DF2_PROFILE=1` / `STRATA_PREFILL_TIMING=1`）

- **Prefill 分阶段分解（`STRATA_PREFILL_TIMING=1`, `dir4_prefill_timing/prefill_timing_breakdown.json`）**：
  - **41,447 tok**：GPU 时间线 **`18,659 → 16,887 ms (-1,772 ms)`**，prompt 墙钟 **`19,424 → 17,652 ms`**（`2,133.8 →` **`2,348.0 tok/s, +10.04%`**）—— 4 类直算 `Q8_0` 稠密 GEMM（`gdn` `2,911→2,411` + `gdn out` `920→745` + `qsa proj` `1,047→883` + `router+shared` `907→768`）合计 **`5,785 → 4,807 ms (-978 ms, -16.91%)`**，`qsa attn` **`3,229 → 2,426 ms (-803 ms, -24.87%)`**。
  - **200,341 tok**：GPU 时间线 **`97,680 → 89,980 ms (-7,700 ms)`**，prompt 墙钟 **`98,785 → 91,089 ms`**（`2,028.1 →` **`2,199.4 tok/s, +8.45%`**）—— 直算 `Q8_0` 稠密 GEMM **`27,937 → 23,202 ms (-4,735 ms, -16.95%)`**，`qsa attn` **`16,807 → 13,737 ms (-3,070 ms, -18.27%)`**。
- **Verify `T=1..8` GPU 阶段实测（`STRATA_VERIFY_PROFILE=1`, `STRATA_SPEC_T_CYCLE=1,4,5,6,7,8`, 真实 Qwen4 提示词 `n=13..29`）**：
  - `T=1`: `11.01 → 11.01 ms`（`head 0.744 → 0.732 ms`）；`T=4`: `14.91 → 14.79 ms (-0.12 ms)`；
  - **`T=5`**: `17.29 → 17.09 ms (-0.20 ms)`（墙钟 `18.90 → 18.66 ms, -0.24 ms`，MoE VRAM hits `3.555 → 3.408 ms`）；
  - **`T=6`**: `17.14 → 16.91 ms (-0.23 ms)`（墙钟 `18.79 → 18.53 ms, -0.26 ms`，MoE VRAM hits `3.974 → 3.724 ms, -6.3%`）；
  - **`T=7`**: `20.55 → 20.20 ms (-0.35 ms)`（墙钟 `22.03 → 21.72 ms, -0.31 ms`，MoE VRAM hits `4.471 → 4.236 ms, -5.3%`）；
  - **`T=8`**: `22.24 → 21.94 ms (-0.30 ms)`（墙钟 `23.84 → 23.48 ms, -0.36 ms`，MoE VRAM hits **`4.867 → 4.550 ms, -6.5%`**）。
- **DFlash2 非捕获分阶段（`STRATA_DF2_PROFILE=1`）**：总 GPU 算子 **`1.890 → 1.781 ms (-0.109 ms, -5.8%)`**（墙钟 `2.091 → 1.970 ms, -0.121 ms`），其中 `kp+kv_ring` **`0.145 → 0.061 ms (-57.9%)`**、`gp+swiglu` **`0.232 → 0.189 ms (-18.5%)`**、`native_mmvq` `0.514 → 0.508 ms`。

#### 3.10.3 隔离 `:8089` 最终综合配对 A/B（`strata.last_good 83d25a72b` vs Stage Q4-15，`q5-prod` FP16 48K）

| 测试套件（隔离 `:8089`, `CONV_SPILL_MIB=0`, `0` 引擎错误） | Stage Q4-14 (`83d25a72b`) | **Stage Q4-15 (`exp/q4-15`)** | 实测变化 | 关键子项与显存说明 |
| :--- | ---: | ---: | ---: | :--- |
| **`pf_untimed` 41K** (`41,447` tok, 零计时开销) | `19,392 ms` (`2,137.3 tok/s`)<br>wall `20.107 s` | **`17,632 ms` (`2,350.6 tok/s`)**<br>wall **`18.326 s`** | **`+9.98%`**<br>**`-1.760 s`** | 生产真机预填充突破 `2,350 tok/s` |
| **`pf_untimed` 200K** (`200,341` tok, 零计时开销) | `98,571 ms` (`2,032.4 tok/s`)<br>wall `99.559 s` | **`90,919 ms` (`2,203.5 tok/s`)**<br>wall **`91.939 s`** | **`+8.42%`**<br>**`-7.652 s`** | 超长 200K 预填充突破 `2,200 tok/s` |
| **`suite7` AB** (7 场景, 3,306 tok) | `273.43 tok/s` (`14.45 ms/w`)<br>`30K pp 2,101.4` / `2,086.2` | **`284.49 tok/s`** (`14.69 ms/w`, `avgT 5.51`)<br>`30K pp` **`2,302.6` / `2,284.3`** | **`+4.04%` dec**<br>**`+9.57%` pp** | `agent_t3 272.1→310.1 (+14.0%)`、`json 380.3→388.9`、`code_py 302.9→306.0`、`keys=True/True/True` |
| **`long8` BA** (`8×18K`, `temp=1.0`, 2,048 tok) | dec `215.92` (`13.75 ms/w`, draft `1.628`)<br>4×18K pp avg `2,080.8 tok/s` | dec `214.11` (`13.78 ms/w`, draft **`1.553`**)<br>4×18K pp avg **`2,283.3 tok/s`** | pp **`+9.73%`**<br>draft **`-4.6% (-75 µs)`** | 满 2048 DF2 环 `df2_attn v2` 见效；18K 冷 prompt 每题快 `-0.76 s` |
| **`short24` ABBA** (`48` 题/臂, `12,288` tok/臂) | `204.58 tok/s` (`204.68 / 204.48`)<br>`12.455 ms/w` (ver `10.844`) | **`204.89 tok/s`** (`206.62 / 203.16`)<br>**`12.415 ms/w`** (ver **`10.796`**) | **`+0.15%` tok/s**<br>**`-0.32%` ms/w** | `acc 56.07% → 57.50% (+1.43 pp)`，短文零回归 |
| **`P=2` 并发校验** (`pair1` + `pair3_greedy`) | `pair1 195.49` / `pair3 250.73 tok/s`<br>`vram_free 1,011 MiB` | `pair1 193.06` / **`pair3 263.92 tok/s`**<br>**`vram_free 1,011 MiB`** | `pair3` **`+5.26%`** | `P=1 4,695 MiB` / `P=2 1,011 MiB` `+0 B` 额外权重显存，0 错误 |

### 3.11 Stage Q4-16：`UD-Q6_K_XL` 单路最高精度预设（`--preset q6-512k` / `--preset q6-512k-i8`）全量实测评估

在 Stage Q4-15（`32499ccd8`）基础上，完成 `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF UD-Q6_K_XL` 的全显存可行性、张量精度审计与隔离 `:8089` 端到端评估（**零字节重下载 `ngram`/分片 2**，严格复用现有 `BF16`/`Q8_0` Engram，所有脚本与原始 JSON 归档于 [`docs/bench-results/2026-12-19-mi50-stage-q4-16/`](bench-results/2026-12-19-mi50-stage-q4-16/SUMMARY.md)）。

#### 3.11.1 `UD-Q6_K_XL` 张量组成与 VRAM / 专家驻留扫描（`512K ctx`, `BF16` Engram, `QuantMind` DFlash2）

- **张量精度对比 `UD-Q5_K_XL`**：40 层主干全部稠密投影、HC、词表头 **100% 沿用 `Q8_0`**（`1,770.7 MiB` Dense+HC Slab、`SoA64+SoA16`、`Split4`、Direct `Q8_0 sdot4` prefill 零改动、零回退）；40 层 10,240 个路由专家从 `32L Q5_K + 8L Q6_K` 全部升级为 **40 层全 `Q6_K` Gate/Up + `Q6_K` Down（`24.61 GiB`, `+2.13 GiB`）**，100% 走 `STRATA_MOE_KQUANT_SOA64=1` 与 `SH9 T=5..8` 快路径；主机端 `token_embd.weight` 由 `Q6_K` 升级为 `Q8_0`（`515 MiB`, 0 VRAM）。

| `UD-Q6_K_XL` 配置（`512K ctx`） | 驻留专家数 | `MoE SoA64` | 空闲显存 | 锁页 KV 内存 | 结论 |
| :--- | :---: | :---: | ---: | ---: | :--- |
| `P=1, FP16 48K` | **`10,240 / 10,240 (100%)`** | **开启** | **`2,519 MiB`** | `10.00 GiB` | 零逐出，充裕余量 |
| **`P=1, FP16 96K` (`--preset q6-512k`)** | **`10,240 / 10,240 (100%)`** | **开启** | **`1,557 MiB`** | `10.00 GiB` | **默认单路 Q6 甜点**：`96K` 零缺页 FP16 窗（`2×` 于 `q5-prod`）+ 100% 专家 |
| `P=1, INT8 96K` | **`10,240 / 10,240 (100%)`** | **开启** | **`2,487 MiB`** | **`5.16 GiB`** | 省一半内存 + 96K 零缺页 |
| **`P=1, INT8 192K` (`--preset q6-512k-i8`)** | **`10,240 / 10,240 (100%)`** | **开启** | **`1,491 MiB`** | **`5.16 GiB`** | **超长单路 Q6 甜点**：`192K` 零缺页 INT8 窗 + 200K `99.64%` 命中 + 仅 `5.16 GiB` 内存 |
| `P=2, FP16 48K` / `INT8 48K` | `9,481` / `10,047` (`<100%`) | **关闭** | `701 MiB` | `20.00` / `10.32 GiB` | 逐出 `193–759` 专家导致速度暴跌至 `48–65 tok/s`，**严格仅推荐 `P=1`** |

#### 3.11.2 隔离 `:8089` 端到端实测对比（`UD-Q6_K_XL` vs Stage Q4-15 `UD-Q5_K_XL`）

| 测试套件（隔离 `:8089`, `CONV_SPILL_MIB=0`, `0` 引擎错误） | `UD-Q5_K_XL`<br>(`q5-prod` FP16 48K) | **`UD-Q6_K_XL`<br>(`q6-512k` FP16 96K)** | `UD-Q6_K_XL`<br>(`FP16 48K`) | **`UD-Q6_K_XL`<br>(`q6-512k-i8` INT8 192K)** |
| :--- | ---: | ---: | ---: | ---: |
| **`short24`** (`24` 题 `temp=1.0`, `6,144` tok) | `204.89 tok/s` (`12.415 ms/w`) | **`204.74 tok/s`** (`12.65 ms/w`, `acc 56.73%`) | `206.97 tok/s` (`12.61 ms/w`, `acc 57.84%`) | `200.29 tok/s` (`12.66 ms/w`, `acc 56.17%`) |
| **`long8`** (`8×18K`, `temp=1.0`, `2,048` tok) | `214.11 tok/s` (`13.78 ms/w`)<br>18K pp `2,283.3 tok/s` | **`210.61 tok/s`** (`13.81 ms/w`, `acc 61.12%`)<br>18K pp **`2,288.4 tok/s`** | — | `197.09 tok/s` (`13.58 ms/w`)<br>18K pp `2,189.9 tok/s` |
| **`suite7`** (7 场景, `3,306` tok) | `284.49 tok/s` (`14.69 ms/w`)<br>30K pp `2,302.6` / `2,284.3` | **`264.31 tok/s`** (`14.49 ms/w`, `math 367.4`)<br>30K pp **`2,302.6` / `2,285.6`**, `keys=True×3` | — | **`272.44 tok/s`** (`14.96 ms/w`, `py 342.5`, `json 376.8`)<br>30K pp `2,194.2` / `2,181.9`, `keys=True×3` |
| **`pf_32k_150k` 41K** (`41,447` tok 零计时) | `2,350.6 tok/s` (`17,632 ms`) | **`2,353.8 tok/s` (`17,608 ms`)** | `2,351.9 tok/s` (`17,623 ms`) | `2,244.8 tok/s` (`18,463 ms`) |
| **`pf_32k_150k` 200K** (`200,341` tok 零计时) | `2,203.5 tok/s` (`90,919 ms`) | **`2,207.9 tok/s` (`90,740 ms`)** | `2,199.0 tok/s` (`91,104 ms`) | `2,135.6 tok/s` (`93,811 ms`) |
| **200K KV 命中率与解码** | `168.0 tok/s` (`48K` FP16) | **`96.28%` (`260.9 MiB` PCIe, `184.4 tok/s`)** | `94.46%` (`388.6 MiB` PCIe, `181.7 tok/s`) | **`99.64%` (`13.8 MiB` PCIe, `-96.4%`!, `188.3 tok/s`)** |

- **选型建议**：需要 2 路并发请继续使用默认 **`--preset q5-prod`**（`UD-Q5_K_XL` `P=2×512K`）；单路使用且追求最高权重精度（40 层全 `Q6_K` 专家 + `Q8_0` 稠密/词嵌入/词表头 + `BF16` Engram）推荐 **`PLE_MODE=bf16 ./deploy/mi50/strata-qwen4-35b.sh --preset q6-512k -d`**（`FP16 96K` 零缺页窗，预填充持平/反超 Q5，解码仅差 `<2%`）；单路高频 `100K–200K` 超长上下文或需省 `4.84 GiB` 主机内存则选 **`--preset q6-512k-i8`**（`INT8 192K` 零缺页窗）。

---

### 3.12 Stage Q4-17：三大 `gfx906` 预填充专核突破——MoE `Q5_K/Q6_K` `SoA64` + HC 直算 `Q8_0 sdot4` + 精确 2-Pass Scaled-FP16 QSA 选块器（`mi50-stage-q4-17`，44/44 组热核全部 `0 B` spill，`+0 B` VRAM）

在 Stage Q4-15 攻克 250 个稠密 `Q8_0` 矩阵与 FP16 QSA Prompt 注意力后，200K 预填充 (`91.2 s`) 中剩余三大占比最高、且同时覆盖 **`UD-Q5_K_XL` (`q5-prod`)** 与 **`UD-Q6_K_XL` (`q6-512k`)** 的硬件瓶颈分别为：**MoE FFN 路由专家 GEMM（`25.66 s = 28.1%`）**、**Hyper-Connection 读写投影（`10.76 s = 11.8%`）** 与 **10 层 QSA 索引选块器（`7.49 s = 8.2%`）**（合计 `43.9 s = 48.1%`）。Stage Q4-17 在 **`+0 B` 额外权重显存**、全量 **`0 B` 寄存器溢出** 与 **严格 `q4_lite` / `flash_next` 跨几何编译** 约束下逐一击破：

#### 3.12.1 三大支柱内核架构、ELF 0-Spill 门禁与 11/11 Parity 校验

| 支柱 | 核心文件与开关（默认开，`STRATA_BIT_EXACT=1` 自动关闭） | 核心 `gfx906` 微架构设计 | 独立微基准峰值 | ELF 门禁 (`q4_lite` / `flash_next`) | Parity 与实机精确度门禁 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **支柱 A — MoE `Q5_K/Q6_K` Prefill** | `gfx906_moe_prefill_soa64.cuh` + `iq_kernels.cu` (`STRATA_GFX906_MOE_PF_SOA64=1`) | `64×128×64` 四分之一波 `4×8`/线程（`2 blk/CU`）、1D L2 局部性网格、同时支持常驻 `SoA64` 与借槽 Raw 专家、`pf_pin_v` LICM 钉扎、`if constexpr (!GU)` `Q6_K h16` 展开；保留 `i8bn<16/32>` 处理小分组 (`avg<28`) | `Q5/Q6 SoA64`: **`23.95 TOP/s`** (`GU 24.72T / DN 22.54T`)；`Q6/Q6 SoA64`: **`21.93 TOP/s`**；Raw: `23.20 / 21.47T` | **`8` 核** (`114–121V, 38–44S`, **`0 B` spill**) | `gfx906_moe_prefill_parity`: **`60/60 PASS`**；`native_i8_parity` / `native_grouped_parity`: `0` 失败 |
| **支柱 B1 — HC 直算 `Q8_0 sdot4` Prefill** | `gfx906_hc_prefill_i8.cuh` + `kernels.{hpp,cu}` + `prefill.cpp` (`STRATA_GFX906_HC_PF_I8=1`) | 融合 `write_norm_rs_inj_q8` 直接输出 `X_q8` 至 `m.xn16`；`down_silu_q8_64x64` 输出 `lo_q8` 至 `m.lo`；`upmix_q8_64x64` 采用 `bn`-fast 互质轮转 `(bn+bm*17)%NUM_N` + 非临时 `R` 预取消除 `D=8192` HBM2 通道冲突；彻底消除 `80 次/chunk` `hc_bf16_view` 反量化 | `down_64x64`: **`29.2 TOP/s`** (`4.71 ms @ 32K`)；`upmix_64x64`: **`20.2 TOP/s`** (`6.80 ms @ 32K`, `+53%`) | **`9` 核** (`15–83V, 14–58S`, **`0 B` spill**) | `gfx906_hc_prefill_i8_parity` (`q4_lite`+`flash_next`) & `hip_gr_upmix_parity --max-t 4096`: **`0` 失败** |
| **支柱 B2 — Exact 2-Pass Scaled-FP16 QSA Select** | `gfx906_qsa_select_pf.cuh` + `qsa_select.cu` (`STRATA_GFX906_QSA_SEL_PF=1`) | 幂次缩放 `F16` `v_dot2_f32_f16` + 严格 Cauchy-Schwarz 误差包络 + 0-ULP FP32 边界重算；`key_cap = n_blocks` 复用 `m.attn` (`+0 B` VRAM)；`b`-fast `score1_f16_128x128<true>` 根治 `max_blocks=131074` 写冲突；**每 256 块超块 `hdr[b>>8]`** 波一致标量加载隔离 block 0 注意力汇；直调上游 `block_scores_tail_kernel`（保留 `+1e9f` 尾块偏置与 32-lane 树归约） | `s1` @ `max_blocks=131074`: **`17.0 TFLOPS`** (`+38%` vs `q`-fast)；200K 峰值 **`1.59×`** | **`8` 核** (`21–115V, 24–72S`, **`0 B` spill**) | `gfx906_qsa_select_pf_parity` `12/12`; 实机 **`STRATA_SELECT_TWO_PASS_CHECK=1`**: **41K (`0/227,835` 差异 ID, `0/21.3M` 重算差异, `0/1.62B` 越界)** + **200K (`0/1,657,881` 差异 ID, `0/154.6M` 重算差异, `0/44.71B` 越界, `0` 回退)**；文本 `EXACT_MATCH=True` (`607/607`, `584/584`) |

- **全量 ELF 与回归门禁**：`elf-audit-gfx906.py` 在 `build-q4lite-mi50` 与 `build-flash-next-mi50` 上全部 **44/44 组 `Count > 0` & `0 B` spill PASS**；全套 11 项回归测试（`prefill_yield_test`、`native_i8_parity`、`native_grouped_parity`、`mmvq_multi_parity`、`hip_gr_upmix_parity`、`qsa_scores_parity`、`qsa_prompt_attn_parity`、`qsa_two_pass_test`、`gfx906_moe_prefill_parity`、`gfx906_hc_prefill_i8_parity`、`gfx906_qsa_select_pf_parity`）全部 **`0` 失败**。

#### 3.12.2 量化精度铁证（零累积漂移：4 臂教师强制 KL + `32K/128K/245K` NIAH）

为验证 80 个 HC 半层 `Q8_0` 激活、40 层 `Q5_K/Q6_K` MoE `sdot4` 与 10 层 2-Pass QSA Select 叠加后不存在深层累积精度漂移，在 `q5-prod` FP16 48K 上与 `strata.last_good` (`3e12c50f9`) 做了四臂教师强制 KL 拆解与 9 针大海捞针测试：

| 精度验证项 | 指标（`30K / 73K / 汇总`） | 对照基准 / 结论 |
| :--- | :--- | :--- |
| **`STRATA_FOLLOW_DIR` KL — MoE 单独 (`1,0,0`)** | Top-1 **`98.44% / 98.44% / 98.44%`**, Med KL **`0.00277 / 0.00037 / 0.00115`**, Mean `0.00970`, PPL **`1.0117`** | 几乎无损 |
| **`STRATA_FOLLOW_DIR` KL — HC 单独 (`0,1,0`)** | Top-1 `95.31% / 93.75% / 94.53%`, Med KL `0.00303 / 0.00037 / 0.00127`, Mean `0.01526`, PPL `1.0213` | 73K 中位 KL 反降 `8×` |
| **`STRATA_FOLLOW_DIR` KL — Stage Q4-17 全开 (`1,1,1`)** | Top-1 **`97.66% / 95.31% / 96.48%`**, Med KL **`0.00290 / 0.00068 / 0.00174`**, Mean `0.01463`, PPL **`1.0097`** | **严于 Stage Q4-14 INT8 KV 参考 (`95.70% / 73K med 0.00139 / PPL 1.0175`)，30K→73K 零累积漂移！** |
| **2 轮真实代码库 `STRATA_LOGPOS` (`pos_92k` `511` tok / 汇总 `520` tok)** | `pos_92k`: Top-1 **`87.67%`**, Med `0.0219`, PPL **`1.0090`**（汇总 `520` tok: `87.88%` / `0.0209` / `1.0117`） | 严于 Stage Q4-14 `fp16_exact vs fp16_prod` 参考 (`86.87% / PPL 0.978`) |
| **NIAH (`32K / 128K / 245K` × `15%/50%/85%`)** | **`9/9 (100.0%) PASS`** (`32K 12.4s`, `128K 49.4s`, `245K 97.97s` 全中 `ORION/VEGA/CYGNUS`) | 超长文检索 100% 完整 |

#### 3.12.3 隔离 `:8089` 端到端配对总榜与分阶段消融（`strata.last_good 3e12c50f9` vs Stage Q4-17，`CONV_SPILL_MIB=0`）

**1) 零计时开销（Untimed）最终综合配对（`Q5` 与 `Q6` 全量默认参数）：**

| 模型与预设（`+0 B` VRAM） | 测试套件 | Baseline (`3e12c50f9`) | Stage Q4-17 (`mi50-stage-q4-17`) | 实测变化 |
| :--- | :--- | :---: | :---: | :---: |
| **`UD-Q5_K_XL` (`q5-prod` FP16 48K, `4,695 MiB` 空闲)** | **41K 预填充 (`41,447` tok)** | `17,626 ms` (`2,351.5 tok/s`) | **`15,677 ms` (`2,643.9 tok/s`)** | **`+12.43%` (`-1.95 s`)** |
| **`UD-Q5_K_XL` (`q5-prod` FP16 48K, `4,695 MiB` 空闲)** | **200K 预填充 (`200,341` tok)** | `90,717 ms` (`2,208.4 tok/s`) | **`79,451 ms` (`2,521.6 tok/s`)** | **`+14.18%` (`-11.27 s`)** |
| **`UD-Q5_K_XL` (`q5-prod` FP16 48K)** | `suite7` 30K `agent_t1` pp / 总 pp / 解码 | `2,304.2` / `2,218.2 tok/s` (`keys=T/T/F`)<br>`278.42 tok/s` (`14.59 ms/r`) | **`2,592.5` / `2,489.0 tok/s` (`keys=T/T/T`)**<br>`262.71 tok/s` (**`14.15 ms/r`**) | **pp `+12.51%` / `+12.21%` (`-2.99 s`)**<br>解码 `ms/r -2.96%` |
| **`UD-Q5_K_XL` (`q5-prod` FP16 48K)** | `long8` 4×18K pp (`71,389` tok) / 解码 | `2,244.4 tok/s` (`31,807 ms`)<br>`217.16 tok/s` (`13.83 ms/r`) | **`2,506.5 tok/s` (`28,482 ms`)**<br>`198.99 tok/s` (**`13.40 ms/r`**) | **pp `+11.67%` (`-3.33 s`)**<br>解码 `ms/r -3.09%` |
| **`UD-Q5_K_XL` (`q5-prod` FP16 48K)** | `short24` (`24×256` `temp=1.0`) | `208.78 tok/s` (`12.44 ms/r`) | `204.82 tok/s` (`12.55 ms/r`) | `pp +0.53%`, 零回归 (`T<64` 未触发) |
| **`UD-Q6_K_XL` (`q6-512k` FP16 96K, `1,557 MiB` 空闲)** | **41K 预填充 (`41,447` tok)** | `17,610 ms` (`2,353.5 tok/s`) | **`15,960 ms` (`2,596.9 tok/s`)** | **`+10.34%` (`-1.65 s`)** |
| **`UD-Q6_K_XL` (`q6-512k` FP16 96K, `1,557 MiB` 空闲)** | **200K 预填充 (`200,341` tok)** | `90,823 ms` (`2,205.9 tok/s`) | **`80,814 ms` (`2,479.0 tok/s`)** | **`+12.38%` (`-10.01 s`)** |
| **`UD-Q6_K_XL` (`q6-512k` FP16 96K)** | `suite7` 30K `agent_t1` pp / 总 pp / 解码 | `2,302.0` / `2,216.6 tok/s` (`keys=T/T/T`)<br>`272.28 tok/s` (`14.79 ms/r`) | **`2,547.9` / `2,447.6 tok/s` (`keys=T/T/T`)**<br>`259.62 tok/s` (**`14.60 ms/r`**) | **pp `+10.68%` / `+10.42%` (`-2.59 s`)**<br>解码 `ms/r -1.26%` |

**2) 逐支柱分阶段消融（`STRATA_PREFILL_TIMING=1`，200K 端到端收益 100% 可加和）：**

| 消融配置 (`MOE, HC, QSA_SEL`) | 41K 读时 (`tok/s`) | 41K `moe_gu` / `hc_tot` / `qsa_sel` (ms) | 200K 读时 (`tok/s`) | 200K `moe_gu` / `hc_tot` / `qsa_sel` (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `Q5 Base (0,0,0)` | `17,689 ms` (`2,343.1`) | `5,257` / `2,244` / `466` | `91,230 ms` (`2,196.0`) | `25,661` / `10,762` / `7,490` |
| `Q5 +HC (0,1,0)` | `17,046 ms` (`2,431.5`, `+3.74%`) | `5,257` / **`1,657`** / `465` | `88,120 ms` (`2,273.5`, `+3.50%`) | `25,671` / **`8,013`** / `7,491` |
| `Q5 +MoE (1,0,0)` | `16,334 ms` (`2,537.4`, `+8.29%`) | **`3,882`** / `2,255` / `466` | `84,677 ms` (`2,365.9`, `+7.74%`) | **`18,747`** / `10,870` / `7,492` |
| `Q5 +MoE+HC (1,1,0)` | `15,737 ms` (`2,633.8`, `+12.41%`) | **`3,880`** / **`1,669`** / `466` | `81,793 ms` (`2,449.4`, `+11.54%`) | **`18,698`** / **`8,103`** / `7,493` |
| **`Q5 All (1,1,1)`** | **`15,763 ms` (`2,629.3`, `+12.22%`)** | **`3,880`** / **`1,668`** / `486` | **`80,017 ms` (`2,503.7`, `+14.01%`)** | **`18,629`** / **`8,089`** / **`5,908`** |
| `Q6 Base (0,0,0)` | `17,638 ms` (`2,349.9`) | `5,269` / `2,238` / `465` | `90,898 ms` (`2,204.0`) | `25,756` / `10,761` / `7,491` |
| **`Q6 All (1,1,1)`** | **`15,994 ms` (`2,591.5`, `+10.28%`)** | **`4,172`** / **`1,664`** / `484` | **`80,905 ms` (`2,476.3`, `+12.35%`)** | **`20,014`** / **`8,048`** / **`5,916`** |

- **归档目录**：[`docs/bench-results/2026-12-20-mi50-stage-q4-17/`](bench-results/2026-12-20-mi50-stage-q4-17/SUMMARY.md)。

---

### 3.13 Stage Q4-18：上游 Qwen4/通用稳定性补丁精选移植与 `#10459` BF16 Selector 16 组实证（`mi50-stage-q4-18`，`44/44` 组 `0 B` spill，`+0 B` 默认显存）

本轮对上游 Strata `v0.2.35`–`v0.2.38` 全部涉及 Qwen4 与通用引擎/服务层的改动做逐项源码核验（暂不改动 `strata-nemochonk`），落地 **2 项 C++ 通用引擎加固 + 5 项 Qwen4 解析/多轮缓存修复**，并对 `#10459`（未量化 BF16 DFlash2 Selector）完成 16 组隔离配对实证：

#### 3.13.1 落地清单、双几何 ELF 门禁与单测验收

| 轨道 | 核心改动与开关（全部默认开，支持 env 关闭） | 改动文件 | 门禁与验证结果 |
| :--- | :--- | :--- | :--- |
| **C++ `#10402`** | ROCm 7.x 分页主机内存 <-> GPU 2 MiB 池化锁页中转（按 2 MiB 设备边界切片，防 `SDMA1 PERMISSION_FAULTS`；`STRATA_HIP_CONV_BOUNCE=1`，宏同时兼容 `STRATA_HIP_GFX906`） | `engine/src/core/conversation_copy.hpp`, `conversation_copy_streams_test.cpp` | `hipHostMalloc(2 MiB)` 占 **`0 KiB` 显存**；`conversation_copy_streams_test`（200 串行线程 + 10×6 并发 + **5 MiB 非对齐跨多 2 MiB 边界回环**）**`220/220 PASS`** |
| **C++ `#10043`** | `SuffixDrafter::reset()` 稀疏 `touched3_`/`touched6_`（`<12.5%` 负载）`O(n)` 清理，避免短上下文高并发下反复 `memset` 全表 | `engine/include/strata/spec/suffix_drafter.hpp`, `suffix_drafter.cpp`, `suffix_drafter_test.cpp` | `suffix_drafter_test` 稀疏/稠密复位一致性 **PASS** |
| **Serve `046799b28`** | 修复思考末尾接 ```` ```python ```` 代码块偶发卡住/吞块 + `OutputParser.feed_token` 对 Qwen4 专用 `</think>` token (`248069`) 直接放行 | `terminal/serve/frontend.py`, `server.py`, `test_parser_think_end_quotes.py` | 本地 + 容器 `strata714` **141/141 PASS**；实机 `:8089` 验证思考与 ```` ```python ```` 分离无泄漏 |
| **Serve `#10174/#10195` & `min_p=0`** | 思考正文行内 `<tool_call>` 识别、反引号紧贴 `</think><tool_call>` 解析、以及 `min_p=0.0` 合法透传（不再静默忽略） | `terminal/serve/frontend.py`, `server.py`, `test_parser_think_end_quotes.py` | 141/141 覆盖全部边界；实机 `min_p=0.0` 请求 `HTTP 200` |
| **Serve `#10018`** | 自动记忆并回补被 OpenAI 客户端剥离的 `reasoning_content`（线程安全 `self._reasoning_lock`，`STRATA_RESTORE_REASONING=1` / `RESTORE_REASONING=1`），在 `encode_prompt` 前执行并与 `STRATA_EXACT_REPLY_CACHE=1` 协同 | `terminal/serve/server.py`, `test_restore_reasoning.py`, `strata-qwen4-35b.sh` | 实机 6.6K 对话剥离 `reasoning_content` 后二轮命中 **`6,605 / 6,627 (99.67%)`** KV 前缀复用 |
| **构建与 ELF/Parity** | 零热核改动，双几何全量验证 | `build-q4lite-mi50`, `build-flash-next-mi50` | 两套构建 **44/44 组 `0 B` spill PASS**；`mmvq_multi_parity` (`148,480/148,480`) & `native_grouped_parity` **0 失败** |

#### 3.13.2 `#10459` QuantMind BF16 Selector vs `selq4` 16 组配对实测（隔离 `:8089`）

使用 `dflash2_pack.py ... --q4_0` 重新生成未量化 BF16 Selector 草稿包 `qwen4-35b-a3b-dflash2-quantmind_unc_agent.q4_0.pack`（`387 MiB`，较 `selq4` `213 MiB` 多占 `+174 MiB` 显存，非 codebook 张量已校验逐字节一致）：

| 测试档位 / 套件 | `selq4` (`233 MiB` 草稿显存) | `bf16sel` (`408 MiB`, `+174 MiB`) | 实测变化 (`bf16` vs `selq4`) |
| :--- | :---: | :---: | :--- |
| `q5-prod` (`P=2×512K FP16 48K`) 空闲显存 | `1,011 MiB` (全常驻) | `837 MiB` (全常驻, `>656` 底线) | `-174 MiB`（安全） |
| `q5-prod-i8` (`P=2×512K INT8 96K`) 空闲显存 | `915 MiB` (全常驻) | `741 MiB` (全常驻, `>656` 底线) | `-174 MiB`（安全） |
| `q6-512k` (`P=1×512K FP16 96K`) 空闲显存 | `1,557 MiB` | `1,383 MiB` | `-174 MiB`（安全） |
| **Q6 `short24` ABBA** (`48` req/臂 `temp=1.0`, 12,288 tok) | **`207.37 tok/s`** (`208.73/206.00`, `58.28%`) | `200.02 tok/s` (`199.24/200.80`, `55.89%`) | **`-3.54%`** (`-2.39 pp` 命中率) |
| **Q5 `short24`** (`24` req `temp=1.0`, 6,144 tok) | **`203.48 tok/s`** (`57.89%`) | `201.36 tok/s` (`56.96%`) | **`-1.04%`** (`-0.93 pp`) |
| **Q6 `long8`** (`8×18K temp=1.0`, 2,048 tok) | `196.81 tok/s` (`58.24%`) | **`206.33 tok/s`** (`60.98%`) | **`+4.84%`** (`+2.74 pp`) |
| **Q5 `long8`** (`8×18K temp=1.0`, 2,048 tok) | `191.76 tok/s` (`55.93%`) | **`203.54 tok/s`** (`60.04%`) | **`+6.14%`** (`+4.11 pp`) |
| **Q6 `suite7`** (`4` 贪心 + `3` 采样) | **`272.52 tok/s`** (`69.06%`) | `256.76 tok/s` (`66.60%`) | `-5.78%`（贪心 4 项持平 `-0.24%`） |
| **Q5 `suite7`** (`4` 贪心 + `3` 采样) | `258.32 tok/s` (`66.86%`) | **`285.15 tok/s`** (`68.94%`) | **`+10.39%`** (`+2.08 pp`) |

- **工程决策**：保持 **`DF2_SEL_Q4=1`（`selq4`）为默认**（保住 `+174 MiB` 显存余量并避免 Q6 `short24` `-3.54%` 倒退），同时在 `strata-qwen4-35b.sh` 暴露 **`DF2_SEL_Q4=0`** 供重度长上下文代码/Agent 用户按需开启。

#### 3.13.3 隔离 `:8089` 回归配对与端到端实机功能铁证（`strata.last_good d6efc385d` vs Stage Q4-18）

- **配对回归（`CONV_SPILL_MIB=0`，同 `selq4`）**：Q6 `short24` `205.42 → 210.48 tok/s` (`+2.46%`)、Q6 `long8` `ms/r 13.75 → 13.33 ms/r`、Q6 `suite7` `265.97 → 285.10 tok/s`（贪心 `code_py 282→284`, `json 367.9→368.1`, `keys=T/T/T`）、Q5 `short24` `ms/r 12.53 → 12.44 ms/r`、Q5 `q5-prod P=2` 空闲显存完全持平 `1,011 MiB`，全 11 臂 0 错误。
- **`#10402` + `#10018` 联合实机闭环（`func_live_new`）**：Conv A（`6,486` prompt + `120` 生成，含思考+正文）被 Conv B 逐出 GPU —— **`parked 6605 tokens (281.2 MiB) in 39.8 ms`（~7.06 GB/s）**；随后客户端**剥离 `reasoning_content`** 发起 Conv A 第 2 轮 —— **`restored 6605 tokens in 36.6 ms`（~7.68 GB/s）** + DFlash2 2,025 行环日志 `8.2 ms` 重建 -> 命中 **`6605 / 6627 (99.67%)` KV 前缀复用**（仅读 `22` 新 token，耗时 `152 ms`），100% 召回隐藏口令 `MI50-BOUNCE-918273`，`0` HIP/SDMA 错误。
- **归档目录**：[`docs/bench-results/2026-12-23-mi50-stage-q4-18/`](bench-results/2026-12-23-mi50-stage-q4-18/SUMMARY.md)。

### 3.14 Stage Q4-19：上游稳定性、HIP/TTM/VMM/Cache 加固与 Serve 精选移植（`mi50-stage-q4-19`，`44/44` 组 `0 B` spill，`+0 B` 默认显存）

从上游 Strata `v0.2.37..v0.2.40` 精选移植 10 项引擎/HIP/缓存修复与 4 项 `terminal/serve/` 修复（严格剔除 NemoChonk / Muse-Glimmer / DeepSeek-V4.1）：
- **引擎 / HIP / 缓存**：`#10938` Linux HIP 弹性 KV 保留映射与逐 granule `hipMemSetAccess`（`STRATA_Q4_ELASTIC_KEEP`）、`#10733/#10603` AMDGPU TTM 锁页上限守卫（`STRATA_HIP_TTM_GUARD`）与早期设备检查、`#10738` `kv_stream.cu` 边界保护、`#10735` DFlash2 流创建回退与 `discard_live()`、`#10775` GPU 致命错误安全退场、`#10560/#10712` PLE `prefetch_raw_rows()` 与 AVX 守卫、`#10724/#10780` `lm_stage_plan.hpp`、`STRATA_CKPT_COW=1`（opt-in 零拷贝共享检查点，`ckpt_cow.hpp`）、`conversation_rewritten_tail_held` + `#2255` 多 pin 逐出（保留 200 GiB 跨模型 SSD 共享池与 `df2_ring`），以及 `#9971` `STRATA_HIP_LTO_PARTITIONS`。
- **`terminal/serve/`**：`#8535` Anthropic `/v1/messages` 非空思考签名 `signature="strata"` + `signature_delta` 与 O(N) `anthropic_collect`、`#10201` 断连取消原因/时间戳/排队打点与低显存告警、`#7491` 并行槽触顶 `BDONE` 解码耗时统计、`closing_tag_stub` 尾部残缺标签清理（Python 单测 **82/82 PASS**）。
- **门禁与配对基准（`:8089` `q6-512k` BF16，`CONV_SPILL_MIB=0`）**：`q4_lite` + `flash_next` 双几何 **44/44 组 `0 B` spill**、`conversation_cache_test` (14,428/18,012) + `conversation_spill_test` (189/189) + GPU Parity **0 fail**；`short24` **`201.69 → 208.23 tok/s (+3.24%, +0.46% ms/rnd)`**、`suite7` **`262.34 → 263.74 tok/s (+0.53%, pp=2,550 tok/s)`**，空闲显存 `1,549 → 1,553 MiB`。
- **归档目录**：[`docs/bench-results/2026-12-23-mi50-stage-q4-19/`](bench-results/2026-12-23-mi50-stage-q4-19/SUMMARY.md)。

### 3.15 Stage Q4-20：三大高杠杆显存/架构借镜突破——`gfx906` 0-ULP `E12` QSA Decode + `TileCert TC-3`/`PF_ALIAS` + DFlash2 `BATCH_DIRECT_SLOT`（`mi50-stage-q4-20`，`46/46` 组 `0 B` spill，释放 `+2,436 MiB` VRAM，解锁单卡 `UD-Q6_K_XL` `P=2×512K` 全常驻）

本轮将上游三项最具显存杠杆的架构创新完整适配至 MI50 `gfx906` Wave64 与 DFlash2 生产体系（全部支持独立 opt-in 开关，默认 OFF 保持零回归）：

#### 3.15.1 三大支柱与质量门禁

| 支柱 | 核心改动与开关 | 改动/新增文件 | 门禁与实测成效 |
| :--- | :--- | :--- | :--- |
| **Pillar A: `STRATA_E12_DECODE`** | 独立 `gfx906` Wave64 0-ULP 3-Kernel QSA 解码选块器（`bound_hist → threshold → refine`），支持 FP16 `260 B/blk`（`=2`）、INT8 `132 B/blk`（`=1`）及 `STRATA_E12_DECODE_HOST_FP32=1` 冷态 FP32 下沉主存 | `gfx906_qsa_e12_decode.cuh`, `e12_decode_contract.hpp`, `e12_decode_test.cpp`, `layer.cpp`, `session.cpp`, `verify.cpp`, `qsa_select.cu` | 新增 2 组 19 核（`17–63` / `12–35 VGPR`, **`0 B` spill**）；`e12_decode_test` **229/229 PASS**；单会话省 **`+306–308 MiB`** VRAM（`P=2` 省 `+615 MiB`） |
| **Pillar B.1: `TC-3` + `STRATA_PF_ALIAS=1`** | 非 GDN 预填充 QSA/PLE 缓冲与几何 GEMM 暂存零 ULP 原位复用（异步 `m.ple_copy` 加护防竞争）、`Verifier` `head_union=1`（arena `68.9 MiB`）及 `TileCert TC-3`（`STRATA_TILECERT_QSA=1`） | `pf_alias.hpp`, `qsa_select_tilecert.hpp`, `pf_alias_test.cpp`, `prefill.cpp`, `verify.cpp` | `pf_alias_test` **789/789 PASS**；Prefill 专家借槽直降 **`-2.08 GiB`**（`4,340→3,372` / `4,093→3,229` 槽），18K/30K Prefill 提速 **`+0.79% ~ +1.43%`** |
| **Pillar B.2: `STRATA_BATCH_DIRECT_SLOT=1` + DFlash2 + `DF2_PROB=1`** | `P>=2` 取消独立主会话（`meta_only=true`），单对话直接在批处理槽执行零拷贝复用/回退，以 `hipGraphExecUpdate` 跨槽复用 O(1) 单槽 HIP Graph；**扩展 `Verifier::sample_rows()` 支持单槽连续窗口 `spec_q_`（`sample_tokens_spec`/`block_verify=1`）与 `tap_batch_` + 对称 `slot_df2` 同步**，打通 DFlash2 + `DF2_PROB=1`；修复直槽模式 `KV streaming` 多槽计数统计；新增 `--preset q6-p2-512k` | `batch_direct_slot.hpp`, `slot_drafter_fit.hpp`, `batch_direct_slot_test.cpp`, `verify.cpp`, `generate.cpp`, `session.cpp`, `prefill.cpp`, `strata-qwen4-35b.sh` | `batch_direct_slot_test` **830/830 PASS**；`q5-prod` 总计释放 **`+2,436 MiB` (`+2.38 GiB`) VRAM**（`1,011→3,447 MiB`）与 **`-10 GiB` 锁页 RAM**（`30→20 GiB`）；**解锁 `q5-prod` `96K/路` FP16 KV（余 `1,523 MiB`）与 `UD-Q6_K_XL` `P=2×512K` 全常驻（余 `1,271 MiB`）** |
| **双几何构建 & Parity** | `build-q4lite-mi50` + `build-flash-next-mi50` 全量验证 | `CMakeLists.txt`, `elf-audit-gfx906.py` | 两套构建均 **46/46 组 `0 B` spill PASS**；`conversation_cache_test` (`14,428`)、`mmvq_multi_parity`、`native_grouped_parity` **0 fail** |

#### 3.15.2 隔离 `:8089` 6 臂配对 A/B 实测（`CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0`，`BF16` Engram + `QuantMind selq4`）

| 测试臂 | 配置 / 开关 | 空闲 VRAM | 锁页 RAM | Prefill 借槽 | `short24` (`T=1.0`) | `long8` (`8×18K, T=1.0`) | `suite7` (`含 30K Agent`) | 预热 `P=2` 并发 (`4×2×256`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`q5_p2_base`** | `last_good` (Q4-19), `q5-prod`, 默认关 | `1,011 MiB` | `30.0 GiB` | `4,340` (`9.84 GiB`) | `201.87 tok/s` (`12.179 ms/r`, `57.14%`) | `199.57 tok/s` (`13.224 ms/r`, `59.83%`, `pp 2,546.3`) | `265.27 tok/s` (`14.211 ms/r`, `68.10%`, `pp 2,571.7`) | **`202.41 tok/s`** (`101.20/路`) |
| **`q5_p2_new_off`** | `exp/q4-20`, `q5-prod`, 默认关 | `1,011 MiB` | `30.0 GiB` | `4,340` (`9.84 GiB`) | **`202.60 tok/s`** (`+0.36%`, `57.13%`) | — | **`271.21 tok/s`** (`+2.24%`, `68.08%`, `pp 2,571.3`) | — |
| **`q5_p2_q420`** | `exp/q4-20`, `q5-prod`, **Q4-20 全开** | **`3,447 MiB` (`+2,436`)** | **`20.0 GiB` (`-10 GiB`)** | **`3,372` (`7.76 GiB`)** | `192.98 tok/s` (`12.958 ms/r`, `58.51%`) | `188.58 tok/s` (`14.676 ms/r`, `59.97%`, **`pp 2,566.3`**) | `236.41 tok/s` (`14.972 ms/r`, `66.85%`, **`pp 2,600.2`**) | `191.26 tok/s` (`95.63/路`) |
| **`q5_p2_96k`** | `q5-prod` + `KV_RESIDENT=98304`, **Q4-20 全开** | **`1,523 MiB`** *(原不可能)* | **`20.0 GiB`** | **`3,372` (`7.76 GiB`)** | — | — | — | `96K/路` FP16 双路全常驻 PASS |
| **`q6_p2_q420`** | **`--preset q6-p2-512k`** (`UD-Q6_K_XL` `P=2×512K`, **新解锁**) | **`1,271 MiB`** *(原不可能)* | **`20.0 GiB`** | **`3,229` (`7.76 GiB`)** | **`194.74 tok/s`** (`13.357 ms/r`, `57.36%`) | **`182.06 tok/s`** (`14.743 ms/r`, `58.14%`, `pp 2,522.5`) | **`251.58 tok/s`** (`15.890 ms/r`, `68.39%`, `pp 2,557.4`, `keys=T/T/T`) | **`179.67 tok/s`** (`89.83/路`) |
| **`q6_p1_base`** | `last_good` (Q4-19), `q6-512k` (`P=1, 96K`) | `1,553 MiB` | `10.0 GiB` | `4,093` (`9.84 GiB`) | `201.32 tok/s` (`12.365 ms/r`, `56.69%`) | `201.63 tok/s` (`13.489 ms/r`, `60.34%`, `pp 2,499.0`) | `274.08 tok/s` (`14.873 ms/r`, `68.64%`, `pp 2,520.6`) | — |
| **`q6_p1_q420`** | `exp/q4-20`, `q6-512k`, `E12+PF_ALIAS+TC3` | **`1,867 MiB` (`+314`)** | `10.0 GiB` | **`3,229` (`7.76 GiB`)** | `200.75 tok/s` (`12.621 ms/r`, `56.56%`) | `196.32 tok/s` (`14.369 ms/r`, `60.15%`, **`pp 2,522.8`**) | `263.13 tok/s` (`15.083 ms/r`, `69.82%`, **`pp 2,556.6`**) | — |

- **工程取舍与建议**：默认关路径零回归（`short24 +0.36%`, `suite7 +2.24%`, `+0 B` VRAM）。开启全部三项显存优化后，Prefill 稳定提速 **`+0.79% ~ +1.43%`** 且借槽少 `-2.08 GiB`，但 `E12` 在 18K (`281` 块) 增加约 `+0.88 ms/rnd`、`BATCH_DIRECT_SLOT` 因单对话走 `run_slot_rows`（跳过单路融合 `qsa_dec_fused_kv_post`/`fuse_convab` 与异步 commit 重叠）增加约 `+0.78 ms/rnd`（合计约 `-4.4% ~ -5.5%` 解码吞吐）。因此既有 `q5-prod` / `q6-512k` 保持默认关闭以保极限单路速度，而 **`--preset q6-p2-512k`** 默认启用三件套，以极小单步代价换取单卡 MI50 此前无法企及的 **`UD-Q6_K_XL` `P=2×512K` 全专家常驻**能力。
- **归档目录**：[`docs/bench-results/2026-12-23-mi50-stage-q4-20/`](bench-results/2026-12-23-mi50-stage-q4-20/SUMMARY.md)。

### 3.16 Stage Q4-21：跨仓库高收益 `gfx906` 预填充突破——`CH=64` 4-blk/CU INT8 QSA `i8_v2` + 可选 `FWHT-64 sdot8 W4A4`（`mi50-stage-q4-21`，`49/49` 组 `0 B` spill，200K 突破 `3,061–3,153 tok/s`，`36/36` NIAH 100%）

本轮将 `glimmer-turbo-gfx906` 中验证有效的两项 `gfx906` 预填充核心技术择优移植至 Strata `Qwen4-35B-A3B`（全部独立封装于 `engine/src/kernels/cuda/gfx906_*.cuh`，保留 `flash_next` 跨几何兼容、opt-out/opt-in 开关与 `STRATA_BIT_EXACT=1` 自动关闭）：

#### 3.16.1 核心组件、双几何 ELF 门禁与精度验证

| 支柱 / 组件 | 核心实现与开关 | 新增/改动文件 | ELF 0-Spill (`q4_lite` / `flash_next`) | 精度与 Parity 门禁 |
| :--- | :--- | :--- | :---: | :--- |
| **Pillar 1A（实测证伪，已回退）** | FP16 稀疏并集 `W=4/8` QSA 预填充注意力 | 未合入（详见 §8.1.18） | V3 `0 B` spill | 真实 41K/200K 反慢 `+26.8% ~ +62.1%`，已干净回退 |
| **Pillar 1B: `i8_v2` + INT8 `PA_FAST=1`** | `CH=64` 2-Half 平衡累加、`uint16_t` 向量化 V 加载、LDS `s_vmax_run` 消除 `tmp[G]` 压力；`STRATA_GFX906_PA_I8_V2=1` 默认开；INT8 预设默认 `PA_FAST=1`（FP16 保持 `PA_FAST=0`） | `gfx906_qsa_prompt_i8_v2.cuh`, `qsa_prompt_attn.cu`, `strata-qwen4-35b.sh`, `elf-audit-gfx906.py` | 4 核 `58–61 VGPR` / `62–63 VGPR` (**`0 B` spill**, 4 blk/CU) | `qsa_prompt_attn_parity`: `q4_lite PA0 15.59 ms` (`0` fail, `3.92e-6`), `PA1 11.22 ms` (`0.000771`); `flash_next PA0 30.71 ms` (`0` fail), **`PA1 17.95 ms`**; KL `mean=0.01018` (`+0.0001`), **NIAH `9/9 (100%)`** |
| **Pillar 2: `TURBO_PREFILL` (`FWHT-64 + sdot8 W4A4`)** | 零 `ds_bpermute` 8×8 寄存器内 `FWHT-64 * D_64` 原地实时重排（`Q8_0` 复用 `Gemm::scratch_` `+0 B` 常驻 VRAM；`Q5_K/Q6_K` 懒分配 `~71 MiB` `B=32` 批工作区）+ `v_dot8_i32_i4` (`40.5 TOP/s`) 预填充 GEMM；默认 **OFF (`TURBO_PREFILL=0`, `+0 B` VRAM)**，可选 `--turbo-prefill` (`1`/`blk32`, `moe`, `max`/`blk256`)；**解码全程 100% 无损** | `gfx906_fwht_q40_common.cuh`, `gfx906_dense_w4a4_gemm.cuh`, `gfx906_moe_prefill_w4a4.cuh`, `gfx906_w4a4_prefill_parity.cu`, `gemm.cu`, `iq_kernels.cu`, `strata_gpu_engine.cmake`, `strata-qwen4-35b.sh` | Dense 7 核 `24–252 VGPR` + MoE 12 核 `31–125 VGPR` (**双几何均 `0 B` spill**) | `gfx906_w4a4_prefill_parity` **9/9 PASS (`0` fail)**; 32K+76K KL: `moe` `Top-1 91.41% / PPL 1.0253`, `blk32` **`Top-1 92.97% / PPL 1.0307`**, `blk256` `89.84% / 1.0499`; **3 组 Turbo NIAH 全部 `9/9 (100.0%)`（`245K@15%` 仅 `85.79 / 80.54 / 78.21 s`）** |
| **全量回归门禁** | `q4_lite` + `flash_next` 双几何编译 + 10 项 GPU Parity | `elf-audit-gfx906.py` | **49/49 组 `0 B` spill PASS** | `mmvq_multi_parity`, `native_grouped_parity`, `native_i8_parity`, `qsa_dec_fused_parity`, `gfx906_moe_prefill_parity` (`60/60`) 全 **0 fail** |

#### 3.16.2 隔离 `:8089` 无计时开销 41K / 200K Prefill 11 臂配对 A/B（`strata.last_good 0f4ec93b2` vs Stage Q4-21）

| 测试臂 | 模型 / KV / 模式 | 空闲 VRAM | 41K 引擎预填充 (`ms` / `tok/s`) | 41K 对比 | 200K 引擎预填充 (`ms` / `tok/s`) | 200K 对比 | 200K HTTP 墙钟 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pf_q6_i8_base` (`last_good`) | `UD-Q6_K_XL` INT8 192K (`PA0`) | `1,495 MiB` | `16,805 ms` (`2,466.4`) | 基线 | `84,019 ms` (`2,384.5`) | 基线 | `84.96 s` |
| **`pf_q6_i8_new_def` (新默认)** | `UD-Q6_K_XL` INT8 192K (`i8_v2 PA1`) | `1,495 MiB` | **`15,470 ms` (`2,679.2`)** | **`+8.63% (-1.34 s)`** | **`77,145 ms` (`2,596.9`)** | **`+8.91% (-6.87 s)`** | **`77.99 s`** |
| **`pf_q6_i8_turbo32`** | + `TURBO_PREFILL=1` (`blk32`) | `1,495 MiB` | **`13,264 ms` (`3,124.8`)** | **`+26.69% (-3.54 s)`** | **`65,432 ms` (`3,061.8`)** | **`+28.40% (-18.59 s)`** | **`66.39 s`** |
| **`pf_q6_i8_turbo256`** | + `TURBO_PREFILL=max` (`blk256`) | `1,495 MiB` | **`12,857 ms` (`3,223.6`)** | **`+30.70% (-3.95 s)`** | **`63,533 ms` (`3,153.4`)** | **`+32.25% (-20.49 s)`** | **`64.43 s`** |
| `pf_q6_fp16_base` (`last_good`) | `UD-Q6_K_XL` FP16 96K (`PA0`) | `1,561 MiB` | `16,017 ms` (`2,587.6`) | 基线 | `81,569 ms` (`2,456.1`) | 基线 | `82.51 s` |
| **`pf_q6_fp16_new_def` (新默认)** | `UD-Q6_K_XL` FP16 96K (`OFF`) | `1,561 MiB` | `15,959 ms` (`2,597.0`) | `+0.36%`（零回归） | `81,039 ms` (`2,472.2`) | `+0.65%`（零回归） | `82.00 s` |
| **`pf_q6_fp16_turbo32`** | + `TURBO_PREFILL=1` (`blk32`) | `1,561 MiB` | **`13,760 ms` (`3,012.2`)** | **`+16.41% (-2.26 s)`** | **`69,613 ms` (`2,877.9`)** | **`+17.17% (-11.96 s)`** | **`70.50 s`** |
| **`pf_q6_fp16_turbo256`** | + `TURBO_PREFILL=max` (`blk256`) | `1,561 MiB` | **`13,432 ms` (`3,085.7`)** | **`+19.25% (-2.59 s)`** | **`68,283 ms` (`2,934.0`)** | **`+19.46% (-13.29 s)`** | **`69.19 s`** |
| `pf_q5_fp16_base` (`last_good`) | `UD-Q5_K_XL` FP16 48K (`PA0`) | `4,699 MiB` | `15,679 ms` (`2,643.4`) | 基线 | `79,783 ms` (`2,511.1`) | 基线 | `80.83 s` |
| **`pf_q5_fp16_turbo32`** | `UD-Q5_K_XL` FP16 + `TURBO_PREFILL=1` | `4,699 MiB` | **`13,743 ms` (`3,015.8`)** | **`+14.09% (-1.94 s)`** | **`69,618 ms` (`2,877.7`)** | **`+14.60% (-10.17 s)`** | **`70.65 s`** |
| **`pf_q5_i8_turbo32`** | `UD-Q5_K_XL` INT8 + `TURBO_PREFILL=1` | `4,667 MiB` | **`13,249 ms` (`3,128.4`)** | **`+18.35% (-2.43 s)`** | **`65,481 ms` (`3,059.5`)** | **`+21.84% (-14.30 s)`** | **`66.41 s`** |

> **GPU 分项拆解（`STRATA_PREFILL_TIMING=1`，`q6-512k*` 200K）**：`qsa attn` 由 `17,364 → 10,415 ms (-40.0%, -6.95 s)`（`i8_v2 PA1` 反超 FP16 `13,596 ms` `-3.18 s`）；MoE `gemm gate/up` 由 `20,026 → 12,904 ms (-35.6%, -7.12 s)`；Dense `gdn + qsa_proj + gdn_out` 由 `19,554 → 15,220 ms` (`blk32`, `-4.33 s`) / **`13,351 ms` (`blk256`, `-6.20 s`)**。

#### 3.16.3 隔离 `:8089` 日常解码零回归与长上下文 16 臂配对 A/B（`short24` `temp=1.0`, `long8` `8×18K`, `suite7`）

| 套件 / 臂（`q6-512k` & `q6-512k-i8`） | `last_good` (`0f4ec93b2`) | Stage Q4-21 默认 (`OFF` / `i8_v2 PA1`) | Stage Q4-21 + `TURBO_PREFILL=1` (`blk32`) |
| :--- | :---: | :---: | :---: |
| **FP16 `short24`** (`24×256, T=1.0`) | `206.65 tok/s` (`12.636 ms/r`, `57.25%`) | **`204.56 tok/s` (`12.494 ms/r, -1.12%`, `57.34%`)** | — |
| **FP16 `long8`** (`8×18K, T=1.0`) | `207.98 tok/s` (`13.791 ms/r`, `pp 2,509.3`) | `201.93 tok/s` (`13.559 ms/r`, `pp 2,504.8`) | **`210.83 tok/s` (`13.759 ms/r`, `pp 2,863.6, +14.12%`)** |
| **FP16 `suite7`** (`含 30K Agent`) | `278.12 tok/s` (`14.840 ms/r`, `pp 2,532.6`, `keys=T/T/T`) | `269.13 tok/s` (`14.503 ms/r`, `pp 2,533.2`, `keys=T/T/T`) | **`271.65 tok/s` (`14.488 ms/r`, `pp 2,951.6, +16.54%`, `keys=T/T/T`)** |
| **INT8 `short24`** (`24×256, T=1.0`) | `196.41 tok/s` (`12.488 ms/r`, `55.02%`) | **`204.94 tok/s (+4.34%)` (`12.586 ms/r`, `57.93%`)** | — |
| **INT8 `long8`** (`8×18K, T=1.0`) | `217.78 tok/s` (`14.036 ms/r`, `pp 2,391.2`) | `203.82 tok/s` (`13.898 ms/r`, **`pp 2,585.6, +8.13%`**) | **`235.43 tok/s` (`14.426 ms/r`, `pp 2,968.9, +24.16%`)** |
| **INT8 `suite7`** (`含 30K Agent`) | `277.88 tok/s` (`15.040 ms/r`, `pp 2,407.6`, `keys=T/T/T`) | `263.55 tok/s` (`14.519 ms/r`, **`pp 2,609.7, +8.39%`**, `keys=T/T/T`) | **`271.12 tok/s` (`14.639 ms/r`, `pp 3,055.0, +26.89%`, `keys=T/T/T`)** |

- **归档目录**：[`docs/bench-results/2026-12-27-mi50-stage-q4-21/`](bench-results/2026-12-27-mi50-stage-q4-21/SUMMARY.md)。

### 3.17 Stage Q4-22：四支柱全链路突破——Qwen4 多系统根缓存 + 零借用短预填充 + 原生 `gfx906` R23 VRAM 启动环 + 零 LDS SGPR `Q8_0` 预填充 GEMM（`mi50-stage-q4-22`，双几何 `50/50` 组 `0 B` spill，`14/14` Parity 零失败，全预填充档位反超 `mi50-ruby Q6`）

本轮围绕 `mi50-ruby` 跨引擎对标暴露的四大差距逐一拆解落地（全部提供 opt-out 开关、`STRATA_BIT_EXACT=1` 自动保真与 `flash_next` 跨几何兼容），并对 3 项低收益/不安全候选给出实测 No-Go 结论（详见 §8.1.19）。

#### 3.17.1 四大合入支柱、双几何 ELF 门禁与 3 项干净 No-Go 总览

| 支柱 / 提交 | 核心实现与开关 | 主要文件 | ELF / Parity / 显存门禁 |
| :--- | :--- | :--- | :--- |
| **Pillar 1 (`0c7290031`)：Qwen4 多系统根检查点** | 合并连续 `<|im_start|>system` 块（Turn 0 `effort+tools` + Turn 1 实际 `system`）并防止 `root_at > prompt_cache_every` 时周期点抢占 `checks[0]`；`STRATA_PROMPT_CACHE_MULTI_SYS=1` 默认开 | `root_boundary.hpp`, `root_boundary_test.cpp`, `generate.cpp`, `cpu.cmake` | `root_boundary_test` **`48` checks PASS**（双几何）；`+0 B` VRAM；20K Agent 复用 `3,700 → 19,929` tok，无工具 3K `0 → 3,126` tok（`1.61 → 0.37 s`） |
| **Pillar 3 (`912d80afa`)：短预填充固定税消除** | **Lever 3A (`STRATA_PF_STAGE_LAZY=1`)**：仅在超出 `kv_resident` 时按实际页数借用 KV stage，消除 `1,024 MiB`（`426` 槽）幽灵借用 + `ensure_direct_kv_resident` 回绕重热；**Lever 3B (`STRATA_PF_SHORT_OWN=1`)**：在空闲 VRAM 内自动划出 `short_own`（`q6-512k`: `1,792` tok / `624 MiB`，`q5-prod P=2` 自动跳过） | `stage_lazy_rule.hpp`, `stage_lazy_rule_test.cpp`, `prefill.{hpp,cpp}`, `generate.cpp`, `cpu.cmake` | `stage_lazy_rule_test` **`72` checks PASS**（双几何）；`q6-512k` 建图后余 `917 MiB`（`>= 900 MiB`）、`q5-prod P=2` 余 `1,019 MiB`（`>= 800 MiB`）；`105K→10K` 回绕 `100%` VRAM 命中；`440 tok +59.7%`、`1.6K +40.8%` |
| **Pillar 2B (`b75ce42bd`)：原生 `gfx906` R23 VRAM Kernarg 环 + L2 代码预取** | 无 `LD_PRELOAD` 原生 ROCr 强符号拦截（`ENABLE_EXPORTS ON`），`4 MiB/队列` 64B 对齐紧致字节环（`16.0 MiB` 总窗口）+ `hsa_queue_create` 预热避免 `ttm_bo_vm_fault` + L2 代码预取桩；`STRATA_GFX906_R23_KARG=1` & `CODE=1`（`STRATA_BIT_EXACT=1` 自动关闭） | `gfx906_launch_vram.{hpp,cpp}`, `hip.cmake`, `generate.cpp`, `strata-qwen4-35b.sh` | `n_vram=99.62%` / `n_stub=98.67%` / 解码 `ring_full=0`；`q6-512k` 建图后余 `915 MiB` / `q5-prod P=2` 余 `997–1,017 MiB`；原生 `seeds.py` **`+6.44%` (`-1.081 ms/r, -9.09%`)** |
| **Pillar 4B (`343ddafde`)：零 LDS SGPR `Q8_0` `SoA64` 预填充 GEMM** | 1,893 条零 `v_alignbyte_b32` 内联汇编直接 SGPR 广播激活，零 LDS、`+0 B` VRAM、`STRATA_GFX906_DENSE_Q8_SGPR=1`（`!soa16 && N>=2048 && grid_sgpr>=60`，`STRATA_BIT_EXACT=1` 自动回退，`hc_upmix` 保持融合） | `gfx906_dense_i8_sgpr_asm.inc`, `gfx906_dense_i8_sgpr_gemm.cuh`, `gfx906_dense_i8_gemm.cuh`, `gemm.cu`, `gfx906_dense_q8_gemm_parity.cu`, `elf-audit-gfx906.py`, `strata-qwen4-35b.sh` | **双几何 `50/50` 组 `0 B` spill**（新组 `2` 核 **`27–84 VGPR / 32–100 SGPR / 0 B spill`**）；`gfx906_dense_q8_gemm_parity` **`0` fail, `bit_diff=0`, 峰值 `36.1 TOP/s (+20.9%)`**；40.5K `gdn -16.9%` / `qsa proj -15.0%` / `gdn out -15.4%` |
| **3 项干净 No-Go + 全套回归门禁** | P2A（`ROC_ACTIVE_WAIT_TIMEOUT` `0.00 ms`）、P4A（`gdn_rec_gfx906` 已胜 `scan9`，已干净回退）、P5（`Q6_K` Down `95.1%` HBM2 峰值 & `R27_HC` 禁用自旋锁） | 详见 §8.1.19 | **14/14 CPU+GPU Parity 零失败**；`STRATA_BIT_EXACT=1` 解码 (`afbcc92546a9e82e...`) 与预填充 (`541eada0c22ae7a2`) SHA256 逐字节一致；**`43.5K/177.2K` FP16 + `340.2K` INT8 (`2,603.7 tok/s`) NIAH `3/3 (100%)`** |

#### 3.17.2 隔离 `:8089` 最终综合配对 A/B（`strata.last_good 813444c47` vs Stage Q4-22，`CONV_SPILL_MIB=0`）

| 套件 / 配置 | Stage Q4-21 (`last_good`) | **Stage Q4-22 (`exp/q4-22`)** | 实测提升 |
| :--- | :---: | :---: | :---: |
| **`q6-512k` `short24`** (`24×256`, `temp=1.0`) | `206.44 tok/s` \| `12.520 ms/r` (`57.81%`) | **`220.07 tok/s` \| `11.662 ms/r`** (`57.75%`) | **`+6.60% tok/s` \| `-0.858 ms (-6.85%)`** |
| **`q6-512k` `long8`** (`8×18K`, `temp=1.0`) | `200.22 tok/s` \| `13.424 ms/r` (`pp 2,453.9`) | **`212.36 tok/s` \| `12.673 ms/r`** (**`pp 2,597.6`**) | **`+6.06% tok/s` \| `-0.751 ms (-5.59%)` \| `pp +5.85%`** |
| **`q6-512k` `suite7`** (`keys=T/T/T`) | `15.080 ms/r` (`pp 2,443.6`, `agent_t1 2,548.6`) | **`13.583 ms/r`** (**`pp 2,590.6`, `agent_t1 2,682.7`**) | **`-1.497 ms (-9.93%)`**；4 项贪心 **`+6.19% ~ +8.87%`**，`json_edit` pp **`+54.97%`** |
| **`q6-512k` FP16 无计时 `41K / 200K`** (`915 MiB` 余) | `2,597.0` / `2,472.2 tok/s` (`16.67 / 82.00 s` 墙钟) | **`2,731.0` / `2,585.0 tok/s`** (**`15.78 / 78.51 s`** 墙钟) | **`+5.16% (-0.78 s)` / `+4.56% (-3.54 s)`** |
| **`q6-512k-i8` INT8 无计时 `41K / 200K`** (`953 MiB` 余) | `2,679.2` / `2,596.9 tok/s` (`16.21 / 77.99 s` 墙钟) | **`2,810.7` / `2,716.8 tok/s`** (**`15.44 / 74.63 s`** 墙钟) | **`+4.91% (-0.72 s)` / `+4.62% (-3.40 s)`** |
| **`q6-512k-i8` + `TURBO_PREFILL=1` `41K / 200K`** | `3,124.8` / `3,061.8 tok/s` (`13.99 / 66.39 s`) | **`3,144.9` / `3,068.3 tok/s`** (**`13.91 / 66.21 s`**) | `+0.64%` / `+0.21%`（零回归） |
| **`q5-prod` (`P=2`, `48K` 驻留) 双路并发** | `1,019 MiB` 余（P3 后） | **`233.02 tok/s` 总吞吐**（建图后 **`997 MiB` 余**） | **PASS（`>= 800 MiB` 红线）** |

#### 3.17.3 跨引擎 `mi50-engine` 基准对比（`SC117 UD-Q6_K_XL`：`mi50-ruby` vs Stage Q4-21 vs Stage Q4-22）

| 基准项（`--seeds 2` / `prefill.py`） | `mi50-ruby Q6` | `Strata Q4-21` | **`Strata Q4-22`** | Q4-22 vs Q4-21 | Q4-22 vs `mi50-ruby Q6` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`code.py` 总计（6 项编程）** | `156.9 tok/s` | `313.4 tok/s` | **`337.0 tok/s`** | **`+7.53%`** | **`2.15×`** |
| **`seeds.py` (`chat / dutch / code / edit / think`)** | `115.0 / 105.8 / 145.3 / 179.9 / 108.0` | `176.7 / 141.0 / 277.0 / 434.7 / 163.1` | **`185.9 / 150.4 / 301.8 / 467.3 / 180.4`** | **`+5.2% / +6.7% / +9.0% / +7.5% / +10.6%`** | **`1.42× ~ 2.60×`** |
| **`prefill.py` `pp1k / pp4k / pp16k / pp32k` (`tok/s`)** | `2,264.9 / 2,164.9 / 2,110.7 / 1,918.3` | `1,665.8 / 2,308.5 / 2,515.3 / 2,552.4` | **`2,444.7 / 2,526.4 / 2,653.4 / 2,689.6`** | **`+46.8% / +9.4% / +5.5% / +5.4%`** | **`+7.9% / +16.7% / +25.7% / +40.2%`（全胜！）** |
| **`prefill.py` 20K Agent `first_s / next_s`** | `9.60 s` / `0.23 s` | `8.63 s` / `6.91 s` | **`8.10 s` / `0.42 s`** | **`16.5×` 提速（`-6.49 s`）** | 首轮快 `1.50 s`；复轮迫近 `0.42 s` |

- **归档目录**：[`docs/bench-results/2026-12-28-mi50-stage-q4-22/`](bench-results/2026-12-28-mi50-stage-q4-22/SUMMARY.md)。

### 3.18 Stage Q4-23：多模态直槽全链路缓存（`GENI`/`BGENI`）+ 跨对话长系统提示误删修复 + 并发 M-RoPE 隔离与 `slot_held` 同步（`mi50-stage-q4-23`，双几何 `50/50` 组 `0 B` spill，多模态/多对话端到端验证 `1/8 → 8/8 PASS`）

针对线上 `:8082`（`q6-p2-512k`，`STRATA_BATCH_DIRECT_SLOT=1`）对话一旦带图（`GENI`）后续每轮即丢失全部图后 KV 与检查点、退化为重复重算 `31K → 59K+` token（`~21–22 s/轮`）的生产故障，本轮对引擎 `BSlot`、RAM `ConversationCache`、200 GiB SSD `ConversationSpill` 及 Python `serve/server.py` 进行了全链路缓存审计，一并定位并根治 **8 项缓存与并发隐患**（默认启用，`STRATA_SLOT_IMG_CACHE=0` 可一键回退）：

#### 3.18.1 八项全链路缓存与并发修复总览

| 编号 / 模块 | 根因隐患 | 修复方案与开关 | 主要文件 |
| :--- | :--- | :--- | :--- |
| **1. 直槽多模态槽留存与泊车 (`STRATA_SLOT_IMG_CACHE=1`)** | `plan_egress` 要求 `!has_images`、槽匹配跳过 `!req_imgs.empty()`、`BSlot` 无 `imgs`、`park_slot` 拒绝 `sl.img`，导致带图对话每轮清空槽缓存且无法泊入 RAM/SSD | `plan_egress(..., allow_slot_images)` 保留带图槽；`BSlot` 记录 `std::vector<ImgKey> imgs`，支持槽内原地前缀/检查点复用与 `park_slot` 泊入 RAM/SSD（`STRATA_SLOT_IMG_CACHE=0` 可关闭） | `batch_direct_slot.hpp`, `generate.cpp`, `strata-qwen4-35b.sh` |
| **2. CUDA/HIP 全局 `d_mrope` 并发活跃槽排空保护** | CUDA/HIP 单卡共享一张 `d_mrope[max_cells][3]` 表；另一槽解码中途若有新请求写入/重置 `d_mrope` 会污染活跃解码槽位置编码 | 在 `batch_on() && (geni \|\| !mrope_identity \|\| active_has_img)` 时先排空活跃解码步再改写 `d_mrope`；纯文本双路 `P=2` 保持零排空开销 | `generate.cpp` |
| **3. 单路直槽 `DONE slot=<id>` 与 `server.py` `slot_held` 同步** | `STRATA_BATCH_DIRECT_SLOT=1` 下单路 `GEN`/`GENI` 写入 `bs[direct_slot]` 却未上报槽号，`server.py` `slot_held` 恒为 `0`，导致 844 tok 侧请求（标题/摘要）顶掉 131K 主对话 | `DONE` 追加 `slot=<direct_slot>`，`server.py` 在正常结束与 EOS 提前关闭流时同步更新 `slot_held`/`slot_used`，激活 `SIDE_REQUEST_MIN=2048` 侧请求隔离与零拷贝槽亲和 | `generate.cpp`, `terminal/serve/server.py` |
| **4. 多模态 `<\|image_pad\|>` 推理尾巴还原 (`#10018`)** | `_remember_reasoning` 直接截取展开后最后 `160` token，被 `1K–4K` 个 `<\|image_pad\|>` 挤掉图前用户文本；纯图片轮 `tail` 为空导致无法匹配 `<\|vision_end\|>` | 解码 `ctx_tail` 前先滤除 `<\|image_pad\|>`，并在 `_reasoning_for` 支持纯图轮 `<\|vision_end\|>` 锚点，确保客户端剥离 `reasoning_content` 后仍 `100%` 命中后缀 KV | `terminal/serve/server.py` |
| **5. `ConversationKvReuse` 图像哈希截断与按槽复用** | 同尺寸不同图片拥有完全相同的 `<\|image_pad\|>` token 序列；旧 `ConversationKvReuse` 无 `imgs` 与 `slot` 字段，存在跨图脏 KV 复用风险且 `park_slot` 无法复用保留主机 KV | 为 `ConversationKvReuse` 增加 `imgs` 与 `slot`，在图像哈希分叉处严格截断 `take_reuse_for`，并打通 `park_slot` 按槽主机 KV 字节零拷贝留存 | `conversation_cache.hpp`, `generate.cpp` |
| **6. `CheckpointSlotInPlace` 重生成/编辑去重** | 直槽原地回退跳过 `reply_replaced` / `pin_sibling` / `rewind_skip` / `park_worth`，每次重生成都会把废弃旧回复冗余泊入数 GiB 缓存 | 在 `CheckpointSlotInPlace` 补齐 `live_tail_is_replaced_reply` 跳过冗余泊车与共享根 `pin_sibling` 钉扎 | `generate.cpp` |
| **7. 直槽长预填充中途取消检查点保留** | `STRATA_BATCH_DIRECT_SLOT=1` 下长预填充中途取消会清空已落盘的 `root_at` 与周期检查点，且在 `checks.clear()` 后误打 `0 checkpoints` 日志 | 取消时保留已完成的槽内检查点（含多模态 `keep_cancelled`），修正日志记录真实 `logged_checks_n` | `generate.cpp` |
| **8. 跨对话长系统提示误删修复（RAM + 200 GiB SSD）** | `conversation_rewritten_tail_held` 仅检查 `n - l <= n / 4` 与任一共享检查点 `p <= l`；当多条独立对话共享长系统+工具提示（`root_at >= 75%` 总长，如 `20K` 系统提示 + `2K–4K` 对话）时，新对话泊车会命中 `p = root_at` 并把其它兄弟对话从 **RAM 与持久化 SSD** 同时误删！ | 在 `conversation_rewritten_tail_held` 增加 `l >= deepest_len` 守卫：唯有公共前缀推进到原快照最深检查点（即真正的单轮助手尾部重渲染）才判定为 supersede，彻底根除兄弟对话互相误删 | `conversation_cache.hpp`, `conversation_cache_test.cpp` |

#### 3.18.2 门禁、多模态/多对话端到端 `:8089` 实测与配对 A/B 基准

- **双几何零溢出与单元/GPU Parity 门禁**：
  - `q4_lite` 与 `flash_next` 双几何构建零警告通过，**`50/50` 组受保护 `gfx906` 热核 `0 B` spill PASS**；
  - C++ 单测（`batch_direct_slot_test` `839/839`、`conversation_cache_test` `14,436+` checks、`conversation_spill_test`、`root_boundary_test`、`reply_branch_test` `16/16` 等）、Python `serve` 单测（**`31/31 PASS`**）及 GPU `mmvq_multi_parity` / `native_grouped_parity`（**`0` fail**）全部通过。

| 隔离 `:8089` 验证 / 配对基准（`q6-p2-512k` BF16，`CONV_SPILL_MIB=0`） | Stage Q4-22 (`last_good 2d736c0d5`) | **Stage Q4-23 (`mi50-stage-q4-23`)** | 实测提升 / 结论 |
| :--- | :---: | :---: | :---: |
| **`verify_multimodal_direct_slot_cache.py` 总检查项** | `1 / 8` 通过 | **`8 / 8` 全部通过（100%）** | **全链路修复闭环** |
| **带图第 2 轮（剥离 `reasoning_content`）复用 / 延迟** | `0 / 4,090` 复用（`2,053.0 ms`） | **`4,060 / 4,090` 复用（仅算 `30` tok，`300.5 ms`）** | **`6.83×` 提速** |
| **带图第 3 轮原地槽复用 / 延迟** | `0 / 4,166` 复用（`2,176.2 ms`） | **`4,145 / 4,166` 复用（仅算 `21` tok，`364.1 ms`）** | **`5.98×` 提速** |
| **单路 `GENI` 后 `server.py` `slot_held[0]`** | `0` tok（侧请求无保护） | **`4,252` tok** | **侧请求防驱逐生效** |
| **同尺寸不同图片 (`224×224`) KV 隔离** | `0 / 3,910` 复用 | **`3,829 / 3,910` 复用** | **仅复用系统前缀，图后严格隔离** |
| **穿插 3 条兄弟对话泊车后再回带图第 4 轮** | `0 / 4,284` 复用（`2,517.6 ms`） | **`4,252 / 4,282` 复用（仅算 `30` tok，`433.3 ms`）** | **`5.81×` 提速（零跨对话误删）** |
| **带图第 4 轮 Regenerate 回退检查点** | `3,829 / 4,284` 复用（`714.3 ms`） | **`4,278 / 4,282` 复用（仅算 `4` tok，`266.0 ms`）** | **`2.69×` 提速（`reply_replaced` 生效）** |
| **并发 `GENI` + 纯文本 `GEN` M-RoPE 贪心一致性** | `true / true` | **`true / true`** | **与单路逐字一致** |
| **配对 `short24`** (`24×256`, `temp=1.0, top_p=0.95`) | `218.70 tok/s` \| `11.85 ms/rnd` (`57.22%`) | `216.25 tok/s` \| **`11.74 ms/rnd (-0.95%)`** (`57.24%`) | **无回归** |
| **配对 `long8`** (`8×18K`, `temp=1.0, top_p=0.95`) | `205.52 tok/s` \| `13.22 ms/rnd` (`59.28%`) | **`209.47 tok/s (+1.92%)`** \| `13.41 ms/rnd` (`59.52%`) | **无回归** |
| **配对 `suite7`** (`4 贪心 + zh_t07 + 30K Agent`) | `278.19 tok/s` \| `14.22 ms/rnd` (`pp 2,722.2`, `keys=T/T/T`) | `266.57 tok/s` \| **`13.87 ms/rnd (-2.41%)`** (`pp 2,720.9`, `agent_t3 287.8`, `keys=T/T/T`) | **单轮延迟 `-2.41%`，4 项贪心零偏差** |

- **归档目录**：[`docs/bench-results/2026-12-30-mi50-stage-q4-23/`](bench-results/2026-12-30-mi50-stage-q4-23/SUMMARY.md)。

### 3.19 Stage Q4-24：按槽独立 M-RoPE 显存切片（`STRATA_SLOT_MROPE=1`）——消除双路超长思考下的图文排空队头阻塞，实现真正零等待 `P=2` 图文并发（`mi50-stage-q4-24`，双几何 `50/50` 组 `0 B` spill，`12/12` 并发图文+多模态回归全过）

针对线上双路（`P=2`）实战中“当 Slot 1 进入 `66,000+` token（`6+` 分钟）超长 `<think>` 解码时，Slot 0 带图对话（`BGENI`）因等待单张全局 `d_mrope` 排空而被队头阻塞”的问题，本轮将 CUDA/HIP 的 M-RoPE 位置表升级为 **按槽独立连续切片 `[1 + batch_slots][max_cells][3]`**（`STRATA_SLOT_MROPE=1` 默认开启，`=0` 可回退至单表排空），彻底消除活跃槽排空等待：

#### 3.19.1 核心设计与零寄存器/零重捕图实现

| 模块 | 核心实现 | 主要文件 | 资源与门禁表现 |
| :--- | :--- | :--- | :--- |
| **`[1 + P]` 连续 M-RoPE 显存切片 (`STRATA_SLOT_MROPE=1`)** | 第 `0` 片专供 `Prefill` 与非批量单路；每个 batch 槽 `b` 独占第 `b + 1` 片（偏移 `(b + 1) * (max_context + 64)`）；物理状态数组 `slot_mrope_identity[b]` 独立于 `BSlot` 之外防 `BSlot{}` 重置，纯文本槽零拷贝、图文/回退经 HBM2 `cudaMemcpyDeviceToDevice` 仅耗时 `~7 us` | `batch_direct_slot.hpp`, `generate.cpp`, `strata-qwen4-35b.sh` | `P=2, 512K` 仅增 **`12 MiB`** VRAM；`q6-p2-512k` 建图后余 `1,257 MiB`（保住 `1,536` tok `short_own` 后余 **`841 MiB >= 800 MiB`**） |
| **`Verifier` / `QSA Indexer` / `MtpDrafter` 零 VGPR 槽偏移寻址** | `Verifier::stage_batch` 将 `h_pos_`（`pos_q/k/i`）偏移至 `(rows[t] + 1) * stride + pos[t]`（`h_step_` 与 `h_commitb_` 保持原序列 cell 索引），现有 `mrope_pos` 零指令改动直读对应槽切片；`QsaIndexerGroups` / `QsaIndexerCommitGroups` 增加标量 `mtab_off[kWindowMaxT]`，`MtpDrafter` 增加 `mrope_cell_offset_` | `verify.{hpp,cpp}`, `native_qsa_indexer.{hpp,cu}`, `mtp.{hpp,cpp}` | **双几何 `50/50` 组 `0 B` spill PASS**（`+0` VGPR）；`batch_direct_slot_test` **`853/853 PASS`**；`mmvq_multi_parity` & `native_grouped_parity` **`0` fail** |

#### 3.19.2 隔离 `:8089` 双路长解码并发图文实测与配对回归基准（`q6-p2-512k` BF16，`CONV_SPILL_MIB=0`）

| 测试项 / 套件 | Stage Q4-23 (`mrope_base`, 单表排空) | **Stage Q4-24 (`mrope_new`, 按槽切片)** | 实测提升 / 结论 |
| :--- | :---: | :---: | :---: |
| **`verify_slot_mrope_concurrent.py` + Q4-23 回归** | `2 / 4` 通过 | **`4 / 4` + `8 / 8`（`12/12` 100% PASS）** | **彻底消除队头阻塞** |
| **另一槽 1,024-tok 长解码中插入 `BGENI` 首轮** | TTFT `3,063.3 ms`（总 `3,715.5 ms`） | **TTFT `543.4 ms`（总 `1,296.0 ms`，比长解码早 `4.79 s` 完成）** | **TTFT `5.64×` 提速**（66K 长思考场景由 `385+ s` 降至 `~0.5 s`） |
| **另一槽长解码中插入 `BGENI` 第 2 轮（复用 `3,049 / 3,082` tok）** | TTFT `2,896.9 ms`（总 `3,232.0 ms`） | **TTFT `352.4 ms`（总 `724.1 ms`，比长解码早 `5.15 s` 完成）** | **TTFT `8.22×` / 总耗时 `4.46×` 提速** |
| **双槽同时跑不同长宽比图片（`336×112` + `224×224`）贪心一致性** | `true / true` | **`true / true`** | **双槽独立 M-RoPE 逐字精确** |
| **图文槽切回双路纯文本恒等表重置一致性** | `true / true` | **`true / true`** | **恒等表恢复逐字精确** |
| **配对 `short24` / `long8` / `suite7`** | `11.82` / `13.34` / `14.18 ms/r`（`suite7 287.78 tok/s`） | **`11.83` (`+0.09%`) / `13.23` (`-0.85%`) / `14.42 ms/r`（`suite7 286.21 tok/s`, `pp 2,719.3`, `keys=T/T/T`）** | **零解码/预填充性能回归** |

- **归档目录**：[`docs/bench-results/2026-12-30-mi50-stage-q4-24/`](bench-results/2026-12-30-mi50-stage-q4-24/SUMMARY.md)。

### 3.20 Stage Q4-25：UTF-8 字节等价 Token-ID 前缀对齐（`STRATA_BYTE_PREFIX_ALIGN=1`）+ 滚动中途解码 GDN 检查点（`STRATA_DECODE_CKPT_INTERVAL=16384`）+ Qwen4 行内 `<tool_call>` 拦截重试（`mi50-stage-q4-25`，100% 无状态 API 零篡改合规，双几何 `50/50` 组 `0 B` spill）

针对真实 `XHigh` 超长思考（单轮 `30K–49K+` tokens）Agent 会话中暴露的两类顽疾——(1) `temp=1.0` 采样产生非规范 BPE 切分（如 `"+p"+"el"` vs `"+"+"pel"`）叠加客户端对 `170,000+` 字符 `reasoning_content` 的微小空白/尾部改动，导致整条精确回复签名缓存未命中并因解码期零检查点而一路回退 `49K` tokens 至 `turn_at`（耗时 `19 s`）；(2) Qwen4 模板不强制在 `<tool_call>` 前换行（如 `...and check it.<tool_call> <function=Edit>`），当模型受 Claude Code 先验影响幻觉出未声明的 `Edit` 工具名时绕过了原本仅检查行首 `_line_start` 的 `ToolMarkupHold`——本轮在不篡改客户端任何历史消息文本（**100% 遵循无状态 API 契约**）的前提下完成三层根治闭环：

#### 3.20.1 `Edit` 工具幻觉精度溯源（`fast_prod` vs `ref_fp16` 教师强制 `LP` 与 62.5K 多随机种子 A/B）

- 在复刻 Alma 1,850 行 Three.js 体素 `index.html` 上下文（`12,694` prompt tokens，仅声明 `{Read, Write, run_script}`）并精确定位到 `...and check it.<tool_call> <function=` 后的首个工具名 token 上，对比线上全速核 `fast_prod`（`STRATA_DENSE_I8=1` + 全部 `gfx906` 快路径核）与纯 FP16/FP32 参考核 `ref_fp16`（关闭 `DENSE_I8` / `DENSE_Q8_GEMM` / `MOE_PF_SOA64` / `HC_PF_I8` / `MMVQ_FAST` / `QSA_SEL_PF`）：
  - **`fast_prod`**：`run` (`run_script`) `logprob = -0.0625` (`93.94%`)、`Write` `-3.3800` (`3.40%`)、`Read` `-5.5973`、`Edit` **`-9.3644` (`0.0086%`)**；
  - **`ref_fp16`**：`run` (`run_script`) `logprob = -0.1411` (`86.84%`)、`Write` `-3.1221` (`4.41%`)、`Read` `-3.8790`、`Edit` **`-6.9988` (`0.0913%`)**。
- **结论**：`gfx906` 优化核**不仅没有抬高 `Edit` 概率，反而比纯 FP16 参考更低**（`0.0086%` vs `0.0913%`），且 62.5K 上下文贪心 + 3 组 `temp=1.0` 随机种子均正常调用已声明工具；模型偶发写出 `<function=Edit>` 纯属其在 8 分钟长思考中显式规划 `"Two small edits"` 后触发了基座模型训练期的 `{Read, Write, Edit}` Agent 先验（即便是纯 FP16 参考，`edit`/`Edit` 也位于未声明词的前 8–9 名），并非推理引擎量化或算子精度损失所致。

#### 3.20.2 三层架构设计与关键不变式

| 层级 | 核心实现 | 主要文件 | 安全不变式与开销 |
| :--- | :--- | :--- | :--- |
| **1. 服务端字节等价 Token-ID 前缀对齐 (`STRATA_BYTE_PREFIX_ALIGN=1`)** | 缓存每轮真实输入+生成 token ID 序列（含 `finish="stop"\|"length"`）；新请求渲染完整 `prompt` 后按 UTF-8 字节流以 C 切片倍增二分求最长公共前缀，仅桥接 `<think>` / `</think>` / `<tool_call>` / `<\|im_end\|>` 紧邻的 Jinja `\| trim` 结构空白（若桥后 `0` token 匹配或回退至桥端则自动撤销桥接，绝不注入幽灵换行），严格校核特殊/控制 token 与 `#537` `plain` 区间等价性，分叉处验证预分词切分不动点 `split_fn(prompt[c:w1]) == pieces[idx:]` 后仅对未命中后缀跑 BPE | `byte_prefix_align.py`, `server.py`, `test_byte_prefix_align.py` | **零客户端内容篡改**：客户端清空/截断/编辑的文本 100% 原样生效；未改动前缀 100% 保留采样非规范 BPE token ID（子毫秒级对齐） |
| **2. Qwen4 行内 `<tool_call>` 流式暂存与自动重写** | `ToolMarkupHold` 与 `dead_markup_tail` 放宽 `<tool_call>` 至三反引号围栏及行内单反引号之外的任意行内位置（后跟 `<` / `{` / ```` ``` ```` / `function=` 或流尾截断时触发暂存），遇到行内普通散文（如 `"<tool_call> opens a block"`）立即原样释放；裸 `<function=` 仍维持严格行首防误判 HTML/代码片段 | `server_parts/core.py`, `test_tool_markup_retry.py` | 流式 SSE **零 `<tool_call>` XML 泄漏**，自动回退一次提示模型改用已声明工具（如 `Write`） |
| **3. 引擎滚动中途解码 GDN 检查点 (`STRATA_DECODE_CKPT_INTERVAL=16384`, `KEEP=3`)** | 单路/`STRATA_BATCH_DIRECT_SLOT=1` 与多槽 `batch_step` 每解码 `16,384` tokens 保存轻量级 `mid_decode=true` 运行态锚点（复用 `CheckpointPool`，零 KV 拷贝）；独立环形上限管理，**绝不挤占或驱逐 `root_at`、周期 prompt 检查点、`pinned` 与 `turn_at`**；原地回退中途检查点时自动识别单轮尾部替换跳过冗余全量 KV 泊车；进入下一轮并生成新常规检查点后自动回收旧中途锚点；泊车/落盘前按 `prompt_cache` 上限裁剪多余中途锚点保持 `.session` 100% 向后兼容 | `decode_ckpt.hpp`, `generate.cpp`, `conversation_cache.hpp`, `decode_ckpt_test.cpp` | 单次保存仅 **`14.5–14.8 ms`**（占 16K 解码周期 `< 0.02%`），`KEEP=3` 覆盖 `64K` 单轮回复任意位置编辑回退 `< 16K` tokens（`~1–3 s`） |

#### 3.20.3 隔离 `:8089` 端到端实测与配对回归基准（`q6-p2-512k` BF16，`CONV_SPILL_MIB=0`）

| 验证项 / 基准套件 | Stage Q4-24 (`last_good d23c49c7e`) | **Stage Q4-25 (`mi50-stage-q4-25`)** | 实测结论 |
| :--- | :---: | :---: | :--- |
| **双几何 ELF 审计 + C++/Python 单测 + GPU Parity** | `50/50` `0 B` spill | **`50/50` `0 B` spill + `decode_ckpt_test` + `47/47` Python 单测 + Parity `0` fail** | **全门禁零警告/零失败通过** |
| **`EXACT_REPLY_CACHE=0` 下 `temp=1.0` `3,119`-tok 长思考次轮复用** | BPE 重分词漂移回退 `turn_at` | **`3,709 / 3,726` 原地零拷贝全量复用（仅读新增 `17` tok）** | **彻底根治 BPE 重分词漂移** |
| **客户端中途编辑 `2,718`-tok 思考尾部（注入 `CLIENT_EDIT_ANCHOR_9481`）** | 回退至 `turn_at` (`95` tok) | **原地回退至 `+2,048` 中途检查点（`0` KV 拷贝、`0` 冗余泊车，精准复述锚点词）** | **中途锚点回退 + 零篡改双重验证通过** |
| **流式行内工具调用拦截与重写** | 行内 `<tool_call> <function=Edit>` 原样漏出 | **流式正文零 XML 泄漏，干净输出工具调用 `Write`** | **消除行内未声明工具标签裸露** |
| **配对 `short24`** (`24×256`, `temp=1.0, top_p=0.95`) | `219.40 tok/s` \| `11.93 ms/rnd` (`56.96%`) | `216.03 tok/s` \| **`11.71 ms/rnd (-1.79%)`** (`56.96%`) | **单轮延迟 `-1.79%`，接受率一致** |
| **配对 `long8`** (`8×18K`, `temp=1.0, top_p=0.95`) | `203.92 tok/s` \| `13.23 ms/rnd` (`58.43%`) | **`206.45 tok/s (+1.24%)`** \| **`13.04 ms/rnd (-1.48%)`** (`61.31%`) | **吞吐与单轮延迟双优** |
| **配对 `suite7`** (`4 贪心 + zh_t07 + 30K Agent`) | `287.20 tok/s` \| `14.52 ms/rnd` (`69.29%`) | `277.65 tok/s` \| **`14.09 ms/rnd (-2.93%)`** (`69.58%`, `code_py 309.9`, `json 387.9`, `pp 2,719.2`, `agent_t3 287.0`) | **单轮延迟 `-2.93%`，4 项贪心全部加速/持平** |

- **归档目录**：[`docs/bench-results/2026-12-30-mi50-stage-q4-25/`](bench-results/2026-12-30-mi50-stage-q4-25/SUMMARY.md)。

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

### 5.3 RAM + NVMe SSD 两级会话缓存实测（跨模型统一 200 GiB 全局 LRU 共享池）

全预设默认开启两级会话缓存（均可通过环境变量覆盖）：
- **一级 RAM 缓存**：`CONV_CACHE_MIB=36864`（生产档 `q5-prod` 36 GiB / 64 槽，其余档 48 GiB 按需分配）、`EXACT_REPLY_CACHE=1`
- **二级 NVMe SSD 跨模型共享池**（`engine/include/strata/core/conversation_spill.hpp`，`STRATA_SPILL_POOL_ROOT=/work/Strata-data/conversation-spill-pool`）：
  - 所有模型（SC117 abliterated Q5、Huihui abliterated Q5、Qwen4 原版 Q5/Q4、Qwen3.8 IQ3_S 以及后续任意新增模型）共享同一个 **`CONV_SPILL_MIB=204800`（200 GiB）总上限**，同时按 `<pool_root>/<model-bucket>/fp-<hex>` 分桶隔离：
    - `qwen4-sc117-q5_k_xl`、`qwen4-huihui-q5_k_xl`、`qwen4-official-q5_k_xl`、`qwen4-official-q4_k_xl`、`qwen38-iq3_s`（新模型只需指向 `<pool_root>/<新模型名>` 并传 `STRATA_SPILL_POOL_ROOT` 即可无缝纳入）。
  - **互不干扰 + 规避同指纹碰撞**：每个模型仅匹配/加载自己分桶内的会话（例如原版 Qwen4 与仅修改 3–31 层的 Huihui 均哈希为 `fp-981bf2bdafb1a6a4`，分桶彻底杜绝跨模型 KV 污染），启动不再删除兄弟模型目录。
  - **全局以新替旧（LRU）**：启动时扫描池内其它未加锁模型目录的 `conv-*.meta/.session` 并计入同一 `200 GiB` 配额；触发配额淘汰时优先删当前模型被覆盖的旧前缀快照，随后按 `.meta` 文件 `mtime` 在**当前模型与所有闲置模型之间全局淘汰最旧条目**（连同 `.meta`/`.df2ring` 一并清理，删前校验 `.lock` 保护存活进程）。
  - **验证结果**：`conversation_spill_test` **189/189 PASS**；MI50 真机验证原版 Q5 接管全部 **`248` 条历史对话（`46,835 MiB`）**，切回 Huihui Q5 线上 `:8082` 启动自动将原版 `248` 条（`46,835 MiB`）计入共享池总额且 0 误读。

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
# 0. 线上生产固定档（默认 MODEL=sc117: SC117/Qwen4-35B-A3B-abliterated-UD-GGUF UD-Q5_K_XL；可选切回 huihui 或 official 原版）
#    注：Stage Q4-12 起 DF2_MODEL=auto 在 sc117/huihui 下自动选用 QuantMind Uncensored-Agent DFlash2（213 MiB），
#    official 自动选用 OceanZ WiSE-FT 524K，并默认开启无损 Block Verification（DF2_BLOCK_VERIFY=1，退回设 0）与 DF2_PROB_DT=0.75（退回设 1.0）；
#    分片 2（SHA-256 936673997e... 逐字节一致）/ 21 GiB Q8_0 Engram / blk.40 MTP / Vision mmproj 全部直接复用；
#    独立使用 packs/sc117_qwen4_q5kxl（773 MiB）与 SSD 桶 qwen4-sc117-q5_k_xl（统一纳入 200 GiB 跨模型共享 LRU 池）。
./deploy/mi50/strata-qwen4-35b.sh --preset q5-prod -d                   # 线上默认：SC117 + QuantMind DFlash2 + BV=1 + DT=0.75 (P=2, 512K FP16 流式 48K, 0.0.0.0:8082)
PLE_MODE=bf16 ./deploy/mi50/strata-qwen4-35b.sh --preset q5-prod-i8 -d  # 双路超长上下文档：P=2×512K INT8 KV + 96K 零缺页窗 (省 9.68 GiB 锁页内存, 独立 -kv-int8 桶)
PLE_MODE=bf16 ./deploy/mi50/strata-qwen4-35b.sh --preset q6-512k -d     # 单路最高精度档：SC117 UD-Q6_K_XL (40层全Q6_K专家100%驻显存, P=1×512K FP16 96K窗, 余 1,557 MiB, 独立 q6_k_xl 桶)
PLE_MODE=bf16 ./deploy/mi50/strata-qwen4-35b.sh --preset q6-512k-i8 -d  # 单路最高精度超长档：SC117 UD-Q6_K_XL (P=1×512K INT8 KV 192K窗, 默认启用 i8_v2 PA1 200K 2,597 tok/s, 仅 5.16 GiB 锁页内存)
PLE_MODE=bf16 ./deploy/mi50/strata-qwen4-35b.sh --preset q6-512k-i8 --turbo-prefill -d      # 开启 opt-in FWHT-64 sdot8 预填充加速 (blk32 均衡档: 200K 3,062 tok/s, 9/9 NIAH, 解码100%无损; 可选 --turbo-prefill=moe 或 =max 达 3,153 tok/s)
DF2_MODEL=oceanz DF2_BLOCK_VERIFY=0 DF2_PROB_DT=1.0 ./deploy/mi50/strata-qwen4-35b.sh --preset q5-prod -d  # 一键回退至 Q4-11 OceanZ / 逐 token 验证行为
./deploy/mi50/strata-qwen4-35b.sh --preset q5-prod --model huihui -d    # 一键切回 Huihui abliterated UD-Q5_K_XL (沿用独立 SSD 缓存)
./deploy/mi50/strata-qwen4-35b.sh --preset q5-prod --model official -d  # 一键切回原版 unsloth/Qwen4-35B-A3B-GGUF (沿用原模型 SSD 缓存)
./deploy/mi50/strata-qwen4-35b.sh --preset q5-512k --model sc117 -d     # 任意 q5-* 档均默认 sc117，支持 --model sc117|abliterated|huihui|official 或 MODEL=...

# 1. 推荐单路默认档（UD-Q5_K_XL + DFlash2 spec=8 conf=0.30，64K FP16 KV，161–181+ tok/s 解码 / ~1,920 tok/s 预填充，余 ~4.6 GiB 显存）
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
   /home/ubuntu/mi50-rocm/Strata-mi50-q4/deploy/mi50/strata-qwen4-35b.sh --preset q5-prod -d
   ```
   并核对引擎日志出现 `123 conversations adopted`（或最新会话数）与 `/health` OK。
6. **Stage Q4-9 实测死胡同与关键架构规律（避免重复踩坑）**：
   - **专家地址错位填充 (`STRATA_EXPERT_STAGGER`) 在全显存 MI50 上几乎无收益**：实测 `0 / 256 / 768 / 1280 B` 错位在 `T8` MoE 仅差 `7.647 → 7.638 ms`（`<0.5%` 噪声），16K prefill 仅 `-20 ms`，反而多占 `~12 MiB` 显存，已回退不合入。
   - **Vega20 (`gfx906`, 60 CU × 4 SIMD = 240 SIMD) 严禁低占空比 (`< 2 waves/SIMD`) 启动计算密集核**：DFlash2 Q4_0 SoA64 初版单 Wave/CTA 仅 `192 waves (0.8 waves/SIMD)` 比基线反慢 `2.1×`；改为 `NW=8` 多 Wave/CTA + 4 列批量 SMEM + 并行列归约后立刻反超基线 **`-33%`（`gp` `-43.2%`）**；同理 DFlash2 注意力由 128-key (`68 blocks`) 切至 64-key (`132 blocks = 2.2 blocks/CU`) 后 `nctx=64..2047` 全面提速 `2.0×–2.85×`。
   - **高 VGPR 核内勿盲插 `__builtin_amdgcn_sched_barrier(0)`，且 `LDS-X` 并非总是优于 Split-K**：BF16 Router 中强加 `sched_barrier(0)` 导致寄存器溢出、延迟暴跌 `3×`（`0.428 → 1.224 ms`）；`LDS-X` 方案因 7 次 `__syncthreads()` 同步也严格慢于多 Wave Split-K。
   - **按值传参的指针数组与非标量化 Wave ID 是隐性 Spill 元凶**：`block_scores_multi_kernel` 运行期索引按值传入的 `QsaScoreRows` 制造 `48 B` spill（改为独立共享键核 + 常索引 LDS 解包后 `0 B` spill）；`gdn_chunk_scan_gfx906_kernel` 因未对 Wave 均匀的 `w = tid >> 6` 调 `__builtin_amdgcn_readfirstlane` 且将 `sg/sexpg/sbeta` 拆为 3 个独立 `__shared__` 数组而产生 `40 B` spill（标量化 `w` + 合并 `ScalarBuf` + `kac/kbc` 拆分后降至 `V=123, 0 B spill`）。
   - **HIP Graph 捕获期间严禁 `cudaMalloc`/`cudaMemset`**：Split-K scratch 必须在权重加载阶段按设备预分配，运行期仅做无分配流绑定。
   - **HC `Q8_0` 原地重排三坑（`q8_inject` / `c16 glc` / `readfirstlane`）**：`UD-Q5_K_XL` 的 `hc_*_inject` 同样是 `Q8_0`（`q8_inject != nullptr`），原地重排后分发器必须全覆盖 `q8_inject` 分支，否则会回退旧内核错读重排权重；跨 CTA 读回中间缓冲（如 `c16` 读 `mixed`）必须用 agent-scope `__hip_atomic_load` (`glc`) 防 L1 脏缓存；Wave 均匀循环变量与指针偏移（如 `kw`）务必用 `__builtin_amdgcn_readfirstlane` 标量化以保 `s_load` 广播、防止 VGPR 跨过 `T=8` 占用率悬崖（`79 VGPR`）。
   - **重模板 `.cu` 快迭代纪律（防单步拉长至 1+ 小时）**：`fused_gr.cu` / `native_mmvq.cu` / `kernels.cu` 全模板重编加真机校验单轮需 3–4 分钟；探索新核时应先在独立 microbench 或单 `T` 编译单元中用 `llvm-objdump` 与 `elf-audit` 锁死 VGPR、`0 B` spill 与指令形态，收敛后再合入全模板矩阵；两套独立内核（如 HC 与 Router）拆成独立步骤与 commit，避免绑在同一迭代环里。

7. **Stage Q4-10 实测证伪的 7 条死胡同与反直觉根因（避免后续重复投入）**：
   - **❌ 残差流 `R` FP16 存储**：80 次 HC 读写总量仅 `42 MB`（HBM2 物理下限 `0.048 ms`），减半最多省 `<0.024 ms (<0.12%)`，且破坏 40 层残差 FP32 累加精度，理论证伪直接淘汰。
   - **❌ L35 后跨流重叠 DFlash2 `record_context`**：`record_context` 仅 `0.26 ms`，L36–39 + `lm_head` 本身已打满 HBM2，且 `df2_kv_ring` 不能写入未通过验证的草稿 token，净收益 `<0.10 ms (<0.5%)`。
   - **❌ Verify 阶段无损 Split-Nibble 词表头裁剪**：全量 `lm_head` 仅 `0.809 ms`，2048D 严苛确定性界无法滤除足够瓦片（最大理论 `<0.20 ms`），启发式界会引入目标 logit 偏差，直接淘汰。
   - **❌ GDN 递推 64/128-CTA 列切分**：独立微基准实测 `T=8` 反慢 `+17%`（`0.559 → 0.654–0.672 ms`），原因在于跨 CTA L2 写回 `oc` + 原子同步栅栏 + 4× 重复 `hbuf` 读取完全吞噬多 CU 并行度。
   - **❌ GDN 递推零屏障 16-lane DPP 转置（反直觉方案）**：独立微基准实测 `T=8` 反慢（`0.559 → 0.582 ms @512T/127V`、`0.664 ms @1024T/62V`），原因在于 4 次串行 16.5 KB LDS 转置 + 非合并 `hbuf` 读取 + VGPR 膨胀抵消了消除 16 次块内屏障的收益（除非将状态永久转置存储，但会破坏分块预填充与会话快照格式）。
   - **❌ Hyper-Connections `Q8_1 sdot4` 量化加速（反直觉方案）**：微基准单算子快 `-0.57 ms`，但接入实机引擎后 `T=8` 净收益仅 `0.01 ms`（`17.40 → 17.39 ms`）、`T=1` 反慢 `+0.07 ms`，且贪心第 127 token 出现分叉（已回退）。根因：160 次 HC 每次仅 `2.23 MB`（纯算仅 `~6 µs`），瓶颈是 **160 次核启动/排空 + 跨 CTA 原子围栏 + `q8_mixed` 尾部 + `inject` CTA 长尾（`~10 µs × 160 = 1.6 ms`）**，而非 VALU 算力。
   - **❌ HC `UP=0` (`c32` 64-CTA 零原子) vs `UP=2` (`c16` 128-CTA)**：实机实测 `UP=0` 在 `T=8` 反慢 `+0.25 ms`（`0.510 → 0.607 ms`），因 64 CTA 在 60 CU 上形成 4-CTA 尾波令 56 个 CU 闲置。

8. **Stage Q4-11 实测死胡同与关键工程教训（避免后续重复踩坑）**：
   - **❌ `P=2` 放宽 `STRATA_BATCH_DF2_WIN_CAP=12/16`**：实测并发吞吐反跌 **`-12%` 至 `-29%`**，根因是增大联合验证窗口显著抬高单步激活的 MoE 路由专家去重数并拉长 DFlash2 emit 时间，远超摊薄权重读的收益。
   - **❌ 持久化单启动软件屏障 HC Mega-Kernel**：独立微基准实测反慢 **`+13%` 至 `+42%`**；在 MI50 上跨 CTA 软件栅栏（`mega_grid_sync`）每次约 `3–4 µs`，严格慢于 HIP Graph 原生 AQL 硬件包派发（`~1.5–2 µs`）。
   - **❌ 单 CTA 合并式 `q8_inject`**：较既有 32-CTA Split-K 多出 **`+24 µs`** 串行长尾，直接淘汰。
   - **❌ PCIe 零拷贝锁页主机 KV 读加非时序 `slc` 修饰 (`kv_stream.cu`)**：微基准实测反慢 **`+1%` 至 `+4.8%`**；Stage Q4-10 的 `kv_stream.cu` 已达 **`11.2 GB/s`**（~98% PCIe Gen3 x16 物理带宽），加 `slc` 绕过 L2 会破坏跨波 PCIe 读合并。
   - **⚠️ 多阶段 LDS 规约数组复用必防 WAR（Write-After-Read）数据竞争**：`gfx906_ple_gate_norm_kernel` 初版复用同一 `s_w[0][8]` 做 3 阶段规约且阶段间缺少读写屏障，在轻载单核微基准下因 8 波锁步运行完全隐藏，但在实机满载并发时快波会覆写慢波未读完的 `pk`/`sum_dot`（直接导致 `short24` 接受率在 18/24 题上系统性下滑）；同理 `gfx906_qsa_topk_kernel` Case 2 中 `s_cnt/s_eq_cells` 读取亦须提至 `qsa906_cta_exc_scan` 内部屏障之前。凡同一核内存在多阶段 LDS 规约，**优先拆为独立 LDS 槽（如 `s_wk/s_wq/s_wd/s_wg` 仅 +64 B、零额外 barrier）**，彻底消灭隐蔽 WAR 竞争。

9. **Stage Q4-12 实测结论与关键工程教训（Block Verification + 草稿温度 + 去审查草稿权重）**：
   - **⚠️ Block Verification 必须采用窗口互不相交的 Philox 计数器（防跨窗口条件偏置）**：传统逐 token 拒收采样拒绝位置 `L` 后不再读取 `t > L` 的随机数，因此下一窗口从 `pos0 + L + 1` 起复用 `pos | kSpecCtrDraft` / `pos | kSpecCtrAccept` 不产生相关性；但 Block Verification 的后向递推会显式依赖整窗 `d_{L+1..γ-1}` 与 `u_{L+1..γ}`，若下一窗口复用同一 counter，这些随机数已被前窗拒绝事件条件化而偏离 `Uniform(0,1)`。必须以严格单调递增的窗起点 `pos0` 与窗内偏移 `(pos0, k)` 联合编码（`spec_bv_draft_counter` / `spec_bv_accept_counter`），才能确保跨窗口 100% 独立无偏（已通过 100 万次跨窗口 3-token Markov 联合分布卡方检验 `chi2=63.5, df=55`）。
   - **⚠️ `STRATA_DF2_PROB_DT` 与 Block Verification 存在明显正协同，但 `DT < 0.75` 会过锐化掉速**：不开启 Block Verification 时，`DT=0.75` 在 `short24` 反降 `-0.74%`（因逐 token 校验会白白丢弃 `p/q > 1` 的盈余）；开启 Block Verification 后，`p/q > 1` 的盈余可向后结转挽救后续草稿，将 `short24` 拉回 `+1.61%`（纯 BV 净贡献 `+2.36%`），同时 `long8` 达 `+4.10%`、`suite7` 达 `+6.29%`。但继续压低至 `DT=0.65 / 0.55 / 0.45` 会过度削平尾部质量导致吞吐回落，故锁定 `DT=0.75` 为甜点。
   - **❌ `BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2` 未全面胜出**：虽在中文散文 `zh_prose_t07`（`235.0`）与 `30K agent_t3_greedy`（`286.1`）占优，但在 `short24`（`-0.61%`）、`code_py`（`287.8 vs 311.1`）与 `json_edit`（`320.3 vs 375.5`）落后于 `quantmind_unc`；仍保留为可选 `DF2_MODEL=blackwellboy`，默认生产切为 `DF2_MODEL=quantmind`（`sc117`/`huihui`）。
   - **归档目录**：[`docs/bench-results/2026-12-16-mi50-stage-q4-12/`](bench-results/2026-12-16-mi50-stage-q4-12/README.md)。

10. **无损 `BF16` Engram (`40.96 GB`) 与 Linux `mlock` 缺页空洞修复**：
    - **根因**：`engine/src/kernels/ngram.cpp` 原先在未设 `VM_LOCKED` 时先用 16 线程遍历预热 38.2 GiB 文件再调 `mlock()`，在宿主机页缓存较满时会触发 `kswapd` 提前回收前 90% 区域的 64K/128K folio，而 `mlock()` 内部 `__mm_populate(..., ignore_errors=1)` 未能全部补回，导致线上推理每次请求持续产生数百 MB NVMe major page faults（累计 `2.2 GB` / `27,293` faults）。
    - **修复**：调整为先提升 `RLIMIT_MEMLOCK` 软上限 -> `mlock2(..., MLOCK_ONFAULT)`（可由 `STRATA_PLE_MLOCK_ONFAULT=0` 回退）抢先对整个 VMA 上锁 -> 16 线程并行摸页（每页直进 unevictable LRU）-> 升级 `mlock()` 并执行 `mincore()` 全量 100% 校验与缺失页自动补洞；同时在 `deploy/mi50/strata-qwen4-35b.sh` 增加 `PLE_MODE=auto|q8|bf16|shard2`（`PLE_MODE=bf16` 自动选中 `Qwen4-35B-A3B-engram-BF16.gguf`、使用独立 SSD 缓存分桶 `qwen4-<model>-<quant>-engram-bf16` 并默认收紧 `CONV_CACHE_MIB=24576`）。
    - **实测验证**：重启后 `PLE table locked in RAM in 1.7 s`，`mincore` 实测 `10,000,225 / 10,000,225` 页 **100.0000% 常驻（`0.00 MiB` 缺失）**，`smaps` `Rss = Locked = Size = 40,000,900 kB`，连续实测请求（含 10K 冷 Prompt）全部 **`0.0 MB from storage (0 major faults)`**，原 `Q8_0` 285 条 SSD 会话缓存池（`59,350 MiB`）完整保留。
    - **上游精选补丁移植**（`a16119dac` + `83de0012c`/`feaf8513e` 精简切片）：
      - `terminal/serve/frontend.py`：修复思考末尾紧贴代码块（```` ```</think>```python ````）误判为引用导致空回复的问题（`test_parser_think_end_quotes.py` **11/11 PASS**）；
      - `engine/src/kernels/cuda/ple.cu` + `ngram.cpp` + `prefill.cpp` + `strata-qwen4-35b.sh`：支持 `Q8_0` / `BF16` 原始行 GPU 端 `STRATA_PLE_COMPACT=1` + `STRATA_PLE_COPY_STREAM=1` 预填充解码（`ple_iq4nl_dequant_test` 全量 65,536 比特模式 **9/9 bitwise equal**，`BF16` 10K Prefill 实测 `2,014.5 tok/s` / `0 major faults`，余 `1,391 MiB` 显存，可通过 `PLE_COMPACT=0` 回退）。

11. **Stage Q4-13 实测死胡同、硬件权衡与关键工程教训（避免重复踩坑）**：
    - **❌ `STRATA_KV_EARLY_PF=1`（异步早期 KV 预取）在 MI50 `gfx906` + PCIe Gen3 x16 上全线反慢（默认关闭，保留 opt-in `=0`）**：
      - 虽 100% 逐位正确（`kv_stream_parity` 全 4 格式 0 fail、`STRATA_BIT_EXACT=1` 8K/79K 完全一致、15 核 `0 B` spill），但在 MI50 上实测全长度退化：
        - **`<=32K` (`short24`)**：尽管 `0` 块预取（所有核设备端 `<2 µs` 早退），仍反慢 **`+1.40 ms/rnd`（`12.41 → 13.81 ms/r, +11.28%`，`202.97 → 184.48 tok/s, -9.11%`）**——根因是 ROCm/Vega20 HIP Graph 内跨流 fork/join（10 个 QSA 层 × 30 次 `cudaEventRecord/Wait` + 60 个侧流核节点）产生固定调度同步开销。
        - **`79K / 169K / 245K`**：遍历 `HC=0/1`、`MEAN=1`、`ROWS=1/2/all`、`LEAD=1/2` 全部组合无一胜出（79K `14.44 → 15.91–16.69 ms/r (+10.2%..+15.6%)`；169K `15.32 → 16.71–18.19 ms/r (+9.1%..+18.8%)`；245K `14.85 → 17.14–17.83 ms/r (+15.5%..+20.1%)`）。即使 `ROWS=all` 将 169K 按需缺页砍半（`307,323 → 154,458`），也额外经 PCIe 3.0 预取了 `540,917` 块（`4,226 MiB`，总 PCIe 读量放大 **`2.26×`**）并与主计算流争抢 HBM2 带宽。
      - **正确替代方案**：把 Dense Slab 省下的 `+572 MiB` 显存直接用于把 `--kv-resident` 从 `32768 → 49152`（零图开销、零多余 PCIe 传输），实测 79K 缺页直降 **`-46.4%`**（`14.44 → 14.13 ms/r`）、169K 缺页直降 **`-30.1%`**、双路 46.3K 并发直接 **`0` 缺页（`158.1 → 179.2 tok/s, +13.3%`）**！
    - **⚠️ `P=2 --kv-resident` 显存悬崖（`49152` 甜点 vs `65536` 专家逐出）**：Dense Slab 省下 `+572 MiB` 后，`P=2×512K` 下 `--kv-resident 49152` 仍保持 **`10,240/10,240` 专家全常驻 + `1,011 MiB` 空闲显存**；但若继续上调至 `65536` 会触及 `656 MiB` 预留底线，迫使 `--expert-cache auto` 逐出 267 个专家（`9,973/10,240`，命中率跌至 `97.4%`，解码暴跌至 `20.21 ms/rnd`），故生产 `q5-prod` 精确锁定 `49152`。
    - **⚠️ `STRATA_PREFILL_YIELD_TOKENS=512/1024`（子分块预填充让步）的严峻吞吐权衡（默认关闭 `0`，按需 opt-in）**：`P=2` 并发读写实测显示，`yield=512/1024` 可将活跃解码者的最大 ITL 卡顿从 **`14.5–14.8 s` 压降至 `1.33–2.63 s`（`-82%..-91%`）**，但把预填充粒度切碎至 512/1024 token 会严重破坏 MI50 MoE/GEMM 分块摊薄，导致 18K/32K 写入者 TTFT 恶化 **`2.5×–5.2×`**（18K `14.6s → 46.8s/75.5s`；32K `33.8s → 83.7s/140.3s`）。
    - **⚠️ `STRATA_DF2_DINKELBACH=1` 与 `T<=8` vs `K=14` 审计（默认关闭 `0`，opt-in）**：在线经验 Dinkelbach 窗口优化器在严格因果停时下保持 `BV=1` 数学无损（`<1e-14`），实测 `long8 +1.11%` / `suite7 +1.02%`，但 `short24` 呈中性（`194.49 → 194.34 tok/s, -0.08%`，因短文放宽窗口带来的 `tok/rnd +5.9%` 被 `ms/rnd +5.9%` 抵消）；此外 MI50 `gfx906` 所有核心快路径核（`fused_gr` / `bf16_router` / `r906_route_and_plan` / `gdn_ab` / `native_mmvq`）均硬上限于 `T<=8` 且 Q4-11 已证实 `T>8` 反慢 `-12%..-29%`，故不引入 `K=14` 双块链式草稿。
    - **⚠️ `gfx906_gr_norm_down_silu_kernel` 消除 `20–32 B` Spill 与 `amdgpu-promote-alloca` 32 KB LDS 膨胀**：初版在 `__launch_bounds__(256, 4)`（64 VGPR 上限）下因 LICM 提升 64-bit 行指针 + Phase 1/2 活跃区间重叠而溢出 `20–32 B`，且局部数组 `acc[4][8]` 触发 `amdgpu-promote-alloca` 把 `<0,0>` LDS 撑爆至 `32,768 B`；改为 CTA 均匀 SGPR 瓦片基址 + 32-bit 偏移、全标量 `float4` 累加器（零局部数组）、并在 Phase 间插入 `sched_barrier(0)` 后，4 个实例化全部收敛至 **`VGPR=63–64, SGPR=40, 0 B spill`**，热路径 `<1,1>` 锁定 `lds=12,288 B`（满 16 Wave64/CU）。
    - **归档目录**：[`docs/bench-results/2026-12-19-mi50-stage-q4-13/`](bench-results/2026-12-19-mi50-stage-q4-13/README.md)。

12. **Stage Q4-14 实测踩坑、精度权衡与关键工程教训（避免重复踩坑）**：
    - **⚠️ `__launch_bounds__(256, 4)` 的 64-VGPR 溢出悬崖（`gfx906_prompt_attn_i8_sdot4_kernel`）**：初版为追求 4 blocks/CU 占用率设 `__launch_bounds__(256, 4)`，因 3-limb Q/K + softmax 累加器活跃区超过 64 VGPR，触发 **`28–56 B` 寄存器溢出**（ELF 门禁拦截）；放宽至 `__launch_bounds__(256, 3)`（85-VGPR 预算，与现有 `prompt_attn_gfx906_kernel` 一致）后，4 个实例化全部收敛至 **`VGPR=78–83, 0 B spill`**，实测 `32K/2048q` 从 `21.74 → 19.06 ms`（`flash_next G=12` 达 `26.46 ms` 反超 FP16 `26.51 ms`）。
    - **⚠️ Radix-128（19-bit）vs Radix-254（24-bit FP32 精确 Horner FMA）**：Prompt 注意力初版采用 `radix-128` 分裂 Q 且直接转 `float` 累加，有效精度仅 ~19 bit，在 `qsa_prompt_attn_parity` 上落于 `1.21e-05`（略超 `1e-5` 门禁）；改为 `qup = 127.0f / qm` 的 **radix-254 3-limb + Horner `fmaf`** 后精度提升 `32×` 至 24-bit（`~6.1e-8/dim`），全套 parity 降至 `1.69e-06 ~ 2.98e-06` 零失败。
    - **⚠️ Decode `sdot4` 1-byte Q vs 2-limb 16-bit Q 的精度/速度权衡**：1-byte per-8-dim Q 量化在极端 `4× RoPE + 12×` 离群通道压力测试下为 `rel_rms=5.64e-03`，且 76K 真实模型 `ppl_ratio=1.0251`；升级为 **2-limb radix-254（16-bit Q，`VGPR=51, 0 B spill`）** 后，合成测试误差骤降 `37×` 至 **`8.85e-05`（normal）/ `1.53e-04`（12× outlier）**，76K `ppl_ratio` 收敛至 `1.0079`（严于纯 FP32 INT8 KV）。代价比 1-limb 增加少量 K `sdot4` ALU（`<=18K` 短文约 `+0.23–0.30 ms/r`），但在 `>48K` 长文与双路 `80K` 下被 `0` 缺页与 `-74.3%` PCIe 流量彻底反超——因此保留 `q5-prod` FP16 为默认档、`--preset q5-prod-i8` 作为长文/省内存专用档。
    - **⚠️ `STRATA_ENABLE_CUDA=ON` 下 `STRATA_USE_HIP` 未定义导致 `32768` 巨额借槽（`9.84 GiB`）**：MI50 ROCm 构建走 HIP-compat (`STRATA_ENABLE_CUDA=ON`)，触发 `generate.cpp` `nv_chunk=32768`，每次长 prefill 借走 `4340` 个专家槽（`~42%` 全模型）。这正是 Stage Q4-13 `yield=0` 卡顿 `14.5 s` 且 `yield=512/1024` 反复重刷 `9.84 GiB` 致 prefill 暴跌 `5.2×` 的真正根因；Stage Q4-14 在 `Mode::Chunk` 下仅当 `batch_on()` 时通过 `loan_cap(4096)` 限额借槽，同时把并发解码 VRAM 命中率从 `57.6%` 抬回 **`90.2%`**，一举解决卡顿与吞吐双痛点。
    - **⚠️ `bench_p2_yield.py` 的 `--tag` 参数污染 prompt 长度**：`bench_p2_yield.py` 将 `--tag` 直接拼进每段合成文本，导致不同长度的 tag（如 `d2_yield_off` vs `d2_yield_chunk4096`）使 prompt token 数相差 `~6.3%`（`29,226` vs `31,077`），直接比 TTFT 会出现假回归；配对评估必须传入相同 `--tag`（如 `--tag p2_same`）以保证逐 token 相同。
    - **⚠️ Qwen4-35B-A3B 256-专家 MoE 路由翻转造成的 KL 底噪**：在 40 层 256 专家 Top-8 MoE + 30 层 GDN 递推模型上，即便完全同用 FP16 KV，仅切换 `STRATA_QSA_ATTN_F16_DOT2=0 vs 1`（`rms<=1.74e-5`）就会在 128-token 自回归连续段产生 `mean_kl=0.004721`（中位 `0.000724`）的路由边界翻转底噪，且不同投机窗口 `T` 调度也会带来 `~0.0045` 漂移；评测 KV 量化 KL 时必须 `--no-draft` 固定窗口序列，并同时对照 `FP16(DOT2=0 vs 1)` 与 `INT8_fp32` 精确参考（而非孤立看绝对 `mean_kl`）。
    - **归档目录**：[`docs/bench-results/2026-12-19-mi50-stage-q4-14/`](bench-results/2026-12-19-mi50-stage-q4-14/SUMMARY.md)。

13. **Stage Q4-15 实测证伪（MI50 `T<=8` Tree8 定量止损）与 5 条 `gfx906` ISA 踩坑教训（避免重复投入）**：
    - **❌ `T<=8` 树状投机解码（Tree8）在 MI50 `gfx906` 上被在线反事实探针全量证伪（止损未合入，原始汇总见 `tree8_probe/tree8_probe_summary.json`）**：
      - **硬件成本根因**：与 R9700 WMMA 近乎平坦的 `Tv` 曲线（`+0.04 ms/row`）不同，MI50 `gfx906` 的实测验证窗口耗时 `Tv(2..8)` 呈 **`+1.10 ~ +1.24 ms/row`** 陡峭爬坡（`short24: 8.87, 10.09, 10.93, 12.36, 13.32, 14.47, 15.55 ms`；`long8: 9.41..16.87 ms`；`suite7: 9.25..15.85 ms`）。由此推导出的更新回报门槛 `R * dC` 高达 **`0.174–0.297 tok/slot`**（`short24` 均 `0.231`）、**`0.205–0.312`**（`long8` 均 `0.255`）、**`0.209–0.405`**（`suite7`）。
      - **反事实探针实测（`BV=1 + DT=0.75`）**：在 `short24`（`n=2,314`, `alpha1=64.95%`）、`long8`（`n=712`, `alpha1=67.95%`）与 `suite7`（`n=448 samp`, `alpha1=67.77%`）下，全局次选分支期望回收 `r_B2_prob` 仅为 **`0.0908 / 0.0942 / 0.1051`**（且 `40%–43%` 剩余拒绝落在 Top-16 之外，`r_out16=0.134–0.140`）；即使按最乐观的 `p1` 置信分桶筛选，峰值分桶 `r_B2_prob` 也仅为 **`0.1686`（`short24`） / `0.1905`（`long8`） / `0.1970`（`suite7_samp`）**——**在 100% 的分桶中严格低于最便宜的 `T3→4` 门槛**！
      - **全部衍生变体均严格负期望**：多步 1-Pass 续写（`b2_cont eq0 = 0.150–0.185`）、第 3 分支（`r_B3_prob = 0.030`）、深度 1 分叉（`d1_B2 = 0.047–0.050`）、尾槽替换（`--draft-conf 0.30` 已将低置信轮裁至 `T=2..3`，留存的 `d1..d6` 接受率反升至 `71%–90%`）以及 2-Pass 条件二次草稿（`+1.1–1.3 ms` 草稿 + `k` 行 verify = 低于盈亏平衡 `1.5–2.3×`）无一正收益。注：无放回精确无损 `BV=1` Tree8 数学形式（`norm(max(0, c[k]*P[k] - Q[k]))` + 窗口/分支互不相交 Philox 计数器）已解析验证至 `2.22e-16` 精度，仅适用于 `dTv/dT << 0.2 ms/row` 的矩阵加速卡（如 R9700/RTX），在 MI50 上绝不应重启 Tree8。
    - **⚠️ 直算 `Q8_0` 预填充 GEMM 严禁盲目展开内环（728 B 溢出 vs 滚动 30.0 TOP/s）**：`gfx906_dense_i8_gemm.cuh` 初版展开 `p=0..7` 并叠加 `bk_sub` 预取重叠，将活跃 VGPR 推爆（`dot4=512` 触发 **`728–732 B` spill**，吞吐暴跌至 `2.0 TOP/s`）；改为 `#pragma nounroll` 滚动循环 + 精准 `sched_barrier(0)` 后收敛至 **`VGPR=123–124, 0 B spill, 30.0 TOP/s`**（且 `GROUP_M=8` L2 局部性优于 `16`）。
    - **⚠️ 4-blk/CU FP16 QSA 注意力必须用 `pa906_pin_v` 抑制 LLVM LICM VGPR 膨胀**：`gfx906_qsa_prompt_f16.cuh` 在 `__launch_bounds__(256, 4)`（64-VGPR 预算）下，LLVM LICM 会把派生 `threadIdx.x` 地址副本提升到主循环之外，硬造 `VGPR=64 + 8–12 B spill`；在阶段边界插入 `pa906_pin_v(x)`（`asm("" : "+v"(x))`）阻断冗余跨阶段提升后，4 个实例化全部压至 **`VGPR=57–59, 0 B spill`**，实测 `32K/2048q` 直降 `-26.4%`。
    - **⚠️ DFlash2 Q4_0 GEMM 严禁用 `NW=2 + 1-col AS4 + slc` 替换 `NW=8 B=4`**：实测用低波数 `NW=2` + `slc` 替代已验证的 `NW=8 B=4`（`16 waves/CU`）后，HIP Graph 实机草稿反慢 **`+0.120 ms/rnd`**（`1.579 → 1.699 ms`）；恢复 `NW=8 B=4` 并将融合 `gu_swiglu` 与 5 层 `ctx_kv` 全部升级至 `NW=8` 后立刻冲至 **`502–579 GB/s`** 与 `-0.121 ms` 非捕获 / `-75 µs` 满环收益。
    - **❌ 融合 `akp/mkp + conv_quant`（`grid = 6 CTAs`）反慢 `3.2×` 已直接丢弃**：将 3 组小矩阵与 `conv_quant` 强融为 `grid = 3 * tpg = 6 CTAs` 后，在 60 CU 上仅占 10% 硬件且被迫退回 `KS=1`，微基准反慢 `3.2×`（`9.11 → 29.14 µs`，`+0.189 ms/rnd`），远不如原 `KS=4`（32 CTAs），验证后立刻丢弃未合入。
    - **⚠️ `moe_gu_soa64<13/14, true>` 路由 `cn==3` 触及 SGPR 104 溢出悬崖**：在 `moe_gu_soa64` 内额外增加第 4 路 `cn==3` 分支会把 `<13/14, true>` 从 `SGPR=90–98` 推至 `104`（触发 `sgpr_spill_count=2..5`, `36 B` private frame）；在 `moe_gu` 中移除路由 `cn==3`（保留单遍 `SH9 T=5..8` 与 `moe_down cn==3`）后恢复 **`VGPR=58–62, SGPR=90–98, 0 B spill`**。
    - **归档目录**：[`docs/bench-results/2026-12-19-mi50-stage-q4-15/`](bench-results/2026-12-19-mi50-stage-q4-15/SUMMARY.md)。

14. **Stage Q4-17 实测踩坑与 6 条 `gfx906` 预填充内核铁律（避免重复走弯路）**：
    - **⚠️ MoE `64×64` (`3 blk/CU`) 全面弱于 `64×128` (`2 blk/CU`) 且 `Q6_K h16` 展开必须 `if constexpr (!GU)`**：原通用 `i8b64_kernel<13, true>` 在 `Q5_K` 上存在隐蔽 **`40 B` VGPR 溢出**且 `dot4` 仅占 `11.8%`；但盲目尝试 `64×64` (`3 blk/CU`, `85V` 预算) 反致 `36–60 B` 溢出、实测仅 `15.4–17.2 TOP/s`，在 `M=32..640` 全区间严格弱于 `64×128` (`21.9–24.0 TOP/s`) 已丢弃；而将 `Q6_K h16` 内循环全展开带入双输出 `GU` 路径会把 `VGPR` 推爆并溢出 **`112–120 B`**（吞吐从 `21.7 → 10.4 TOP/s` 腰斩），仅对单输出 `Down` 使用 `if constexpr (!GU)` 展开、配合 `pf_pin_v(l)` LICM 屏障方可锁定全 8 核 **`114–121 VGPR, 0 B spill`** 与 **`23.95 / 21.93 TOP/s`**。
    - **⚠️ HC `upmix` 在 `D = 8192`（`32 KB` 行步长）遭遇 HBM2 通道冲突**：在 `GROUP_M=8` 下，`q4_lite` (`D=8192 = 32 × 256 B`) 的 `upmix` 被 HBM2 通道周期撞死在 **`13.2 TOP/s` (`10.40 ms`)**，而非 2 的幂次 `flash_next` (`D=10240`) 反而快 `+52%` (`20.1T`)；改为 `bn`-fast 互质轮转 `(bn_raw + bm * 17) % NUM_N` + 批量非临时 `R` 加载 + `64×64`（`83 VGPR, 3 blk/CU, 0 B spill`）后，`q4_lite` `upmix` 暴涨 **`+53%` (`10.40 → 6.80 ms, 20.2 TOP/s`)**。
    - **❌ QSA Select `Q8_SDOT4` 2-Pass 因误差带过宽反慢 `0.52–0.68×`，必须采用幂次缩放 `F16` (`v_dot2_f32_f16`)**：Per-32 `Q8_SDOT4` 的 Cauchy-Schwarz 误差包络宽度是 `F16`（11-bit 尾数，高于 CUDA TF32）的 **`20×`**，迫使 `2.35%–7.98%` 的块触发重算，总体反慢于 FP32 基线；改用幂次缩放 `F16` 后重算率压降至 `0.07%–0.34%`（实机仅 `65–92` 块/查询），同时必须用 `(acc * qs) * ks` 规避 `gfx906` FTZ 在 `2^-50` 极小值下的下溢，并按当前块数 `key_cap = n_blocks` 切分 `m.attn`（`4.9–15.1 MiB <= 32 MiB`，避免按 `max_blocks=131074` 导致 `35.8 MiB` 溢出 `m.attn`）。
    - **⚠️ 独立 Parity 无法替代实机 `STRATA_SELECT_TWO_PASS_CHECK=1`（`QsaStep` 4-int ABI 与尾块 `+1e9f` 偏置）**：独立测试与内核头文件曾同时写错 `kStepCount = 3`（实为 `qsa.hpp` 的 4-int `{pos, n_kv, n_bid, width}`），且自写 `tail_kernel` 漏掉了 `n_kv % 4 != 0` 的 `+1e9f` 偏置与 32-lane 树归约顺序；首次实机开启 `STRATA_SELECT_TWO_PASS_CHECK=1` 立即抓出全部 3 处集成缺陷，修复并加 `static_assert` 后实机 41K+200K 覆盖 **`46.50 B` 块零差异**。
    - **⚠️ 实机 `max_blocks = 131,074` (`512 KiB + 8 B/行`) 下 `q`-fast 网格导致 `-28%` 写冲突与注意力汇 block 0 击穿全局 `F_skip`**：微基准使用紧致步长 `nb+1` 时 `q`-fast 跑出 `17.4T`，但实机 `CTX=512K` 的 `512 KiB/行` 步长使 `q`-fast 同时向 256 行相距 `512 KiB` 的地址写回，引发严重 L2/HBM2 组冲突（`s1` 暴跌至 `12.3T`），且真实 Qwen4 的注意力汇 block 0 巨大范数撑爆全局 `hdr->max_kn`，令 `band_kernel` 跳过率归零，实机 200K 仅省 `-572 ms`；切换为 **`b`-fast `score1_f16_128x128<true>`**（恢复 **`17.0 TFLOPS`**）+ **每 256 块超块 `hdr[b>>8]`**（波一致标量加载隔离 block 0）后，实机 200K `qsa select` 净收益翻近 `3×` 至 **`-1,585 ms (-21.2%)`**！
    - **归档目录**：[`docs/bench-results/2026-12-20-mi50-stage-q4-17/`](bench-results/2026-12-20-mi50-stage-q4-17/SUMMARY.md)。

15. **Stage Q4-18 实测发现与 ROCm 7.14 适配教训**：
    - **⚠️ `#10459` 未量化 BF16 Selector 在 `QuantMind` 上呈显著场景分化（切勿盲目替换 `selq4` 默认值）**：在 `QuantMind Uncensored-Agent` 草稿模型 + `SC117 UD-Q6_K_XL / UD-Q5_K_XL` 下，`bf16` selector 虽在 `long8` 18K 长文代码/Agent 上稳定领先 **`+4.84% ~ +6.14%`**（更精准区分长文稀有标识符 bigram 转移），但在 `short24`（`temp=1.0, dt=0.75` 短对话）上 `Q4_0` codebook（余弦 `0.989–0.996`）的轻微正则平滑反而令 `selq4` 在 Q6 ABBA 48 req/臂以 **`207.37 vs 200.02 tok/s (+3.54%, +2.39 pp)`** 稳定胜出且省 `174 MiB` 显存；故默认保留 `DF2_SEL_Q4=1`，仅提供 `DF2_SEL_Q4=0` 按需开关。
    - **⚠️ MI50 构建宏陷阱（`STRATA_USE_HIP` 未定义）**：MI50 通过 `-DSTRATA_HIP_GFX906=ON` + `STRATA_ENABLE_CUDA=ON` 走 HIP 兼容层，上游使用 `#if defined(STRATA_USE_HIP)` 保护的 AMD 修复（如 `#10402`）会静默失效；移植上游 HIP 修复时必须统一改用 `#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)`。
    - **⚠️ ROCm 7.14 冷进程首次 `hipStreamCreateWithFlags` 的 `146 MiB` HSA 队列初始化开销**：单测 `conversation_copy_streams_test` 在冷进程下误报 `151,552 KiB` 超出 CUDA `16 MiB` 上限；实测 `hipMemGetInfo` 逐调用拆解证实 `hipHostMalloc(2 MiB)` 占 **`0 KiB` 显存**，而进程首次创建 HIP 流会一次性初始化 `146 MiB` CLR/HSA 队列池（真实引擎加载阶段早已预热）；在 HIP 测试中先暖机并释放一条流后，实测边际拷贝流+事件显存回落至 **`4,096 KiB`** 并 `220/220 PASS`。
    - **归档目录**：[`docs/bench-results/2026-12-23-mi50-stage-q4-18/`](bench-results/2026-12-23-mi50-stage-q4-18/SUMMARY.md)。

16. **Stage Q4-19 上游稳定性与 Serve 精选移植（`v0.2.37..v0.2.40`，不引入 NemoChonk / Muse-Glimmer / DeepSeek-V4.1）**：
    - **引擎 / HIP / 缓存加固**：移植 `#10938` Linux HIP 弹性 KV 保留映射（`hip_kv_trim_keep_mapped`，默认开启防 KFD 死锁、`STRATA_Q4_ELASTIC_KEEP=0` 可关闭）及逐 granule `hipMemSetAccess`、`#10733/#10603` Linux AMDGPU TTM KV 锁页上限与早期设备检查（`STRATA_HIP_TTM_GUARD=0` 可关闭）、`#10738` `kv_stream.cu` 边界保护、`#10735` DFlash2 流优先级创建回退与 `discard_live()`、`#10775` GPU 致命错误退出、`#10560/#10712` PLE `prefetch_raw_rows()` 与 AVX 守卫、`#10724/#10780` `lm_stage_plan.hpp`、`STRATA_CKPT_COW=1`（opt-in 零拷贝共享检查点，`ckpt_cow.hpp`）、`conversation_rewritten_tail_held` + `#2255` 多 pin 逐出（保留 200 GiB 跨模型 SSD 共享池与 `df2_ring`），以及 `#9971` `STRATA_HIP_LTO_PARTITIONS`。
    - **`terminal/serve/` 修复**：移植 `#8535` Anthropic `/v1/messages` 非空 `THINKING_SIGNATURE = "strata"` 与 `signature_delta`（加 O(N) `anthropic_collect`）、`#10201` 断连取消原因/时间戳/排队打点与 `narrate_start` 低显存告警、`#7491` 并行槽触顶 `BDONE` 解码耗时统计、`closing_tag_stub`（过滤尾部残缺 `</`、`</tool`），并补齐 4 个单元测试模块。
    - **验证与配对基准**：`q4_lite` + `flash_next` 双几何构建零错误、**44/44 组 ELF 0 B spill**、`conversation_cache_test`（14,428/18,012 checks）+ `conversation_spill_test`（189 checks）+ Python `serve`（**82/82 PASS**）+ `mmvq_multi_parity` / `native_grouped_parity`（0 fail）；隔离 `:8089`（`q6-512k` BF16，`CONV_SPILL_MIB=0`）配对 A/B `short24` **`201.69 → 208.23 tok/s (+3.24%, +0.46% ms/rnd)`**、`suite7` **`262.34 → 263.74 tok/s (+0.53%, pp=2,550 tok/s, keys=True/True/True)`**，空闲显存 `1,549 → 1,553 MiB`；实机 `q5-prod` (`P=2`, `STRATA_CKPT_COW=1`) 验证 `1,011 MiB` 空闲、Anthropic 流式/非流式签名与 `STRATA_CKPT_COW=1 active` 全部通过。
    - **归档目录**：[`docs/bench-results/2026-12-23-mi50-stage-q4-19/`](bench-results/2026-12-23-mi50-stage-q4-19/SUMMARY.md)。

17. **Stage Q4-20 实测踩坑与显存架构借镜教训（`E12` / `PF_ALIAS` / `BATCH_DIRECT_SLOT`）**：
    - **⚠️ `Prefill::carve()` 不可放 `meta_only` 提前返回守卫**：`Prefill::init()` 在 `STRATA_BATCH_DIRECT_SLOT=1` 启动阶段会先用 `meta_only` 主会话 `ss` 调用 `carve()` 规划缓冲，实际执行前再经 `Prefill::set_session(&active_ss)` 绑定真实槽会话；`meta_only` 守卫只能放在 `run_impl()` 与 `run_multi()` 入口，切勿拦截 `carve()`。
    - **⚠️ `STRATA_PF_ALIAS=1` 下 `m.ple_emb` 复用 `m.bo` 必须保护异步 `m.ple_copy` 流**：原 Stage Q4-13 异步 PLE 预上传假定 `m.ple_emb` 与 `m.bo` 物理隔离；当 `PF_ALIAS=1` 在非 compact 模式下将两者重叠时，必须在 `prefill.cpp` 以 `(compact_fmt != 0 || m.ple_emb != m.bo)` 守卫异步预上传，避免 `m.bo` 与下层 PLE 拷贝发生流间写覆盖。
    - **⚠️ `STRATA_BATCH_DIRECT_SLOT=1` 与 DFlash2 + `DF2_PROB=1` 协同三要点**：(1) 必须对 `batch_df2 || (batch_direct_slot && use_df2)` 均启用 `ver.set_batch_taps(true)`，否则单对话走 `run_slot_rows` 时不会写入 `tap_dev_`；(2) 上游 `Verifier::sample_rows()` 不消费 `spec_q_`，必须补充单槽连续窗口分支调用 `sample_tokens_spec`/`sample_tokens_proposal`（含 `block_verify=1`）方可保留 `STRATA_DF2_PROB=1` 无损拒绝采样；(3) `KV streaming` 日志统计在直槽模式下需聚合 `bslot_ss[0]` 全部槽位计数，否则读取 `meta_only` `ss` 会恒报 `0 block reads`。
    - **⚠️ `E12` 与 `BATCH_DIRECT_SLOT` 的单步延迟开销透明化**：`E12=2 + HOST_FP32=1` 在 `<32K` 上下文比原生 FP32 Wave64 选块器多 `+0.26–0.88 ms/rnd`（主要优势在省 `306 MiB/槽` VRAM 及 `>=64K–512K` 内存墙）；`BATCH_DIRECT_SLOT=1` 使单对话走 `batch_rec_=true` 路径并跳过单路 `qsa_dec_fused_kv_post`/`fuse_convab`/异步 commit 重叠，增加约 `+0.78 ms/rnd`。因此两项均保持 opt-in，默认仅在需极致 VRAM 余量的 `--preset q6-p2-512k` 启用。
    - **归档目录**：[`docs/bench-results/2026-12-23-mi50-stage-q4-20/`](bench-results/2026-12-23-mi50-stage-q4-20/SUMMARY.md)。

18. **Stage Q4-21 实测踩坑、负收益证伪与 `gfx906` `sdot8` 预填充工程规律（避免重复踩坑）**：
    - **❌ Pillar 1A（FP16 `W=4/8` 稀疏并集 QSA 预填充注意力）在真实 Qwen4-35B-A3B 上反慢 `+27% ~ +62%`（已证伪回退）**：
      - 虽在合成 100% 重叠微基准上 V3 `W=4`（`0 B` spill）以 `11.997 ms` 小胜 `f16_v2` (`12.480 ms`)，但对真实 Qwen4-35B-A3B 10 层 QSA 索引实测（`overlap_analysis.json`）显示真实相邻查询去重仅 `47.5%`（`W=4`，计算量膨胀 `1.90×`）/ `32.5%`（`W=8`，计算量膨胀 `2.60×`）。实机 41K/200K 预填充中 `qsa attn` 从 `f16_v2` (`W=1`: `2,424 / 13,596 ms`) 恶化至 `W=4` (`3,139 / 17,242 ms`, `+26.8%`) 与 `W=8` (`3,867 / 22,040 ms`, `+62.1%`)。
      - **硬件根因**：现有 `f16_v2`（`W=1`, `4 blk/CU × 60 CU = 240` 并发顺序查询 CTA）的相邻查询 CTA 已在 MI50 **8 MiB L2 缓存**中免费完成硬件跨 CTA KV 去重（41K→200K 单 query 耗时仅微增 `+3%`），无需软件并集膨胀、双调归并或掩码负载不均（`Binomial(SUB, p)` 引起的波屏障长尾）。因此真正的高收益点不在 FP16 并集，而在将原 `CH=32 / 3 blk/CU` 标量 V 读取的 `i8_sdot4` 升级为 `CH=64 / 4 blk/CU` 的 **`i8_v2`**（200K `qsa attn` 直降 **`-40.0%`**, `17.36 → 10.42 s`, 反超 FP16 `13.60 s`）。
    - **⚠️ `gfx906` 切勿在在线权重重排核内高频调用 `ds_bpermute`（共享 16-cycle LDS 管线致慢 `16×`）**：Pillar 2 初版 FWHT-64 权重重排每行需 `13` 次 `ds_bpermute`（`13 × 16 行 × 4 波 = 3,328 次/CTA`），彻底打爆 `gfx906` 共享 LDS 管线（MoE 重排耗时 `20.26 ms`、Dense `2.21 ms`）；重构为 **零 `ds_bpermute` 8×8 寄存器内 FWHT-64**（`fw40_quant_8x8_q40`：3 级寄存器蝶形 + 2 级 DPP + 1 次 `ds_swizzle(0x101f)`，`sm_w[64][68]` 16B 对齐 `float4` 加载，循环次数由 `16` 砍至 `2`）后，MoE 重排暴速 **`2.8×`**（`20.26 → 7.08 ms`），Dense 重排压至 **`0.052–0.092 ms`**！
    - **⚠️ MoE 在线 W4A4 重排收益高度依赖真实 chunk 大小（`64` tok/专家合成微基准会低估真实收益 `2–4×`）**：合成微基准采用 `256 专家 × 64 tok/专家` 时，在线重排占比偏高使总耗时 `7.08–7.55 ms` 慢于 `gfx906_moe_pf` `5.11 ms`；但真实 Strata 预填充单 chunk `T = 4096–8192`（每活跃专家平均 `128–256` token），重排开销被额外摊薄 **`2–4×`**，令 `40.5 TOP/s` `sdot8` 矩阵核主导全场，实机 200K MoE `gemm gate/up` 反以 **`20,026 → 12,904 ms (-35.6%, -7.12 s)`** 大幅胜出！
    - **⚠️ Dense W4A4 `BLK=32` vs `BLK=256` 精度/速度帕累托前沿与 `flash_next` 几何守卫**：`BLK=32` 配合 `MOE=2` 在 32K+76K 教师强制 KL 保持 **`Top-1 92.97% / PPL 1.0307`** 且 200K 提速 `+17.2%` (FP16) / `+28.4%` (INT8)；`BLK=256` 额外再省 `-1.3 ~ -1.9 s`（INT8 冲至 **`3,153.4 tok/s`**）且同样通过 `9/9` NIAH，但 KL 略升（`Top-1 89.84% / PPL 1.0499`）。故 `TURBO_PREFILL=1` 默认映射至最均衡的 `blk32`，`TURBO_PREFILL=moe` / `=max` 分别供极致保真与极致吞吐选用，整体默认保持 `0`（全无损 `+0 B` VRAM）。同时 `gfx906_moe_prefill_w4a4.cuh` 通过 `(n_embd % 256) == 0 && (n_ff % 256) == 0` 在 `flash_next`（`n_ff=640`）上自动安全回退。
    - **归档目录**：[`docs/bench-results/2026-12-27-mi50-stage-q4-21/`](bench-results/2026-12-27-mi50-stage-q4-21/SUMMARY.md)。

19. **Stage Q4-22 跨引擎深挖踩坑、显存/TTM 陷阱与 3 项干净 No-Go 证伪（避免重复踩坑）**：
    - **⚠️ Qwen4 双 `<|im_start|>system` 模板 + `checks[0]` 占位导致根检查点被逐出**：Qwen4 `chat_template.jinja` 固定输出两段连续 `<|im_start|>system`（Turn 0 放 `effort+tools`、Turn 1 放真正 `system` 提示）。旧逻辑在首个 `<|im_start|>` 即截断 `root_at`（带工具仅切在 `3,700` tok、无工具仅 `~12` tok `< 2,048` 导致根缓存完全失效）；且当 `root_at=19,930 > prompt_cache_every=16,384` 时，`16,384` 周期点会抢占固定钉扎的 `checks[0]` 槽位，使真正的根检查点落入 `checks[1]` 并在后续轮次 `checks.size() > --prompt-cache` 时被 `conv_cache` 逐出。Pillar 1（`root_boundary.hpp`）通过合并连续前导系统块并跳过根前周期写入，一举将 20K Agent 复轮 TTFT 从 `6.91 s` 压至 `0.42 s`（叠加 P3）。
    - **⚠️ 流式 KV `take_stage()` 幽灵 `1 GiB` 借用 + `ctl[1] != -1` 回绕重热陷阱**：流式 KV 预设（`kv_mode=1`, `CTX=512K`, `page_size=4`）下，`prefill.cpp:take_stage()` 原本对任意短请求都无条件划走 `q0.n_pages = 131,072` 页 = `1,024 MiB`（`426` 个 Q6_K 专家槽），即使 440 tok 请求 `100%` 命中 VRAM 也要额外白付 `+134..+174 ms` PCIe `refill()` + GPU `wait copy`！Pillar 3 通过 `STRATA_PF_STAGE_LAZY=1` + `STRATA_PF_SHORT_OWN=1`（`q6-512k` 复用空闲显存 `624 MiB`，`q5-prod P=2` 自动跳过）直接将 440/1,651 tok 提速 `+59.7% / +40.8%`。但当直连常驻 KV 且发生 `105K → 10K` 长短回绕时（`STRATA_KV_RESTORE_PREWARM=0`），部分早期块已被驱逐回主机内存或经 `kv_stream_reset` 破坏了恒等预映射（`ctl[1] == -1` 为恒等预映射完好哨兵，驱逐/重置后变为 `ctl[1] >= 0` 即 `ctl[1] != -1`），必须在直连读取前执行 `ensure_direct_kv_resident` 补热并恢复 `ctl[1] == -1`，否则将出现主机缺页或错误读。
    - **⚠️ R23 懒分配 `64 MiB` BAR 页错陷阱（`256 MiB → 16 MiB` 紧致字节环 + 预热治愈）与 Pillar 2A No-Go**：
      - R23 初版按 `q_size=16384` 为 4 条队列各分配 `64 MiB`（共 `256 MiB`）大槽位环且未预热，首次在 CPU 写 BAR 时触发 Linux AMDGPU `ttm_bo_vm_fault`，导致 `dflash2` 暴涨 **`+2.07 ms/rnd`**（`1.54 → 3.62 ms/rnd`），彻底掩盖了 `verify` `-0.80 ms/rnd` 的真实收益且突破显存预算。重构为 **64B 对齐 `4 MiB/队列` 紧致字节环（总仅 `16.0 MiB`）+ `hsa_queue_create()` 内 eager 预热** 后，`dflash2` 反向加速至 `1.424 ms/rnd (-4.2%)`，原生集成免 `LD_PRELOAD` 实现 `short24 +6.60%` / `long8 +6.06%` / `suite7 -9.93% ms/r`！
      - **❌ Pillar 2A（`ROC_ACTIVE_WAIT_TIMEOUT` / `HSA_ENABLE_INTERRUPT=0`）实测 No-Go**：遍历 `2 ms`、`25 ms` 与关闭中断均测得 **`0.000 ms/rnd`** 收益（`edit` 同哈希 `1,121 vs 1,121 ms`，CLI `dflash2` `1.545 vs 1.540–1.548 ms`），根因是 Strata 的零门铃 HIP Graphs 每轮仅同步两次，无主机轮询等待瓶颈。
    - **❌ Pillar 4A（`gfx906_gdn_chunk`）实测 No-Go（已干净回退）与 Pillar 4B `hc_upmix` 融合边界**：
      - 审计证实 Stage Q4-9 现有 `gdn_rec_gfx906`（`2.95 ms @ T=4096` `q4_lite` / `3.08 ms` `flash_next`, `115 VGPR, 0 B spill`）凭借 `v_dot2_f32_f16` + 融合 RMSNorm 已快于 `mi50-ruby` 的串行 FP32 `k_gdn_pf_scan_c9`（等比折算含 norm 约 `3.43 ms`）；实测 8 路列拆分单 Wave64 撞上 MI50 **`256 > 240` SIMD 鸽巢悬崖** + `8×` `K/Q/TP` 读放大反慢 **`+56% ~ +62%`**，直接 `512T` 跨阶段预取又撞上 `115/128` VGPR 悬崖触发 **`104 B` spill** 反慢 **`+23% ~ +25%`**，已完整回退。
      - Pillar 4B 零 LDS SGPR `Q8_0` 预填充 GEMM（`36.1 TOP/s`, `0 B` spill）将 41K/200K 整段再提速 `+4.6% ~ +5.2%`，但 **`hc_upmix` (`8192×256`) 不可拆成裸 SGPR GEMM**：现融合核 `gfx906_hc_upmix_q8_64x64_kernel` 同时融合 4 路残差混合、RMSNorm 与输出转换，强拆会多出一趟 `8192 × T × 4` B HBM 读写。
    - **❌ Pillar 5（`Q6_K` `T=2..8` 解码与 `R27_HC`）ISA 审计 No-Go**：反汇编确认现有 `gfx906_moe_{gu,down}_soa64_kernel<14,true>`（`0 flat_load`, `0 B` spill, `vgpr=58–64`, `sgpr=98–100` 已贴顶）在 `Q6_K` Down 上已达 **`833.7 GB/s`（MI50 HBM2 物理极限 `876.7 GB/s` 的 `95.1%`！）**；`mi50-ruby` 的 `R25_ASM` 仅为单 token/CTA Down 专核且绑死不兼容的 R11 53-dword 布局；`R27_HC` 依赖 **`G9_R6_HC` 无界跨 CTA 自旋锁**（存在死锁风险）、将 HC 激活降为有损 `Q8_1` 且硬编码 `nt <= 3, Q4_E == 2048`（破坏 `T=4..8` 与 `flash_next`）。扣除 R23 已消除的 240 次启动税后，安全改写的理论极限仅 `~0.10–0.22 ms/rnd`（低于 `-0.30 ms/rnd` 门槛），果断止步。
    - **归档目录**：[`docs/bench-results/2026-12-28-mi50-stage-q4-22/`](bench-results/2026-12-28-mi50-stage-q4-22/SUMMARY.md)。

20. **Stage Q4-23 多模态直槽缓存与跨对话误删深层陷阱（避免重复踩坑）**：
    - **⚠️ `conversation_rewritten_tail_held` 缺少 `l >= deepest_len` 导致长系统提示下的兄弟对话在 RAM 与 200 GiB SSD 同时被误删**：该函数原本假设“只要公共前缀 `l` 覆盖原快照 `>= 75%` 长度且越过任一检查点 `p <= l`，就是同一对话最后一轮重渲染”。但在真实 Agent 场景下，系统提示 + 工具定义往往长达 `13K–20K` token（`root_at`），而首轮/次轮用户对话仅 `2K–4K` token（`root_at >= 75%` 总长）！此时任意一条新开的兄弟对话泊车时，都会与旧对话共享 `l >= root_at` 并命中 `p = root_at`，直接触发 `drop_superseded`（RAM）与 `superseded_by`（200 GiB 持久化 SSD）把旧对话连根删掉（线上日志特征：`dropped superseded snapshot 20268 tokens (extended by 20259)`）。加上 **`l >= deepest_len`** 后，唯有公共前缀真正推进到原对话最深检查点（单轮尾部重写）才允许替代，彻底杜绝兄弟对话误伤。
    - **⚠️ `<|image_pad|>` 撑爆 `_remember_reasoning` 160-token 上下文窗口**：客户端在下一轮请求中按 OpenAI 规范剥离历史 `reasoning_content` 后，`serve/server.py` 依赖 `_remember_reasoning` 记录的 `ctx_tail`（160 token）把 `<|thought|>...` 拼回以维持 token 前缀连续（`#10018`）。多模态消息编码后包含 `1,000–4,000` 个 `<|image_pad|>`，若不先滤除 `<|image_pad|>` 再解码 `ctx_tail`（并在纯图片轮匹配 `<|vision_end|>`），图前文本会被挤出窗口导致思维链无法还原、整段图后 KV 全部失效。
    - **⚠️ `STRATA_BATCH_DIRECT_SLOT=1` 单路请求必须回传 `DONE slot=<direct_slot>`**：单路请求走 `GEN`/`GENI` 命令而非 `BGEN`（由引擎内部挑选 `direct_slot`），若 `DONE` 不回传实际槽号，Python `server.py` 的 `self.slot_held` 永远停留在 `0` 或旧值，`pick_slot` 的 `SIDE_REQUEST_MIN=2048` 侧请求保护随之失效，一条几百 token 的标题生成请求就会把 130K 主对话逐出显存槽。
    - **⚠️ 同网格尺寸不同图片的 `<|image_pad|>` token ID 完全相同**：所有 KV 复用路径（含 `BSlot`、`ConversationCache`、`ConversationSpill` 及主机保留页 `ConversationKvReuse`）必须同时校验 `(ids, imgs)` 的图像哈希与偏移并在首个哈希分叉点之前截断，绝不能仅凭 token ID 前缀复用图后 KV；且 CUDA/HIP 修改单卡全局 `d_mrope` 前必须确认无其它活跃解码槽正在运行。
    - **⚠️ `dev-mi50.sh bench` 切换双臂时需等待锁页缓存完全释放**：`30K+` 长对话测试后，`strata`（或 `strata.last_good`）释放 `8 GiB` `hipHostMalloc` 锁页会话缓存 + `41 GiB` BF16 Engram 页表需 `3–6 s`；仅 `pkill` 父进程加 `sleep 2` 会导致下一臂 `serve.server` 撞上 `:8089` `Address already in use` 静默退出。现已改为 `stop_bench_arm` 轮询确认 `serve.server` / `strata(.last_good)` / `strata-vision` 全部退出并记录 `${tag}.server.log`。
    - **归档目录**：[`docs/bench-results/2026-12-30-mi50-stage-q4-23/`](bench-results/2026-12-30-mi50-stage-q4-23/SUMMARY.md)。

21. **Stage Q4-24 按槽独立 M-RoPE 并发工程要点（避免重复踩坑）**：
    - **⚠️ 单表 M-RoPE 活跃槽排空在 `60K+` 超长思考下会引发分钟级队头阻塞**：单卡共享一张 `d_mrope` 时，带图请求（`BGENI`）必须等另一路解码结束才能安全改写位置表；一旦另一路开启 `128K` 输出预算并连续思考数万 token，带图槽会被阻塞数分钟。按槽分配 `[1 + batch_slots][max_cells][3]` 连续切片（`P=2, 512K` 仅 `+12 MiB` VRAM）后，`Prefill` 读第 `0` 片、各解码槽读第 `b + 1` 片，无需重捕图、零 VGPR 增量即可实现 `100%` 无等待并发。
    - **⚠️ 物理 VRAM 切片的恒等状态标记绝不可放进 `struct BSlot`**：`generate.cpp` 多处通过 `sl = BSlot{}` 重置槽元数据；若把 `mrope_identity` 放在 `BSlot` 内，`sl = BSlot{}` 会将其重置为 `true`，导致物理显存第 `b + 1` 片仍残留上一轮图片 M-RoPE 表时被下一条纯文本请求误判为恒等表而跳过重置！必须以独立于 `BSlot` 生命周期的 `slot_mrope_identity[b]` 数组追踪物理显存切片状态，且跨槽拷贝（`copy_slot_to_slot`）目标槽应始终同步当前请求所在的第 `0` 片（包含本轮新图位置），切勿用源槽上一轮旧表覆盖本轮新表。
    - **归档目录**：[`docs/bench-results/2026-12-30-mi50-stage-q4-24/`](bench-results/2026-12-30-mi50-stage-q4-24/SUMMARY.md)。

22. **Stage Q4-25 字节等价前缀对齐与滚动中途解码检查点的 3 个关键工程陷阱（避免重复踩坑）**：
    - **⚠️ Jinja `| trim` 结构空白跳过必须是“两端均有真实 token 匹配”的内部桥，绝不可留作悬空尾桥**：当客户端在次轮主动清空 `reasoning_content=""` 时，缓存序列中 `<think>` 后的首个 `\n` 若仅因新 prompt 在 `<think>` 后紧跟非空白 `</think>` 就被无条件跳过且随后匹配失败停下，会把上一轮的 `\n` 误带入空 `<think>\n</think>`。记录 `skipped_ws_from[ws_end] = ws_start` 并在桥后 `0` token 匹配（或切分点回退至 `ws_end`）时立即撤销桥接回退至 `ws_start`，即可在 `100%` 兼容 Jinja `| trim` 的同时保证零幽灵空白注入。
    - **⚠️ 滚动中途解码检查点绝不可直接混入 `o.prompt_cache` 淘汰池，且落盘前须对齐 `max_checkpoints`**：`save_check` 在 `checks.size() > o.prompt_cache`（默认 `6`）时会**最优先驱逐 `as_tail=true` 的 `turn_at` 检查点**！若将中途解码检查点直接塞入同一计数池，超过 2 个锚点就会把 `turn_at` 甚至周期检查点驱逐，反而恶化常规分支回退；同时 `.session` 读取校验 `max_checkpoints = prompt_cache`，若带 `>6` 个检查点直接落入 200 GiB 共享 SSD 池会导致旧二进制（`strata.last_good`）回滚时拒读快照。采用 `mid_decode=true` 独立环形预算 + 下一轮常规检查点自动退役 + `park_source` 落盘前按 `prompt_cache` 裁剪旧 `mid_decode` 锚点，彻底兼顾活跃槽零驱逐与持久化向后兼容。
    - **⚠️ 原地回退至中途解码检查点（`CheckpointSlotInPlace`）须同步识别单轮尾部替换以免白拷整槽 KV**：原 `live_tail_is_replaced_reply` 仅在 `live[resume] == turn_token`（即回退到 `turn_at`）时跳过旧分支泊车；回退至中途解码检查点时 `live[resume]` 位于同一条回复内部而非 `<|im_start|>`，若不补充 `is_mid_decode_replaced_tail` 判定，引擎会在原地回退前先把整条 80K+ 对话白拷一遍（`~1.5 GiB`）到 RAM 缓存再在下轮立刻当作 `superseded` 丢弃。
    - **归档目录**：[`docs/bench-results/2026-12-30-mi50-stage-q4-25/`](bench-results/2026-12-30-mi50-stage-q4-25/SUMMARY.md)。

### 8.2 后续优化空间与外部参考评估（`jwyjohn/qwen4-35b-a3b-mi50` 拆解）

- **Stage Q4-11 落地后的物理天花板评估（保持 `UD-Q5_K_XL` + 零损 FP16 KV + 100% 无损 DFlash2）**：
  - 经过 Stage Q4-10 + Q4-11，MI50 在 `UD-Q5_K_XL` + 512K 流式 FP16 KV 下已将 **MoE `Q6_K` 推至 `833.7 GB/s`（95.1% HBM2 极限）**、宽稠密 `Q8_0` 推至 `717–763 GB/s`、`lm_head` 维持 `785 GB/s`、10 层 **QSA `scores+topk` 压降 `54%–61%`**（150K `T=8` `2.972 → 1.281 ms`）、**QSA FP16 注意力压降 `15%–21%`**（150K `T=8` `1.144 → 0.909 ms`）、`<=32K` 流式 KV 保持 **`0.0 MiB` PCIe 缺页**，从而将 `T=8` GPU verify 整步压缩至 **`16.94 ms`（短）/ `17.90 ms`（32K）/ `20.52 ms`（150K, `-11.74%`）**，150K 预填充提速至 **`2,050.5 tok/s (-2.24 s)`**。
  - 后续已逼近单卡 MI50（`876.7 GB/s` HBM2 + PCIe Gen3 x16）的硬件物理极限，剩余深水区主要在于：**1) `>32K` 超长上下文流式 KV 命中率优化（当前 150K 命中率 ~95%、`kv-resolve` 占 `1.85 ms @T8`）**；**2) 社区更高接受率的 Qwen4 DFlash2 / 自适应草稿模型更新**。
- **关于 `jwyjohn/qwen4-35b-a3b-mi50` Roofline 理论上限的评估**：
  - 该项目（W4A8 G32 + 4 层 FP16 + INT8 KV + NVMe Engram，Go/KFD 裸跑）实测短贪心 **`179.9–182.5 tok/s`**、320K 贪心 **`126.36 tok/s`**、Prefill **`2,134.9 tok/s`**（相对本方案 `UD-Q5_K_XL` 短贪心 `258–269 tok/s` 已领先约 45%）。
  - 其 `tools/qwen4/roofline.py` 算出的 320K 理论上限（Prefill `5,750.77` / Decode `418.91 tok/s` 及 80% 线 `335.13 tok/s`）存在 4 处去物理化假设：**每阶段边界白扣 `64 MiB` 假想缓存**（MI50 物理 L2 仅 8 MiB）、**未计入 GDN 30 层状态（~60 MiB/步）与 4 路 HC 残差及中间激活读写**、**忽略 `gfx906` 无 MFMA 的反量化 ALU 与不规则 MoE 分组尾效应**、以及假设 100% 峰值带宽与零启动开销。因此 **320K 下 `335 / 419 tok/s` 物理上几乎不可达**（单卡 MI50 320K 真实工程极限约 `200–240 tok/s`，短文高接受率才有机会触及 `310–350 tok/s`）。
