# AMD Instinct MI50 (`gfx906`) × Qwen4-35B-A3B — Stage Q4-14 推进方案

> **适用起点**：`Strata` 本地分支 `mi50`（基线 `5e098232f`，标签 `mi50-stage-q4-13`，`strata.last_good = 5e098232f`）  
> **硬件与生产现状**：MI50 32 GiB HBM2 (`gfx906`, `1850/1175 MHz`, `876.7 GB/s` D2D, PCIe Gen3 x16 `11.2 GB/s`) + Xeon E5-2673 v4 (20C/40T) + 123 GiB RAM + ROCm 7.14 (`strata714`)  
> **线上 `:8082` 当前配置**：`PLE_MODE=bf16 ./deploy/mi50/strata-qwen4-35b.sh --preset q5-prod -d`  
> （`SC117 UD-Q5_K_XL` 10,240/10,240 全专家常驻 + `BF16` Engram `40.96 GB` 全锁内存 0 major faults + `QuantMind Uncensored-Agent` DFlash2 + `BV=1, DT=0.75` + `P=2 × 512K FP16` 流式 KV `KV_RESIDENT=49152` + 余 `1,003 MiB` 显存）  
> **前置必读**：`AGENTS.md`、`Strata/AGENTS.md`、`Strata/docs/MI50_QWEN4_35B.md`（尤其 §3.8 与 §8 踩坑与死胡同清单）

---

## 1. 当前基线与物理天花板诊断

| 指标（Stage Q4-13 `5e098232f` 实测） | 当前成绩 | 剩余瓶颈定位 |
| :--- | :---: | :--- |
| **`short24` (`temp=1.0`, 24 题)** | **`205.56 tok/s`** (`12.53 ms/rnd`) | 单轮已贴近 HBM2 物理极限（MoE `Q6_K` 95.1%、QSA/HC/Router 全融合）；主要提速空间在 **提升单轮接受数**（当前 ~2.58 tok/rnd） |
| **`long8` (`8×18K, temp=1.0`)** | **`213.82 tok/s`** (`13.72 ms/rnd`) | `<=48K` 100% VRAM 命中 |
| **`suite7` (7 场景 / 30K Prefill)** | **`267.04 tok/s`** (`14.45 ms/rnd`) / **`2,099.3 tok/s`** | Prefill 剩余大头在 40L 稠密 `Q8_0` 反量化→rocBLAS 与 10L QSA Prefill 注意力 |
| **`18K / 79K / 169K` 长文聚合解码** | **`190.34 tok/s`**（169K 二轮 `203.10 tok/s`） | **`>48K` 仍走 PCIe Gen3 x16 (`11.2 GB/s`) 流式拉 FP16 KV**（169K 仍有 `214K` 次缺页）；已证伪 ROCm 多流早预取 (`STRATA_KV_EARLY_PF=0`) |
| **`P=2` 并发** (`pair3` 贪心 / `pair4` 双 46.3K) | **`218.70`** / **`179.2 tok/s`** (`0` KV 缺页) | 长 prompt 预填充期间另一路 writer 卡顿 `~14.5 s`；现有 `yield=512/1024` 切太碎导致 prefill 降速 `2.5–5.2×` |
| **ELF 0-Spill & 跨几何门禁** | **33/33 组 (332 核) `0 B` spill**，`flash_next` `180/180` | 必须继续坚守 |

**核心结论**：纯单链 `T<=8` + `FP16 KV` 的解码微观算子已接近 92–95% 物理上限，Stage Q4-14 应转向 **容量翻倍（INT8 KV）、接受率跃升（T<=8 小树/草稿对齐）、Prefill 剩余大头、以及并发调度** 这四个真正有大收益的维度。

---

## 2. 推进路线图（按优先级与确定性排序）

### 方向一（P0，确定性最高）：`gfx906` 原生 `sdot4` `INT8 KV` 全链路补齐与 `96K–112K` 常驻 KV 评估

* **动机与物理收益**：
  * JetBrains 67 组编码实测（384K）及上游 `v0.2.26+` 已证实 `INT8 KV` 相对 FP16 几乎无损（`76K KL = 0.000238, ppl = 1.0031`）。
  * `FP16 KV` 占 `20 KiB/tok`，`INT8 KV` 仅占 `~10.5 KiB/tok`。在 Stage Q4-13 Dense Slab (`+572 MiB`) 基础上，`q5-prod` (`P=2 × 512K`) 同等显存下 `--kv-resident` 可从 **`48K` 直接翻倍至 `96K–112K/槽`**（100K 内长对话 0 PCIe 缺页），超过 100K 后 PCIe 3.0 缺页流量直接减半，且锁页 RAM 从 **`20 GiB → 10 GiB`**（额外释放 `10 GiB` 给 RAM 会话缓存）。
* **现状代码审计起点**（已有基础，无需从零写）：
  * [qsa_decode_attn.cu](file:///Users/lixius/code/mi50ssh/Strata/engine/src/kernels/cuda/qsa_decode_attn.cu#L393-L405) 与 `#L1885-L1895` **已内置** `attn_chunk_kernel_gfx906_opt<true>`（`dm == 3`, `v_dot4_i32_i8` / `sdot4` 算 QK + `v_dot2_f32_f16` 算 V）支持 `kv_mode == 1` (`int8`)！
  * **待补齐缺口**：
    1. 审计 `gfx906_dot2_attn_mode()` 在 `q4_lite` 上的默认取值，以及 `attn_chunk_kernel_gfx906_opt<true>` 的 `llvm-readelf` 寄存器与 `0 B` spill 状况（纳入 `elf-audit-gfx906.py`）。
    2. 补齐 **`P=2` 批量槽位 (`qsa_decode_attn_slots` / `qsa_decode_attn_slots_gated`) 的 `gfx906` `sdot4` `INT8 KV` 核**（Stage Q4-11/13 目前仅对 `kv_mode == 0` FP16 实现了 `gfx906_attn_f16_dot2_slots_kernel`），放到独立 `engine/src/kernels/cuda/gfx906_qsa_attn_i8.cuh`。
    3. 验证 Stage Q4-13 `gfx906_qsa_dec_kv_post_kernel<TAB, 1>`（`KV_FMT=1` INT8）与 `qsa_decode_attn_batch_gated` 在 `kv_mode == 1` 下的 0-ULP parity。
    4. 检查 `engine/src/kernels/cuda/qsa_prompt_attn.cu` 在 `gfx906` + `int8` KV 下的预填充速度与显存带宽，防止 `int8` Prefill 慢于 FP16。
* **验收门禁**：
  1. `elf-audit-gfx906.py` 新增 `INT8` 核组全 `0 B` spill；`qsa_dec_fused_parity` + `stage12_multislot_parity` (`slots int8`) + `kv_stream_parity` 全 PASS。
  2. **精度门禁**：100-token teacher-forced KL / NIAH（32K / 128K / 245K）对比 `FP16 KV`，确认 KL `< 0.005` 且 NIAH 100% 召回。
  3. **配对 A/B**（`FP16 48K res` vs `INT8 96K res`）：要求 `short24`/`long8`/`suite7` 无回归（`<=1%` 内或持平），`79K / 169K / 245K` 与 `P=2` 双路长文显著提速且缺页大降；通过后新增 `--preset q5-prod-i8`（或评估是否切换默认）。

---

### 方向二（P0，低风险高实用）：整 Chunk 边界动态 `PREFILL_YIELD` + 上游 `SharedKvPool` (CoW)

* **动机**：
  * Stage Q4-13 已测出 `STRATA_PREFILL_YIELD_TOKENS=512/1024` 能把 `P=2` 下另一路解码的最大卡顿从 `14.5 s` 压到 `1.3–2.6 s`（`-84%..-91%`），但因把 `4096` chunk 切太碎导致 MoE 专家分组效率大跌，并发 prefill 变慢 `2.5–5.2×`。
  * 根因很简单：在 MI50 上 **每 `4096`（或 `2048`）整 chunk 只需 `~1.8–2.0 s`**，没必要切到 `512`！
* **实现设计**：
  1. **整 Chunk 边界 / 饥饿感知 `PREFILL_YIELD`**（修改 [prefill_yield.hpp](file:///Users/lixius/code/mi50ssh/Strata/engine/src/program/prefill_yield.hpp) 与 [generate.cpp](file:///Users/lixius/code/mi50ssh/Strata/engine/src/program/generate.cpp)）：
     * 新增 `STRATA_PREFILL_YIELD_MODE=chunk`（或 `STRATA_PREFILL_YIELD_MIN_WAIT_MS`）：保持 Prefill 走原生满速 `2048/4096` chunk 不切碎，仅在**每完成 1 个 chunk（约 1–2 s）**且存在活跃 writer 槽位时插入 `1` 轮（或 `K` 轮）writer 解码步。
     * 预期结果：并发 prefill 吞吐损耗 `< 8%`（而非 `2.5–5.2×`），同时把 writer 最大 ITL 从 `14.5–85 s` 锁死在 **`<= 2.0 s`**，单路请求 `0` 开销！
  2. **可选：移植上游 `SharedKvPool` (CoW 前缀共享)**（参考上游 `git show b7d5d232c` + `ed3165e10` + `8e77c7230`）：
     * 针对多 Agent 共享长 System Prompt / 代码仓前缀的 `P=2/P=4` 场景，避免多槽重复存同一段 KV 与重复预填充（需确保与 Stage Q4-10 `gfx906_kv_stream.cuh` 恒等预映射兼容）。
* **验收门禁**：`prefill_yield_test` PASS；复跑 Stage Q4-13 的 [bench_p2_yield.py](file:///Users/lixius/code/mi50ssh/Strata/docs/bench-results/2026-12-19-mi50-stage-q4-13/bench_p2_yield.py)，目标 `max_itl <= 2.5 s` 且 `w18k/w32k TTFT` 增幅 `< 15%`。

---

### 方向三（P1，解码吞吐最大上限突破）：`T <= 8` 严格预算内的 **2-Branch Tree8 无损 DFlash2** + 草稿模型演进

* **动机**：
  * Stage Q4-13 确认 `gfx906` 全部解码快核（`fused_gr`、`gfx906_bf16_router`、`r906_route_and_plan_256x8`、`gfx906_gdn_ab`、`native_mmvq`）原生支持 `T = 1..8`，且 `T > 8` 会拉高 MoE 激活专家并集并触发 `2×` 权重读。
  * 在 `T <= 8` 硬预算内，传统单链 8 token 在 `temp=1.0` 对话里平均仅接受 `2.58` token（后半段 `pos 4..7` 命中率急剧衰减，大量验证行浪费在低概率尾巴上）。
  * **核心思路（Tree8，总行数严格 `<= 8`）**：
    * 复用 `Dflash2Drafter` 已有批量前向核（`draft_slots_batch` / `2×4` 批量草稿），当第 1 步或某高熵位置的 top-1/top-2 概率接近（例如 `p1 < 0.65 && p2 >= 0.15`）时，把 8 个验证槽拆成 **主链 5 + 副链 3（或 4+4）的 2 分支小树**（总节点 `T <= 8`，**100% 复用现有 `T=1..8` 全部 `gfx906` 0-spill 快核**，只需在 QSA attention 和 GDN 递推层加轻量父节点索引 `tree_parent[8]`！）。
    * 参考上游 `5fa42fb71`（R9700 2-branch DFlash2）与 ICLR 2025 无损 Tree Verification（兼容现有 Philox 独立 counter，保证数学 100% 无损）。
    * 仅在 `P=1` 且 `T<=8` 启用，独立环境变量 `STRATA_DF2_TREE8=0`（默认先 opt-in，配对压测稳赢再转默认）。
* **备选轻量化方向（零代码风险）**：
  * 跟踪 HuggingFace 社区新的 Qwen4-35B-A3B DFlash2 权重，或对 `QuantMind` DFlash2 用 `SC117 UD-Q5_K_XL` 的中英文代码+对话轨迹做轻量蒸馏/WiSE-FT 融合（打包仍为 `213 MiB q4_0-selq4`，`+0 B` VRAM）。
* **验收门禁**：
  1. 跨窗口 100 万次 Markov 卡方分布无偏检验 + `STRATA_BIT_EXACT=1` 贪心逐 token 一致；
  2. 大样本热均衡 `ABCCBA` 配对：`short24` (`temp=1.0`)、`long8` (`18K`)、`suite7` 均须在 `tok/s` 上取得净正收益且 `ms/rnd` 不恶化。

---

### 方向四（P1/P2，长文本 Prefill 深挖）：`STRATA_PREFILL_TIMING=1` 瓶颈拆解 + `Q8_0` 稠密 `sdot4` 预填充与 QSA Prefill 优化

* **动机**：Stage Q4-13 落地 HC 融合后，41K/169K Prefill 达 `2,134 / 2,018 tok/s`。要突破 `2,200–2,350 tok/s`，需先跑一次 `STRATA_PREFILL_TIMING=1`（32K & 150K）精确锁定前两大耗时项。
* **重点目标**：
  1. **40 层稠密 `Q8_0` 投影预填充**（`engine/src/prefill/prefill.cpp` + `dense_i8.cu`）：当前在 `gfx906` 上走反量化 FP16 再调 rocBLAS GEMM；评估复用 `NemoChonk` 已经验证达到 **`22.5–23.6 TOP/s`、`0 B` scratch、0 spill** 的 `nc_q8_soa64_gemm_64x64`（`gfx906` 原生 `sdot4` W8A8 GEMM 直接消费原地 64-row SoA `Q8_0` 权重，零反量化流量！见 [gfx906_nc_q8_mmvq.cuh](file:///Users/lixius/code/mi50ssh/Strata/engine/src/nemochonk/gfx906_nc_q8_mmvq.cuh)），封装为 `engine/src/kernels/cuda/gfx906_dense_i8_gemm.cuh`！
  2. **10 层 QSA Prefill 注意力**（`engine/src/kernels/cuda/qsa_prompt_attn.cu`）：审计 `gfx906` 下 32K–150K 的分块大小、寄存器 spill 与 `v_dot2_f32_f16` 利用率。
* **验收门禁**：`0 B` spill、32K/150K Prefill 端到端实测 `+3%` 以上且输出 logits/greedy 精度无退化。

---

### 方向五（P2，画质探索 & 文档微调）

1. **`UD-Q6_K_XL` 单路高画质预设实测**：借 Stage Q4-13 Dense Slab `+572 MiB` 显存红利，验证 `UD-Q6_K_XL`（`28.36 GiB`）+ `DFlash2` + `48K` 流式 FP16/INT8 KV 在 MI50 上的空闲显存（预计 `~2.0+ GiB`）与速度，补充为可选 `--preset q6-512k`。
2. **顺手同步两行文档文案**：更新 [AGENTS.md](file:///Users/lixius/code/mi50ssh/AGENTS.md#L3) 与 [Strata/AGENTS.md](file:///Users/lixius/code/mi50ssh/Strata/AGENTS.md#L103) 中关于 `QuantMind DFlash2`、`BF16` Engram 与 `KV_RESIDENT=49152` 的当前生产说明。

---

## 3. 新会话执行 SOP 与必守红线

1. **分支与隔离**：从干净 `mi50` 切 `exp/q4-14-<topic>`，**一次只做一个方向并单独提交**；绝不 `git push`。
2. **保护基线与线上缓存**：
   * 编辑前确认 `strata.last_good` 为 `5e098232f`（勿提前覆盖）。
   * 任何 `:8089` 压测必须停掉 `:8082` 并显式传 `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0 CONV_CACHE_MIB=8192`。
   * 压测完毕必须以 **`PLE_MODE=bf16 ./deploy/mi50/strata-qwen4-35b.sh --preset q5-prod -d`** 恢复线上 `:8082`，核对 `/health` OK、`0 major faults`、共享 SSD 池与空闲显存。
3. **强制四门禁**：`./deploy/mi50/dev-mi50.sh audit`（全 `0 B` spill）→ `parity`（0 失败）→ 隔离 `:8089` 配对 A/B（`short24` + `long8` + `suite7` + `79K/169K` + `P=2`）→ `-DSTRATA_GEOMETRY=flash_next` 跨几何编译通过。
4. **收尾归档**：更新 `docs/MI50_QWEN4_35B.md`、归档至 `docs/bench-results/<YYYY-MM-DD>-mi50-stage-q4-14/`、合并 `mi50`、刷新 `strata.last_good`、打本地标签 `mi50-stage-q4-14`。

### 新会话一键启动建议 Prompt

> 请阅读 `Strata/docs/MI50_QWEN4_35B_ROADMAP_Q4_14.md` 与 `Strata/AGENTS.md`，从 `mi50` 切出 `exp/q4-14` 分支，优先实施**方向一（`gfx906` `sdot4` `INT8 KV` 全链路补齐与 `96K` 常驻 KV 配对评估）**与**方向二（整 chunk 边界 `PREFILL_YIELD`）**，严格按 ELF 0-spill / parity / 隔离 `:8089` 配对 A/B 门禁逐项验证并收尾归档。
