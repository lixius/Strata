# AMD Instinct MI50 (`gfx906`) × NemoChonk-Nano-95B — 下一阶段性能与系统推进方案

> **适用起点**：`Strata` 本地分支 `mi50`（NemoChonk 独立引擎位于 `engine/src/nemochonk/`，基线标签 `mi50-stage-nemochonk-plana` + `622be38ff`）  
> **硬件环境**：AMD Instinct MI50 32 GiB HBM2 (`gfx906`, `876.7 GB/s` D2D, PCIe Gen3 x16 `11.2 GB/s`) + Intel Xeon E5-2673 v4 (20C/40T AVX2, 123.4 GiB 4-ch DDR4 `~70 GB/s`) + ROCm 7.14 (`strata714`)  
> **目标模型**：`mistralai/NemoChonk-Nano-95B-A7B-Preview`（95.2B 总参 / 6.7B 激活，40 块：`32L GDP + 8L NoPE DSA + 4L Dense FFN + 28L 512×10 MXFP4 Shortcut Latent MoE` + `depth=3` 512 专家 MTP，`262,144` Tekken v15 词表，`1M` 上下文）  
> **独立二进制与服务**：`strata-nemochonk`、`deploy/mi50/strata-nemochonk.sh`、`deploy/mi50/elf-audit-nemochonk.py`、`deploy/mi50/bench-nemochonk.py`、`terminal/serve/nemochonk_serve.py`  
> **前置必读**：`Strata/docs/MI50_NEMOCHONK_95B.md`（完整架构、Plan A 精度报告与 `STRATA_VERIFY_PROFILE=1` 拆解）

---

## 1. 当前实测基线与核心瓶颈剖析

与 `Qwen4-35B-A3B`（100% 全专家常驻显存）完全不同，**NemoChonk-95B 的 `MXFP4` 专家重达 `46.22 GiB`（14,848 专家），32 GiB MI50 仅能常驻 `~54.6%`（`8,100` 槽 / Plan A `7,870` 槽）**，其余 ~45% 专家必须在 18 线程 Xeon AVX2 DDR4 或 PCIe 3.0 间动态调度。

因此，JetBrains 博客（`Qwen4-35B-A3B on 12/16 GB GPU`）与 Strata 上游的 **混合专家缓存/异步换入换出/前瞻预热** 优化，以及我们在 Qwen4 Stage Q4-8/12/13 沉淀的 **Split-Byte 词表头、因果 Dinkelbach、Suffix 投机**，正好**100% 精准对口 NemoChonk-95B 的四大瓶颈**：

| 维度 | 当前实测基线（[MI50_NEMOCHONK_95B.md](file:///Users/lixius/code/mi50ssh/Strata/docs/MI50_NEMOCHONK_95B.md) §§6, 9） | 实测头号瓶颈（直接来自 `VERIFY_PROFILE`） |
| :--- | :--- | :--- |
| **Decode `T=4` Verify (`25.63 ms/rnd`)** | `plana_u8_basepack`（Q8_0 头）: Greedy **`97.27`** / Daily **`78.40 tok/s`**<br>`plana_fp16kv`（BF16 头）: Greedy **`81.17`** / Daily **`66.66 tok/s`** | **① 28L MoE `exec` 占 `12.66 ms` (`49.4%`!)**：`T=1→T=4` MoE 暴涨 **3.0×**（`4.23 → 12.66 ms`），全因 ~5–15% CPU 缺页专家撞上 DDR4 `31.2 GB/s` 墙；<br>**② Plan A BF16 `lm_head` 4 次/轮占 `7.66 ms` (`3×1.85 + 2.11`)** 且挤掉 230 个专家槽，拖慢 `-8%~-13%`；<br>**③ `zh_prose (0.81×)` / `code_py (0.94×)` 在固定 `spec=3` 下反慢于 `T=1`**（低接受率浪费 `T=4` CPU 缺页） |
| **Prefill (`4K / 16K / 32K`)** | **`1,010–1,040` / `990–1,015` / `950–973 tok/s`**（`512`-tok chunk = `633.5 ms`） | **① 28L MoE `exec` 占 `345.8 ms` (`54.6%`)**：512-tok chunk 太短，每层 ~230 个缺页专家频繁经 PCIe 3.0 流式传输；<br>**② 32L GDP 占 `178.3 ms` (`28.1%`)**（`proj 116.6 / scan 53.0`） |
| **冷启动 / 会话切换命中率** | 冷启 `77–87%` → 热态 `93–95%`（`--expert-profile` 可达 `98.4%`） | `step_promote` 同步跑在主流 `impl_->st` 上；缺少跨会话持久化热点自动沉淀与预填充阶段异步预热 |
| **系统内存与长上下文** | `--mlock-experts 1` 锁 `46.22 GiB` + 32G RAM 会话缓存 + 1M 锁页 KV（`8 KiB/tok` = 8G）；DSA 驻留 `64K` | 内存压力偏高；超过 `64K` 后走 PCIe 3.0 FP16 流式 KV；单路 `P=1` |

---

## 2. 推进路线图（Stage NC-2，按收益与确定性排序）

### 方向一（P0，Decode 头号收益 `+10%–18%`）：混合专家缓存升级（非阻塞异步晋升 + Prefill 预热 + Decode 期间 CPU/PCIe-GPU 并发拆单）

直接吸收 JetBrains 博客（`STRATA_ADAPT_EARLY`、`--prefill-warm-cache`、`--adapt-every/decay`）与 Strata 上游（`78cb38b35` `ForesightSwap`）的精华，重构 [nc_expert_cache.hpp](file:///Users/lixius/code/mi50ssh/Strata/engine/src/nemochonk/nc_expert_cache.hpp) 与 [nc_runner.hip.cpp](file:///Users/lixius/code/mi50ssh/Strata/engine/src/nemochonk/nc_runner.hip.cpp)：

1. **非阻塞异步后台晋升流（`STRATA_NC_ASYNC_PROMOTE=1`）**：
   * 当前 `step_promote(impl_->st, budget)` 直接在计算流 `impl_->st` 上同步拷贝 `3.34 MiB/专家` 并做原地 SoA64 重排，直接阻塞下一轮解码。
   * 改为独立 `hipStreamNonBlocking` 拷贝流 `promote_st_` + 槽位双状态（`staging -> active` 事件就绪后原子切换映射表），把 `step_promote` 的 PCIe 拷贝与下一轮的 GPU 稠密/GDP/MTP 计算彻底重叠（`0.00 ms` 步间等待），同时把 29 层 EMA 衰减参数调优（测试 `decay = 0.85–0.92`, `adapt_every = 1..4`）。
2. **Prefill 预热缓存播种 + 自动持久化专家画像（`--prefill-warm-cache` / `--expert-profile-save`）**：
   * 在 Prefill 期间统计本 prompt 实际命中的高频专家分布，Prefill 末段异步把 Top-K 缺失专家提前灌入 HBM2 槽位（让 Turn 1 首字起就接近 `94–97%` 命中而非 `77%`）；
   * 借鉴上游 `#9638`：服务运行期间定期将 29×512 专家热力图增量落盘到 `--expert-profile` 并支持重启秒加载，直接常态逼近 **`98%+` VRAM 命中率**（`12.66 ms` MoE 缺页时间有望腰斩！）。
3. **Decode `T=4` 期间「CPU AVX2 + PCIe-GPU 双通路并发」处理缺页专家（`STRATA_NC_DEC_PCIE_SPLIT=1`）**：
   * 当前仅在 Prefill 启用了四缓冲 PCIe-to-GPU 流式执行（`d_staging_[0..3]`）；Decode `T=4` 下所有缺页专家全砸给 18 核 CPU AVX2（`31.2 GB/s` 成为单点瓶颈），而 MI50 的 PCIe Gen3 x16（`11.2 GB/s`）与 GPU `sdot4` 此时完全空转！
   * 当某层 `T=4` 缺页专家数 `>= 4`（尤其是被 2–4 个 token 共同命中的缺页专家 `M >= 2`）时，把重度/溢出缺页分流到已有的 `d_staging_[0..3]` GPU 流式执行，与 18 核 CPU AVX2 并发，再在汇合点累加（需保证与 CPU 同等精度或 `STRATA_BIT_EXACT=1` 自动关闭以保 256/256 位等）。
4. **可选低内存模式（借鉴 JetBrains 优化 1：`--nondup-ram` + 1 GiB Rolling Shadow Buffer）**：
   * 若后续需要在同一台 123 GiB 主机上扩大 RAM 会话缓存（如 64 GiB）或同时跑其他服务，可为 `experts.bin` 增加非重复存储 + 1 GiB 后台 quiet-PCIe 影子换出缓冲（当前 123 GiB 够用时保持 `--mlock-experts 1` 即可）。

* **验收门禁**：`elf-audit-nemochonk.py` 全核 `0 B` spill；`nc_dsa_moe_test` 全 PASS；固定槽位 `256/256` 贪心逐位一致；`:8089` 配对 `bench-nemochonk.py` 实测冷/暖态 VRAM 命中率与 Greedy/Daily 吞吐净提升。

---

### 方向二（P0，Plan A 精度与速度兼得 `+8%–12%`）：无损 **Bijective Split-8+8 BF16 `lm_head`**（彻底收复 Plan A 性能差）

* **痛点与核心洞察**：
  * Plan A（`plana_fp16kv`）把 `output.weight` (`262,144 × 3,072`, `1,536 MiB`) 升为无损 BF16 后 Oracle 精度最高，但单轮要跑 **4 次 BF16 `lm_head`**（3 次 `T=1` MTP 草稿 `3 × 1.85 ms = 5.55 ms` + 1 次 `T=4` 验证 `2.11 ms` = **`7.66 ms/rnd`**），导致 Daily 掉到 `66.7 tok/s`（比 `Q8_0` 头 `78.4 tok/s` 慢了 `-15%`）。
* **借鉴 Qwen4 Stage Q4-8 Split-Nibble v2 的原创 `gfx906` 方案（`STRATA_NC_BF16_HEAD_SPLIT8=1`，`+0 B` 显存，0-ULP 数学无损）**：
  * **100% 双射（Bijective）BF16 8+8 字节拆分**：对每个 64-row tile（`384 KiB`）在加载期原地重排为紧邻双平面 `[Plane A: 192 KiB | Plane B: 192 KiB]`（同 tile 避免 2 MiB TLB 抖动，汲取 Qwen4 Stage Q4-8 教训 #2！）：
    * `Plane A`（1 B/elem）：编码为 `FP8 E4M3` 近似字节（`{sign:1, exp_off:4, mant[6:4]:3}`，覆盖权重主分布 `[2^-14, 2^+1]` 相对误差 `<6%`）；
    * `Plane B`（1 B/elem）：存放剩余精确 8 bit（`{exp_hi_escape:4, mant[3:0]:4}`），使 `(Plane A, Plane B)` 精确无损还原全部 65,536 种 BF16 比特模式。
  * **双路径执行**：
    * **主干 Verify (`T=4`)**：同时读同页 `Plane A + Plane B` 在寄存器中 2 条位指令拼回精确 BF16（**0-ULP 完全等价原 BF16 核**，`~2.11 ms` 不变）；
    * **MTP Draft (`3 × T=1`)**：**两阶段 Top-K**：Stage-1 仅扫 `Plane A`（**带宽直接砍半**，`1.85 ms → ~0.95 ms`）+ `rho` 误差上界筛选 Top-32 tiles（`2,048` 行，刚好铺满 MI50 60 CU）；Stage-2 对这 32 tiles 读精确 `Plane A + Plane B` 算精确 BF16 logits（`<0.05 ms`）！
  * **预期收益**：3 次 MTP `lm_head` 从 `5.55 ms → ~3.0 ms`（每轮白省 **`~2.5 ms`**，直接把 Plan A 从 `66.7 → ~74–76 tok/s`），且 **`+0 B` 显存、0 精度损失**！
* **修改文件**：[gfx906_nc_q8_mmvq.cuh](file:///Users/lixius/code/mi50ssh/Strata/engine/src/nemochonk/gfx906_nc_q8_mmvq.cuh)、[nc_runner.hip.cpp](file:///Users/lixius/code/mi50ssh/Strata/engine/src/nemochonk/nc_runner.hip.cpp)。
* **验收门禁**：`nc_gdp_dense_test` 逐位还原全部 65,536 BF16 bit pattern `max_abs = 0.0`；Verify `T=4` 与旧 BF16 核 0-ULP；MTP `T=1` 24 题采样接受率 100% 持平且单轮省 `>= 2.0 ms`。

---

### 方向三（P1，消灭 `zh_prose` / `code_py` 负优化并抬高日常吞吐）：因果 Dinkelbach 动态 MTP 深度 + `DRAFT_TEMP` + 零显存 Suffix 投机

修改 [nc_mtp_spec.hpp](file:///Users/lixius/code/mi50ssh/Strata/engine/src/nemochonk/nc_mtp_spec.hpp) 与 [nc_main.cpp](file:///Users/lixius/code/mi50ssh/Strata/engine/src/nemochonk/nc_main.cpp)：

1. **因果在线经验 Dinkelbach MTP 深度控制器（`STRATA_NC_MTP_DINKELBACH=1`）**：
   * NemoChonk 已有 ICLR 2025 无损 `block_verify = true`！直接把 Qwen4 Stage Q4-13 已验证 `<1e-14` 无偏的因果停时 Dinkelbach 求解器（[df2_dinkelbach.hpp](file:///Users/lixius/code/mi50ssh/Strata/engine/include/strata/core/df2_dinkelbach.hpp)）移植到 `nc_mtp_spec.hpp`，按实时观测的 **`T_verify(w)`（特别反映当前 MoE CPU 缺页代价！）** 与各步接受率，在 `w ∈ {0, 1, 2, 3}` 之间动态选择最优草稿步数。
   * **直接收益**：在 `zh_prose (33.9% acc)` / `code_py` 这种 `T=4` CPU 缺页代价高于接受收益的场景自动缩为 `spec=0/1`（消灭 `0.81×` / `0.94×` 倒挂），在 `math/tool_call` 自动拉满 `spec=3`！
2. **无损草稿温度锐化（`STRATA_NC_MTP_PROB_DT=0.75..0.85`）**：
   * 复刻 Qwen4 Stage Q4-12 验证的 **Block Verification + `DT` 正协同**（`BV=1` 下 `p/q > 1` 盈余可向后结转），扫参 `DT ∈ {1.0, 0.85, 0.75, 0.70}`，提升日常 `temp=1.0, min_p=0.005` 接受率（数学 100% 严格无损）。
3. **零显存 6-gram / ShadowSam 后缀投机（`STRATA_NC_SUFFIX=1`）**：
   * 在调用 `4.48 ms` 的 GPU MTP 之前先做 `<20 µs` 的主机端上下文后缀匹配；代码重构、JSON 模板、工具调用参数与多轮引用命中时直接**跳过整轮 MTP 计算**，0 额外显存且 100% 无损。

* **验收门禁**：卡方跨窗口联合分布无偏检验 PASS；固定 `256/256` 贪心逐位一致；`bench-nemochonk.py` Daily 7 项中 `zh_prose` 与 `code_py` 全面反超 `solo`（`>= 1.00×`），7 项均速净提升。

---

### 方向四（P1，Prefill 从 `1,000 → 1,350+ tok/s`）：动态大 Prefill Chunk (`1024 / 2048`) + `32L GDP` 预填充加速

* **动机**：
  * 目前 Prefill 固定 `512`-tok chunk（`633.5 ms`）：28L MoE `exec` 占 `345.8 ms (54.6%)`、32L GDP 占 `178.3 ms (28.1%)`。
  * 512 tokens 平均每层激活 ~230 个缺页专家，每个专家仅服务 ~22 tokens 就得走一次 `3.34 MiB` PCIe 3.0 传输；把 chunk 扩到 **`1024` 或 `2048`**，同样传一次 `3.34 MiB` 专家可摊销 **2×–4×** tokens，直接把 PCIe 带宽和 CPU 缓存未命中开销砍半！
* **实现方案**：
  1. **Prefill 临时借用专家槽位支持 `chunk = 1024 / 2048`**（借鉴 JetBrains P10 思路，在 [nc_runner.hip.cpp](file:///Users/lixius/code/mi50ssh/Strata/engine/src/nemochonk/nc_runner.hip.cpp) 实现）：
     * 预填充前若空闲显存不足，临时将尾部 150–300 个最冷专家槽（~`0.5–1.0 GiB`）让给预填充激活/MoE scratch（无需 D2H，因为 `experts.bin` 在 RAM 中已有只读副本，直接标记 `unmapped` 即可，零搬运成本！），预填充结束后归还槽位并在解码期自然重新填充！
  2. **优化 `32L GDP` 预填充（`178.3 ms`）**（[gfx906_nc_gdp.cuh](file:///Users/lixius/code/mi50ssh/Strata/engine/src/nemochonk/gfx906_nc_gdp.cuh)）：
     * `proj` 占 `116.6 ms`、`scan` 占 `53.0 ms`：检查大 chunk（`1024/2048`）下 `nc_q8_soa64_gemm_64x64` 的分块与 L2 复用，以及 `nc_gdp_prefill_48cta` 是否存在跨块串行长尾或可做双 Householder 融合。
* **验收门禁**：`elf-audit-nemochonk.py` 全 `0 B` spill；`real_golden.bin` 40-block Oracle PASS；4K / 16K / 32K Prefill 吞吐实测提升（目标 `>= 1,250–1,350 tok/s`）。

---

### 方向五（P2，超长上下文与多路服务）：`INT8` DSA KV（`4 KiB/tok` -> `128K` 驻留）+ `P=2` 并发服务

1. **`INT8` DSA KV Cache（`STRATA_NC_DSA_KV_INT8=0|1`）**（[gfx906_nc_dsa.cuh](file:///Users/lixius/code/mi50ssh/Strata/engine/src/nemochonk/gfx906_nc_dsa.cuh)）：
   * 当前 Clamped FP16 KV 占 `8 KiB/tok`（64K 驻留占 `512 MiB`）。新增 `INT8 + FP16 per-block scale` DSA KV（`~4.2 KiB/tok`，复用 `sdot4` 核），同等显存下驻留窗直接翻倍至 **`128K`**（或保持 `64K` 腾出 `~260 MiB` 多装 **`+82` 个 HBM2 专家槽**！），且 `>128K` 至 `1M` 的 PCIe 流式读量与锁页 RAM 均砍半；同样将 `KV_INT8_V1` 混入 `pack_fingerprint` 保证 SSD 缓存零冲突。
2. **服务层增强（`terminal/serve/nemochonk_serve.py` & `nc_main.cpp`）**：
   * 同步 Qwen4 Stage Q4-13 移植的维护修复（如 SIGABRT 诊断、优雅停服）；
   * 视需求扩展 `P=2` 双槽连续批处理（充分利用 29 层 MoE 权重读写摊销）。

---

## 3. 新会话执行 SOP 与必守红线

1. **分支与隔离**：从干净 `mi50` 切 `exp/nemochonk-stage2-<topic>`，**一次聚焦一个方向并单独提交**；绝不修改 Qwen4 主引擎路径（两套二进制完全隔离），绝不 `git push`。
2. **线上 `:8082` 与 200 GiB SSD 缓存池保护**：
   * NemoChonk 隔离 `:8089` 压测必须先停掉线上 `:8082`（确认当前 `:8082` 跑的是 Qwen4 还是 NemoChonk，测试结束按用户原线上配置恢复！），且 `:8089` 严禁写 SSD 缓存（`CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0`）。
   * 切勿删除 `/work/Strata-data/conversation-spill-pool/qwen4-*` 或 `nemochonk-*` 目录。
3. **强制五门禁**：
   1. `./deploy/mi50/elf-audit-nemochonk.py` 全量 **`0 B` spill / `0 B` scratch**；
   2. `nc_gdp_dense_test` + `nc_dsa_moe_test` 全 PASS；
   3. `real_golden.bin` 40-block + MTP Oracle PASS；
   4. 固定槽位 `--spec 0` vs `--spec 3 --draft-conf 0` **256/256 贪心逐位一致**；
   5. 隔离 `:8089` 配对 `bench-nemochonk.py`（4K/16K/32K Prefill + 6 项 Greedy + 7 项 Daily `temp=1.0, min_p=0.005` + 12.3K Turn-2 RESUME + 32K NIAH）。
4. **收尾归档**：更新 `docs/MI50_NEMOCHONK_95B.md`、归档至 `docs/bench-results/<YYYY-MM-DD>-mi50-nemochonk-stage2/`、合并 `mi50`、打本地标签 `mi50-stage-nemochonk-stage2`。

### 新会话一键启动建议 Prompt

> 请阅读 `Strata/docs/MI50_NEMOCHONK_95B_ROADMAP.md` 与 `Strata/docs/MI50_NEMOCHONK_95B.md`，从 `mi50` 切出 `exp/nemochonk-stage2` 分支，优先实施**方向一（非阻塞异步专家晋升 + Prefill 预热 + 持久化专家画像 + Decode 期间 CPU/PCIe-GPU 拆单）**与**方向三（因果 Dinkelbach 动态 MTP 深度 + `DT` + Suffix 投机）**，随后攻克**方向二（Plan A Bijective Split-8+8 BF16 `lm_head`）**与**方向四（Prefill `1024/2048` 临时借槽大 chunk）**，严格过齐 5 项门禁并归档报告。
