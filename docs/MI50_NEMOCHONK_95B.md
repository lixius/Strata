# AMD Instinct MI50 (`gfx906`) × Mistral 5 Nano — NemoChonk-95B Standalone Engine Report

> **Hardware**: AMD Instinct MI50 32 GiB HBM2 (`gfx906:sramecc+:xnack-`, 60 CUs, Wave64, `876.7 GB/s` HBM2 D2D) + Intel Xeon E5-2673 v4 (20C/40T AVX2+FMA+F16C, 123.4 GiB 4-channel DDR4) + ROCm 7.14 Docker (`strata714`)  
> **Target Model**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (**95.2B total / 6.7B active**, native `MXFP4` routed experts, `1M` max context, Mistral 5 Tekken v15 `n4-v6` `262,144` vocab, tunable `reasoning_effort`: `low | high | max`)  
> **Standalone Binary & Server**: `/work/Strata-nemochonk/build-nemochonk-mi50/strata-nemochonk` + `terminal/serve/nemochonk_serve.py` + `deploy/mi50/strata-nemochonk.sh` (live on `http://0.0.0.0:8082`, isolated from Qwen4-35B-A3B)  
> **Raw Archived Results**: [`docs/bench-results/2026-12-18-mi50-nemochonk/`](bench-results/2026-12-18-mi50-nemochonk/README.md)

---

## 1. Executive Summary (100% Measured on MI50)

| Gate / Benchmark | Measured Result | Notes / Artifact |
| :--- | :---: | :--- |
| **Strict `gfx906` ELF 0-Spill Gate** | **470 / 470 PASS (`0 B` spill, `0 B` scratch)** | `strata-nemochonk` (237), `nc_gdp_dense_test` (191), `nc_dsa_moe_test` (42); max 71 VGPR / 88 SGPR ([`elf_audit.json`](bench-results/2026-12-18-mi50-nemochonk/elf_audit.json)) |
| **MI50 RAS ECC Health** | **0 Correctable / 0 Uncorrectable** | Verified via `rocm-smi --showrasinfo all` under full load |
| **Real-Weight 40-Block + MTP Oracle** | **OVERALL PASS** | `block 00..39` cos `0.999982 -> 0.999440`, `final_hidden` `cos_last=0.999462`, `trunk_logits_last` `cos=0.999388` top-1 MATCH (`1327==1327`), `mtp_logits` cos `0.999637..0.999685` ([`oracle_verify_vram.txt`](bench-results/2026-12-18-mi50-nemochonk/oracle_verify_vram.txt)) |
| **Greedy Speculative Bit-Exactness** | **256 / 256 EXACT MATCH** (`first_diff=-1`) | `--spec 0` vs `--spec 3 --draft-conf 0` (fixed slots & CPU-only) |
| **HTTP Prefill (`4K / 16K / 32K`)** | **`1,037.6 / 1,043.0 / 1,009.0 tok/s`** | `prod` 256K streaming KV median: **`1,031.1 / 1,014.5 / 972.9 tok/s`** |
| **HTTP Greedy Decode (6-task mean)** | **`77.28` (`solo`) → `84.27` (`mtp`) → `91.44 tok/s` (`prod`)** | `+18.3%` over `T=1`; peaks at **`105.23 tok/s`** (`math_max`), **`102.12 tok/s`** (`math_high`) |
| **HTTP Daily `temp=1.0, top_p=1.0, min_p=0.005`** | **`71.85` (`solo`) → `76.00` (`mtp`) → `77.91 tok/s` (`prod`)** | Native 2-tool parallel call **`89.62 tok/s`** (`1.42×`, `75.9%` acc), `math_high` **`88.08 tok/s`** |
| **CLI 4K Bench (`--bench-pp 4096 --bench-tg 128`)** | **`79.02` (`spec=0`) → `138.48 tok/s` (`spec=3`)** | Unprofiled `12.76 ms/rnd` (`T=1`) vs `24.98 ms/rnd` (`3.46 tok/rnd`, `81.8%` acc) |
| **Turn-2 Prefix Cache `RESUME` (12.3K ctx)** | **`113.7 – 114.0 ms` TTFT** (`106×` faster) | `cache_n = 12,360 / 12,376` (`99.87%` prefix hit) vs Turn-1 `12,065.3 ms` |
| **32K NIAH Recall (32,863 tok, 55% depth)** | **100% PASS (`NC95B-7419-ZEPHYR`)** | `967.64 tok/s` prefill, **`98.60 tok/s`** decode at 32.8K depth across all 3 arms |
| **Live `:8082` Production Service** | **ONLINE (`prod`, `256K` ctx, `64K` resident)** | `6.67 s` cold load, `8,100/14,848` HBM2 expert slots (`25.21 GiB`), isolated SSD bucket `nemochonk-nano-mxfp4` |

---

## 2. Architecture & Binary Pack Layout

`mistralai/NemoChonk-Nano-95B-A7B-Preview` consists of **40 hybrid blocks** (72 Megatron sublayers, pattern `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`), `dim = 3072`, `vocab_size = 262,144` (Tekken v15 `n4-v6`), `max_position_embeddings = 1,048,576`, and an embedded 1-layer `depth=3` MoE MTP drafter (`mtp_layers.0`):

- **3-Stream Wide Residual**: FP32 `R[T, 3, 3072]` (`write_init_scale = 0.01`, `retention = {init: 0.999, max_forget: 0.1}`) fused with RMSNorm (`eps = 1e-5`) and activation quantization.
- **32× 3-Step Householder Gated DeltaProduct (GDP)**: `n_qk_heads = 24`, `n_v_heads = 24`, `qk_head_dim = 128`, `v_head_dim = 64`, `conv_kernel_size = 4` + SiLU, `num_householder = 3` (softplus log-decay applied on Householder step `h = 0`, `g = 0` on `h = 1, 2`), `RMSNormGated` (`group_size = 64`, `norm_before_gate = False`), exact per-step rollback snapshots `S_steps[T, 24, 128, 64]` + `conv_steps[T, 16896, 3]` (~26 µs rollback).
- **8× NoPE DSA Sparse MQA**: Lightning Indexer (`4 × 128`, `norm_eps = 1e-6`, `ReLU` dot product, `INT8 + FP32 scale` key cache, Wave64 single-CTA exact `topk = 2048`) driving `16:1` NoPE Sparse MQA (`head_dim = 256`, lossless `FP16` KV cache = `8 KiB/tok` across 8 layers, paged 64-token blocks supporting full VRAM or 64K VRAM-resident + pinned host streaming up to `1M` context).
- **4× Dense FFN**: `ClampedReLU2(16.0)` (`hidden_dim = 12,288`).
- **28× Shortcut Latent MoE**: `shortcut_moe_pos1 = true` (reads `R` prior to mixer write), `512` routed experts choose `10`, `sigmoid_bias_topk` (`score` space, `routed_scale = 3.16`), latent bottleneck `3072 -> 768 -> 4096 (ClampedReLU2) -> 768 -> 3072`, plus 1 dense shared expert (`3072 -> 4096 -> 3072`).
- **Built-in 3-Token MTP (`mtp_layers.0`)**: `target_activation_layers = "-1"` (post-norm trunk hidden), `mtp_linear [3072, 6144]`, 1 DSA + 512-expert Shortcut Latent MoE block, sharing `output.weight` (`[262144, 3072]`).

### Packed Artifacts (`/work/Strata-data/packs/nemochonk-nano-95b/`, packed in 94.6 s)

| File | Exact Size | Contents & Precision |
| :--- | :---: | :--- |
| `trunk.bin` | `6,391,922,688 B` (`5.953 GiB`) | Contiguous GPU region (`4.453 GiB`, 233 `Q8_0` matrices repacked in-place to 64-row SoA64 on upload; sensitive small projections `wo_gate`, `w_decay`, `w_beta`, `idx.wk`, `weights_proj`, `gate`, `down_proj`, `up_proj` in `BF16`; norms/biases/conv1d/`A_log`/`dt_bias` in `F32`) + host `tok_embeddings.weight` (`1.500 GiB` `BF16`) |
| `experts.bin` | `47,915,732,992 B` (`44.625 GiB`) | `28 × 512 = 14,336` `MXFP4` experts (`stride = 3,342,336 B`, 64 B aligned), nibbles reordered from HF even/odd `(2k, 2k+1)` to `NC_MXFP4_NIBBLE_SPLIT_HALF` (`block_mxfp4`, bit-exact `max_abs_diff = 0.0` vs HF dequant) for shared GPU `sdot4` + CPU AVX2 `mxfp4_q8_0` execution |
| `mtp.bin` | `1,801,658,368 B` (`1.678 GiB`) | GPU trunk (`86.2 MiB`, 8 `Q8_0` SoA64 tensors) + `512` `MXFP4` experts (`1.594 GiB`) |
| `manifest.json`, `params.json`, `tekken.json` | `12 KiB` + symlinks | Metadata and relative symlinks to `/work/models/NemoChonk-Nano-95B-A7B-Preview/` |

---

## 3. MI50 32 GiB HBM2 + 123 GiB DDR4 Hybrid Memory Budget

All allocations below are directly measured from `strata-nemochonk` startup logs and `rocm-smi`:

| Preset / Config | GPU Trunk + MTP | GPU DSA KV + Indexer | GPU Expert Cache Slots (`SoA64`) | Free HBM2 Reserve | Host Pinned KV | Host Expert Pool (`MADV_HUGEPAGE`) | Conv Cache (RAM / SSD) | Load Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`solo`** (`64K`, `--spec 0`) | `4.45 GiB` | `578.2 MiB` (8L) | `8,160 / 14,336` (`25.40 GiB`, `56.9%`) | `0.95 GiB` | `0 MiB` | `44.63 GiB` (THP mmap) | `8 GiB / 0` | `6.17 s` |
| **`mtp`** (`64K`, `--spec 3`) | `4.54 GiB` | `650.5 MiB` (9L) | `8,102 / 14,848` (`25.22 GiB`, `54.6%`, 512 MTP pinned) | `0.95 GiB` | `0 MiB` | `46.22 GiB` (THP mmap) | `8 GiB / 0` | `6.86 s` |
| **`prod`** (`256K`, `64K` res, `--spec 3`, `:8082`) | `4.54 GiB` | `651.4 MiB` (9L) | **`8,100 / 14,848` (`25.21 GiB`, `54.6%`, 512 MTP pinned)** | **`0.94 GiB`** | `1,950.8 MiB` | `46.22 GiB` (THP mmap) | **`16 GiB / 100 GiB` persist** | **`6.67 s`** |

- With adaptive 29-layer EMA promotion (`step_promote`), the `~55%` HBM2 slot cache captures **`77–87%` VRAM hit rate** from cold start during benchmark runs and **`93.0–94.9%` VRAM hit rate** once warm (and up to `98.4%` with `--expert-profile`), while the 512 pinned MTP slots deliver **100% VRAM hit rate (0 CPU misses)** on every MTP draft step!
- Host `vm.nr_hugepages` is automatically set to `0` (`--nr-hugepages auto`) because `experts.bin` uses file-backed `mmap + MADV_HUGEPAGE` (THP `[madvise]`), leaving the full `123.4 GiB` host RAM available for THP experts, pinned streaming KV, and the 16 GiB RAM conversation cache.

---

## 4. Strict `gfx906` ELF `0 B` Spill Audit & Hardware Microbenchmarks

Audited via `deploy/mi50/elf-audit-nemochonk.py /work/Strata-nemochonk/build-nemochonk-mi50 --json elf_audit.json`:

- **Total Audited**: **470 / 470 `gfx906` kernels PASS** (`strata-nemochonk`: 237, `nc_gdp_dense_test`: 191, `nc_dsa_moe_test`: 42)
- **Spills & Scratch**: **`max_vgpr_spill = 0`, `max_sgpr_spill = 0`, `max_private_bytes = 0 B`** (0 scratch instructions confirmed via `llvm-objdump`)
- **Peak Resource Bounds**: `max_vgpr = 71` (prefill), `max_sgpr = 88`, `max_lds_bytes = 37,012 B`

### Key Hot Kernel Register, LDS, Occupancy & MI50 Microbench Table

| Kernel Family | VGPR | SGPR | VSpill / SSpill / Priv | LDS (B) | Occ (w/SIMD) | Measured MI50 Performance |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `nc_q8_soa64_nw1 / nw2 / hier_sk` (`Q8_0` MMVQ) | `24–42` | `18–48` | `0 / 0 / 0 B` | `0–4,160` | `6–10 / 10` | `lm_head`: **844.4 GB/s (96%, 1.01 ms)** `T=1`, **808.7 GB/s (1.06 ms)** `T=4`; `wqkv`: **803.6 GB/s**; `shared w1`: **875 GB/s (100%)** |
| `nc_q8_soa64_gemm_64x64 / 64x32` (`W8A8` Prefill) | `63–68` | `24–25` | `0 / 0 / 0 B` | `7,680–10,240` | `3–4 / 10` | **22.5–23.6 TOP/s** `sdot4` (`0 B` scratch VRAM) |
| `nc_bf16_mmvq_w64 / gemm_64x64` | `42–62` | `26–39` | `0 / 0 / 0 B` | `0–17,408` | `4–6 / 10` | `wo_gate`: **726 GB/s** (`13.0 µs`); `down_proj`: **647 GB/s** (`7.3 µs`) |
| `nc_wide_res_fused_3072` (Write+DualRead+Norm+Q8) | `50–51` | `40–46` | `0 / 0 / 0 B` | `64` | `5 / 10` | **13.1 µs** (`T=1`), **12.4 µs** (`T=4`), **118.1 µs** (`T=512`) |
| `nc_gdp_decode_fused` / `prefill_48cta` (32L GDP) | `48–63` | `57–68` | `0 / 0 / 0 B` | `4,496–6,928` | `4–5 / 10` | 32L total: **0.33 ms** (`T=1`), **0.73 ms** (`T=4`), **52.1 ms** (`T=512`) |
| `nc_dsa_indexer_scores` + `topk2048<512>` | `26 / 35` | `34 / 88` | `0 / 0 / 0 B` | `4,224 / 37,012` | `9 / 7` | 8L `@16K`: **0.54 / 0.57 ms** (`T=1/4`); `@64K`: **0.67 / 0.79 ms** |
| `nc_dsa_mqa_decode_chunk<64>` / `prefill_f16` | `43 / 71` | `38 / 56` | `0 / 0 / 0 B` | `15,400 / 15,552` | `5 / 3` | 8L `16:1 @2048`: **0.34 ms** (`T=1`), **0.45 ms** (`T=4`) |
| `nc_moe_sigmoid_bias_topk` (`512 -> 10`) | `30` | `44` | `0 / 0 / 0 B` | `0` | `8 / 10` | **21 µs** (`T=1`), **26 µs** (`T=4`) |
| `nc_moe_w1_act_q8_soa64` / `w2_soa64` (`MXFP4`) | `23–38` | `28–82` | `0 / 0 / 0 B` | `0–8,192` | `6–10 / 10` | GPU `sdot4`: **632–681 GB/s** (`53 µs/L` `T=1`, `98 µs/L` `T=4`); 18T AVX2 CPU: **55.9 GB/s DDR4** |

---

## 5. Mathematical & Reference Oracle Parity

1. **Unit Golden Vectors (`/work/nemochonk-dev/oracle/unit_*.bin`)**:
   - `nc_gdp_dense_test` (**50 / 50 PASS**): `wide_res` (`2.38e-7..9.54e-7`, fused `Q8_0` `0.000e+00`), `q8_mmvq` & `W8A8` GEMM (`1.79e-7..2.38e-6`), `BF16` (`1.31e-6..1.19e-5`), `gdp` prefill/decode/rollback (`3.73e-9..5.96e-7`, `conv_state` `0.000e+00`).
   - `nc_dsa_moe_test` (**ALL PASS**): DSA Indexer `score_cos = 0.999957`, Top-2048 exactness **`0 / 2048` mismatches** across 5 distributions up to 256K, Sparse MQA `16:1` `max_abs = 4.63e-6..4.98e-6` (`cos = 0.99999999`), MoE GPU `sdot4` SoA64 vs AoS **`0.00e+00`**, GPU `sdot4` vs 18T Xeon AVX2 `mxfp4_q8_0` **`1.07e-6`**, Hybrid 50/50 **`8.34e-7`**.
2. **Full 40-Block + 3-Step MTP Real-Weight Oracle (`real_golden.bin`, full VRAM `8,294/14,848` slots)**:
   - `block 00`: `cos = 0.999982` → `block 15`: `0.999882` → `block 30`: `0.999622` → `block 39`: `0.999440`
   - `final_hidden`: `cos_all = 0.999353`, `cos_last = 0.999462`
   - `trunk_logits_last`: `cos = 0.999388`, `max_abs = 0.5806`, **top-1 MATCH (`1327 == 1327`)**
   - `mtp_logits_steps`: step 0 `cos = 0.999637`, step 1 `cos = 0.999680` (`1398 == 1398` MATCH), step 2 `cos = 0.999685` (`1327 == 1327` MATCH) → **`OVERALL: PASS`**
3. **Speculative Verification Exactness**:
   - Fixed-slot & CPU-only greedy `--spec 0` vs `--spec 3 --draft-conf 0`: **256 / 256 EXACT MATCH** (`first_diff = -1`) after unifying `CHUNK=64` Split-K reduction in `gfx906_nc_dsa.cuh`.
   - Note on HTTP paired runs: with adaptive EMA `step_promote` active and different slot totals (`8,160` without MTP vs `8,102` with 512 pinned MTP slots), a small subset of experts execute on GPU vs CPU across arms (`~1e-6` FP32 accumulation order delta), causing benign greedy tie differences over 384-token runs while remaining mathematically equivalent.

---

## 6. Two-Pass Optimization & `STRATA_VERIFY_PROFILE=1` Breakdown

### Pass 1 → Pass 2 Bottleneck Elimination (`--ctx 65536`, `--bench-pp 4096 --bench-tg 128`)

- **Pass 1 Bottlenecks Identified**:
  1. `nc_expert_cache.hpp` capped `promote_candidates_.size() < 64` globally across 29 layers, starving layers 5–28 from ever promoting (`vram_hit ~58%`, `moe_exec = 22.97 ms` at `T=4`).
  2. Prefill MoE (`2,342 ms` / 512-tok chunk = 89.1% of prefill) ran all ~230 miss experts/layer sequentially on CPU AVX2.
  3. Separate `moe_gate` + `moe_down_proj` launches, unpinned MTP expert slots, and late CPU kick-off.
- **Pass 2 Fixes Landed**:
  1. Fair 29-layer EMA deduped promotion + `pin_mtp_slots = true` (512 MTP slots pinned -> 0 MTP CPU misses) + post-prefill & adaptive `step_promote`.
  2. Expert-centric L1D-reuse AVX2 pool (branchless AVX2 `ClampedReLU2` + unsigned `maddubs` on non-negative `W2` activations) + concurrent quad-buffered PCIe-to-GPU heavy-miss streaming (2 dedicated non-temporal copy threads on physical cores `18, 19`, executing directly on raw AoS `d_staging_[0..3]`).
  3. Fused `moe_gate + moe_down_proj` (`nc_bf16_linear_pair`), early CPU kick-off before `shared_experts`, skipped `top1_prob` when `draft_conf=0`, and zero-bounce pinned logits DMA.

### Exact `STRATA_VERIFY_PROFILE=1` Stage Breakdown (`4096 pp`, `128 tg`, [`profile_and_oracle.txt`](bench-results/2026-12-18-mi50-nemochonk/profile_and_oracle.txt))

| Stage | Prefill 512-tok chunk (`spec=0`) | Prefill 512-tok chunk (`spec=3`) | Decode `T=1` (`spec=0`) | Decode `T=4` verify (`spec=3`) |
| :--- | :---: | :---: | :---: | :---: |
| **Embed + WideRes** | `8.90 ms` (`1.4%`) | `8.91 ms` (`1.3%`) | `1.78 ms` (`11.5%`) | `1.92 ms` (`7.5%`) |
| **32L GDP** (`proj / scan / out`) | `178.34 ms` (`116.6 / 53.0 / 8.7`) | `178.26 ms` (`116.6 / 53.0 / 8.7`) | `4.06 ms` (`2.89 / 0.66 / 0.51`) | `5.01 ms` (`3.18 / 1.20 / 0.63`) |
| **8L DSA** (`proj / idx / attn / out`) | `41.73 ms` (`6.0 / 12.6 / 17.0 / 6.1`) | `41.69 ms` (`6.0 / 12.6 / 17.0 / 6.1`) | `1.45 ms` (`0.27 / 0.49 / 0.46 / 0.23`) | `1.75 ms` (`0.38 / 0.56 / 0.55 / 0.26`) |
| **4L Dense FFN** | `15.98 ms` (`2.5%`) | `15.98 ms` (`2.4%`) | `0.44 ms` (`2.8%`) | `0.46 ms` (`1.8%`) |
| **28L MoE** (`route+down / exec / up+sh`) | `388.31 ms` (`31.4 / 345.8 / 11.1`) | `423.61 ms` (`31.4 / 381.0 / 11.2`) | `6.61 ms` (`1.70 / 4.23 / 0.69`) | `15.30 ms` (`1.74 / 12.66 / 0.91`) |
| **`lm_head` (`262K Q8_0 SoA64`)** | `0.13 ms` | `0.13 ms` | `1.02 ms` (`6.6%`) | `1.06 ms` (`4.1%`) |
| **MTP Draft (`depth=3`) + Rollback** | `0 ms` | `15.40 ms` (catch-up) | `0 ms` | `4.48 ms` + `0.026 ms` rb |
| **Profiled Total (serialized)** | **`633.52 ms`** (`783.9 tok/s`) | **`668.72 ms`** (`727.4 tok/s`) | **`15.44 ms/tok`** (`61.3 tok/s`) | **`25.63 ms/rnd`** (`108.9 tok/s`, `3.46 tok/rnd`) |
| **Unprofiled Wall-Clock (overlapped)** | **`817.4 tok/s`** (`3.97×` vs P1) | **`772.4 tok/s`** (`4.09×` vs P1) | **`79.02 tok/s`** (`12.76 ms/rnd`) | **`138.48 tok/s`** (`24.98 ms/rnd`, `81.8%` acc) |

---

## 7. Isolated `:8089` Paired A/B HTTP Benchmarks & Live `:8082` Verification

All `:8089` runs used `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0` and clean `EXPERT_PROFILE=""` (zero state leakage across arms; raw JSONs archived in [`docs/bench-results/2026-12-18-mi50-nemochonk/`](bench-results/2026-12-18-mi50-nemochonk/README.md)).

### 7.1 Prefill Scaling (Unique Nonces, `max_tokens=1`)

| Context Length | `solo` (`64K`, `T=1`) | `mtp` (`64K`, `spec=3, conf=0`) | `prod` (`256K` streaming KV, `64K` res, `spec=3, conf=0.25`) |
| :--- | :---: | :---: | :---: |
| **4K** (`4,134–4,138` tok) | `883.65 tok/s` (peak `924.44`) | `823.31 tok/s` (peak `864.51`) | **`1,031.06 tok/s`** (peak **`1,037.56`**) |
| **16K** (`16,419–16,423` tok) | **`1,024.00 tok/s`** (peak **`1,043.03`**) | `982.09 tok/s` (peak `1,004.68`) | **`1,014.46 tok/s`** (`16.19 s`) |
| **32K** (`32,808–32,812` tok) | **`1,009.04 tok/s`** (`32.51 s`) | `970.68 tok/s` (`33.80 s`) | **`972.93 tok/s`** (`33.72 s`) |

### 7.2 Paired A/B Decode: Greedy (`temp=0, seed=42`) & Model-Card Daily (`temp=1.0, top_p=1.0, min_p=0.005`)

| Workload (`effort`) | `solo` (`T=1`, `spec=0`) | `mtp` (`spec=3, conf=0.0`) | `prod` (`256K`, `spec=3, conf=0.25`) | `prod` vs `solo` | `prod` Accept Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Greedy `code_py`** (`high`) | `73.49 tok/s` | `71.79 tok/s` | **`75.96 tok/s`** | `1.03×` | `42.5%` |
| **Greedy `math_low`** (`low`) | `73.45 tok/s` | `87.64 tok/s` | **`90.00 tok/s`** | `1.23×` | `59.4%` |
| **Greedy `math_high`** (`high`) | `77.38 tok/s` | `88.37 tok/s` | **`102.12 tok/s`** | `1.32×` | `66.4%` |
| **Greedy `math_max`** (`max`) | `81.70 tok/s` | `105.02 tok/s` | **`105.23 tok/s`** | `1.29×` | `64.9%` |
| **Greedy `json_struct`** (`low`) | `77.81 tok/s` | `87.27 tok/s` | **`91.32 tok/s`** | `1.17×` | `57.2%` |
| **Greedy `zh_prose`** (`low`) | `79.87 tok/s` | `65.55 tok/s` | **`84.01 tok/s`** | `1.05×` | `47.6%` |
| **Greedy 6-Task Mean** | **`77.28 tok/s`** | **`84.27 tok/s`** (`+9.0%`) | **`91.44 tok/s`** (`+18.3%`) | **`1.18×`** | **`56.3%`** |
| **Daily `code_py_s101`** (`high`) | **`71.83 tok/s`** | `66.67 tok/s` | `67.17 tok/s` | `0.94×` | `52.8%` |
| **Daily `math_low_s102`** (`low`) | `72.82 tok/s` | `77.05 tok/s` | **`81.96 tok/s`** | `1.13×` | `67.6%` |
| **Daily `math_high_s103`** (`high`) | `74.23 tok/s` | `87.08 tok/s` | **`88.08 tok/s`** | `1.19×` | `67.3%` |
| **Daily `math_max_s104`** (`max`) | `74.56 tok/s` | **`84.17 tok/s`** | `81.19 tok/s` | `1.09×` | `57.5%` |
| **Daily `json_s105`** (`low`) | `72.56 tok/s` | `74.12 tok/s` | **`77.79 tok/s`** | `1.07×` | `60.9%` |
| **Daily `zh_prose_s106`** (`low`) | **`74.04 tok/s`** | `53.30 tok/s` | `59.71 tok/s` | `0.81×` | `33.9%` |
| **Daily `tool_call_s107`** (`low`, 2 tools) | `62.91 tok/s` | **`89.62 tok/s`** | **`89.46 tok/s`** | **`1.42×`** | **`75.5%`** |
| **Daily 7-Task Mean** (`t=1.0, min_p=0.005`) | **`71.85 tok/s`** | **`76.00 tok/s`** (`+5.8%`) | **`77.91 tok/s`** (`+8.4%`) | **`1.08×`** | **`59.4%`** |

> **Key Engineering Finding**: Setting `DRAFT_CONF=0.25` in the `prod` preset delivers a clean win across BOTH greedy (`84.27 → 91.44 tok/s`, turning `zh_prose` from `0.82×` into `1.05×`) and daily sampling (`76.00 → 77.91 tok/s`, `acc 54.6% → 59.4%`) while remaining 100% mathematically lossless (early-stopping uncertain MTP draft steps below `0.25` top-1 probability saves wasted `T=4` CPU miss work). Furthermore, `256K` streaming FP16 KV (`64K` resident) adds **zero latency penalty** relative to `64K` all-VRAM.

### 7.3 Prefix Cache `RESUME`, `32K` NIAH, & Live `:8082` Functional Verification

- **Multi-Turn Prefix Cache `RESUME` (`~12.3K` tokens)**:
  - `solo`: Turn-1 `12,050.8 ms` → Turn-2 `cache_n = 12,355 / 12,372` (`99.86%`), **TTFT = `114.8 ms`**, `79.59 tok/s`
  - `mtp`: Turn-1 `12,194.8 ms` → Turn-2 `cache_n = 12,353 / 12,369` (`99.87%`), **TTFT = `113.7 ms`**, **`124.59 tok/s`**
  - `prod`: Turn-1 `12,065.3 ms` → Turn-2 `cache_n = 12,360 / 12,376` (`99.87%`), **TTFT = `114.0 ms`**, **`111.15 tok/s`**
- **`32K` NIAH Recall (`32,861–32,863` tokens, needle `NC95B-7419-ZEPHYR` at 55% depth)**:
  - **3 / 3 PASS** across `solo` (`1,003.7 tok/s` pp, `73.0 tok/s` tg), `mtp` (`964.7 tok/s` pp, `95.5 tok/s` tg), and `prod` (`967.6 tok/s` pp, **`98.6 tok/s`** tg).
- **Live `:8082` `reasoning_effort` Scaling (`temp=1.0, top_p=1.0, min_p=0.005, seed=42`, [`live_8082_verify.json`](bench-results/2026-12-18-mi50-nemochonk/live_8082_verify.json))**:
  - Same math prompt (`n <= 100` divisible by 3 or 5 but not both, exact answer `47`):
    - `reasoning_effort="low"`: `206` tok, **`81.58 tok/s`**, `339` reasoning chars, `170` answer chars (`acc = 64.4%`)
    - `reasoning_effort="high"`: `222` tok, **`79.84 tok/s`**, `365` reasoning chars, `253` answer chars (`acc = 58.3%`)
    - `reasoning_effort="max"`: `325` tok, **`83.14 tok/s`**, **`705` reasoning chars**, `285` answer chars (`acc = 60.1%`)
- **Live `:8082` Endpoints Verified**:
  - `GET /` (Strata Web UI: Chat with `low | high | max` `reasoning_effort`, Monitor with live AMD MI50 `amdgpu` telemetry / 60s sparklines / context fill / request history / conversation cache, 29×512 Experts heatmap, About, Load/Unload) — **PASS**
  - `GET /health`, `GET /metrics` (`?requests=all`), `GET /status`, `GET /slots`, `GET /api/expert-heat`, `GET/POST /settings`, `POST /unload`, `POST /load`, `GET /v1/models` (`nemochonk-nano-95b`, `tekken-v15`, `262,144` max context) — **PASS**
  - `POST /v1/chat/completions` streaming SSE (`reasoning_content` + `content` deltas) — **PASS**
  - Native Mistral v15 tool calling (`[TOOL_CALLS]name[ARGS]{...}` -> 9-char alphanumeric `id`, both single `get_weather` at **`84.91 tok/s`** and parallel 2-tool `get_weather + calculator` at **`89.46 tok/s`**) — **PASS**
  - Chinese generation at daily `temp=1.0, top_p=1.0, min_p=0.005` — **PASS** (`73.99 tok/s`, `94.94%` VRAM hit; `100.13 tok/s` greedy)
  - `POST /v1/completions` (`78.56 tok/s`) — **PASS**
  - Anthropic `POST /v1/messages` non-streaming (`thinking` + `text` blocks, `79.77 tok/s`) & SSE (`message_start` → `content_block_delta` → `message_stop`) — **PASS**

---

## 8. `strata-nemochonk.sh` CLI Reference & Switch-Back to Qwen4-35B-A3B

### 8.1 Production Launcher (`deploy/mi50/strata-nemochonk.sh`)

```bash
# Start live production server on 0.0.0.0:8082 (256K streaming FP16 KV, 64K resident, spec=3, conf=0.25, SSD spill)
/home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh --preset prod -d

# Check status, GPU/RAM memory, and /health
/home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh status

# Tail server or engine logs (/work/run/nemochonk-{server,engine}.log)
/home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh logs server
/home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh logs engine

# Other presets: mtp (64K, spec=3), solo (64K, spec=0), 256k, 512k, 1m (1,048,576 ctx)
/home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh --preset 1m -d

# Rebuild binary, repack weights, or run isolated :8089 paired A/B benchmarks
/home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh build
/home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh pack
/home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh bench --paired --port 8089

# Stop NemoChonk server cleanly
/home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh stop
```

**Key Flags & Environment Overrides**: `-H/--host`, `-p/--port`, `-d/--daemon`, `--preset prod|mtp|solo|256k|512k|1m`, `--spec 0..3`, `--draft-conf <F>`, `--block-verify 0|1`, `--reasoning-effort low|high|max`, `--ctx <N>`, `--kv-resident <N>`, `--vram-experts-gib <F>`, `--vram-reserve-mib <N>`, `--pool-workers <N>`, `--mlock-experts 0|1`, `--expert-profile <path>`, `--pack-dir <dir>`, `--nr-hugepages auto|keep|<N>`, `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0` (mandatory for isolated `:8089` tests).

### 8.2 One-Command Switch-Back to Production Qwen4-35B-A3B (`:8082`)

`/home/ubuntu/mi50-rocm/Strata-mi50-q4`, `build-q4lite-mi50/strata.last_good`, and every `/work/Strata-data/conversation-spill-pool/qwen4-*` SSD bucket are **100% untouched**. To switch `:8082` back to Qwen4-35B-A3B (`SC117 UD-Q5_K_XL` + QuantMind DFlash2) in one command:

```bash
/home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh stop && \
  /home/ubuntu/mi50-rocm/Strata-mi50-q4/deploy/mi50/strata-qwen4-35b.sh --preset q5-prod -d
```

And to switch `:8082` back to NemoChonk-95B at any time:

```bash
/home/ubuntu/mi50-rocm/Strata-mi50-q4/deploy/mi50/strata-qwen4-35b.sh stop && \
  /home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh --preset prod -d
```

---

## 9. Plan A Precision Upgrade & 4-Arm Paired Evaluation (`2026-12-18`, Stage `mi50-stage-nemochonk-plana`)

To eliminate avoidable runtime and weight quantization losses while staying inside the single MI50 32 GiB HBM2 budget, four backwards-compatible, env-gated precision upgrades were implemented and evaluated end-to-end (archived under [`docs/bench-results/2026-12-18-mi50-nemochonk-plana/`](bench-results/2026-12-18-mi50-nemochonk-plana/README.md)):

### 9.1 Implemented Precision Upgrades & Feature Flags

1. **Full 8-bit Unsigned `[0, 255]` + FP32 Scale for Non-Negative `ClampedReLU2(16.0)` Activations & MoE `latent_in`** (`STRATA_NC_MOE_U8_ACT=1|0`, `STRATA_NC_FFN_U8_ACT=1|0`, both **default ON**):
   - Uses exact shifted-int8 `sdot4` identity $\sum w_i u_i = \sum w_i (u_i - 128) + 128 \sum w_i$ on GPU (`gfx906_nc_moe.cuh`, `gfx906_nc_q8_mmvq.cuh`, `gfx906_nc_wide_res.cuh`) and native zero-`vpsignb` `_mm256_maddubs_epi16(u8, i8)` on 18-thread Xeon AVX2 (`nc_expert_cache.hpp`), eliminating both the wasted sign bit (`[0,127] -> [0,255]`) and FP16 scale underflow (`~6e-8` floor) across all 28 trunk + 1 MTP MoE layers, 4 Dense FFN layers, and 29 Shared Experts.
   - Unified 2-way dual-accumulator AVX2 reduction across `MT=1..4` restores peak **70.4 GB/s** (`T=1`) / **31.2 GB/s** (`T=4`) DDR4 throughput AND guarantees **256/256 greedy speculative bit-exactness (`first_diff = -1`)** between `--spec 0` and `--spec 3`.
2. **DSA KV Cache Precision Upgrade: Clamped FP16 (`[-65504, 65504]`, default) + Opt-In Native BF16 KV (`STRATA_NC_DSA_KV_BF16=0|1`)**:
   - `nc_dsa_kv_write_f16_kernel` now clamps K/V to `[-65504.0f, 65504.0f]` before FP16 conversion (zero `±Inf` poisoning risk).
   - Native BF16 KV kernels (`nc_dsa_kv_write_bf16_kernel`, `nc_dsa_mqa_decode_chunk_bf16_kernel`, `nc_dsa_mqa_prefill_bf16_kernel`) reuse the exact 2 B/elem paged layout (`+0 B` VRAM), keep exact FP32 `Q` and softmax probabilities (`max_abs = 7.45e-09` vs double-precision CPU ref), and mix `KV_BF16_V1` into `info.pack_fingerprint` so persistent SSD caches never collide.
   - **Data-driven default (`STRATA_NC_DSA_KV_BF16=0`)**: On normal-range K/V (`<= 65504`), clamped FP16 has 10-bit mantissa vs BF16's 7-bit mantissa (**2× lower Oracle error vs FP32**, 4/4 top-1 exact match vs 3/4 with BF16 KV, and **2× faster prefill DSA attention** via `v_dot2_f32_f16`). Opt-in `STRATA_NC_DSA_KV_BF16=1` is available whenever exact `3.4e38` BF16 dynamic range is desired.
3. **Lossless Native BF16 `output.weight` (`lm_head`, `[262144, 3072]`) & `*.dsa.idx.wq_b` (`[512, 3072]`, 8 trunk + 1 MTP)**:
   - Packable via `nemochonk_pack.py --precision plana` (or `--bf16-lm-head` / `--bf16-idx-wqb`) into an isolated pack (`/work/Strata-data/packs/nemochonk-nano-95b-plana`, symlinking `experts.bin`). Auto-detected at runtime from `NcTensorDesc::dtype` (100% backwards-compatible with existing Q8_0 packs), skipping intermediate `Q8Act` quantization on both `idx.q_input_norm` and `final_hidden` / `mtp_hidden`.
   - Dedicated `gfx906` BF16 `lm_head` kernels (`gfx906_nc_q8_mmvq.cuh`):
     - `T=1`: 0-LDS 0-barrier `nc_bf16_lm_head_t1_w64_kernel<4>` achieves **`1.85 ms` (`870.0 GB/s`, 99.2% MI50 HBM2 peak!)**.
     - `T=2..8`: 32-row LDS-shared `nc_bf16_lm_head_lds_kernel` (`sX[NT][8][65]`, zero bank conflicts) eliminates 48 KB `x` L1D/L2 thrashing and cuts `T=4` from `3.82 ms` → **`2.11 ms` (`764.6 GB/s`, 87.2% HBM2 peak, 1.81× faster!)**.

### 9.2 Strict ELF Audit, Fixed-VRAM Oracle Ablation, & Bit-Exactness

- **Strict ELF Audit ([`elf_audit.json`](bench-results/2026-12-18-mi50-nemochonk-plana/elf_audit.json))**: **566 / 566 `gfx906` kernels PASS** (`0 B` VGPR spill, `0 B` SGPR spill, `0 B` private scratch; max VGPR=82, max SGPR=88, max LDS=37,012 B).
- **256-Token Greedy Speculative Bit-Exactness (`STRATA_NC_PROMOTE_PER_STEP=0`, uniform 7,067 trunk GPU slots)**: **256 / 256 PASS (`first_diff = -1`)** on `BASE`, `PLANA_FP16KV`, and `PLANA_BF16KV` with full 18-thread AVX2 MT enabled.
- **Confounder-Free Fixed-VRAM (`--vram-experts-gib 18`) Real-Weight Oracle Ablation ([`oracle_ablation.txt`](bench-results/2026-12-18-mi50-nemochonk-plana/oracle_ablation.txt))**:

| Config | `lm_head` / `idx.wq_b` | KV Cache | MoE/FFN Act | `block 00` cos | `final_hidden` `cos_all` / `cos_last` | `trunk_logits` cos / `max_abs` | `mtp_step_0` (top1) | `mtp_step_1` | `mtp_step_2` (top1) | Top-1 Exact |
|---|---|---|---|---|---|---|---|---|---|---|
| **`BASE_Q8`** | Q8_0 / Q8_0 | FP16 | I7+F16d | `0.999982` | `0.999296` / `0.999720` | `0.999622` / `0.3726` | `0.999645` (`7498` ✗) | `0.999743` | `0.999746` (`1327` ✓) | 3 / 4 |
| **`STEP2_U8`** | Q8_0 / Q8_0 | FP16(clamp) | **U8+F32d** | **`0.999986`** | **`0.999337`** / `0.999672` | `0.999614` / **`0.3624`** | **`0.999759`** (`9056` ✓) | `0.999698` | `0.999750` (`1327` ✓) | **4 / 4** |
| **`STEP4_PACK_ONLY`** | **BF16 / BF16** | FP16(clamp) | I7+F16d | `0.999982` | `0.999296` / `0.999720` | **`0.999713`** / `0.3746` | `0.999686` (`7498` ✗) | **`0.999777`** | `0.999759` (`1327` ✓) | 3 / 4 |
| **`PLANA_FP16KV`** ★ | **BF16 / BF16** | **FP16(clamp)** | **U8+F32d** | **`0.999986`** | **`0.999337`** / `0.999672` | `0.999619` / **`0.3636`** | **`0.999798`** (`9056` ✓) | `0.999710` | **`0.999774`** (`1327` ✓) | **4 / 4** |
| **`PLANA_BF16KV`** | **BF16 / BF16** | **BF16** | **U8+F32d** | **`0.999986`** | `0.999227` / `0.999351` | `0.999215` / `0.5500` | `0.999627` (`9056` ✓) | `0.999699` | `0.999639` (`13125` ✗) | 3 / 4 |

### 9.3 4-Arm Isolated `:8089` Paired Production HTTP Benchmarks (`prod` preset, `256K` ctx, `spec=3`, `conf=0.25`, `CONV_SPILL_MIB=0`)

| Metric | `baseline_prod` (old `last_good` + Q8_0 pack) | `plana_u8_basepack` (Step 2 `U8+F32d` + Q8_0 pack) | `plana_fp16kv` ★ (Plan A pack + Clamped FP16 KV) | `plana_bf16kv` (Plan A pack + Native BF16 KV) |
|---|---|---|---|---|
| **HBM2 Expert Slots** | `8,100 / 14,848` | `8,100 / 14,848` (`+0`) | `7,870 / 14,848` (`-230`) | `7,870 / 14,848` (`-230`) |
| **Prefill `4K` / `16K` / `32K` (`tok/s`)** | `1,039.8` / `1,015.5` / `973.2` | `1,013.6` / `994.8` / `954.6` (`-2.0%`) | `1,010.5` / `989.5` / `950.1` (`-2.5%`) | `972.3` / `945.5` / `907.6` (`-6.7%`) |
| **Greedy 6-Task Mean (`tok/s`, `ms/rnd`, `acc`)** | `93.66` (`26.80 ms`, `59.1%`) | **`97.27` (`+3.9%`, `25.00 ms`, `55.8%`)** | `81.17` (`-13.3%`, `29.45 ms`, `54.4%`) | `82.29` (`-12.2%`, `29.44 ms`, `56.0%`) |
| **Daily 7-Task Mean (`t=1.0, min_p=0.005`)** | `72.45` (`33.39 ms`, `51.8%`) | **`78.40` (`+8.2%`, `32.77 ms`, `55.5%`)** | `66.66` (`-8.0%`, `36.36 ms`, `51.2%`) | `68.06` (`-6.1%`, `36.20 ms`, `51.9%`) |
| **Turn-2 RESUME `12.3K` TTFT (`cache_n`)** | `112.6 ms` (`12,354/12,370`) | **`111.9 ms`** (`12,357/12,373`) | `115.3 ms` (`12,358/12,374`) | `116.0 ms` (`12,357/12,373`) |
| **`32K` NIAH (`NC95B-7419-ZEPHYR`)** | PASS (`97.7 tok/s`) | **PASS (`103.3 tok/s`)** | PASS (`94.1 tok/s`) | PASS (`93.2 tok/s`) |
| **Native 2-Tool Calling (`tool_call_s107`)** | PASS (`80.4 tok/s`, 2 tools) | **PASS (`92.8 tok/s`, 2 tools)** | PASS (`75.6 tok/s`, 2 tools) | PASS (`82.5 tok/s`, 2 tools) |

### 9.4 Engineering Takeaways & Pitfalls Avoided

- **Zero-cost precision win (`plana_u8_basepack`)**: Step 2 (`U8+F32d` `ClampedReLU2` + MoE FP32 latent scale + unified 2-way AVX2) plus clamped FP16 KV uses `+0 B` VRAM, fixes the baseline `mtp_step_0` top-1 mismatch (4/4 exact), AND runs **+3.9% faster on greedy (`97.27 tok/s`) / +8.2% faster on daily sampling (`78.40 tok/s`)** than the original baseline.
- **Full Plan A (`plana_fp16kv`)**: Restoring lossless BF16 `output.weight` + BF16 `idx.wq_b` cuts `lm_head` cosine error by 7.4× and yields the highest overall Oracle fidelity (`mtp_step_0 = 0.999798`, `mtp_step_2 = 0.999774`, 4/4 top-1 match) at a measured cost of `-2.5%` prefill and `-8.0%` daily decode (`66.7 tok/s`, `+2.97 ms/rnd` across 4 `lm_head` calls per MTP round + 230 fewer VRAM expert slots).
- **Pitfall 1 — `T=4` BF16 `lm_head` L1D/L2 thrashing**: A naive 1-Wave64 `RPB=4` kernel saturated 98.7% HBM2 at `T=1` (`12 KB` `x` fits inside MI50's 16 KB L1D) but stalled to 48% HBM2 (`3.82 ms`) at `T=4` because `48 KB` `x` thrashed L1D across 65K CTAs (`3.1 TB` L2 traffic). Switching `T=2..8` to 512-thread (`NW=8`, 32 rows/CTA) LDS-shared `sX[NT][8][65]` recovered **87.2% HBM2 (`2.11 ms`)**.
- **Pitfall 2 — AVX2 `MT=1,2` vs `MT=3,4` accumulation order**: Different FMA reduction order between dual-accumulator (`MT<=2`) and single-accumulator (`MT>=3`) CPU AVX2 loops caused occasional 1-LSB tie-flips in `spec=0` vs `spec=3`. Unifying ALL `MT=1..4` onto a single 2-way dual-accumulator loop restored **256/256 bit-exactness (`first_diff = -1`)** AND improved `T=4` DDR4 throughput (`29.3 -> 31.2 GB/s`).
- **Switching Packs / KV Mode at Runtime**:
  ```bash
  # Live Plan A (BF16 lm_head + BF16 idx.wq_b + U8+F32d + Clamped FP16 KV)
  /home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh --preset prod --pack /work/Strata-data/packs/nemochonk-nano-95b-plana -d

  # Opt-in Native BF16 KV cache (exact 3.4e38 dynamic range, distinct SSD cache fingerprint)
  STRATA_NC_DSA_KV_BF16=1 /home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh --preset prod --pack /work/Strata-data/packs/nemochonk-nano-95b-plana -d

  # Max-speed Q8_0 lm_head pack (keeps Step 2 U8+F32d + Clamped FP16 KV -> 78.4 tok/s daily, 97.3 tok/s greedy!)
  /home/ubuntu/mi50-rocm/Strata-nemochonk/deploy/mi50/strata-nemochonk.sh --preset prod --pack /work/Strata-data/packs/nemochonk-nano-95b -d
  ```
