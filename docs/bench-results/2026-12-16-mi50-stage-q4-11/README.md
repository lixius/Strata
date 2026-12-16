# MI50 (`gfx906`) Stage Q4-11 Paired Benchmark Archive (`2026-12-16`)

- **Baseline (`last_good`)**: Stage Q4-10 (`ef7e9bfe7`, tag `mi50-stage-q4-10`)
- **Candidate (`stage_q4_11`)**: Stage Q4-11 (`exp/q4-11` merged to `mi50`, tag `mi50-stage-q4-11`)
- **Hardware / Model**: AMD Instinct MI50 32 GiB HBM2 (`gfx906`, `1850/1175 MHz`, `876.7 GB/s` D2D) + `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF UD-Q5_K_XL` + `OceanZ/Qwen4-35B-A3B-DFlash2` (`q4_0-selq4`, `conf=0.30`) + `512K FP16` streaming KV (`--kv-resident 32768`) + `PLE Q8_0` RAM-resident (`--ple-io ram`)
- **Isolation**: All paired HTTP benchmarks ran on isolated `127.0.0.1:8089` with `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0 CONV_CACHE_MIB=8192` (production `:8082` and its 200 GiB shared SSD LRU pool untouched).

## 1. Stage Q4-11 Breakthroughs Included (All Isolated `gfx906_*.cuh` + Opt-Out Flags + `0 B` Spill + `+0 B` VRAM)

1. **Q4-11.1a — Single-Launch Adaptive Wave64 QSA Top-K (`gfx906_qsa_topk.cuh`, `STRATA_QSA_TOPK_GFX906=1`)**:
   - Replaces 7-launch `qsa_block_topk_split` (70 launches/step across 10 QSA layers, 6 global reads of `scores`) with a 1-launch, 0-global-scratch, 100% bit-exact Wave64 kernel (`V=42, S=100, LDS=37,076 B, 0 B spill`): Path 0 identity (`n_kv <= width`), Path 1 (`nb <= 4096`, 1 coalesced `float4` read into LDS + 4-way privatized radix + Wave64 DPP emit), Path 2 (`nb > 4096`, 2-pass BF16 sampling + barrier-free 4×`float4` native FP32 `f > lb_f` scan + exact Case 1 / Case 2 / Case 3 in-kernel fallback).
   - Standalone 10L ABBA: **10/10 robust wins, `0.3568×` geomean** (`s38_q4: 139→25 µs`, `k72_q4: 588→298 µs`, `k150_q8: 921→364 µs`, `k500_q8: 1602→648 µs`); `qsa_topk_parity --selftest` **18/18 cases (54/54 distributions) 100% bit-exact PASS** (`3.7×–24.3×` decode, up to **`33.1×`** prefill 64q@524K).
2. **Q4-11.1b — 4-Head DPP Reduce-Scatter QSA Block Scorer (`gfx906_qsa_select.cuh`, `STRATA_QSA_SCORES_GFX906=1`)**:
   - Upgrades all 4 QSA scorers (`multi`, `slots`, `slot_groups`, `rows`) to 4-head pure-DPP reduce-scatter + 1 `shfl_xor(16)` + parallel ReLU + 2-DPP head sum, `512T × 120 CTAs` (`2 CTAs/CU = 16 Wave64/CU`, eliminating Stage Q4-9's 240-CTA tail wave), and branch-free 2-block-at-a-time non-temporal (`slc`) key reuse (`4 kernels, V=36–47, S=40–48, 0 B spill`).
   - Standalone 10L ABBA: **9/9 robust wins, `0.4836×` geomean** (`k72_q4: 578→255 µs`, `k150_q4: 1110→454 µs`, `k150_q8: 2077→814 µs`, `rms=4.4e-8`); `qsa_select_bench` 150K 4q `48.3 µs (398 GB/s)` vs fallback `149.8 µs (128 GB/s)`.
3. **Q4-11.2 — Native `v_dot2_f32_f16` QSA FP16 Decode Attention + `attn_merge_v2` Default (`gfx906_qsa_attn_f16.cuh`, `STRATA_QSA_ATTN_F16_DOT2=1`, `STRATA_ATTN_MERGE_V2=1`)**:
   - FP16 LDS `sqh[G][HD]` (4 KB), native `v_dot2_f32_f16` QK scoring, DPP-first 16-value reduce-scatter (1 `ds_bpermute` vs 8), pure-DPP softmax + `0xb1` register-paired `sph_t[CHUNK/2][G]` (`kProbScale=256.0f`), raw-`uint16_t` packed `v_dot2_f32_f16` V accumulation (`2 kernels, V=50, S=45, LDS=7,712 B, 0 B spill`), plus `attn_merge_v2` enabled by default on `gfx906` (`0.8511×` geomean, 100% bitwise exact).
   - Standalone 10L ABBA: **8/8 robust wins, `0.6722×` geomean** (`s38_q4: 278→173 µs`, `f2051_q4: 815→564 µs`, `f2051_q8: 1158→873 µs`; `max_abs <= 7.64e-5`, `rms <= 1.74e-5`).
4. **Q4-11.3 — 2-Launch Fused Layer-1 PLE Postops + BF16 Key/Val Pair + `STRATA_DF_PLE=1` Default (`gfx906_ple_postops.cuh`, `STRATA_PLE_GFX906=1`)**:
   - Fuses 5 gate/norm launches into 1 0-spill Wave64 DPP kernel (`V=28, S=29`, 4 independent LDS wave-reduction slots `s_wk/s_wq/s_wd/s_wg` preventing WAR races) + fuses dilated conv1d/SiLU/residual/9-step history/snapshots into 1 kernel (`V=32, S=20..46`), fuses `key_bf16`+`value_bf16` via `bf16_gemv_fp32_mmvf_multi_pair`, and defaults `STRATA_DF_PLE=1` on `gfx906`.
   - Standalone ABBA: **4/4 robust wins, `0.1382×` geomean** vs token loop (`T=4: 96→11.9 µs`, `T=8: 195→17.4 µs`; `max_abs <= 9.54e-7`, `rms <= 2.57e-8`).
5. **Tooling (`deploy/mi50/kernel-iter-mi50.py`)**:
   - Reusable gfx906 ABBA randomized interleaving + `llvm-readelf` ELF 0-spill fast-screening harness (`0.5%` robust-win threshold).

## 2. Paired `STRATA_VERIFY_PROFILE=1` GPU Stage Timings (`STRATA_SPEC_T_CYCLE=1,4,8`)

| Context | Width | `QSA scores+topk` (ms) | `QSA attention` (ms) | `QSA kv-resolve` (ms) | **Total GPU Verify (ms)** | **Wall Window (ms/rnd)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Short (`22` tok)** | `T=1` | `0.222 → 0.093 (-58.1%)` | `0.385 → 0.328 (-14.8%)` | `0.067 → 0.064` | **`9.68 → 9.50 (-1.9%)`** | `11.06 → 10.90 (-1.4%)` |
| **Short (`22` tok)** | `T=4` | `0.263 → 0.109 (-58.6%)` | `0.386 → 0.329 (-14.8%)` | `0.071 → 0.071` | **`12.71 → 12.42 (-2.3%)`** | `14.34 → 14.05 (-2.0%)` |
| **Short (`22` tok)** | `T=8` | `0.334 → 0.130 (-61.1%)` | `0.413 → 0.334 (-19.1%)` | `0.076 → 0.073` | **`17.35 → 16.94 (-2.4%)`** | `18.82 → 18.44 (-2.0%)` |
| **32K (`31,849` tok)** | `T=1` | `0.758 → 0.464 (-38.8%)` | `0.467 → 0.403 (-13.7%)` | `0.068 → 0.066` | **`10.49 → 10.02 (-4.5%)`** | `11.96 → 11.50 (-3.8%)` |
| **32K (`31,849` tok)** | `T=4` | `0.937 → 0.509 (-45.7%)` | `0.777 → 0.631 (-18.8%)` | `0.072 → 0.071` | **`13.77 → 13.08 (-5.0%)`** | `15.52 → 14.68 (-5.4%)` |
| **32K (`31,849` tok)** | `T=8` | `1.295 → 0.597 (-53.9%)` | `1.123 → 0.891 (-20.7%)` | `0.077 → 0.075` | **`18.88 → 17.90 (-5.2%)`** | `20.52 → 19.62 (-4.4%)` |
| **150K (`153,008` tok)** | `T=1` | `1.032 → 0.725 (-29.7%)` | `0.462 → 0.410 (-11.3%)` | `0.516 → 0.429` | **`11.20 → 10.66 (-4.8%)`** | `12.60 → 12.07 (-4.2%)` |
| **150K (`153,008` tok)** | `T=4` | `1.836 → 0.912 (-50.3%)` | `0.799 → 0.642 (-19.6%)` | `1.560 → 1.079` | **`16.31 → 14.66 (-10.1%)`** | `17.73 → 16.16 (-8.9%)` |
| **150K (`153,008` tok)** | `T=8` | **`2.972 → 1.281 (-56.9%)`** | **`1.144 → 0.909 (-20.5%)`** | **`2.665 → 1.852`** | **`23.25 → 20.52 (-11.74%)`** | **`25.05 → 22.10 (-11.78%)`** |

## 3. End-to-End Paired A/B Summary (CLI Greedy & Isolated `:8089` HTTP)

- **CLI Greedy (`128` tok, same `OceanZ` DFlash2)**:
  - **Short (`22` tok)**: `160.63 → 178.23 tok/s (+10.96%)` (`acc 55.9% → 59.2%`)
  - **32K (`31,849` tok)**: Prefill `2,184.8 → 2,219.4 tok/s (+1.59%)`, Decode `149.45 → 171.70 tok/s (+14.89%, acc 59.2% → 67.7%)`
  - **150K (`153,008` tok)**: Prefill `76.86s → 74.62s (-2.24 s, 1,990.8 → 2,050.5 tok/s, +3.00%)`, Decode `143.84 → 164.01 tok/s (+14.02%, acc 63.5% → 70.0%)`
- **HTTP Isolated `:8089` (`CONV_SPILL_MIB=0`, `q5-prod` config)**:
  - **`short24` (`24 reqs, temp=1.0`)**: `12.47 → 12.07 ms/rnd (-3.23%)`, per-req acc wins `12–12` exact tie
  - **`long8` (`8 × 18K, temp=1.0`)**: `14.12 → 13.24 ms/rnd (-6.23%)`, 18K prefill faster 4/4 (`2,036 → 2,046 tok/s`)
  - **`suite7` (`7 reqs, 3,306 tok`)**: `15.30 → 14.58 ms/rnd (-4.68%)`, 30K prefill `2,033.4 → 2,064.3 tok/s (+1.52%)`, `agent_22k_t3_greedy` `233.4 → 273.7 tok/s (+17.3%)`
  - **`79K` HTTP (`79,015` tok, 2 turns)**: Prefill `2,011.8 → 2,049.0 tok/s (+1.85%, -713 ms)`, Decode `144.40 → 147.81 tok/s (+2.36%)`, `15.89 → 15.25 ms/rnd (-4.02%)`
  - **`169K` HTTP (`168,764` tok, 2 turns)**: Prefill `1,924.9 → 1,980.9 tok/s (+2.91%, -2.48 s)`, Decode `144.44 → 156.02 tok/s (+8.02%, Turn 2 +31.6%)`, `17.04 → 16.41 ms/rnd (-3.72%)`
  - **`P=2` Concurrent**: `pair1_t10` `182.43 → 199.97 tok/s (+9.61%)`, `pair4_42k_t10` dual-42K decode `15.80 → 14.84 ms/rnd (-6.08%)`.

## 4. Quality Gates Verified

- **ELF 0-Spill Gate (`elf-audit-gfx906.py`)**: **26/26 kernel groups (298 protected kernels) PASS, `0 B` spill**.
- **GPU Parity**: `mmvq_multi_parity` 0 failures, `native_grouped_parity` 0 failures, `qsa_topk_parity --selftest` 18/18 (54/54) bit-exact PASS, `qsa_merge_daily_parity` 1172/1172 bit-identical (`STRATA_BIT_EXACT=1` & `DOT2=0`), `verify_batch_parity` PASS (`STRATA_BIT_EXACT=1` & `PLE_GFX906=0`), `stage12_multislot_parity` `qsa_decode_attn_slots fp16` 5/5 bit-identical vs per-slot.
- **Cross-Geometry & Non-`gfx906` Build**: `qsa_select.cu`, `qsa_decode_attn.cu`, and `native_ple_postops.cu` compile cleanly under `-DSTRATA_GEOMETRY_FLASH_NEXT=1` and non-`gfx906` targets.

## 5. Files in Archive

- `summary_q4_11.json` — structured machine-readable Stage Q4-11 audit, microbench, `VERIFY_PROFILE`, CLI, and HTTP A/B metrics
- `suite7_base.json`, `suite7_new.json` — paired `suite7` raw JSON outputs
- `p1_base.json`, `p1_new.json`, `p2_base.json`, `p2_new.json` — paired `18K/79K/169K` & `P=2` concurrent raw JSON outputs
- `bench_q4_11_long_p2.py` — reproducible `18K/79K/169K` & `P=2` paired benchmark script
