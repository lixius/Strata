# MI50 (`gfx906`) Stage Q4-9 Paired Benchmark Archive (`2026-12-08`)

- **Baseline (`last_good`)**: Stage Q4-8 `v2` (`6d316ba3d`, tag `mi50-stage-q4-8-v2`)
- **Candidate (`stage_q4_9`)**: Stage Q4-9 (`ecfa98fd9` on `exp/q4-9`, merged to `mi50`, tag `mi50-stage-q4-9`)
- **Hardware / Model**: AMD Instinct MI50 32 GiB HBM2 (`gfx906`, `1850/1175 MHz`) + `Qwen4-35B-A3B UD-Q5_K_XL` + `RadixArk/Qwen4-35B-A3B-Dflash2` (`q4_0-selq4.pack`) + `PLE Q8_0` RAM-resident (`--ple-io ram`)
- **Isolation**: All paired server benchmarks ran on isolated `127.0.0.1:8089` with `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0 CONV_CACHE_MIB=8192` (production `:8082` and its 22.8 GiB SSD cache untouched).

## 1. Stage Q4-9 Optimizations Included

1. **OPT-2 (`gfx906_q80_soa64_splitk.cuh`, `STRATA_Q8_SOA64_OUT=1`)**: `Q8_0` 64-row SoA Split-K (`KS=16` for `NCOLS<=2`, `KS=8` for `NCOLS>=3`) for medium-row `out-proj` (`2048×4096`) — 40L `out-proj` `T8: 1.236 → 0.877 ms (-29.0%, -0.359 ms/win)`.
2. **OPT-2B.1 (`gfx906_hc_q8_soa.cuh`, `STRATA_HC_Q8_SOA64=1`)**: In-place load-time 64-row SoA repack of 162 HC `Q8_0` matrices (`344.2 MiB, +0 B VRAM`) with wave-uniform double-buffered `s_load_dwordx16` + hierarchical Split-K — 40L `hc_down+up` `T1 -24.8% (-0.457 ms)`, `T8: 3.578 → 2.843 ms (-20.5%, -0.735 ms/win)`.
3. **OPT-2B.2 (`gfx906_bf16_router.cuh` + `verify_kernels.cu`, `STRATA_BF16_W64_V2=1`)**: Multi-wave Split-K Wave64 BF16 router + O(1) 64-bit LDS bitmask & DPP scan `r906_route_and_plan_256x8` — router 40L `T8: 0.639 → 0.427 ms (-33.2%)`, indexer 10L `T8 -17.9%`, `route_and_plan` 40L `T8: 0.441 → 0.353 ms (-20.0%)`.
4. **OPT-3A + OPT-3B (`gfx906_dflash2.cuh`, `STRATA_DF2_Q4_SOA64=1`, `STRATA_DF2_RING_FP16=1`, `STRATA_DF2_ATTN_CHUNK=64`)**: Multi-wave (`NW=8/4`) parallel-column Q4_0 SoA64 GEMM (`0.800 → 0.536 ms, -33.0%`) + bit-exact FP16 KV ring (`uint4` 128-bit load + 4×4 in-wave `bpermute`/`ds_write_b64` `Vt`) + 64-key chunked attention (`nctx=2047`: `0.453 → 0.226 ms, -50.1%`). End-to-end graphed DFlash2 drafting: short `1.952 → 1.516 ms/rnd (-22.3%)`, 16K `2.069 → 1.617 ms/rnd (-21.8%)`, `-9 MiB` (`P=1`) / `-18 MiB` (`P=2`) net VRAM saved.
5. **OPT-4 (`prefill.cpp`, `STRATA_PF_LAST_KV_ONLY=1`)**: Exact last-layer (`blk.39` QSA) prefill early exit after KV + indexer append when `needs_final_R == false` (no MTP/dump) — 16K prod-env prefill `7,955.5 → 7,636.8 ms (+4.18%, 2,059.3 → 2,145.3 tok/s)`, TTFT `10,219.5 → 9,904.4 ms (-315 ms)`, 30K HTTP prefill `1,966.4 → 2,043.4 tok/s (+3.92%)`.
6. **OPT-5 (`gfx906_qsa_select.cuh`, `prefill/kernels.cu`, `elf-audit-gfx906.py`, `STRATA_QSA_SCORES_GFX906=1`)**: 0-spill Wave64 DPP QSA block scorer (4 kernels, `32K nq=1/4/8: -42.9% / -29.1% / -22.1%`) + 0-spill `gdn_chunk_scan_gfx906_kernel` (`40 B → 0 B` spill, `V=123`) + expanded 17-group (248 kernels) `0 B` spill ELF quality gate.

*(Evaluated & reverted: `STRATA_EXPERT_STAGGER` showed `<0.5%` noise-level change at `-12 MiB` VRAM.)*

## 2. Paired End-to-End A/B Results (`strata.last_good` vs Stage Q4-9)

| Suite | `last_good` (Q4-8 `v2`) | **Stage Q4-9** | `tok/s` Delta | `ms/round` Delta | Acceptance / Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`short24`** (`temp=1.0, top_p=0.95`, 24 reqs, 6,144 tok) | `152.90 tok/s` (`15.37 ms/r`) | **`170.89 tok/s` (`14.37 ms/r`)** | **`+11.77%`** | **`-6.49%`** | `55.86% → 57.43%` |
| **`long8`** (18K reuse, `temp=1.0, top_p=0.95`, 8 reqs, 2,048 tok) | `161.32 tok/s` (`17.88 ms/r`) | **`172.93 tok/s` (`16.61 ms/r`)** | **`+7.20%`** | **`-7.10%`** | `62.70% → 62.04%` |
| **Daily `temp=1.0` Combined (32 reqs, 8,192 tok/arm)** | `154.92 tok/s` | **`171.40 tok/s`** | **`+10.64%`** | — | Zero regression |
| **`suite7` All 7 Scenarios** (3,306 tok) | `202.85 tok/s` (`18.65 ms/r`) | **`217.13 tok/s` (`17.24 ms/r`)** | **`+7.04%`** | **`-7.53%`** | **7/7 strictly faster** (`-6.4%` to `-11.3%` `ms/r`) |
| **`suite7` Greedy 4 Scenarios** (`code+json+math+30K`) | `242.88 tok/s` | **`259.11 tok/s`** | **`+6.68%`** | — | JSON `298.4`, Math `292.2`, Py `273.9`, 30K `203.0` |
| **`suite7` 30K Prefill** (`agent_22k_t1_temp06`) | `1,966.4 tok/s` | **`2,043.4 tok/s`** | **`+3.92%`** | — | `keys=True/True/True` |
| **`P=2` Concurrent Batch** (`temp=1.0`, 4 reqs / 2 pairs, 1,536 tok) | `194.08 agg tok/s` (`24.49 ms/win`) | **`206.93 agg tok/s` (`22.55 ms/win`)** | **`+6.62%`** | **`-7.92%`** | Emit `2.37 → 1.82 ms`, 0 errors |

## 3. Quality Gates Verified

- **ELF 0-Spill Gate (`elf-audit-gfx906.py`)**: **17/17 kernel groups (248 kernels) PASS, `0 B` spill**.
- **Parity Suites**: `mmvq_multi_parity` ok, `native_grouped_parity` 0 failures, `fused_gr_bench` (`STRATA_HC_Q8_SOA64=1`) 0 differing, `dflash2_q4_parity` (`STRATA_DF2_Q4_SOA64=1`) 40/40 PASS, `df2_attention` FP16 `ck=128` 0/16384 diffs (`0.00e+00`), `qsa_scores` Wave64 DPP max abs err `5.7e-6`, `route_and_plan_256x8` 160/160 exact.
- **Cross-Geometry Build**: `-DSTRATA_GEOMETRY=flash_next` compiles cleanly (0 errors).

## 4. Files in Archive

- `stage_q4_9_paired_summary.json` — structured per-request & aggregate metrics parsed from all paired A/B runs
- `suite7_base.json`, `suite7_new.json` — raw `bench_mtp1207_vs_df2.py` outputs
- `p2_base.json`, `p2_new.json` — raw `bench_p2_ab.py` concurrent `P=2` outputs
- `bench_16x_t1.py`, `bench_long8_t1.py`, `bench_mtp1207_vs_df2.py`, `bench_p2_ab.py` — reproducible benchmark scripts
