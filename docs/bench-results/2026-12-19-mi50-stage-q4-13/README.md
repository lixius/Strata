# MI50 (`gfx906`) Stage Q4-13 Paired Benchmark Archive (`2026-12-19`)

- **Baseline (`last_good`)**: Stage Q4-12 + BF16 Engram (`e557aa4f3`)
- **Candidate (`stage_q4_13`)**: Stage Q4-13 (`exp/q4-13` merged to `mi50`, tag `mi50-stage-q4-13`)
- **Hardware / Model**: AMD Instinct MI50 32 GiB HBM2 (`gfx906`, `1850/1175 MHz`, `876.7 GB/s` D2D) + Xeon E5-2673 v4 + ROCm 7.14 (`strata714`) + `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF UD-Q5_K_XL` + `PLE_MODE=bf16` (40.96 GB RAM-locked) + `QuantMind Uncensored-Agent DFlash2` (`conf=0.30`, `BV=1`, `DT=0.75`) + `512K FP16` streaming KV
- **Isolation**: All paired HTTP benchmarks ran on isolated `127.0.0.1:8089` with `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0 CONV_CACHE_MIB=8192` (production `:8082` and its 200 GiB shared SSD LRU pool untouched).

---

## 1. Verified Winners Promoted to Default ON

1. **Contiguous Dense + HC VRAM Slab (`STRATA_NATIVE_DENSE_ARENA=1`) + `KV_RESIDENT=49152` (48K) Upgrade**:
   - Packs **492 dense + HC Q8_0 matrices into 1 contiguous 256B-aligned VRAM slab** (`1770.7 MiB` slab / `1772.0 MiB` actual free drop), recovering **`+572 MiB` VRAM** (`P=2 q5-prod` free VRAM `1,391 → 1,963 MiB`, `P=1` `4,443 → 5,015 MiB`).
   - Preserves all 162 HC Q8_0 SoA64 & 250 dense Q8_0 in-place repacks (`STRATA_BIT_EXACT=1` 100% bit-identical).
   - Unlocks bumping `q5-prod` (`P=2 × 512K FP16`) `--kv-resident` from `32768 → 49152` (**+50% zero-miss resident KV window**) while keeping **100% (`10,240/10,240`) experts resident in VRAM** and `1,011 MiB` free (`993 MiB` post-graph). Dual-46.3K concurrent (`pair4_42k_t10`) drops from `118.7 MiB` RAM reads (`87.9–98.4%` hit) to **`0.0 MiB` (`100.00%` VRAM hit, 0 misses)** and speeds up decode **`158.1 → 179.2 tok/s (+13.3%)`**.
2. **0-ULP Wave64 Fused QSA Decode Pre/Post & Gated Merge+Q8_1 (`gfx906_qsa_dec_fused.cuh`, `gfx906_qsa_attn_f16.cuh`, `STRATA_QSA_DEC_FUSED=1`)**:
   - Fuses Q extract + RMSNorm + RoPE + `q_idx` (`qsa_dec_q_post`), K RMSNorm + RoPE + KV append + indexer snap/append (`qsa_dec_kv_post`), and `attn_merge_v2` + SiLU output gate + Q8_1 quantize (`gfx906_attn_merge_v2_gated_q8_kernel<8>`), eliminating 60 launches/round + `attn_` global round-trip.
   - ELF: 11 new kernels `VGPR=20–48, SGPR=33–86, 0 B spill`. Parity: `qsa_dec_fused_parity` **38/38 0-ULP PASS** (`DOT2=1`, `DOT2=0`, `STRATA_BIT_EXACT=1`), end-to-end `STRATA_BIT_EXACT=1` greedy 100% bit-identical.
   - Isolated A/B (`FUSED=0 → 1`): `short24` `198.36 → 202.34 tok/s (+2.01%, 12.70 → 12.51 ms/rnd)`, `long8` `13.83 → 13.54 ms/rnd (-2.09%)`, `suite7` `262.57 → 279.41 tok/s (+6.41%)`.
3. **Lossless Prefill Optimizations (`gfx906_prefill_hc.cuh`, `STRATA_PF_SKIP_DEAD_MIXED=1`, `STRATA_PF_DF2_TAP_BF16=1`, `STRATA_PLE_ASYNC_PREUPLOAD=1`, `STRATA_PF_FUSE_HC_SILU=1`)**:
   - Skips dead half-0 FP32 `m.mixed`, taps DFlash2 landmarks directly from 16-bit `m.mixed_bf` (`df2_tap_rows_{bf16,f16}_kernel`, `VGPR=13, 0 B spill`), overlaps Layer-0 PLE H2D pre-upload, and fuses HC write/norm+inject + norm+down+SiLU directly on Q8_0 SoA64 (`VGPR=41–64, 0 B spill`, skipping dead `xn16` and 80 `hc_bf16_view` launches/chunk).
   - Parity: `hip_gr_upmix_parity --max-t 8192 --bench` **0 failures** (`hc_write+down` `1.15× @ 4K`, `1.22× @ 8K`).
   - End-to-end prefill A/B (`all-OFF → all-ON`): 41.4K **`2,102.2 → 2,133.8 tok/s (+1.50%, hc down+silu 1,273 → 971 ms, -23.7%)`**; 200.3K **`1,980.6 → 2,002.2 tok/s (+1.09%, -1.09 s, hc down+silu 6,088 → 4,606 ms, -24.3%)`**.
4. **Solo DFlash2 Defer (`STRATA_SOLO_DF2_DEFER=1`), Linux HIP Elastic KV Fix (`STRATA_HIP_ELASTIC_KV_FIX=1`), and Serve Fixes (`#9812/#9850/#9995/#9638`)**:
   - `SOLO_DF2_DEFER=1`: 3/3 suffix greedy exact match (`407.21 → 409.71 tok/s, +0.61%`), `suite7` `15.12 → 14.97 ms/rnd (-0.97%)`.
   - `HIP_ELASTIC_KV_FIX=1`: verified `--kv-grow` 4,096 → 10,381 tokens with 0 ROCm/HIP faults (`2,044.4 tok/s`).
   - Serve maintenance tests: **38/38** container `unittest` PASS.

---

## 2. Kept Opt-In (Default OFF) Based on MI50 Hardware Data

1. **Early Speculative Async KV Prefetch (`STRATA_KV_EARLY_PF=0` default on `gfx906`)**:
   - 100% correct (`kv_stream_parity` 0 failures across all 4 formats, `STRATA_BIT_EXACT=1` 8K & 79K 100% bit-identical, 15/15 kernels `0 B` spill).
   - **Negative on MI50 `gfx906` PCIe Gen3 x16**: regresses `<=32K` `short24` `12.41 → 13.81 ms/rnd (+11.28%, -9.11% tok/s)` despite 0 prefetches due to ROCm multi-stream HIP Graph fork/join sync overhead (`+1.40 ms/rnd`), and regresses every tested config across 79K (`14.44 → 15.91–16.69 ms/rnd`), 169K (`15.32 → 16.71–18.19 ms/rnd`), and 245K (`14.85 → 17.14–17.83 ms/rnd`) due to 2.2–2.6× speculative PCIe traffic amplification.
2. **Sub-Chunk Prefill Yield (`STRATA_PREFILL_YIELD_TOKENS=0` default)**:
   - `prefill_yield_test` PASS. On `P=2`, `yield=512/1024` slashes active reader max ITL stall `14.5s → 1.3–2.6s (-84%..-91%)` but slows 18K/32K writer prefill `2.5×–5.2×` (`14.6s → 46.8s/75.5s`).
3. **Online Empirical Dinkelbach Window Optimizer (`STRATA_DF2_DINKELBACH=0` default)**:
   - `df2_dinkelbach_test` PASS (`<1e-14` exact BV=1 enumeration). Paired A/B: `short24` `194.49 → 194.34 tok/s (-0.08%)`, `long8` `196.13 → 198.32 (+1.11%)`, `suite7` `270.89 → 273.65 (+1.02%)`.

---

## 3. Final Paired A/B vs `strata.last_good` (`e557aa4f3`)

| Suite | `last_good` (`e557aa4f3`, 32K KV) | **Stage Q4-13** | `tok/s` / Prefill Delta | `ms/rnd` Delta | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`short24`** (`P=1`, 24 reqs, `temp=1.0`) | `200.46 tok/s` (`12.77 ms/r`) | **`205.56 tok/s` (`12.53 ms/r`)** | **`+2.54%`** | **`-1.90%`** | `vram_free 4443 → 5015 MiB` |
| **`long8`** (`P=1`, 8×18K, `temp=1.0`) | `196.11 tok/s` (`13.76 ms/r`) | **`213.82 tok/s` (`13.72 ms/r`)** | **`+9.03%`** | **`-0.27%`** | `acc 58.56% → 62.50%` |
| **`suite7`** (`P=1`, 7 reqs, 3,306 tok) | `264.59 tok/s` (`14.82 ms/r`)<br>30K pp `2,068.4` | **`267.04 tok/s` (`14.45 ms/r`)**<br>30K pp **`2,099.3`** | **`+0.93%`** dec<br>**`+1.49%`** pp | **`-2.54%`** | `think_math 361.8`, `zh_prose 261.1` |
| **`P=1` Long (`18K/79K/169K`)** @ `32K` | `178.25 tok/s` (`13.48 ms/r`)<br>79K/169K pp `2,065.8 / 1,992.1` | **`186.42 tok/s` (`13.33 ms/r`)**<br>pp **`2,094.7 / 2,017.3`** | **`+4.58%`** dec<br>**`+1.40% / +1.26%`** pp | **`-1.11%`** | Pure kernel gain @ 32K |
| **`P=1` Long (`18K/79K/169K`)** @ **`48K`** | `178.25 tok/s`<br>169K T2 `174.60 tok/s` | **`190.34 tok/s`**<br>169K T2 **`203.10 tok/s`** | **`+6.78%`** agg<br>**`+16.32%`** 169K T2 | — | 79K hit `99.05%`, 169K pp `2,018.2 (-1.10s)` |
| **`P=2` Concurrent** (`base@32K` vs **`cand@48K`**) | `pair3_greedy 212.69`<br>`pair4_42k` dec `158.1` (`118.7 MiB` RAM) | **`pair3_greedy 218.70`**<br>**`pair4_42k` dec `179.2` (`0.0 MiB` RAM!)** | **`+2.83%`** greedy<br>**`+13.3%`** 46K dec | — | `100.00%` VRAM hit (`0` misses) on dual-46.3K! `1011 MiB` free |

---

## 4. Quality Gates Verified

- **ELF 0-Spill Gate (`elf-audit-gfx906.py`)**: **33/33 protected kernel groups (332 kernels) PASS, `0 B` spill**.
- **GPU & CPU Tests**: `mmvq_multi_parity` (0 fail), `native_grouped_parity` (0 fail), `qsa_dec_fused_parity` (38/38 0-ULP PASS under `DOT2=1/0` & `BIT_EXACT=1`), `qsa_merge_daily_parity` (PASS), `verify_batch_parity` (PASS), `hip_gr_upmix_parity --max-t 8192` (0 fail), `kv_stream_parity` (0 fail, all 4 formats), `prefill_yield_test` (PASS), `df2_dinkelbach_test` (PASS), `native_dense_hc_default_test` (PASS), `flash_next` `native_dense_price_test` & `native_dense_ple_key_test` (PASS under `ON`, `ARENA=0`, `SLAB=0`), Python serve tests (38/38 PASS).
- **Cross-Geometry Build**: Full `-DSTRATA_GEOMETRY=flash_next` build (`180/180` targets) passed cleanly on MI50.
