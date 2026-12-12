# MI50 (`gfx906`) Stage Q4-10 Paired Benchmark Archive (`2026-12-12`)

- **Baseline (`last_good`)**: Stage Q4-9 (`ee6691459`, tag `mi50-stage-shared-spill-pool`)
- **Candidate (`stage_q4_10`)**: Stage Q4-10 (`exp/q4-9` merged to `mi50`, tag `mi50-stage-q4-10`)
- **Hardware / Model**: AMD Instinct MI50 32 GiB HBM2 (`gfx906`, `1850/1175 MHz`, `876.7 GB/s` D2D peak) + `Huihui-Qwen4-35B-A3B-abliterated UD-Q5_K_XL` + `FP16 KV` (`--max-context 524288 --kv-resident 32768`) + `PLE Q8_0` RAM-resident (`--ple-io ram`)
- **Isolation**: All paired server benchmarks ran on isolated `127.0.0.1:8089` with `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0 CONV_CACHE_MIB=8192` (production `:8082` and its SSD cache untouched).

## 1. Stage Q4-10 Breakthroughs Included (All Isolated `.cuh` + Opt-Out Flags + `0 B` Spill)

1. **B1 — In-Place Zero-Loss 64-Row SoA `Q5_K` & `Q6_K` MoE Experts (`gfx906_moe_kquant_soa64.cuh`, `STRATA_MOE_KQUANT_SOA64=1`, `+0 B` VRAM)**:
   - Load-time GPU in-place repack of all 10,240 `Q5_K` (32L GU) & `Q6_K` (8L GU + 40L Down) experts into 64-row SoA tiles (`Q6_K` Down microbench **`833.7 GB/s` = 95.1% HBM2 peak**, GU **`690.3 GB/s`**); 8 hot kernels `54–64 VGPR / 0 B spill`, 2 repack kernels `23–25 VGPR / 0 B spill`.
   - Real-model `VERIFY_PROFILE` `T=8`: `21.81 → 18.19 ms` (**`-3.62 ms`**); 128/128 greedy identical.
2. **B2 — Wide Dense `Q8_0` SoA64 In-CTA `NW=2` Split-K + `n_out=2048` Hierarchical Split-K (`gfx906_q80_soa64_splitk.cuh`, `STRATA_Q8_SOA64_WIDE_NW=1`, `STRATA_Q8_SOA64_OUT_HIER=1`)**:
   - In-CTA 2-wave Split-K (`NW=2`) for wide dense `Q8_0` (`GDN qkv`, `QSA q`) + hierarchical Split-K (`AS1` + hoisted `AS4`) for `n_out=2048` `out-proj`; 16 `NW=2` kernels `24–33 VGPR / 0 B spill`, 8 `Hier-SK` kernels `25–34 VGPR / 0 B spill`.
   - Microbench `T=8`: `2.210 → 1.368 ms (716.8 GB/s, -0.842 ms)`; real-model `VERIFY_PROFILE` `T=8`: `18.19 → 17.40 ms` (**`-0.79 ms`**).
3. **B3 — Wave64 1-Read Multi-Token Split-K `gdn_ab` (`gfx906_gdn_ab.cuh`, `STRATA_GDN_AB_W64=1`)**:
   - Reads each 30L BF16 `alpha/beta` weight row ONCE via non-temporal `AS1` `global_load_dwordx4 slc` across all `T=1..8` tokens with pure FP32 ALU DPP reduction (`22–42 VGPR / 0 B spill`, `max|dg|=9.5e-6, max|db|=2.1e-6`).
   - Real-model 30L `gdn_ab`: `T1 0.267 → 0.159 ms (-0.108 ms)`, `T8 0.380 → 0.296 ms (-0.084 ms)`.
4. **B4 — Streaming KV Identity Pre-Map + O(1) Wave64 Resolve + `<= kv-resident` Restore Prewarm (`gfx906_kv_stream.cuh`, `kv_stream.cu`, `layer.cpp`, `conversation_snapshot.cpp`; `STRATA_KV_IDENTITY_PREMAP=1`, `STRATA_KV_RESOLVE_FAST=1`, `STRATA_KV_RESTORE_PREWARM=1`)**:
   - Eliminates cold PCIe faults for contexts `<= 32,768` (`--kv-resident 32768`) via 1:1 identity pre-map (`ctl[1] = -1` sentinel inherited across `copy_residency`, cleared cleanly on snapshot restore unless `STRATA_KV_RESTORE_PREWARM=1` bulk-DMAs `[0, end)` in `+14 ms` once) + O(1) fast path + 4B-aligned `I32x4a4` (`cap = 2051`) Wave64 DPP full-scan fallback (`21 VGPR / 0 B spill`).
   - 32K streamed `VERIFY_PROFILE`: `kv-resolve` `T1 0.603 → 0.089 ms (-6.8×)`, `T4 0.944 → 0.145 ms (-6.5×)`, `T8 1.798 → 0.210 ms (-8.6×, -1.59 ms)`; `T8` total `20.66 → 18.99 ms (-1.67 ms)`; 80/80 greedy identical on both 32K and `32K > 20K` forced eviction; `long8` RAM reads `155.9 MiB → 0.0 MiB` (`100.00%` VRAM hit).
5. **B5 — `OceanZ/Qwen4-35B-A3B-DFlash2` WiSE-FT 524K Draft Checkpoint (`DF2_MODEL=auto|oceanz|radixark|dari|incoai`, `conf=0.30` calibrated optimal)**:
   - Same `213 MiB q4_0-selq4` footprint, 100% lossless speculative rejection sampling (`STRATA_DF2_PROB=1`); beats `RadixArk`, `incoai`, and `dari-ai/Agent` across `short24`, `long8`, `suite7`, and `P=2`.

## 2. Paired End-to-End A/B Results

### 2.1 Pure Engine Gain (Stage Q4-9 `ee6691459` vs Stage Q4-10, SAME `RadixArk` DFlash2 pack)

| Suite | Stage Q4-9 (`last_good`) | **Stage Q4-10 (Same `RadixArk`)** | `tok/s` Delta | `ms/round` Delta | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`short24`** (`temp=1.0, top_p=0.95`, 24 reqs, 6,144 tok) | `166.07 tok/s` (`14.44 ms/r`) | **`189.05 tok/s` (`12.87 ms/r`)** | **`+13.84%`** | **`-10.87%`** | VRAM hit `99.77% → 100.00%` (`0.0 MiB` RAM) |
| **`long8`** (18K reuse, `temp=1.0`, 8 reqs, 2,048 tok) | `186.83 tok/s` (`16.89 ms/r`) | **`196.07 tok/s` (`14.21 ms/r`)** | **`+4.95%`** | **`-15.87%`** | VRAM hit `97.65% → 100.00%` (`155.9 → 0.0 MiB`) |
| **Daily `temp=1.0` Combined** (32 reqs, 8,192 tok/arm) | `170.81 tok/s` | **`190.76 tok/s`** | **`+11.68%`** | — | Zero accuracy/acceptance regression |
| **`suite7` All 7 Scenarios** (3,306 tok) | `212.48 tok/s` (`16.89 ms/r`) | **`258.08 tok/s` (`15.07 ms/r`)** | **`+21.46%`** | **`-10.78%`** | **7/7 strictly faster** (`code 332.7`, `math 336.8`, `30K T3 329.5`) |
| **`P=2` Concurrent** (`temp=1.0`, 4 reqs / 2 pairs, 1,024 tok) | `175.41 agg tok/s` | **`194.42 agg tok/s`** | **`+10.84%`** | — | `100.00%` VRAM hit, 0 errors |

### 2.2 4-Way DFlash2 Checkpoint Comparison (`strata.b4`, `temp=1.0`, fixed seeds, `conf=0.30`)

| DFlash2 Checkpoint (`213 MiB q4_0-selq4`) | `short24` (`tok/s` / acc / AL) | `long8` 18K (`tok/s` / acc / AL) | **32-Req Combined** | `suite7` (7 scenarios) | `P=2` Concurrent |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `RadixArk` (Dec 4, original) | `187.86` / `55.45%` / `2.38` | `191.87` / `59.82%` / `2.75` | `188.84` (`+0.00%`) | `258.08 tok/s` | `194.42 agg` |
| `incoai` (Dec 8) | `187.11` / `48.28%` / `2.51` | `196.47` / `56.76%` / `2.94` | `189.37` (`+0.28%`) | — | — |
| `dari-ai/Agent` (Dec 10) | `192.46` / `58.69%` / `2.45` | `193.63` / `62.89%` / `2.73` | `192.75` (`+2.07%`) | — | — |
| **`OceanZ` (Dec 10, WiSE-FT 524K)** | **`198.81` / `59.65%` / `2.55`** | **`212.62` / `66.46%` / `3.11`** | **`202.09` (`+7.02%`)** | **`266.08 tok/s`** (JSON `344.0`) | **`206.48 agg`** |

- **`OceanZ` `--draft-conf` calibration (`short24` / `long8`)**: `0.20` → `191.96 / 197.82`; **`0.30` → `198.81 / 212.62` (strict optimum)**; `0.35` → `193.93 / 197.19`.

## 3. Quality Gates Verified

- **ELF 0-Spill Gate (`elf-audit-gfx906.py`)**: **23/23 kernel groups (292 protected kernels) PASS, `0 B` spill**.
- **GPU Parity**: `mmvq_multi_parity` 0 failures (0 bits diff), `native_grouped_parity` 0 failures (bitwise equal to `v1`), `kv_stream_parity` 0 failures (bitwise across `int8`/`fp16`/`q4_0`/`k8v4`, 1,224 batches, `cap=2051`), `kv_stream_resolve_groups` 8/8 bitwise PASS.
- **Cross-Geometry Build**: `-DSTRATA_GEOMETRY=flash_next` compiles cleanly for all modified translation units.

## 4. Files in Archive

- `summary_cumulative.json` — cumulative Stage Q4-9 vs Q4-10 (same `RadixArk`) `short24`, `long8`, and `P=2` metrics
- `summary_4way.json` — 4-way DFlash2 checkpoint (`radixark`, `incoai`, `dari_agent`, `oceanz`) `short24` + `long8` metrics
- `suite7_q4_9_radixark.json`, `suite7_q4_10_radixark.json`, `suite7_q4_10_oceanz.json` — 3-way `suite7` raw JSON outputs
- `bench_16x_t1.py`, `bench_long8_t1.py`, `bench_mtp1207_vs_df2.py` — reproducible benchmark scripts
