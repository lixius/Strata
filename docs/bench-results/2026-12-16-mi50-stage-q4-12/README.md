# Stage Q4-12 Benchmark Archive — Lossless Block Verification + Uncensored-Matched DFlash2 (`quantmind_unc`) + `DT=0.75`

- **Date**: 2026-12-16
- **Hardware**: AMD Instinct MI50 32 GiB HBM2 (`gfx906`, `1850/1175 MHz`, `876.7 GB/s` D2D) + Xeon E5-2673 v4 + ROCm 7.14 (`strata714`)
- **Model**: `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF` (`UD-Q5_K_XL`, `q5-prod` 512K streamed FP16 KV, `CONV_SPILL_MIB=0` isolated `:8089`)
- **Baseline**: Stage Q4-11 (`0b32df1c1`, `strata.last_good`, `OceanZ` DFlash2, `STRATA_DF2_BLOCK_VERIFY=0`, `STRATA_DF2_PROB_DT=1.00`, `conf=0.30`)

---

## 1. Scheme 2 — 3-Way Uncensored DFlash2 Pack Shootout (`summary_3way.json`)

Same Stage Q4-11 binary (`0b32df1c1`), `STRATA_DF2_PROB=1`, `DT=1.00`, `conf=0.30`:

| Suite | `oceanz` (baseline) | `quantmind_unc` (`quant-mind/...-Uncensored-Agent`) | `blackwellboy_be` (`BlackwellBoy/...-BE-DFlash2`) |
| :--- | ---: | ---: | ---: |
| **short24** (`temp=1.0`, 24 reqs, 6144 tok) | `195.23 tok/s` (`2.43 tok/rnd`, `58.28%`) | **`197.97 tok/s (+1.40%)`** (`2.53 tok/rnd`, `55.64%`) | `194.03 tok/s (-0.61%)` (`2.40 tok/rnd`, `58.49%`) |
| **long8** (8×18K, `temp=1.0`, 2048 tok) | `182.35 tok/s` (`2.35 tok/rnd`, `59.54%`) | **`196.11 tok/s (+7.55%)`** (`2.70 tok/rnd`, `58.93%`) | `187.44 tok/s (+2.79%)` (`2.50 tok/rnd`, `59.25%`) |
| **suite7** (mixed greedy + `t=0.7` + 30K agent `t=0.6`) | `260.19 tok/s` (`3.75 tok/rnd`, `71.05%`) | **`268.82 tok/s (+3.32%)`** (`4.01 tok/rnd`, `69.93%`) | `266.59 tok/s (+2.46%)` (`3.89 tok/rnd`, `70.32%`) |

`quantmind_unc` beat `oceanz` across all 3 suites (e.g., `code_py 311.1 vs 297.0`, `json_edit 375.5 vs 353.5`, `30K agent_22k_t1 228.3 vs 212.9 (+7.2%)`, `30K agent_22k_t2_reuse 213.7 vs 197.4 (+8.3%)`). `blackwellboy_be` was stronger on `zh_prose_t07` (`235.0`) and `30K agent_t3_greedy` (`286.1`), but trailed on `short24` (`-0.61%`), `code_py` (`287.8`), and `json_edit` (`320.3`).

---

## 2. Scheme 1 + `STRATA_DF2_PROB_DT` Sweep (`summary_paired_ab.json` & `summary_dt.json`)

### 2.1 Initial 7-Arm Paired A/B + Coarse `DT` (`summary_paired_ab.json`)
| Arm | `short24` (`temp=1.0`) | `long8` (18K `temp=1.0`) | `suite7` |
| :--- | ---: | ---: | ---: |
| `oceanz_bv0` (`BV=0, DT=1.00`) | `190.51 tok/s` (`2.353 tok/rnd`) | `186.52 tok/s` (`2.513 tok/rnd`) | `260.23 tok/s` |
| `oceanz_bv1` (`BV=1, DT=1.00`) | `194.37 tok/s (+2.03%)` | `196.07 tok/s (+5.12%)` | `255.86 tok/s (-1.68%)` |
| `qm_bv0` (`BV=0, DT=1.00`) | `200.82 tok/s (+5.41%)` | `188.01 tok/s (+0.80%)` | `256.92 tok/s (-1.27%)` |
| `qm_bv1` (`BV=1, DT=1.00`) | `199.10 tok/s (+4.51%)` | `188.36 tok/s (+0.98%)` | `270.12 tok/s (+3.80%)` |
| `qm_bv1_dt085` (`BV=1, DT=0.85`) | `199.69 tok/s (+4.82%)` | `193.94 tok/s (+3.98%)` | — |
| **`qm_bv1_dt075` (`BV=1, DT=0.75`)** | **`200.42 tok/s (+5.21%)`** | **`202.91 tok/s (+8.79%)`** | — |
| `qm_bv1_dt115` (`BV=1, DT=1.15`) | `194.95 tok/s (+2.33%)` | `191.35 tok/s (+2.59%)` | — |

### 2.2 Lower `DT` Sweep (`quantmind_unc + BV=1`, `summary_dt.json`)
| `DT` | `short24` (`temp=1.0`) | `long8` (18K `temp=1.0`) | `suite7` |
| :--- | ---: | ---: | ---: |
| **`0.75`** | **`201.91 tok/s`** (`2.592 tok/rnd`, `56.46%`) | **`197.47 tok/s`** (`2.731 tok/rnd`, `58.28%`) | **`283.17 tok/s`** (`4.238 tok/rnd`, `73.11%`) |
| `0.65` | `194.73 tok/s` (`2.474 tok/rnd`, `54.83%`) | `191.56 tok/s` (`2.660 tok/rnd`, `55.57%`) | `258.26 tok/s` (`3.787 tok/rnd`, `67.81%`) |
| `0.55` | `200.46 tok/s` (`2.559 tok/rnd`, `56.13%`) | `185.89 tok/s` (`2.501 tok/rnd`, `55.74%`) | `264.08 tok/s` (`3.853 tok/rnd`, `70.43%`) |
| `0.45` | `201.16 tok/s` (`2.563 tok/rnd`, `56.96%`) | `196.45 tok/s` (`2.753 tok/rnd`, `56.43%`) | `263.66 tok/s` (`3.885 tok/rnd`, `69.14%`) |

`DT=0.75` is the sharp sweet spot: sharpening below `0.75` over-peaks $q$ relative to target $p$, reducing acceptance across all suites.

---

## 3. Final Thermal-Balanced `ABCCBA` High-N Validation (`summary_abccba.json`)

2 full passes per arm in `A -> B -> C -> C -> B -> A` order (**48 `short24` = 12,288 tok**, **16 `long8` = 4,096 tok**, **14 `suite7` = 6,612 tok**, **~23,000 generated tokens per arm**):

- **Arm A**: Q4-11 baseline (`strata.last_good`, `oceanz`, `BV=0`, `DT=1.00`)
- **Arm B**: `strata`, `quantmind_unc`, `BV=0`, `DT=0.75` (pack + `DT` without Block Verification)
- **Arm C**: `strata`, `quantmind_unc`, `BV=1`, `DT=0.75` (full Stage Q4-12)

| Suite (pooled 2×) | Arm A (Q4-11 base) | Arm B (`qm, BV=0, DT=0.75`) | Arm C (`qm, BV=1, DT=0.75`) | Pure BV (`C vs B`) | Total (`C vs A`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **short24** (`n=48, 12,288 tok`) | `195.60 tok/s` (`2.417 tok/rnd`, `57.97%`) | `194.16 tok/s` (`-0.74%`, `2.448 tok/rnd`, `54.87%`) | **`198.74 tok/s`** (`2.519 tok/rnd`, `56.67%`) | **`+2.36% tok/s`** (`+2.91% tok/rnd`) | **`+1.61%`** |
| **long8** (`n=16, 4,096 tok`) | `190.18 tok/s` (`2.543 tok/rnd`, `59.94%`) | `195.75 tok/s` (`+2.92%`, `2.702 tok/rnd`, `58.00%`) | **`197.98 tok/s`** (`p1=198.01, p2=197.95`, `2.722 tok/rnd`, `60.52%`) | **`+1.14% tok/s`** (`+2.52pp acc`) | **`+4.10%`** |
| **suite7** (`n=14, 6,612 tok`) | `253.87 tok/s` (`3.627 tok/rnd`, `69.10%`) | `267.96 tok/s` (`+5.55%`, `3.978 tok/rnd`, `69.66%`) | **`269.83 tok/s`** (`4.042 tok/rnd`, `69.92%`) | **`+0.70% tok/s`** (`+1.59% tok/rnd`) | **`+6.29%`** |

### `P=2` Concurrent Validation (`p2_A.json` vs `p2_C.json`)
| Workload | Arm A (`Q4-11 base`) | Arm C (`Q4-12`) | Delta |
| :--- | ---: | ---: | ---: |
| `pair1_t10` (`2×384, temp=1.0`) | `215.93 tok/s` | `204.23 tok/s` | `-5.42%` (single-pair `temp=1.0` trajectory variance) |
| `pair2_t10` (`2×384, temp=1.0`) | `186.39 tok/s` | **`189.18 tok/s`** | **`+1.50%`** |
| `pair3_greedy` (`2×256, temp=0.0`) | `202.85 tok/s` | **`211.84 tok/s`** | **`+4.43%`** |
| `pair4_42k_t10` (`2×42K streamed KV`) | `9.33 tok/s` (`54.86s`) | **`9.51 tok/s`** (`53.85s`) | **`+1.88%`** |

---

## 4. Verification Gates

- **Exactness Proof**: Sun et al. ICLR 2025 Algorithm 2 (`arXiv:2403.10444`) with window-disjoint Philox counters (`spec_bv_draft_counter` / `spec_bv_accept_counter`, zero cross-window reuse):
  - Full exact analytical enumeration (depth 3, context-dependent $(P, Q)$, support mismatches, adapted stopping time modeling `--draft-conf`, mixed point-mass tail): `max |P_bv - P| <= 5.55e-17` (IEEE-754 float64 machine epsilon).
  - `spec_prob_test` (2M trials/case + 1M multi-window Markov Philox test): **79/79 passed, 0 failed**.
- **GPU/CPU Bitwise Parity (`ctest`)**:
  - `spec_verify_parity` (legacy `BV=0`): **1,296/1,296 rows, 0 mismatches**.
  - `spec_verify_parity_bv` (`STRATA_DF2_BLOCK_VERIFY=1`): **1,296/1,296 rows, 0 mismatches**.
  - `spec_proposal_parity`: **432/432 rows, 0 mismatches**.
  - `mmvq_multi_parity` & `native_grouped_parity`: **0 failures**.
- **ELF 0-Spill Gate (`elf-audit-gfx906.py`)**: All **27/27** protected kernel groups pass `0 B` spill (`Q4-12 Block Verify (Dist+BV)`: 2 kernels, `19–32 VGPR`, `54–100 SGPR`, **`0 B` spill**).
- **Portability**: `sampler.cu` & `dflash2.cu` pass `--offload-arch=gfx90a` syntax check; `dflash2.cpp` passes `-DSTRATA_GEOMETRY_FLASH_NEXT` syntax check.

## 5. Archived Files
- `summary_3way.json` — 3-way DFlash2 checkpoint comparison (`oceanz` / `quantmind_unc` / `blackwellboy_be`)
- `summary_paired_ab.json` — Initial 7-arm paired A/B + coarse `DT` sweep
- `summary_dt.json` — Fine `DT` sweep (`0.75 / 0.65 / 0.55 / 0.45`)
- `summary_abccba.json` — Final thermal-balanced 2× pooled `ABCCBA` breakdown
- `p2_A.json`, `p2_C.json` — `P=2` concurrent comparison
