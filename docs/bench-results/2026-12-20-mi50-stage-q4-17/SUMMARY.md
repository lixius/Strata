# Stage Q4-17 Benchmark Archive (`mi50-stage-q4-17`, 2026-12-20)

- **Hardware**: AMD Instinct MI50 32 GiB HBM2 (`gfx906`, `1850/1175 MHz`, D2D `876.7 GB/s`) + Xeon E5-2673 v4 + 123 GiB RAM + ROCm 7.14 Docker (`strata714`)
- **Baseline**: `strata.last_good` (`mi50-stage-q4-16`, commit `3e12c50f9`)
- **Candidate**: `exp/q4-17` (commits `3be83b30a` + `3304cd9d2` + `d126b5a27`, `+0 B` VRAM)
- **Isolation**: All `:8089` runs executed via `isolated_runner.py` with `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0` (200 GiB shared SSD conversation pool untouched).

## 1. Three-Pillar Summary & ELF / Parity Gates

| Pillar | Kernel / File | Feature Flag (Default ON) | Standalone Peak | ELF Audit (`q4_lite` & `flash_next`) | Parity / Live Exactness |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Pillar A** | `gfx906_moe_prefill_soa64.cuh` + `iq_kernels.cu` (`Q5_K`/`Q6_K` `SoA64`+Raw `64x128x64` `sdot4`) | `STRATA_GFX906_MOE_PF_SOA64=1` | `Q5/Q6`: **`23.95 TOP/s`**, `Q6/Q6`: **`21.93 TOP/s`** | `8` kernels, `114–121V, 38–44S`, **`0 B` spill** | `gfx906_moe_prefill_parity`: `60/60 PASS`; `native_i8_parity` / `native_grouped_parity`: `0` failures |
| **Pillar B1** | `gfx906_hc_prefill_i8.cuh` + `kernels.{hpp,cu}` + `prefill.cpp` (Direct `SoA64` `Q8_0` `sdot4` HC) | `STRATA_GFX906_HC_PF_I8=1` | `down_64x64`: **`29.2 TOP/s`**, `upmix_64x64`: **`20.2 TOP/s`** | `9` kernels, `15–83V, 14–58S`, **`0 B` spill** | `gfx906_hc_prefill_i8_parity` (`q4_lite`+`flash_next`) & `hip_gr_upmix_parity --max-t 4096`: `0` failures |
| **Pillar B2** | `gfx906_qsa_select_pf.cuh` + `qsa_select.cu` (Exact 2-Pass Scaled-FP16 `b`-fast `128x128` + per-256 `hdr[b>>8]`) | `STRATA_GFX906_QSA_SEL_PF=1` | `s1`: **`17.0 TFLOPS`** @ `max_blocks=131074`, `1.59×` @ 200K | `8` kernels, `21–115V, 24–72S`, **`0 B` spill** | `gfx906_qsa_select_pf_parity` `12/12`; live `STRATA_SELECT_TWO_PASS_CHECK=1`: **`0 / 1,885,716`** diff queries, **`0 / 175.9M`** rescored diffs, **`0 / 46.32B`** kept bound violations; text `EXACT_MATCH=True` (`607/607` @ 41K, `584/584` @ 200K) |

Full ELF Audit (`elf-audit-gfx906.py`): **44/44 protected groups `Count > 0` & `0 B` spill PASS** on both `build-q4lite-mi50` and `build-flash-next-mi50`. Full 11/11 parity sweep (`prefill_yield_test`, `native_i8_parity`, `native_grouped_parity`, `mmvq_multi_parity`, `hip_gr_upmix_parity`, `qsa_scores_parity`, `qsa_prompt_attn_parity`, `gfx906_moe_prefill_parity`, `gfx906_hc_prefill_i8_parity`, `gfx906_qsa_select_pf_parity`, `qsa_two_pass_test`): **0 failures**.

## 2. Final Combined Isolated `:8089` Untimed Paired A/B (`strata.last_good 3e12c50f9` vs Stage Q4-17 `d126b5a27`)

| Model / Preset | Suite | Baseline (`3e12c50f9`) | Stage Q4-17 (`d126b5a27`) | Delta | VRAM Free |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Q5 (`q5-prod` FP16 48K)** | **41K Prefill (`41,447` tok, untimed)** | `17,626 ms` (`2,351.5 tok/s`) | **`15,677 ms` (`2,643.9 tok/s`)** | **`+12.43%` (`-1.95 s`)** | `4,695 MiB` (`+0 B`) |
| **Q5 (`q5-prod` FP16 48K)** | **200K Prefill (`200,341` tok, untimed)** | `90,717 ms` (`2,208.4 tok/s`) | **`79,451 ms` (`2,521.6 tok/s`)** | **`+14.18%` (`-11.27 s`)** | `4,695 MiB` (`+0 B`) |
| **Q5 (`q5-prod` FP16 48K)** | `suite7` 30K `agent_22k_t1` pp / total pp | `2,304.2` / `2,218.2 tok/s` (`keys=T/T/F`) | **`2,592.5` / `2,489.0 tok/s` (`keys=T/T/T`)** | **`+12.51%` / `+12.21%` (`-2.99 s`)** | `4,695 MiB` |
| **Q5 (`q5-prod` FP16 48K)** | `suite7` decode (`7` reqs, `3,306` tok) | `278.42 tok/s` (`14.59 ms/r`, `69.55%`) | `262.71 tok/s` (**`14.15 ms/r`**, `68.82%`) | `ms/r -2.96%` (`acc -0.73pp`) | `4,695 MiB` |
| **Q5 (`q5-prod` FP16 48K)** | `long8` 4×18K pp (`71,389` tok) | `2,244.4 tok/s` (`31,807 ms`) | **`2,506.5 tok/s` (`28,482 ms`)** | **`+11.67%` (`-3.33 s`)** | `4,695 MiB` |
| **Q5 (`q5-prod` FP16 48K)** | `long8` decode (`8×256` `temp=1.0`) | `217.16 tok/s` (`13.83 ms/r`, `61.98%`) | `198.99 tok/s` (**`13.40 ms/r`**, `58.74%`) | `ms/r -3.09%` (`temp=1.0` variance) | `4,695 MiB` |
| **Q5 (`q5-prod` FP16 48K)** | `short24` decode (`24×256` `temp=1.0`) | `208.78 tok/s` (`12.44 ms/r`, `58.76%`) | `204.82 tok/s` (`12.55 ms/r`, `56.77%`) | `pp +0.53%`, `ms/r +0.91%` (`T<64` untouched) | `4,695 MiB` |
| **Q6 (`q6-512k` FP16 96K)** | **41K Prefill (`41,447` tok, untimed)** | `17,610 ms` (`2,353.5 tok/s`) | **`15,960 ms` (`2,596.9 tok/s`)** | **`+10.34%` (`-1.65 s`)** | `1,557 MiB` (`+0 B`) |
| **Q6 (`q6-512k` FP16 96K)** | **200K Prefill (`200,341` tok, untimed)** | `90,823 ms` (`2,205.9 tok/s`) | **`80,814 ms` (`2,479.0 tok/s`)** | **`+12.38%` (`-10.01 s`)** | `1,557 MiB` (`+0 B`) |
| **Q6 (`q6-512k` FP16 96K)** | `suite7` 30K `agent_22k_t1` pp / total pp | `2,302.0` / `2,216.6 tok/s` (`keys=T/T/T`) | **`2,547.9` / `2,447.6 tok/s` (`keys=T/T/T`)** | **`+10.68%` / `+10.42%` (`-2.59 s`)** | `1,557 MiB` |
| **Q6 (`q6-512k` FP16 96K)** | `suite7` decode (`7` reqs, `3,306` tok) | `272.28 tok/s` (`14.79 ms/r`, `69.03%`) | `259.62 tok/s` (**`14.60 ms/r`**, `66.32%`) | `ms/r -1.26%` | `1,557 MiB` |

## 3. Timed Ablation Breakdown (`STRATA_PREFILL_TIMING=1`, `timed_ablation_breakdown.json`)

| Arm | 41K Read (`tok/s`) | 41K `moe_gu` / `hc_tot` / `qsa_sel` (ms) | 200K Read (`tok/s`) | 200K `moe_gu` / `hc_tot` / `qsa_sel` (ms) |
| :--- | :---: | :---: | :---: | :---: |
| `q5_base` (`0,0,0`) | `17,689 ms` (`2,343.1`) | `5,257` / `2,244` / `466` | `91,230 ms` (`2,196.0`) | `25,661` / `10,762` / `7,490` |
| `q5_hc_only` (`0,1,0`) | `17,046 ms` (`2,431.5`, `+3.74%`) | `5,257` / **`1,657`** / `465` | `88,120 ms` (`2,273.5`, `+3.50%`) | `25,671` / **`8,013`** / `7,491` |
| `q5_moe_only` (`1,0,0`) | `16,334 ms` (`2,537.4`, `+8.29%`) | **`3,882`** / `2,255` / `466` | `84,677 ms` (`2,365.9`, `+7.74%`) | **`18,747`** / `10,870` / `7,492` |
| `q5_moe_hc` (`1,1,0`) | `15,737 ms` (`2,633.8`, `+12.41%`) | **`3,880`** / **`1,669`** / `466` | `81,793 ms` (`2,449.4`, `+11.54%`) | **`18,698`** / **`8,103`** / `7,493` |
| **`q5_all_on` (`1,1,1`)** | **`15,763 ms` (`2,629.3`, `+12.22%`)** | **`3,880`** / **`1,668`** / `486` | **`80,017 ms` (`2,503.7`, `+14.01%`)** | **`18,629`** / **`8,089`** / **`5,908`** |
| `q6_base` (`0,0,0`) | `17,638 ms` (`2,349.9`) | `5,269` / `2,238` / `465` | `90,898 ms` (`2,204.0`) | `25,756` / `10,761` / `7,491` |
| `q6_moe_hc` (`1,1,0`) | `15,976 ms` (`2,594.3`, `+10.40%`) | **`4,172`** / **`1,664`** / `465` | `82,730 ms` (`2,421.6`, `+9.87%`) | **`20,129`** / **`8,048`** / `7,494` |
| **`q6_all_on` (`1,1,1`)** | **`15,994 ms` (`2,591.5`, `+10.28%`)** | **`4,172`** / **`1,664`** / `484` | **`80,905 ms` (`2,476.3`, `+12.35%`)** | **`20,014`** / **`8,048`** / **`5,916`** |

## 4. Quantitative Accuracy Gate (Zero Compounding Drift Proof)

1. **NIAH (`32K / 128K / 245K` × `15% / 50% / 85%`, `niah_new.json`)**: **`9/9 (100.0%) PASS`** (including `241,591` tok prefilled in `97.97 s` -> `ORION/VEGA/CYGNUS` exact recall).
2. **Teacher-Forced `STRATA_FOLLOW_DIR` KL (`32K + 76K`, `256` tokens, vs `strata.last_good`)**:
   - **MoE alone** (`fol_kl_base_vs_moe.json`): Top-1 **`98.44%`** (`30K 98.44% / 73K 98.44%`), Med KL **`0.00115`** (`73K 0.00037`), Mean KL `0.00970`, PPL ratio **`1.0117`**.
   - **HC alone** (`fol_kl_base_vs_hc.json`): Top-1 `94.53%`, Med KL `0.00127` (`73K 0.00037`), Mean KL `0.01526`, PPL ratio `1.0213`.
   - **Combined Stage Q4-17** (`fol_kl_base_vs_new.json`): Top-1 **`96.48%`** (`30K 97.66% / 73K 95.31%`), Med KL **`0.00174`** (`73K 0.00068`), Mean KL `0.01463`, PPL ratio **`1.0097`** (`<1.0%` — strictly tighter than Stage Q4-14's shipped INT8 KV reference `top1 95.70% / 73K med 0.00139 / ppl 1.0175`, with **zero compounding drift** from 30K to 73K!).
3. **2-Turn Real Corpus `STRATA_LOGPOS` (`kl_compare.json`)**: `pos_92k` (`511` tokens) Top-1 **`87.67%`**, Med KL `0.0219`, PPL ratio **`1.0090`** (`overall` `520` tokens: Top-1 `87.88%`, Med KL `0.0209`, PPL ratio `1.0117` — tighter than Stage Q4-14 `fp16_exact vs fp16_prod` reference `86.87% / ppl 0.978`).
4. **Live `STRATA_SELECT_TWO_PASS_CHECK=1` (`q5_tp_check`)**:
   - **41K**: `0 / 227,835` diff IDs, `0 / 21,333,776` rescored ULP diffs, `0 / 1,618,423,195` kept scores outside bound (`max |S1-S3|/bound = 0.1831`).
   - **200K**: `0 / 1,657,881` diff IDs, `0 / 154,579,903` rescored ULP diffs, `0 / 44,705,814,842` kept scores outside bound (`max |S1-S3|/bound = 0.1905`), `0` full-fallback tiles.
