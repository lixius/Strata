# MI50 (`gfx906`) Stage Q4-21 Benchmark & Gate Archive (`2026-12-27`)

- **Baseline**: `strata.last_good` (`0f4ec93b2`, Stage Q4-20)
- **Candidate**: `exp/q4-21` -> `mi50` (`mi50-stage-q4-21`)
  - Commit `aaf1623cd`: Pillar 1B `CH=64` 4-blk/CU INT8 QSA Prompt Attention v2 (`gfx906_qsa_prompt_i8_v2.cuh`) + INT8 `PA_FAST=1` default
  - Commit `df726315b`: Pillar 2 opt-in `FWHT-64 * D_64 + Q4_0_SOA64 + v_dot8_i32_i4` (`sdot8` W4A4) Dense & MoE Prefill (`gfx906_fwht_q40_common.cuh`, `gfx906_dense_w4a4_gemm.cuh`, `gfx906_moe_prefill_w4a4.cuh`, `TURBO_PREFILL=0|1|moe|max`)
  - Documented Negative Finding (reverted, never merged): Pillar 1A FP16 `W=4/8` sparse-union QSA prompt attention (`+27–62%` regression on real 41K/200K due to MI50 8 MiB L2 already deduplicating `W=1` `4 blk/CU` cross-CTA KV loads)
- **Hardware / Model**: AMD Instinct MI50 32 GiB (`gfx906`, `1850/1175 MHz`), ROCm 7.14 (`strata714`), `SC117 Qwen4-35B-A3B-abliterated` (`UD-Q6_K_XL` & `UD-Q5_K_XL`) + `BF16` Engram + `QuantMind Uncensored-Agent DFlash2 (selq4)`
- **Isolation**: All HTTP `:8089` tests executed via `isolated_runner.py` with `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0 CONV_CACHE_MIB=8192` (zero touch to production `:8082` or the 200 GiB shared SSD pool).

---

## 1. Dual-Geometry ELF 0-Spill & Parity Gates

- **`build-q4lite-mi50`**: **49/49 protected kernel groups `0 B` spill PASS** ([`gates/elf_audit_q4lite.txt`](gates/elf_audit_q4lite.txt))
  - `Q4-21 QSA Prompt Attn INT8 v2`: 4 kernels, `58–61 VGPR`, `74–83 SGPR`, `0 B` spill
  - `Q4-21 Dense W4A4 Prefill`: 7 kernels, `24–252 VGPR`, `18–59 SGPR`, `0 B` spill
  - `Q4-21 MoE W4A4 Prefill`: 12 kernels, `31–125 VGPR`, `45–63 SGPR`, `0 B` spill
- **`build-flash-next-mi50`**: **All protected kernel groups `0 B` spill PASS** ([`gates/elf_audit_flash_next.txt`](gates/elf_audit_flash_next.txt))
  - `Q4-21 QSA Prompt Attn INT8 v2` (`G=12`): 4 kernels, `62–63 VGPR`, `66–76 SGPR`, `0 B` spill
- **Full GPU Parity (`0` failures)** ([`gates/parity_summary.txt`](gates/parity_summary.txt)):
  - `mmvq_multi_parity`, `native_grouped_parity`, `native_i8_parity`, `qsa_dec_fused_parity`: **0 failures**
  - `qsa_prompt_attn_parity 32768 2048 5`:
    - `q4_lite` `PA0` (lossless): **`15.588 ms`** (vs old `i8_sdot4 19.060 ms`, `+22.3%`; `vs FP64 3.92e-06`, **FAILURES: 0**)
    - `q4_lite` `PA1` (`4 blk/CU`): **`11.221 ms`** (`1.43×` vs old `PA1`, `1.70×` vs old `PA0`, faster than FP16 `f16_v2 12.715 ms`; `vs FP64 0.000771`, tighter than old `i8_sdot4 PA1 0.000808`)
    - `flash_next` (`G=12`) `PA0` (lossless): **`30.707 ms`** (`vs FP64 3.82e-06`, **FAILURES: 0**)
    - `flash_next` (`G=12`) `PA1` (`4 blk/CU`): **`17.949 ms`** (`2.42×` vs scalar FP32 `43.361 ms`, beats FP16 `PA0 21.344 ms` by `-3.40 ms`!)
  - `gfx906_moe_prefill_parity`: **60/60 PASS (0 FAIL)**
  - `gfx906_w4a4_prefill_parity`: **9/9 PASS (TOTAL FAILURES: 0)** — Dense `cos=0.9906–0.9907` (`35.4 TOP/s` end-to-end, `39.5 TOP/s` GEMM, repack `0.052–0.092 ms`); MoE 2-stage `Q5_K`/`Q6_K` `cos=0.971–0.976` (`40.5 TOP/s` GEMM).

---

## 2. Accuracy Gates: Teacher-Forced KL (`32K + 76K`, `--no-draft`) & `9/9` NIAH (`32K / 128K / 245K`)

### 2.1 Teacher-Forced KL vs FP16 `PA0` (`256` tokens, decode 100% lossless)

| Arm | Top-1 Agree | Mean KL | Median KL | Max KL | PPL Ratio | JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Old INT8 `i8_sdot4 PA0` | `93.75%` | `0.010212` | `0.001123` | `0.2482` | `1.0167` | [`kl_fp16_pa0_vs_int8_pa0.json`](kl/kl_fp16_pa0_vs_int8_pa0.json) |
| **Pillar 1B `i8_v2 PA0` (lossless)** | **`93.75%`** | **`0.010085`** | `0.001459` | `0.2298` | **`1.0158`** | [`kl_cmp_pa0.json`](kl/kl_cmp_pa0.json) |
| **Pillar 1B `i8_v2 PA1` (INT8 default)** | **`92.19%`** | **`0.010183`** | **`0.001144`** | **`0.1425`** | **`1.0197`** | [`kl_cmp_pa1.json`](kl/kl_cmp_pa1.json) |
| Pillar 2 `MOE=1` (MoE GU only) | `93.75%` | `0.017460` | `0.002343` | `0.3403` | `1.0169` | [`kl_cmp_scope1_moe_gu.json`](kl/kl_cmp_scope1_moe_gu.json) |
| Pillar 2 `TURBO_PREFILL=moe` (`MOE=2, DEN=0`) | `91.41%` | `0.019966` | `0.002901` | `0.4122` | `1.0253` | [`kl_cmp_scope2_moe_full.json`](kl/kl_cmp_scope2_moe_full.json) |
| Pillar 2 Dense-only (`DEN=1, BLK=32`) | **`94.92%`** | `0.034198` | `0.004956` | `0.5050` | `1.0283` | [`kl_cmp_scope3a_dense_512.json`](kl/kl_cmp_scope3a_dense_512.json) |
| Pillar 2 Dense-only (`DEN=1, BLK=256`) | `91.80%` | `0.047896` | `0.009451` | `0.5676` | `1.0495` | [`kl_cmp_dense_b256.json`](kl/kl_cmp_dense_b256.json) |
| **Pillar 2 `TURBO_PREFILL=1` (`MOE=2, DEN=1, BLK=32`)** | **`92.97%`** | `0.050716` | `0.007125` | `0.7468` | **`1.0307`** | [`kl_cmp_turbo_b32.json`](kl/kl_cmp_turbo_b32.json) |
| **Pillar 2 `TURBO_PREFILL=max` (`MOE=2, DEN=1, BLK=256`)** | `89.84%` | `0.051929` | `0.005966` | `0.6587` | `1.0499` | [`kl_cmp_turbo_b256.json`](kl/kl_cmp_turbo_b256.json) |

### 2.2 Long-Context NIAH (`32K / 128K / 245K` × 3 depths = 9 cases per config; **36/36 PASS**)

| Config | Recall | `32K@15%` wall | `128K@15%` wall | `245K@15%` wall | Free VRAM | JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Pillar 1B `q6-512k-i8` default (`i8_v2 PA1`)** | **`9/9 (100.0%)`** | `12.66 s` | `47.59 s` | `94.85 s` | `1,495 MiB` | [`niah_i8v2_pa1.json`](niah/niah_i8v2_pa1.json) |
| **Pillar 2 `q6-512k` + `TURBO_PREFILL=1` (`blk32`)** | **`9/9 (100.0%)`** | `10.72 s` | `42.65 s` | **`85.79 s`** | `1,561 MiB` | [`niah_fp16_turbo32.json`](niah/niah_fp16_turbo32.json) |
| **Pillar 1B+2 `q6-512k-i8` + `TURBO_PREFILL=1` (`blk32`)** | **`9/9 (100.0%)`** | `10.33 s` | `40.46 s` | **`80.54 s`** | `1,495 MiB` | [`niah_i8_turbo32.json`](niah/niah_i8_turbo32.json) |
| **Pillar 1B+2 `q6-512k-i8` + `TURBO_PREFILL=max` (`blk256`)** | **`9/9 (100.0%)`** | **`10.04 s`** | **`39.25 s`** | **`78.21 s`** | `1,495 MiB` | [`niah_i8_turbo256.json`](niah/niah_i8_turbo256.json) |

---

## 3. Isolated `:8089` Untimed 41K / 200K Prefill Paired A/B (`strata.last_good` vs Stage Q4-21)

Source: [`prefill_ab/pf_untimed_summary.json`](prefill_ab/pf_untimed_summary.json) (`STRATA_PREFILL_TIMING` unset; `41,447` & `200,341` prompt tokens + 128 gen).

| Arm | Model / KV | Free VRAM | 41K Engine (`ms` / `tok/s`) | 41K Delta | 200K Engine (`ms` / `tok/s`) | 200K Delta | 200K HTTP Wall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `pf_q6_i8_base` (`last_good`) | `Q6_K_XL` INT8 192K (`PA0`) | `1,495 MiB` | `16,805 ms` (`2,466.4`) | baseline | `84,019 ms` (`2,384.5`) | baseline | `84.96 s` |
| **`pf_q6_i8_new_def` (Default)** | `Q6_K_XL` INT8 192K (`i8_v2 PA1`) | `1,495 MiB` | **`15,470 ms` (`2,679.2`)** | **`+8.63% (-1.34 s)`** | **`77,145 ms` (`2,596.9`)** | **`+8.91% (-6.87 s)`** | **`77.99 s`** |
| **`pf_q6_i8_turbo32`** | + `TURBO_PREFILL=1` (`blk32`) | `1,495 MiB` | **`13,264 ms` (`3,124.8`)** | **`+26.69% (-3.54 s)`** | **`65,432 ms` (`3,061.8`)** | **`+28.40% (-18.59 s)`** | **`66.39 s`** |
| **`pf_q6_i8_turbo256`** | + `TURBO_PREFILL=max` (`blk256`) | `1,495 MiB` | **`12,857 ms` (`3,223.6`)** | **`+30.70% (-3.95 s)`** | **`63,533 ms` (`3,153.4`)** | **`+32.25% (-20.49 s)`** | **`64.43 s`** |
| `pf_q6_fp16_base` (`last_good`) | `Q6_K_XL` FP16 96K (`PA0`) | `1,561 MiB` | `16,017 ms` (`2,587.6`) | baseline | `81,569 ms` (`2,456.1`) | baseline | `82.51 s` |
| **`pf_q6_fp16_new_def` (Default)** | `Q6_K_XL` FP16 96K (`OFF`) | `1,561 MiB` | `15,959 ms` (`2,597.0`) | `+0.36%` (0 reg) | `81,039 ms` (`2,472.2`) | `+0.65%` (0 reg) | `82.00 s` |
| **`pf_q6_fp16_turbo32`** | + `TURBO_PREFILL=1` (`blk32`) | `1,561 MiB` | **`13,760 ms` (`3,012.2`)** | **`+16.41% (-2.26 s)`** | **`69,613 ms` (`2,877.9`)** | **`+17.17% (-11.96 s)`** | **`70.50 s`** |
| **`pf_q6_fp16_turbo256`** | + `TURBO_PREFILL=max` (`blk256`) | `1,561 MiB` | **`13,432 ms` (`3,085.7`)** | **`+19.25% (-2.59 s)`** | **`68,283 ms` (`2,934.0`)** | **`+19.46% (-13.29 s)`** | **`69.19 s`** |
| `pf_q5_fp16_base` (`last_good`) | `Q5_K_XL` FP16 48K (`PA0`) | `4,699 MiB` | `15,679 ms` (`2,643.4`) | baseline | `79,783 ms` (`2,511.1`) | baseline | `80.83 s` |
| **`pf_q5_fp16_turbo32`** | `Q5_K_XL` FP16 + `TURBO_PREFILL=1` | `4,699 MiB` | **`13,743 ms` (`3,015.8`)** | **`+14.09% (-1.94 s)`** | **`69,618 ms` (`2,877.7`)** | **`+14.60% (-10.17 s)`** | **`70.65 s`** |
| **`pf_q5_i8_turbo32`** | `Q5_K_XL` INT8 + `TURBO_PREFILL=1` | `4,667 MiB` | **`13,249 ms` (`3,128.4`)** | **`+18.35% (-2.43 s)`** | **`65,481 ms` (`3,059.5`)** | **`+21.84% (-14.30 s)`** | **`66.41 s`** |

---

## 4. Isolated `:8089` Daily Decode & Long-Context Paired A/B (`short24`, `long8`, `suite7`)

Source: [`decode_ab/dec_ab_summary.json`](decode_ab/dec_ab_summary.json) (all `suite7` arms verified `keys=True/True/True`; decode is 100% lossless across all arms).

| Arm | Free VRAM | Decode `agg` (`tok/s`) | `ms/round` | DF2 Acc | Long Prefill (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `fp16_short24_base` vs `new` | `1,561 MiB` | `206.65` vs `204.56` | `12.636` → **`12.494`** (`-1.12%`) | `57.25%` vs `57.34%` | — |
| `fp16_long8_base` vs `new` vs **`turbo32`** | `1,561 MiB` | `207.98` / `201.93` / **`210.83`** | `13.791` / **`13.559`** / `13.759` | `60.09%` / `58.53%` / `61.50%` | `2,509.3` / `2,504.8` / **`2,863.6 (+14.12%)`** |
| `fp16_suite7_base` vs `new` vs **`turbo32`** | `1,561 MiB` | `278.12` / `269.13` / `271.65` | `14.840` / **`14.503`** / **`14.488`** | `70.01%` / `68.19%` / `69.48%` | `2,532.6` / `2,533.2` / **`2,951.6 (+16.54%)`** |
| `i8_short24_base` vs **`new`** | `1,495 MiB` | `196.41` → **`204.94 (+4.34%)`** | `12.488` vs `12.586` | `55.02%` → `57.93%` | — |
| `i8_long8_base` vs **`new`** vs **`turbo32`** | `1,495 MiB` | `217.78` / `203.82` / **`235.43`** | `14.036` / **`13.898`** / `14.426` | `63.94%` / `58.22%` / `67.43%` | `2,391.2` / **`2,585.6 (+8.13%)`** / **`2,968.9 (+24.16%)`** |
| `i8_suite7_base` vs **`new`** vs **`turbo32`** | `1,495 MiB` | `277.88` / `263.55` / `271.12` | `15.040` / **`14.519`** / `14.639` | `70.90%` / `68.71%` / `70.88%` | `2,407.6` / **`2,609.7 (+8.39%)`** / **`3,055.0 (+26.89%)`** |

---

## 5. Pillar 1A Documented Negative Finding (FP16 `W=4/8` Sparse-Union QSA Attention)

- Real Qwen4-35B-A3B sparse overlap ([`overlap_analysis.json`](overlap_analysis.json)): `W=4` traffic ratio `47.45%` (`1.90×` compute inflation), `W=8` `32.49%` (`2.60×` compute inflation).
- Real 41K / 200K GPU timeline (`q6-512k`, `STRATA_PREFILL_TIMING=1`):
  - Existing `f16_v2` (`W=1`, `4 blk/CU`): 41K `qsa attn 2,424 ms` (GPU `15,213 ms`) | 200K `qsa attn 13,596 ms` (GPU `79,822 ms`)
  - V3 `W=4` (`0 B` spill): 41K `3,139 ms` (`+29.5%`) | 200K `17,242 ms` (`+26.8%`, GPU `83,209 ms`)
  - V3 `W=8` (`0 B` spill): 41K `3,867 ms` (`+59.5%`) | 200K `22,040 ms` (`+62.1%`, GPU `87,858 ms`)
- Root cause: `W=1` `4 blk/CU × 60 CUs = 240` concurrent sequential-query CTAs already receive hardware cross-CTA L2 deduplication across MI50's 8 MiB L2 for free; software union pays union inflation + bitonic merge + wave barrier skew (`Binomial(SUB, p)`). Code cleanly reverted before Pillar 1B.
