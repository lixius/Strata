# MI50 (`gfx906`) Stage Q4-15 Benchmark & Verification Summary

- **Date**: 2026-12-19
- **Baseline**: `mi50` (`83d25a72b`, `strata.last_good = 83d25a72b`, Stage Q4-14)
- **Hardware**: AMD Instinct MI50 32 GiB HBM2 (`gfx906`, 1850/1175 MHz, 876.7 GB/s D2D) + Xeon E5-2673 v4 + 123 GiB RAM + ROCm 7.14 (`strata714`)
- **Model**: `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF UD-Q5_K_XL` (10,240/10,240 experts VRAM-resident) + `BF16` Engram (`--ple-io ram`) + `QuantMind Uncensored-Agent` DFlash2 (`BV=1, DT=0.75`)
- **Isolation**: All `:8089` benchmarks ran via `isolated_runner.py` with `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0`, stripped SSD spill args/env, and `CONV_CACHE_MIB=8192` (`0` writes to the 200 GiB shared SSD pool). Production `:8082` was paused once for all GPU runs and restored once at wrap-up.

---

## 1. Scope & Commits (`exp/q4-15`)

1. **Direction 4 Step 1 (`5fb721a12`) — Direct `Q8_0` (`SoA64+SoA16`) W8A8 `sdot4` Prefill GEMM** (`gfx906_dense_i8_gemm.cuh`, `gemm.cu`, `gfx906_dense_q8_gemm_parity.cu`):
   - Eliminates the `Q8_0 -> FP16` dense prefill dequant + rocBLAS HGEMM round-trip on all 250 `Q8_0` dense matrices (`110` 64-row SoA + `140` 16×4 planar SoA) via direct `v_dot4_i32_i8` W8A8 GEMM (`64x128` + `64x64` auto-dispatch, `GROUP_M=8`), achieving **30.0 TOP/s** (`0 B` spill, `+0 B` VRAM). Opt-out: `STRATA_GFX906_DENSE_Q8_GEMM=0` (auto-disabled under `STRATA_BIT_EXACT=1`).
2. **Direction 4 Step 2 (`c845183b2`) — Dedicated 4-blk/CU FP16-KV QSA Prompt Attention v2** (`gfx906_qsa_prompt_f16.cuh`, `qsa_prompt_attn.cu`):
   - Dedicated `v_dot2_f32_f16` FP16-KV QSA prompt attention kernel at **4 blocks/CU** (`vgpr=57-59, 0 B spill` via `pa906_pin_v` LICM pinning), cutting `32K/2048q` microbench latency **`16.646 -> 12.248 ms (-26.4%, 1.359x)`** (`flash_next G=12`: `26.508 -> 21.384 ms, -19.3%`). Opt-out: `STRATA_GFX906_PA_F16_V2=0` (auto-disabled under `STRATA_BIT_EXACT=1`).
3. **Direction 3 Investigation — Quantitative Disproval of `T<=8` Tree8** (STOPPED, no probe code merged; raw probe summaries in `tree8_probe/`):
   - Counterfactual online probe across `short24` (`n=2314`), `long8` (`n=712`), and `suite7` (`n=448 samp + 337 greedy`) proved MI50's `+1.10..+1.24 ms/row` verify slope imposes a renewal hurdle (`0.174–0.405 tok/slot`) strictly above the best `p1`-bucket sibling recovery (`0.1686–0.1970`) in 100% of buckets (details in §5 below).
4. **Decode Pivot Step 1 (`169a00661`) — `T=5..8` Verify Cliff Relief** (`gfx906_moe_kquant_soa64.cuh`, `gfx906_q80_soa64_splitk.cuh`):
   - Single-pass `SH9 T=5..8` MoE `Q5_K/Q6_K` SoA64 (`STRATA_MOE_SOA64_SH9_T8=1`, `vgpr=57-64, 0 B spill`) + balanced `KS_BLK=4, NW=2` `Q8_0` Hier-SK for `NCOLS=5..8` (`STRATA_Q8_SOA64_HIER_KS4=1`, `vgpr=25-34, 0 B spill`).
5. **Decode Pivot Step 2 (`b0fc191b6`) — DFlash2 & 0-ULP `Split4` LM Head** (`gfx906_dflash2.cuh`, `dflash2.{hpp,cpp,cu}`, `native_mmvq.cu`):
   - DFlash2 `NW=8` fused `GU-SwiGLU+Quant` (`STRATA_DF2_GU_SWIGLU=1`, `501.9–579.4 GB/s`), fused 5-layer `ctx_kv` + `kv_ring_f16_multi` (`STRATA_DF2_CTX_FUSE=1`, `-69.6%` microbench / `-57.9%` live profile), `vgpr=128` occ=2 `df2_attn` v2 (`STRATA_DF2_ATTN_V2=1`, `-16.8%` @ ctx=2047), and 0-ULP bit-exact `Split4` LM Head (`AS4` `s_load` + `AS1` `slc` pipelining + DPP argmax, `792.7 GB/s` @ `T=1`, `722.2 GB/s` @ `T=8`).

---

## 2. ELF 0-Spill Audit (`41/41`) & Full Parity Gates (`q4_lite` + `flash_next`)

- **ELF Audit (`deploy/mi50/elf-audit-gfx906.py`)**: **41/41 groups `Count > 0` & `0 B` spill PASS** on both `q4_lite` (`build-q4lite-mi50`) and `flash_next` (`build-flash-next-mi50`, `G=12`):
  - `Q4-15 Direct Q8_0 Prefill` (`gemm.cu.o`, 5 kernels): `vgpr=30-124, sgpr=20-41, spill=0 B`
  - `Q4-15 QSA Prompt Attn FP16 v2` (`qsa_prompt_attn.cu.o`, 4 kernels): `vgpr=57-59, sgpr=65-75, spill=0 B` (`flash_next`: `vgpr=57-58, sgpr=58-69, 0 B`)
  - `Q4-10 MoE Q5K/Q6K SoA64` (`iq_kernels.cu.o`, 8 kernels): `vgpr=57-64, sgpr=78-100, spill=0 B`
  - `Q4-10 Q8_0 SoA64 Hier-SK` (`native_mmvq.cu.o`, 12 kernels): `vgpr=25-34, sgpr=32-48, spill=0 B`
  - `Q4-15 DFlash2 Fused GU+CtxKV` (`dflash2.cu.o`, 28 kernels): `vgpr=21-74, sgpr=32-100, spill=0 B`
  - `Q4-9 DFlash2 FP16 Attn` (`dflash2.cu.o`, 14 kernels): `vgpr=12-128, sgpr=25-74, spill=0 B`
  - `OPT-3 Split4 Full` (8 kernels): `vgpr=27-35, sgpr=26-40, spill=0 B`; `OPT-3 Split4 Top16` (12 kernels): `vgpr=14-43, sgpr=15-80, spill=0 B`
- **Parity Sweep (8/8 suites PASS, 0 failures)**:
  - `prefill_yield_test`: `ok`
  - `gfx906_dense_q8_gemm_parity --no-bench`: **32/32 PASS** (`exact_l2=2.6e-8..8.2e-8`)
  - `qsa_prompt_attn_parity 32768 2048 5`: **0 failures** (`q4_lite` `fp16-gated` `16.646 -> 12.248 ms, -26.4%, 2.72e-6 vs FP64`; `STRATA_BIT_EXACT=1` exact fallback `5b50bd3045afe1ab`; `flash_next` `26.508 -> 21.384 ms, -19.3%, 3.27e-6`)
  - `qsa_dec_fused_parity`: **0 failures**
  - `dflash2_q4_parity`: **123/123 PASS** (`q4_lite` & `flash_next`; `gu+swiglu max_qdiff=0, 501.9-579.4 GB/s`; `5L ctx_kv+ring -69.6%`, `kv_ring_multi 0` bitwise diffs)
  - `dflash2_attn_bench`: **8/8 PASS** (`q4_lite ctx=2047`: `44.28 -> 36.84 us, -16.8%`; `flash_next ctx=2047`: `82.06 -> 69.66 us, -15.1%`)
  - `native_grouped_parity`: **0 failures**
  - `mmvq_multi_parity --split4-bench`: **0 failures** (`q4_lite` & `flash_next`; `148,480/148,480` bitwise; `Split4 Full T=1..8` 0 bitwise diffs, `792.7 GB/s @ T=1, 722.2 GB/s @ T=8`; `Split4 Top16` 0-ULP exact, `576.0 GB/s @ nc=7`)

---

## 3. Final Combined Paired A/B Suite (`final_ab/` vs `strata.last_good = 83d25a72b`)

All `:8089` runs used `q5-prod` FP16 48K resident (`CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0`), `0` engine errors, identical `vram_free` (`4,695 MiB` @ `P=1`, `1,011 MiB` @ `P=2`).

| Suite (`final_ab/`) | Baseline (`83d25a72b`) | **Stage Q4-15 (`exp/q4-15`)** | Delta | Notes |
| :--- | ---: | ---: | ---: | :--- |
| **`pf_untimed` 41K** (`41,447` tok, zero-overhead) | `19,392 ms` (`2,137.3 tok/s`)<br>wall `20.107 s` | **`17,632 ms` (`2,350.6 tok/s`)**<br>wall **`18.326 s`** | **`+9.98%`**<br>`-1.760 s` | Untimed production prefill |
| **`pf_untimed` 200K** (`200,341` tok, zero-overhead) | `98,571 ms` (`2,032.4 tok/s`)<br>wall `99.559 s` | **`90,919 ms` (`2,203.5 tok/s`)**<br>wall **`91.939 s`** | **`+8.42%`**<br>`-7.652 s` | Untimed production prefill |
| **`dir4_s12` 41K** (`STRATA_PREFILL_TIMING=1`) | `19,424 ms` (`2,133.8 tok/s`)<br>Q8 `5,785` / QSA `3,229 ms` | **`17,652 ms` (`2,348.0 tok/s`)**<br>Q8 **`4,807`** / QSA **`2,426 ms`** | **`+10.04%`**<br>Q8 `-16.9%` / QSA `-24.9%` | Dense Q8 `-978 ms`, QSA `-803 ms` |
| **`dir4_s12` 200K** (`STRATA_PREFILL_TIMING=1`) | `98,785 ms` (`2,028.1 tok/s`)<br>Q8 `27,937` / QSA `16,807 ms` | **`91,089 ms` (`2,199.4 tok/s`)**<br>Q8 **`23,202`** / QSA **`13,737 ms`** | **`+8.45%`**<br>Q8 `-17.0%` / QSA `-18.3%` | Dense Q8 `-4,735 ms`, QSA `-3,070 ms` |
| **`suite7` AB** (7 scenarios, 3,306 tok) | `273.43 tok/s` (`14.45 ms/w`)<br>`30K pp 2,101.4` / `2,086.2` | **`284.49 tok/s`** (`14.69 ms/w`, `avgT 5.51`)<br>`30K pp` **`2,302.6` / `2,284.3`** | **`+4.04%` dec**<br>**`+9.57%` pp** | `agent_t3 272.1 -> 310.1 (+14.0%)`, `json 380.3 -> 388.9`, `keys=True/True/True` |
| **`long8` BA** (`8 x 18K`, `temp=1.0`, 2,048 tok) | dec `215.92 tok/s` (`13.75 ms/w`, draft `1.628`)<br>4×18K pp avg `2,080.8 tok/s` | dec `214.11 tok/s` (`13.78 ms/w`, draft **`1.553`**)<br>4×18K pp avg **`2,283.3 tok/s`** | pp **`+9.73%`**<br>draft **`-4.6% (-75 us)`** | `avgT 4.118 -> 4.216`; cold 18K pp `-0.76 s/req` |
| **`short24` ABBA** (`48` reqs/arm, `12,288` tok/arm) | `204.58 tok/s` (`204.68 / 204.48`)<br>`12.455 ms/w` (ver `10.844`) | **`204.89 tok/s`** (`206.62 / 203.16`)<br>**`12.415 ms/w`** (ver **`10.796`**) | **`+0.15%` tok/s**<br>**`-0.32%` ms/w** | `acc 56.07% -> 57.50% (+1.43 pp)`, zero regression |
| **`P=2` concurrency sanity** (`vram_free 1,011 MiB`) | `pair1 195.49` / `pair3 250.73 tok/s` | `pair1 193.06` / **`pair3 263.92 tok/s`** | `pair3` **`+5.26%`** | Clean `P=2` multi-slot execution, `0` errors |

---

## 4. Deterministic GPU Hardware Profiles (`final_ab/gpu_profiles_and_timing.json`)

- **Verify Window Profile (`STRATA_VERIFY_PROFILE=1`, `STRATA_SPEC_T_CYCLE=1,4,5,6,7,8`, real Qwen4 prompt, `n=13..29` per `T`)**:
  - `T=1`: `11.01 -> 11.01 ms` (`head 0.744 -> 0.732 ms`)
  - `T=4`: `14.91 -> 14.79 ms (-0.12 ms)`
  - **`T=5`**: `17.29 -> 17.09 ms (-0.20 ms)` (wall `18.90 -> 18.66 ms, -0.24 ms`; MoE VRAM hits `3.555 -> 3.408 ms, -0.147 ms`)
  - **`T=6`**: `17.14 -> 16.91 ms (-0.23 ms)` (wall `18.79 -> 18.53 ms, -0.26 ms`; MoE VRAM hits `3.974 -> 3.724 ms, -0.250 ms, -6.3%`)
  - **`T=7`**: `20.55 -> 20.20 ms (-0.35 ms)` (wall `22.03 -> 21.72 ms, -0.31 ms`; MoE VRAM hits `4.471 -> 4.236 ms, -0.235 ms, -5.3%`)
  - **`T=8`**: `22.24 -> 21.94 ms (-0.30 ms)` (wall `23.84 -> 23.48 ms, -0.36 ms`; MoE VRAM hits `4.867 -> 4.550 ms, -0.317 ms, -6.5%`)
- **DFlash2 Uncaptured Profile (`STRATA_DF2_PROFILE=1`)**:
  - Total GPU ops: **`1.890 -> 1.781 ms (-0.109 ms, -5.8%)`** (wall `2.091 -> 1.970 ms, -0.121 ms`):
    - `gemm:kp + df2_kv_ring`: `0.098 + 0.047 = 0.145 ms` -> `gemm:kp_fused 0.046 + df2_kv_ring_fused 0.015 = 0.061 ms` (**`-0.084 ms, -57.9%`**)
    - `gemm:gp + df2_swiglu_quant`: `0.193 + 0.039 = 0.232 ms` -> `gemm:gp_swiglu 0.189 ms` (**`-0.043 ms, -18.5%`**)
    - `native_mmvq` (`Split4` Top-16): `0.514 -> 0.508 ms` (`-0.006 ms`)

---

## 5. Direction 3 (`T<=8` Tree8) Quantitative Disproval (`tree8_probe/`)

- **Verify Cost Curve on MI50 `gfx906`**: `Tv(2..8)` climbs **`+1.10..+1.24 ms/row`** (`short24: 8.87, 10.09, 10.93, 12.36, 13.32, 14.47, 15.55 ms`; `long8: 9.41..16.87 ms`; `suite7: 9.25..15.85 ms`) — ~25× steeper than R9700 WMMA (`+0.04 ms/row`).
- **Renewal Breakeven Hurdle (`R * dC`)**: `0.174–0.297 tok/slot` (`short24`, avg `0.231`), `0.205–0.312` (`long8`, avg `0.255`), `0.209–0.405` (`suite7`).
- **Measured Counterfactual Sibling Recovery (`BV=1 + DT=0.75`, `r_B2_prob`)**:
  - `short24` (`n=2314`, `alpha1=64.95%`): overall `r_B2_prob = 0.0908` (`r_out16 = 0.1403`); best `p1` bucket (`0.50–0.65`) peaks at **`0.1686 < 0.174`** (below cheapest `T3->4` hurdle in 100% of buckets).
  - `long8` (`n=712`, `alpha1=67.95%`): overall `r_B2_prob = 0.0942` (`r_out16 = 0.1335`); best `p1` bucket (`0.80–0.92`) peaks at **`0.1905 < 0.205`** (below hurdle in 100% of buckets).
  - `suite7` (`n=448 samp`, `alpha1=67.77%`): overall `r_B2_prob = 0.1051`; best `p1` bucket (`0.65–0.80`) peaks at **`0.1970 < 0.209`**.
- **All Extensions Strictly Negative EV**: Multi-step 1-pass (`b2_cont eq0 = 0.150–0.185`), 3rd sibling (`r_B3_prob = 0.030`), depth-1 fork (`d1_B2 = 0.047–0.050`), tail substitution (refuted: `--draft-conf 0.30` trims uncertain rounds to `T=2..3`, while kept `d1..d6` hit `71–90%`), and 2-pass conditional (`+1.1–1.3 ms` draft + `k` verify rows = `1.5–2.3×` below breakeven). Stopped cleanly without merging probe code; pivoted to the lossless decode optimizations above.
