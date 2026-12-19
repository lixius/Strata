# MI50 (`gfx906`) Stage Q4-14 Benchmark & Verification Summary

- **Date**: 2026-12-19
- **Baseline**: `mi50` (`2eb122e7e`, `strata.last_good = 5e098232f`, Stage Q4-13)
- **Hardware**: AMD Instinct MI50 32 GiB HBM2 (`gfx906`, 1850/1175 MHz) + Xeon E5-2673 v4 + 123 GiB RAM + ROCm 7.14 (`strata714`)
- **Model**: `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF UD-Q5_K_XL` (10,240/10,240 experts VRAM-resident) + `BF16` Engram (`--ple-io ram`) + `QuantMind Uncensored-Agent` DFlash2 (`BV=1, DT=0.75`)
- **Isolation**: All `:8089` benchmarks ran via `isolated_runner.py` with `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0`, stripped SSD spill args/env, and `CONV_CACHE_MIB=8192` (`0` writes to the 200 GiB shared SSD pool). Production `:8082` was paused once for all GPU runs and restored once at wrap-up.

---

## 1. ELF 0-Spill & Parity Gates (`q4_lite` + `flash_next`)

- **ELF Audit (`deploy/mi50/elf-audit-gfx906.py`)**: **38/38 groups PASS (`0 B` spill, all `Count > 0`)**:
  - `Q4-14 QSA INT8 sdot4 Attn` (`gfx906_attn_i8_sdot4(_slots)?_kernel`, 2 kernels): `vgpr=51, sgpr=45-51, spill=0 B` (`q4_lite`); `vgpr=49, sgpr=42-47, spill=0 B` (`flash_next` `G=12`)
  - `Q4-14 QSA Prompt Attn INT8 sdot4` (`gfx906_prompt_attn_i8_sdot4_kernel`, 4 kernels): `vgpr=78-83, sgpr=71-79, spill=0 B` (`q4_lite`); `vgpr=80-82, sgpr=67-75, spill=0 B` (`flash_next` `G=12`)
  - `Q4-14 QSA INT8 Opt Legacy` (6 kernels): `vgpr=41-47, sgpr=43-47, spill=0 B`
  - `Q4-14 QSA Prompt Attn` (10 kernels): `vgpr=74-84, sgpr=59-73, spill=0 B`
  - `Q4-14 KV Q8 Append` (4 kernels): `vgpr=8, sgpr=28-44, spill=0 B`
- **Parity Tests (0 Direction 1 / Direction 2 failures)**:
  - `prefill_yield_test`: `ok` (both `q4_lite` & `flash_next`)
  - `qsa_dec_fused_parity` (default, `STRATA_QSA_ATTN_I8_SDOT4=0`, `STRATA_GFX906_QSA_SLOTS_I8=0`, `STRATA_BIT_EXACT=1`): **ALL 4 MODES PASS** (`normal rel_rms=8.85e-05 rel_max=1.44e-04`, `12x outlier rel_rms=1.53e-04 rel_max=2.30e-04`, `slots==batch` 0-ULP; `SDOT4=0`/`BIT_EXACT=1` `0.00e+00`; `flash_next` `normal=9.64e-05, outlier=1.60e-04, ALL PASSED`)
  - `qsa_prompt_attn_parity`: **0 failures** (`q4_lite`: `int8 32K/2048q 2.98e-06 vs FP64, 19.061 ms` vs old `21.742 ms` / FP16 `16.684 ms`; `1500/1500q 1.69e-06, 5.268 ms`; `flash_next G=12`: `int8 32K/2048q 2.85e-06, 26.456 ms` beating FP16 `26.508 ms`)
  - `qsa_slots_parity`: **16/16 PASS** (0 declined, both `q4_lite` & `flash_next`)
  - `stage12_multislot_parity`: **18/18 INT8 checks PASS bitwise** (`qsa_decode_attn_slots int8`, `kv_append_q8_slots`, `kv_stream_resolve_groups int8`; 9 unrelated pre-existing `native_ple_postops_slots_snap` baseline fails)
  - `kv_stream_parity`: PASS (0 failures); `kv_q8_parity`: OK (`0.590` steps); `mmvq_multi_parity`: 0 failures; `native_grouped_parity`: 0 failures.

---

## 2. Direction 2: Whole-Chunk Boundary Dynamic `PREFILL_YIELD` (`dir2_yield/`)

Invocation (identical `--tag p2_same` prompts so both arms tokenize to exact `30,292` and `56,527` tokens):
```bash
python3 isolated_runner.py --tag d2_ab_off --parallel 2 --env STRATA_PREFILL_YIELD_MODE=off \
  --cmd "python3 ../bench_q4_13/bench_p2_yield.py --url http://127.0.0.1:8089 --tag p2_same --out d2_ab_off.json"
python3 isolated_runner.py --tag d2_ab_chunk --parallel 2 --env STRATA_PREFILL_YIELD_MODE=chunk \
  --cmd "python3 ../bench_q4_13/bench_p2_yield.py --url http://127.0.0.1:8089 --tag p2_same --out d2_ab_chunk.json"
```

| Case (`P=2`, identical prompts) | `MODE=off` Reader Max ITL | **`MODE=chunk` Reader Max ITL** | `MODE=off` Writer TTFT | **`MODE=chunk` Writer TTFT** | Concurrent Decode VRAM Hits |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `r_greedy_w_18k` (`30,292` tok) | `14,474.81 ms` | **`2,141.68 ms (-85.20%)`** | `14,533.71 ms` (`2,107.1 t/s`) | **`16,340.90 ms (+12.43%)`** (`1,871.6 t/s`, 8 yields / 16 steps) | `90.3%` |
| `r_t10_w_32k` (`56,527` tok) | `14,613.99 ms` | **`2,249.66 ms (-84.61%)`** | `33,449.63 ms` (`1,698.8 t/s`) | **`30,529.23 ms (-8.73% faster!)`** (`1,862.2 t/s`, 14 yields / 28 steps) | `57.6% -> 90.2%` (`54.85 -> 24.16 ms/win`) |
| `P=1` solo (`26,430` tok, `MODE=chunk`) | — | — | — | `2,097.6 tok/s`, uncapped `32768` chunk, **0 yields** | `100%` (0 overhead) |

---

## 3. Direction 1: Accuracy Gate — NIAH & Teacher-Forced KL (`dir1_accuracy/`)

- **NIAH (`32K / 128K / 245K` x 15%/50%/85% depths)**:
  - `INT8 96K` (`niah_int8_96k.json`): **9/9 (100.0% PASS)** (`272.57 tok/s | 16.46 ms/r`, 245K wall `122.22 s`)
  - `FP16 48K` (`niah_fp16_48k.json`): **9/9 (100.0% PASS)** (`270.36 tok/s | 17.00 ms/r`, 245K wall `122.06 s`)
- **Teacher-Forced KL (`STRATA_FOLLOW_LOGPOS` 256 assistant tokens @ 32K+76K, `--no-draft`, `TOPK=256`)**:
  - Determinism: `FP16_run1 vs FP16_run2 = 0.000000` (`top1 = 100.0%`).
  - Pure FP16 KV MoE-router flip floor: `FP16(F16_DOT2=0)` vs `FP16(F16_DOT2=1)` already yields `32K mean_kl = 0.004721` (`med = 0.000724`, `top1 = 95.3%`).
  - `FP16` vs `INT8_fp32` (exact FP32 INT8 KV): `32K mean_kl = 0.010360 (med 0.002122, ppl_ratio 1.0145)`; `76K mean_kl = 0.012121 (med 0.001661, ppl_ratio 1.0032)`.
  - `FP16` vs **`INT8_sdot4_v2` (2-limb 16-bit decode + 24-bit prompt)**: `32K top1 = 97.66%, mean_kl = 0.008664 (med 0.001767, ppl_ratio 0.9945)`; `76K top1 = 95.31%, mean_kl = 0.011506 (med 0.001693, ppl_ratio 1.0079)` — strictly tighter than exact FP32 INT8 KV (`INT8_fp32`) at both lengths (`median_kl = 0.0017 < 0.005`, first-token KL before GDN cascade `0.00021`).
  - Real-text 2-turn `STRATA_LOGPOS` (967 tokens @ 49K/82K, `kl_real2_report.json`): `FP16_prod vs INT8_sdot4` (`top1 87.80%, mean_kl 0.3456`) beats `FP16_exact vs FP16_prod(DOT2)` (`86.87%, 0.3951`) and `FP16_prod vs INT8_fp32` (`86.97%, 0.3519`).

---

## 4. Direction 1: Paired A/B Benchmarks (`dir1_ab_core/`, `dir1_ab_long_p2/`)

| Suite (`:8089`, `CONV_SPILL_MIB=0`) | `FP16 48K res` | **`INT8 96K res`** | Delta (`tok/s` / `ms/r`) | Notes (VRAM / RAM / KV Faults) |
| :--- | ---: | ---: | ---: | :--- |
| `short24` (`last_good` vs new `FP16`) | `199.51` (`12.46 ms/r`) | **`206.19`** (`12.43 ms/r`) | `+3.35%` / `-0.26%` | Zero regression on default `q5-prod` FP16 |
| `short24` (`FP16 48K` vs `INT8 96K`) | `206.19` (`12.43 ms/r`) | `201.07` (`12.66 ms/r`) | `-2.49%` / `+1.91%` | `+0.78%` vs `last_good`; `+0.23 ms/r` 2-limb cost |
| `long8` (`8x18K`, `temp=1.0`) | `198.31` (`13.21 ms/r`, pp `2,044.3`) | `195.64` (`13.51 ms/r`, pp `2,050.3`) | `-1.35%` / `+2.28%` | Prefill `+0.29%` faster on INT8 |
| `suite7` (7 scenarios, 3,306 tok) | `263.07` (`14.28 ms/r`, pp `2,026.7`) | **`266.50`** (`14.75 ms/r`, pp `2,028.5`) | **`+1.31%`** / `+3.28%` | `keys=True/True/True`, pp `+0.09%` |
| `P=1 Long` (`18K/79K/169K/245K`, 2,440 tok) | `185.12` (`14.36 ms/r`) | **`191.84`** (`14.36 ms/r`) | **`+3.63%`** / `-0.01%` | **Pinned RAM `10.00 -> 5.16 GiB (-48.4%)`**; Total PCIe KV **`5,079.1 -> 1,307.6 MiB (-74.3%)`** |
| - `79K` (2 turns) | `120,267` misses (`939.6 MiB`) | **`0` misses (`0.0 MiB`)** | `t2` reuse `+22.0%`, `ms/r -2.25%` | **100.00% VRAM hit (-100% faults)** |
| - `169K` (2 turns) | `293,294` misses (`2,291.4 MiB`) | **`158,990` misses (`640.5 MiB`)** | **`t2 +29.8%`** (`162.6 -> 211.0`), wall `-22.2%` | `-45.8%` misses, **`-72.0%` PCIe bytes** |
| - `245K` (2 turns) | `236,549` misses (`1,848.1 MiB`) | **`165,615` misses (`667.1 MiB`)** | **`t2 +11.7%`** (`173.8 -> 194.1`), wall `-15.0%` | `-30.0%` misses, **`-63.9%` PCIe bytes** |
| `P=2` Concurrent (`short/greedy/46K/80K`) | `vram_free 1,011 MiB`, `20.00 GiB` RAM | **`vram_free 915 MiB`, `10.32 GiB` RAM** | `pair1 +7.20%`, `pair3 +2.97%`, `ms/r -2.77%` | **10,240/10,240 experts VRAM-resident**, `+9.68 GiB` RAM freed |
| - `pair5_80k` (`2 x 82.6K` dual long) | `79,801` misses (`623.4 MiB`), `68.48 ms/win` | **`0` misses (`0.0 MiB`), `65.16 ms/win`** | tail dec **`+6.9%`** (`170.5 -> 182.3`) | **100.00% VRAM hit across >2.0M block reads** |

**Preset decision**: Keep `--preset q5-prod` (`FP16 48K`) as the default production preset for zero short-context overhead; ship `--preset q5-prod-i8` (`P=2 x 512K`, `KV_TYPE=int8`, `KV_RESIDENT=98304`, auto `-kv-int8` SSD bucket isolation) as opt-in for `>48K` long-context and RAM-efficient deployments.
