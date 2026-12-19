# MI50 (`gfx906`) Stage Q4-16 — `UD-Q6_K_XL` Single-Stream High-Quality Preset Evaluation Summary

- **Date**: 2026-12-19
- **Baseline Engine**: `mi50` (`32499ccd8`, `mi50-stage-q4-15`, `strata.last_good = 32499ccd8`, 41/41 ELF `0 B` spill)
- **Hardware**: AMD Instinct MI50 32 GiB HBM2 (`gfx906`, 1850/1175 MHz) + Xeon E5-2673 v4 + 123 GiB RAM + ROCm 7.14 (`strata714`)
- **Model**: `SC117/Qwen4-35B-A3B-abliterated-UD-GGUF UD-Q6_K_XL` shard 1 ONLY (`28.36 GiB`, SHA-256 `220d5281bcbc33e5...`) + existing on-disk `BF16` Engram (`Qwen4-35B-A3B-engram-BF16.gguf`, `--ple-io ram`) / `Q8_0` Engram (`Qwen4-35B-A3B-PLE-Q8_0.gguf`, **0 B `ngram` / shard 2 re-downloaded**) + `QuantMind Uncensored-Agent` DFlash2 (`BV=1, DT=0.75`).
- **Isolation**: All `:8089` runs executed via `isolated_runner.py` with `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0 CONV_CACHE_MIB=8192` and stripped SSD spill pool vars (`0` writes to the 200 GiB shared SSD pool). Production `:8082` was paused once and restored once at wrap-up.

---

## 1. Exact GGUF Tensor Dtype Audit (`UD-Q6_K_XL` vs `UD-Q5_K_XL`)

- **All 40 main layers dense projections + HC + `output.weight`**: **100% `Q8_0`** (identical to `UD-Q5_K_XL` -> exact same `1,770.7 MiB` Dense+HC VRAM Slab, `Q8_0` `SoA64+SoA16`, Direct `Q8_0 sdot4` prefill GEMM, and 0-ULP `Split4` LM Head).
- **All 40 main layers routed experts (`10,240` slots)**:
  - `UD-Q5_K_XL`: `32L Q5_K + 8L Q6_K` Gate/Up, `40L Q6_K` Down (`22.48 GiB`)
  - **`UD-Q6_K_XL`**: **ALL `40L Q6_K` Gate/Up AND `40L Q6_K` Down (`24.61 GiB`, `+2.13 GiB`)** — 100% covered by `STRATA_MOE_KQUANT_SOA64=1` + `SH9 T=5..8` + `i8b64 V4` prefill kernels (`0` fallbacks).
- **`token_embd.weight`** (host-mapped, 0 VRAM): upgraded `Q6_K` (`398 MiB`) -> **`Q8_0` (`515 MiB`)**.
- **Engram / PLE (`per_layer_token_embd.weight`)**: reuses existing on-disk `Qwen4-35B-A3B-engram-BF16.gguf` (`PLE_MODE=bf16`) or `Qwen4-35B-A3B-PLE-Q8_0.gguf` (`PLE_MODE=auto|q8`, symlinked as shard 2 for `iq_pack.py`/`native_dense.cpp` split-header match `split.no=1, split.count=2, split.tensors.count=912`).

---

## 2. VRAM & Expert Residency Sweep (`vram_sweep/vram_sweep_summary.json`, 512K ctx, `BF16` Engram)

| Config (`UD-Q6_K_XL`) | Experts Resident | `MoE SoA64` | `VRAM free` | Pinned KV RAM | Notes |
| :--- | :---: | :---: | ---: | ---: | :--- |
| `P=1, FP16 48K` | **`10,240 / 10,240 (100%)`** | **YES** (`24.61 GiB`) | **`2,519 MiB`** | `10.00 GiB` | 0 evictions, wide headroom |
| **`P=1, FP16 96K` (`--preset q6-512k`)** | **`10,240 / 10,240 (100%)`** | **YES** (`24.61 GiB`) | **`1,557 MiB`** | `10.00 GiB` | **2× zero-fault FP16 KV window (`96K`) + 100% experts!** |
| `P=1, INT8 96K` | **`10,240 / 10,240 (100%)`** | **YES** (`24.61 GiB`) | **`2,487 MiB`** | **`5.16 GiB`** | Half RAM + 96K zero-fault |
| **`P=1, INT8 192K` (`--preset q6-512k-i8`)** | **`10,240 / 10,240 (100%)`** | **YES** (`24.61 GiB`) | **`1,491 MiB`** | **`5.16 GiB`** | **192K zero-fault INT8 KV + 100% experts + `-4.84 GiB` RAM!** |
| `P=2, FP16 48K` | `9,481 / 10,240 (92.6%)` | NO | `701 MiB` | `20.00 GiB` | `759` experts evicted -> `41.25 ms/r` (`48.5 tok/s`) |
| `P=2, INT8 48K` | `10,047 / 10,240 (98.1%)` | NO | `701 MiB` | `10.32 GiB` | `193` experts evicted -> `30.75 ms/r` (`65.0 tok/s`) |

---

## 3. Isolated `:8089` Performance Benchmarks vs Stage Q4-15 `UD-Q5_K_XL` (`bench/`)

All runs completed with `0` engine errors and `PLE table locked in RAM in 2.0 s`.

| Suite (`:8089`, `CONV_SPILL_MIB=0`) | `UD-Q5_K_XL` (`q5-prod` Q4-15 `FP16 48K`) | **`UD-Q6_K_XL` (`q6-512k` `FP16 96K`)** | `UD-Q6_K_XL` (`FP16 48K`) | **`UD-Q6_K_XL` (`q6-512k-i8` `INT8 192K`)** |
| :--- | ---: | ---: | ---: | ---: |
| **Experts / VRAM free / Pinned RAM** | `10,240` (`P=1 4,695` / `P=2 1,003 MiB`) | **`10,240` / `1,557 MiB` / `10.00 GiB`** | `10,240` / `2,519 MiB` / `10.00 GiB` | **`10,240` / `1,491 MiB` / `5.16 GiB`** |
| **`short24`** (`24` reqs `temp=1.0`, `6,144` tok) | `204.89 tok/s` (`12.415 ms/w`) | **`204.74 tok/s`** (`12.65 ms/w`, `acc 56.73%`) | `206.97 tok/s` (`12.61 ms/w`, `acc 57.84%`) | `200.29 tok/s` (`12.66 ms/w`, `acc 56.17%`) |
| **`long8`** (`8×18K`, `temp=1.0`, `2,048` tok) | `214.11 tok/s` (`13.78 ms/w`)<br>pp avg `2,283.3 tok/s` | **`210.61 tok/s`** (`13.81 ms/w`, `acc 61.12%`)<br>pp avg **`2,288.4 tok/s`** | — | `197.09 tok/s` (`13.58 ms/w`)<br>pp avg `2,189.9 tok/s` |
| **`suite7`** (7 scenarios, `3,306` tok) | `284.49 tok/s` (`14.69 ms/w`)<br>30K pp `2,302.6` / `2,284.3` | **`264.31 tok/s`** (`14.49 ms/w`, `math 367.4`, `json 368.8`)<br>30K pp **`2,302.6` / `2,285.6`**, `keys=True/True/True` | — | **`272.44 tok/s`** (`14.96 ms/w`, `py 342.5`, `json 376.8`)<br>30K pp `2,194.2` / `2,181.9`, `keys=True/True/True` |
| **`pf_32k_150k` 41K** (`41,447` tok untimed) | `17,632 ms` (`2,350.6 tok/s`, wall `18.326 s`) | **`17,608 ms` (`2,353.8 tok/s`, wall `18.415 s`)** | `17,623 ms` (`2,351.9 tok/s`, wall `18.432 s`) | `18,463 ms` (`2,244.8 tok/s`, wall `19.165 s`) |
| **`pf_32k_150k` 200K** (`200,341` tok untimed) | `90,919 ms` (`2,203.5 tok/s`, wall `91.939 s`) | **`90,740 ms` (`2,207.9 tok/s`, wall `91.693 s`)** | `91,104 ms` (`2,199.0 tok/s`, wall `92.068 s`) | `93,811 ms` (`2,135.6 tok/s`, wall `94.758 s`) |
| **200K KV Streaming Hit & Decode** | (`48K` FP16) `168.0 tok/s` | **`96.28%` hit (`260.9 MiB` PCIe, `184.4 tok/s`)** | `94.46%` hit (`388.6 MiB` PCIe, `181.7 tok/s`) | **`99.64%` hit (`13.8 MiB` PCIe, `-96.4%`! `188.3 tok/s`)** |

---

## 4. Shipped Presets (`deploy/mi50/strata-qwen4-35b.sh`)

- Production default remains **`--preset q5-prod`** (`P=2 × 512K`, `UD-Q5_K_XL`, `FP16 48K`, `10,240/10,240` experts, `1,003 MiB` free).
- New single-stream maximum-quality presets (both keep `10,240/10,240` all-`Q6_K` experts resident, reuse existing on-disk `BF16`/`Q8_0` Engram, and isolate SSD buckets under `qwen4-<model>-q6_k_xl*`):
  - **`--preset q6-512k`** (`P=1 × 512K`, `FP16 96K` resident, `1,557 MiB` free): near-identical speed to `UD-Q5_K_XL` (`short24 204.7 tok/s`, `41K/200K pp 2,354 / 2,208 tok/s`) with 2× zero-fault FP16 KV window (`96K`) and all-40-layer `Q6_K` experts.
  - **`--preset q6-512k-i8`** (`P=1 × 512K`, `INT8 192K` resident, `1,491 MiB` free, `5.16 GiB` pinned RAM): `99.64%` VRAM hit at 200K (`13.8 MiB` PCIe) and `-4.84 GiB` host RAM.
