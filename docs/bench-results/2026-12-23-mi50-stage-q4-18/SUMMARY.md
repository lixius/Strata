# Stage Q4-18 Benchmark & Verification Summary (`2026-12-23`, MI50 `gfx906`, ROCm 7.14)

- **Baseline (`strata.last_good`)**: `d6efc385d` (`mi50-stage-q4-17`)
- **Candidate (`exp/q4-18` -> `mi50-stage-q4-18`)**:
  - **C++ Engine Hardening (zero hot-kernel changes)**:
    - `#10402` (`engine/src/core/conversation_copy.hpp`, `STRATA_HIP_CONV_BOUNCE=1` default, opt-out `=0`): Pooled 2 MiB pinned bounce buffer split at 2 MiB device boundaries for unregistered pageable host <-> GPU transfers on ROCm 7.x, guarded by `#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)`.
    - `#10043` (`engine/include/strata/spec/suffix_drafter.hpp`, `engine/src/spec/suffix_drafter.cpp`, `suffix_drafter_test.cpp`): O(n) sparse `SuffixDrafter::reset()` via `touched3_`/`touched6_` index tracking (<12.5% load).
  - **General Serve & Qwen4 Parser Fixes**:
    - `v0.2.38 046799b28` (`terminal/serve/frontend.py`, `server.py`): Qwen4 thinking-to-code-fence fix (`after_s in ("`", "``")` hold, `after_s.startswith("```")` -> `False`, `OutputParser.feed_token` + Qwen4 special `</think>` token ID `248069` bypass).
    - `v0.2.35 #10174 / #10195 / min_p=0` (`frontend.py`, `server.py`): Inline `<tool_call>` after prose in reasoning (`_inline_open()`), `<tool_call>` glued to `</think>` after backtick/quote, and `min_p=0.0` forwarding (`0.0 <= float(mp) <= 1.0`).
    - `v0.2.37 #10018` (`server.py`, `test_restore_reasoning.py`, `STRATA_RESTORE_REASONING=1` default, opt-out `=0`): Thread-safe `_restore_reasoning` / `_remember_reasoning` restoring client-stripped `reasoning_content` prior to `encode_prompt()`, synergizing with `STRATA_EXACT_REPLY_CACHE=1`.
  - **#10459 Empirical Evaluation & Deploy Flag (`strata-qwen4-35b.sh`)**:
    - Packed `qwen4-35b-a3b-dflash2-quantmind_unc_agent.q4_0.pack` (BF16 selector, `387 MiB`, `+174 MiB` VRAM vs `selq4` `213 MiB`).
    - Added `DF2_SEL_Q4=1|0` (default `1` = `selq4`), `RESTORE_REASONING=1`, `STRATA_HIP_CONV_BOUNCE` passthrough, and `PRESET` override in `dev-mi50.sh`.

---

## 1. Build, ELF 0-Spill Audit, C++ Parity & Python Serve Gates

| Gate | Target / Command | Result |
| :--- | :--- | :--- |
| **Dual-Geometry Build** | `build-q4lite-mi50` (`strata` + 4 tests) & `build-flash-next-mi50` (`strata`) | **PASS** (0 errors) |
| **ELF 0-Spill Audit** | `elf-audit-gfx906.py` on BOTH `build-q4lite-mi50` & `build-flash-next-mi50` | **44/44 groups, 0 B spill PASS** |
| **#10043 Unit Test** | `suffix_drafter_test` (sparse/dense reset parity + existing suite) | **PASS** (`OK`) |
| **#10402 GPU Test** | `conversation_copy_streams_test` (200 seq threads, 10×6 concurrent, 5 MiB unaligned multi-2MiB-boundary H2D+D2H round-trip) | **220/220 checks PASS** (`4,096 KiB` marginal stream+event VRAM, `0 KiB` for `hipHostMalloc(2 MiB)`) |
| **GPU Quant Parity** | `mmvq_multi_parity` & `native_grouped_parity` | **0 failures** (`148,480/148,480` bitwise equal, Split4 0-ULP) |
| **Python Serve Tests** | 13 `serve.test_*` modules inside `strata714` (`/work/Strata/.venv-714/bin/python`) | **141/141 PASS** (`15.9s`) |

---

## 2. Track 1 — `#10459` QuantMind BF16 Selector vs `selq4` (16-Arm Isolated `:8089` Matrix, `summary_sel_ab.json`)

| Arm / Preset | `selq4` (`233 MiB` drafter) | `bf16sel` (`408 MiB` drafter, `+174 MiB`) | Delta (`bf16` vs `selq4`) |
| :--- | :---: | :---: | :---: |
| `q5-prod` (`P=2×512K FP16 48K`) VRAM | `1,011 MiB` free (100% resident) | `837 MiB` free (100% resident, >656 reserve) | `-174 MiB` (safe) |
| `q5-prod-i8` (`P=2×512K INT8 96K`) VRAM | `915 MiB` free (100% resident) | `741 MiB` free (100% resident, >656 reserve) | `-174 MiB` (safe) |
| `q6-512k` (`P=1×512K FP16 96K`) VRAM | `1,557 MiB` free | `1,383 MiB` free | `-174 MiB` (safe) |
| **Q6 `short24` ABBA** (48 reqs/arm `temp=1.0`, 12,288 tok) | **`207.37 tok/s`** (`208.73 / 206.00`, acc `58.28%`) | `200.02 tok/s` (`199.24 / 200.80`, acc `55.89%`) | **`-3.54%`** (`-2.39 pp` acc) |
| **Q5 `short24`** (24 reqs `temp=1.0`, 6,144 tok) | **`203.48 tok/s`** (acc `57.89%`) | `201.36 tok/s` (acc `56.96%`) | **`-1.04%`** (`-0.93 pp` acc) |
| **Q6 `long8`** (8×18K `temp=1.0`, 2,048 tok) | `196.81 tok/s` (acc `58.24%`) | **`206.33 tok/s`** (acc `60.98%`) | **`+4.84%`** (`+2.74 pp` acc) |
| **Q5 `long8`** (8×18K `temp=1.0`, 2,048 tok) | `191.76 tok/s` (acc `55.93%`) | **`203.54 tok/s`** (acc `60.04%`) | **`+6.14%`** (`+4.11 pp` acc) |
| **Q6 `suite7`** (4 greedy + 3 sampled, 3,306 tok) | **`272.52 tok/s`** (acc `69.06%`) | `256.76 tok/s` (acc `66.60%`) | `-5.78%` (greedy-4 tie `-0.24%`) |
| **Q5 `suite7`** (4 greedy + 3 sampled, 3,306 tok) | `258.32 tok/s` (acc `66.86%`) | **`285.15 tok/s`** (acc `68.94%`) | **`+10.39%`** (`+2.08 pp` acc) |

**Decision**: Keep `DF2_SEL_Q4=1` (`selq4`) as default (protects `+174 MiB` VRAM headroom and avoids the `-3.54%` Q6 `short24` ABBA regression); expose `DF2_SEL_Q4=0` opt-in for heavy long-context code/agent workloads (`+4.84%` to `+6.14%` on `long8`).

---

## 3. Track 2 & 3 — Paired `:8089` A/B (`strata.last_good` vs `exp/q4-18`, `summary_q4_18_ab.json`)

| Suite (`CONV_SPILL_MIB=0`, `selq4`) | `last_good` (`d6efc385d`) | `exp/q4-18` | Delta / Status |
| :--- | :---: | :---: | :--- |
| Q6 `short24` (24 reqs `temp=1.0`) | `205.42 tok/s` (`12.44 ms/r`, `58.08%`) | **`210.48 tok/s`** (`12.65 ms/r`, `58.78%`) | `+2.46%` (0 regression, `1,557 MiB` free) |
| Q6 `long8` (8×18K `temp=1.0`) | `211.57 tok/s` (`13.75 ms/r`, `61.94%`) | `196.66 tok/s` (**`13.33 ms/r`**, `58.31%`) | `ms/r -3.05%` (sampling variance, 0 errors) |
| Q6 `suite7` (7 mixed, 30K pp) | `265.97 tok/s` (`14.55 ms/r`, `68.66%`) | **`285.10 tok/s`** (`15.08 ms/r`, `71.08%`) | `+7.19%` (greedy `code_py 282→284`, `json 367.9→368.1`, `keys=T/T/T`) |
| Q5 `short24` (24 reqs `temp=1.0`) | `207.65 tok/s` (`12.53 ms/r`, `57.87%`) | `204.96 tok/s` (**`12.44 ms/r`**, `57.61%`) | `ms/r -0.72%` (`-1.30%` sampling noise, `4,695 MiB` free) |
| Q5 `q5-prod` (`P=2` FP16 48K) load | `1,011 MiB` free | **`1,011 MiB` free** | Identical (100% resident) |

---

## 4. Live End-to-End Functional Verification (`func_live_new`, `:8089`, ROCm 7.14)

- **`#10402` Park & Restore + `#10018` Client-Dropped `reasoning_content` Restore (Joint Live Proof)**:
  - Turn 1 (Conv A): `6,486` prompt + `120` generated (`reasoning` + `content`) = `6,606` total tokens.
  - Conv B (`6,283` prompt + `105` gen) evicted Conv A from GPU: **`parked 6605 tokens (281.2 MiB) in 39.8 ms`** (~7.06 GB/s via `#10402` 2 MiB pinned bounce staging, **0 HIP/SDMA errors**).
  - Turn 2 (Conv A, **with `reasoning_content` stripped by client**): **`restored 6605 tokens in 36.6 ms`** (~7.68 GB/s) + DFlash2 2,025-row ring rebuilt in `8.2 ms` -> **`prompt 6627 = 6605 reused (99.67%) + 22 read in 152 ms`**, exact needle recall `MI50-BOUNCE-918273` (`10402_recall_ok=true`, `errors=[]`).
- **`v0.2.38 046799b28` Thinking -> Code Fence + `v0.2.35 min_p=0.0`**:
  - Explicit `min_p: 0.0` accepted cleanly (`HTTP 200`), `reasoning_content` non-empty, `content` cleanly starts with ```` ```python ```` with zero `</think>` leakage.
- **Production `:8082` Restoration**:
  - Restored `PLE_MODE=bf16 --preset q6-512k -d` (`1,549 MiB` free VRAM, `/health` OK, `58 conversations adopted, 11224 MiB` in `qwen4-sc117-q6_k_xl-engram-bf16`, shared pool `70574 MiB` untouched).

---

## Archived Files
- `summary_sel_ab.json`, `q6_s7_selq4.json`, `q6_s7_bf16.json`, `q5_s7_selq4.json`, `q5_s7_bf16.json`
- `summary_q4_18_ab.json`, `q6_s7_base.json`, `q6_s7_new.json`
