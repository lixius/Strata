# MI50 (`gfx906`) Stage Q4-22 Benchmark & Gate Archive (`2026-12-28`)

- **Baseline**: `strata.last_good` (`813444c47`, Stage Q4-21)
- **Candidate**: `exp/q4-22` -> `mi50` (`mi50-stage-q4-22`)
  - Commit `0c7290031` (**Pillar 1**): Qwen4 multi-system root checkpoint boundary & pre-root periodic checkpoint retention (`engine/include/strata/program/root_boundary.hpp`, `engine/src/program/root_boundary_test.cpp`, `engine/src/program/generate.cpp`, `engine/cmake/backends/cpu.cmake`; `STRATA_PROMPT_CACHE_MULTI_SYS=1` default ON)
  - Commit `912d80afa` (**Pillar 3**): Short-prompt prefill fixed-tax elimination — Lever 3A lazy KV stage (`STRATA_PF_STAGE_LAZY=1`) + Lever 3B `gfx906` `short_own` prefill scratch (`STRATA_PF_SHORT_OWN=1`, auto-sized `1,792` tok / `624 MiB` on `q6-512k`, cleanly skipped on `q5-prod P=2`) + `ensure_direct_kv_resident` rewind guard (`stage_lazy_rule.hpp`, `stage_lazy_rule_test.cpp`, `prefill.hpp`, `prefill.cpp`, `generate.cpp`, `cpu.cmake`)
  - Commit `b75ce42bd` (**Pillar 2B**): Native `gfx906` R23 VRAM kernarg byte-ring (`4 MiB/queue`, `16.0 MiB` total, eager pre-fault) + L2 code-prefetch dispatch stubs via strong-symbol ROCr interposition (`gfx906_launch_vram.{hpp,cpp}`, `hip.cmake`, `generate.cpp`, `strata-qwen4-35b.sh`; `STRATA_GFX906_R23_KARG=1`, `STRATA_GFX906_R23_CODE=1`, auto-OFF under `STRATA_BIT_EXACT=1`)
  - Commit `343ddafde` (**Pillar 4B**): Zero-LDS SGPR `Q8_0` `SoA64` prefill GEMM (`1,893` ASM insns, `84 VGPR / 100 SGPR / 0 B LDS / 0 B spill`, up to `36.1 TOP/s`, `bit_diff=0`, `+0 B` VRAM; `gfx906_dense_i8_sgpr_asm.inc`, `gfx906_dense_i8_sgpr_gemm.cuh`, `gfx906_dense_i8_gemm.cuh`, `gemm.cu`, `gfx906_dense_q8_gemm_parity.cu`, `elf-audit-gfx906.py`, `strata-qwen4-35b.sh`; `STRATA_GFX906_DENSE_Q8_SGPR=1`, auto-OFF under `STRATA_BIT_EXACT=1`)
  - **Documented Clean No-Go Verdicts (0 code merged / cleanly reverted)**:
    - **Pillar 2A (`ROC_ACTIVE_WAIT_TIMEOUT` / `HSA_ENABLE_INTERRUPT=0`)**: `0.00 ms/round` delta across `2 ms`, `25 ms`, and interrupt-off (HIP Graphs only sync twice/round).
    - **Pillar 4A (`gfx906_gdn_chunk` vs Stage Q4-9 `gdn_rec_gfx906`)**: Reverted cleanly; existing `gdn_rec_gfx906` (`2.95 ms @ T=4096`, `115 VGPR`, `0 B` spill, `v_dot2_f32_f16` + fused RMSNorm) already beats `mi50-ruby`'s sequential FP32 `scan9` (`~3.43 ms` scaled), while 8-way col-split (`+56..62%`, 256 waves > 240 SIMDs Pigeonhole cliff) and `512T` cross-phase prefetch (`104 B` spill, `+23..25%`) were slower.
    - **Pillar 5 (`Q6_K` `T=2..8` decode & safe HC decode vs `R25_ASM`/`R27_HC`)**: Skipped after ISA/disassembly audit; `Q6_K` Down already runs at `833.7 GB/s` (95.1% HBM2 peak, `vgpr=64 / sgpr=100` ceilings), `R27_HC` relies on unbounded `G9_R6_HC` cross-CTA spin-wait + lossy `Q8_1` HC activations (`nt<=3`, `Q4_E==2048`), and safe ceiling (`~0.10–0.22 ms/rnd`) is below the `>= -0.30 ms/rnd` gate.
- **Hardware / Model**: AMD Instinct MI50 32 GiB (`gfx906`, `1850/1175 MHz`), ROCm 7.14 (`strata714`), `SC117 Qwen4-35B-A3B-abliterated` (`UD-Q6_K_XL` `--preset q6-512k` / `--preset q6-512k-i8`, plus `UD-Q5_K_XL` `--preset q5-prod`) + `BF16` Engram + `QuantMind Uncensored-Agent DFlash2 (selq4)`
- **Isolation**: All HTTP `:8089` tests executed with `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0` (zero touch to production `:8082` or the 200 GiB shared SSD pool).

---

## 1. Dual-Geometry ELF 0-Spill, Full Parity, Bit-Exact & NIAH Gates

- **`build-q4lite-mi50`**: **50/50 protected kernel groups `0 B` spill PASS** ([`gates/elf_audit_q4lite.txt`](gates/elf_audit_q4lite.txt))
  - New `Q4-22 Dense Q8_0 SGPR GEMM`: `2` kernels, `27–84 VGPR`, `32–100 SGPR`, `0 B` LDS, **`0 B` spill**
- **`build-flash-next-mi50`**: **50/50 protected kernel groups `0 B` spill PASS** ([`gates/elf_audit_flash_next.txt`](gates/elf_audit_flash_next.txt))
  - New `Q4-22 Dense Q8_0 SGPR GEMM`: `2` kernels, `27–84 VGPR`, `32–100 SGPR`, `0 B` LDS, **`0 B` spill**
- **Full CPU + GPU Parity (`14/14 PASS`, `0` failures)** ([`gates/parity_summary.txt`](gates/parity_summary.txt)):
  - CPU tests: `root_boundary_test` (`48` checks, both geometries), `stage_lazy_rule_test` (`72` checks, both geometries), `conv_cache_test`, `message_boundary_test`, `conversation_cache_test`, `conversation_spill_test` — all **0 failures**.
  - GPU parity: `gfx906_dense_q8_gemm_parity` (**0 failures, `bit_diff=0`, `pad_bad=0`, up to `36.1 TOP/s`**, both geometries), `mmvq_multi_parity`, `native_grouped_parity`, `native_i8_parity`, `qsa_dec_fused_parity` (`0-ULP`), `qsa_prompt_attn_parity`, `gfx906_moe_prefill_parity`, `gfx906_w4a4_prefill_parity` — all **0 failures**.
- **`STRATA_BIT_EXACT=1` greedy parity vs `strata.last_good` (`813444c47`)**:
  - Decode (`128/256` tok): **IDENTICAL SHA256** (`afbcc92546a9e82e...` / `2cba880df0015f75...`)
  - Prefill (`1,659` tok): **IDENTICAL SHA256** (`541eada0c22ae7a2`)
- **Long-Context NIAH Spot Check (`3/3 HIT`, `100%`)**:

| Preset | Target | Actual Prompt Tokens | HTTP Wall | Engine Prefill | Needle Code | Result | JSON |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| `q6-512k` (FP16 96K) | `32K` | `43,502` | `16.81 s` | — | `ORBIT-7410-DELTA` | **HIT** | [`niah/niah_q6_fp16.json`](niah/niah_q6_fp16.json) |
| `q6-512k` (FP16 96K) | `128K` | `177,233` | `68.70 s` | — | `ORBIT-7547-DELTA` | **HIT** | [`niah/niah_q6_fp16.json`](niah/niah_q6_fp16.json) |
| `q6-512k-i8` (INT8 192K) | `245K` | `340,214` | `131.16 s` | `2,603.7 tok/s` | `ORBIT-7410-DELTA` | **HIT** | [`niah/niah_q6_i8.json`](niah/niah_q6_i8.json) |

---

## 2. Isolated `:8089` Paired A/B vs `strata.last_good` (`813444c47`, `q6-512k` & `q5-prod`)

### 2.1 Daily Decode, Long-Context & Concurrency Suites

| Suite | Stage Q4-21 (`last_good`) | **Stage Q4-22 (`exp/q4-22`)** | Delta | JSON |
| :--- | :---: | :---: | :---: | :--- |
| **`short24`** (`24×256`, `temp=1.0`, `q6-512k`) | `206.44 tok/s` \| `12.520 ms/r` (`57.81%` acc) | **`220.07 tok/s` \| `11.662 ms/r`** (`57.75%` acc) | **`+6.60% tok/s` \| `-0.858 ms (-6.85%)`** | [`paired_ab/short24_paired.json`](paired_ab/short24_paired.json) |
| **`long8`** (`8×18K`, `temp=1.0`, `q6-512k`) | `200.22 tok/s` \| `13.424 ms/r` (`59.98%` acc, `pp 2,453.9`) | **`212.36 tok/s` \| `12.673 ms/r`** (`58.50%` acc, **`pp 2,597.6`**) | **`+6.06% tok/s` \| `-0.751 ms (-5.59%)` \| `pp +5.85%`** | [`paired_ab/long8_paired.json`](paired_ab/long8_paired.json) |
| **`suite7`** (`7` tasks incl. 30K Agent, `q6-512k`) | `281.79 tok/s` \| `15.080 ms/r` (`69.70%` acc, `pp 2,443.6`) | `277.84 tok/s` \| **`13.583 ms/r`** (`67.35%` acc, **`pp 2,590.6`**) | **`-1.497 ms (-9.93%)` \| `pp +6.02%`** *(all 4 greedy `+6.19..+8.87%`)* | [`paired_ab/suite7_paired.json`](paired_ab/suite7_paired.json) |
| **`q5-prod` (`P=2`, `48K` res) 2-stream concurrency** | `1,019 MiB` free (post-P3) | **`233.02 tok/s` agg** (`171.11` + `116.66`, `1,024 tok / 4.394 s`, `997 MiB` free post-graph) | **PASS (`>= 800 MiB` guardrail)** | [`paired_ab/q5_p2_conc.json`](paired_ab/q5_p2_conc.json) |

### 2.2 `suite7` Per-Task Breakdown (`suite7_base.json` vs `suite7_new.json`)

| Case | Prompt Tok | `last_good` `pp` / `dec` (`tok/s`) | **Q4-22 `pp` / `dec` (`tok/s`)** | `pp` Delta | `dec` Delta | Keys (`alpha/beta/gamma`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `code_py_greedy` | `45` | `417.8` / `296.3` | **`438.6` / `316.4`** | `+4.98%` | **`+6.78%`** | — |
| `json_edit_greedy` | `499` | `861.4` (`579.3 ms`) / `366.6` | **`1,334.9` (`373.8 ms`) / `389.3`** | **`+54.97%`** *(P3 `short_own`)* | **`+6.19%`** | — |
| `think_math_greedy` | `55` | `417.6` / `352.9` | **`438.9` / `375.7`** | `+5.10%` | **`+6.46%`** | — |
| `zh_prose_t07` *(sampled)* | `62` | `423.8` / `283.1` | `447.3` / `229.0` | `+5.55%` | `-19.11%` *(t=0.7 acc var)* | — |
| `agent_22k_t1_temp06` *(sampled)* | `30,038` | `2,548.6` / `286.5` | **`2,682.7`** / `225.0` | **`+5.26%`** | `-21.47%` *(t=0.6 acc var)* | `T/T/F` → **`T/T/T`** |
| `agent_22k_t2_reuse` | `30,136` | `398.0` / `200.1` | **`418.5` / `214.1`** | `+5.15%` | **`+7.00%`** | `T/T/T` → **`T/T/T`** |
| `agent_22k_t3_greedy` | `30,112` | `2,526.0` / `267.2` | **`2,657.5` / `290.9`** | **`+5.21%`** | **`+8.87%`** | `T/T/T` → **`T/T/T`** |

Source JSONs: [`paired_ab/suite7_base.json`](paired_ab/suite7_base.json), [`paired_ab/suite7_new.json`](paired_ab/suite7_new.json).

---

## 3. Cross-Engine `mi50-engine` Suite (`mi50-ruby Q6` vs `Strata Q4-21` vs `Strata Q4-22`)

All runs on `SC117 Qwen4-35B-A3B-abliterated UD-Q6_K_XL` (Strata uses `--preset q6-512k`, `PLE_MODE=bf16`, `VISION=off`, `CONV_SPILL_MIB=0`).

### 3.1 `prefill.py` (`1K / 4K / 16K / 32K` + 20K Agent TTFT)

| Metric | `mi50-ruby Q6` ([`ruby`](mi50_engine/ruby_sc117_q6_hostkv_prefill.json)) | `Strata Q4-21` ([`q4_21`](mi50_engine/strata_sc117_q6_prefill.json)) | **`Strata Q4-22`** ([`q4_22`](mi50_engine/q4_22_q6_prefill.json)) | Q4-22 vs Q4-21 | Q4-22 vs Ruby Q6 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`pp1k` (`tok/s`)** | `2,264.9` | `1,665.8` | **`2,444.7`** | **`+46.76%`** | **`+7.94%` (overtook Ruby!)** |
| **`pp4k` (`tok/s`)** | `2,164.9` | `2,308.5` | **`2,526.4`** | **`+9.44%`** | **`+16.70%`** |
| **`pp16k` (`tok/s`)** | `2,110.7` | `2,515.3` | **`2,653.4`** | **`+5.49%`** | **`+25.71%`** |
| **`pp32k` (`tok/s`)** | `1,918.3` | `2,552.4` | **`2,689.6`** | **`+5.38%`** | **`+40.21%`** |
| **`agent_first_s` (`20.3K` tok)** | `9.60 s` | `8.63 s` | **`8.10 s`** | **`-0.53 s` (`1.07×`)** | **`-1.50 s` (`1.19×`)** |
| **`agent_next_s` (`20K` shared root)** | `0.23 s` | `6.91 s` *(3,700 reused)* | **`0.42 s`** *(19,929 reused)* | **`16.5×` faster (`-6.49 s`)** | `~0.19 s` gap *(zero-borrow P3)* |

### 3.2 `code.py` (`--seeds 2`, 6 coding workloads) & `seeds.py` (`--seeds 2`, 5 workloads)

| Suite / Task | `mi50-ruby Q6` | `Strata Q4-21` | **`Strata Q4-22`** | Q4-22 vs Q4-21 | Q4-22 vs Ruby Q6 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`code.py` ALL (`10,218` tok)** | `156.9` | `313.4` | **`337.0`** | **`+7.53%`** | **`2.15×`** |
| `code.py`: `module` / `bugfix` / `typescript` | `145.8` / `203.6` / `171.9` | `273.8` / `458.0` / `383.1` | **`292.3` / `481.1` / `417.5`** | `+6.76%` / `+5.04%` / `+8.98%` | `2.00×` / `2.36×` / `2.43×` |
| `code.py`: `tests` / `toolcall` / `sql` | `155.6` / `192.6` / `141.4` | `310.6` / `362.4` / `290.0` | **`324.4` / `372.9` / `328.6`** | `+4.44%` / `+2.90%` / `+13.31%` | `2.08×` / `1.94×` / `2.32×` |
| **`seeds.py`: `chat`** | `115.0` | `176.7` | **`185.9`** | **`+5.21%`** | **`1.62×`** |
| **`seeds.py`: `dutch`** | `105.8` | `141.0` | **`150.4`** | **`+6.67%`** | **`1.42×`** |
| **`seeds.py`: `code`** | `145.3` | `277.0` | **`301.8`** | **`+8.95%`** | **`2.08×`** |
| **`seeds.py`: `edit`** *(exact hash `a5b707674f`)* | `179.9` | `434.7` | **`467.3`** | **`+7.50%`** | **`2.60×`** |
| **`seeds.py`: `think`** | `108.0` | `163.1` | **`180.4`** | **`+10.61%`** | **`1.67×`** |

Source JSONs: [`mi50_engine/ruby_sc117_q6_hostkv_code.json`](mi50_engine/ruby_sc117_q6_hostkv_code.json), [`mi50_engine/strata_sc117_q6_code.json`](mi50_engine/strata_sc117_q6_code.json), [`mi50_engine/q4_22_q6_code.json`](mi50_engine/q4_22_q6_code.json), [`mi50_engine/ruby_sc117_q6_hostkv_seeds.json`](mi50_engine/ruby_sc117_q6_hostkv_seeds.json), [`mi50_engine/strata_sc117_q6_seeds.json`](mi50_engine/strata_sc117_q6_seeds.json), [`mi50_engine/q4_22_q6_seeds.json`](mi50_engine/q4_22_q6_seeds.json).

---

## 4. Untimed `41K / 200K` Prefill Paired A/B (`41,447` & `200,341` prompt tok + `128` gen)

Baseline values from Stage Q4-21 [`pf_untimed_summary.json`](../2026-12-27-mi50-stage-q4-21/prefill_ab/pf_untimed_summary.json); Stage Q4-22 HTTP wall times from `prefill_ab/*.json` and engine prefill rates / free VRAM from server logs (`bench_pf_32k_150k.py`).

| Arm (`UD-Q6_K_XL`) | Free VRAM | 41K Engine `tok/s` (Q4-21 → **Q4-22**) | 41K HTTP Wall (Q4-21 → **Q4-22**) | 200K Engine `tok/s` (Q4-21 → **Q4-22**) | 200K HTTP Wall (Q4-21 → **Q4-22**) | JSON |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`q6-512k` FP16 96K** (default) | `915 MiB` *(post-graph)* | `2,597.0` → **`2,731.0`** (`+5.16%, -0.78 s`) | `16.668 s` → **`15.779 s`** (`-0.89 s`) | `2,472.2` → **`2,585.0`** (`+4.56%, -3.54 s`) | `81.999 s` → **`78.509 s`** (`-3.49 s`) | [`prefill_ab/pf_q6_fp16.json`](prefill_ab/pf_q6_fp16.json) |
| **`q6-512k-i8` INT8 192K** (default) | `953 MiB` *(post-graph)* | `2,679.2` → **`2,810.7`** (`+4.91%, -0.72 s`) | `16.211 s` → **`15.444 s`** (`-0.77 s`) | `2,596.9` → **`2,716.8`** (`+4.62%, -3.40 s`) | `77.993 s` → **`74.625 s`** (`-3.37 s`) | [`prefill_ab/pf_q6_i8.json`](prefill_ab/pf_q6_i8.json) |
| **`q6-512k-i8` + `TURBO_PREFILL=1`** | `953 MiB` *(post-graph)* | `3,124.8` → **`3,144.9`** (`+0.64%`, 0 reg) | `13.990 s` → **`13.905 s`** (`-0.09 s`) | `3,061.8` → **`3,068.3`** (`+0.21%`, 0 reg) | `66.390 s` → **`66.209 s`** (`-0.18 s`) | [`prefill_ab/pf_q6_i8_turbo.json`](prefill_ab/pf_q6_i8_turbo.json) |

Script archived at [`scripts/bench_pf_32k_150k.py`](scripts/bench_pf_32k_150k.py).

---

## 5. Per-Pillar Isolated Ablations & Clean No-Go Records

### 5.1 Pillar 1 (`0c7290031`) — Qwen4 Multi-System Root Checkpointing
- **Bug**: Qwen4's `chat_template.jinja` emits two consecutive `<|im_start|>system` blocks (Turn 0: `effort + tools`; Turn 1: actual `system` prompt). Legacy `generate.cpp` broke on the first `<|im_start|>` (`3,700` tok with tools, `~12` tok without tools `< 2048` min -> dead root cache), and when `root_at=19,930 > prompt_cache_every=16,384`, the periodic `16,384` checkpoint occupied pinned `checks[0]`, leaving the real root at `checks[1]` exposed to `conv_cache` eviction on later turns once `checks.size() > --prompt-cache`.
- **Isolated `:8089` verification (pre-P3)**:
  - `prefill.py` 20K Agent: `conv 2/3` **`19,929` reused + `335–337` read = `0.61–0.63 s`** (vs `6.91 s` baseline, **11.5× faster**; later cut to **`0.42 s`** / **16.5×** with Pillar 3).
  - No-tools 3K system prompt: `STRATA_PROMPT_CACHE_MULTI_SYS=1` **`3,126` reused + `112` read = `0.37 s` (`357 ms`)** vs opt-out `=0` **`0` reused + `3,238` read = `1.61 s` (`1,601 ms`)**.

### 5.2 Pillar 3 (`912d80afa`) — Short-Prompt Prefill Fixed-Tax Elimination
- **Root Cause**: Streamed-KV `take_stage()` unconditionally carved `q0.n_pages = 131,072` pages (`CTX=512K`, `page_size=4`) = `1,024 MiB` (`426` Q6_K expert slots) inside the borrowed prefill region on every prompt, adding `+107..+123 ms` PCIe `refill()` + `+27..+51 ms` GPU `wait copy` = `+134..+174 ms` pure waste even when `100%` of KV fits in VRAM.
- **Isolated `:8089` paired A/B (`q6-512k`, `LAZY=0 SHORT_OWN=0` → default `1/1`, [`probes/p3_q6_on_prefill.json`](probes/p3_q6_on_prefill.json))**:
  - `440 tok` (warm): `479 → 300 ms` (`918 → 1,466 tok/s`, **`+59.7%`**, `597 → 0` lent, `149.4 → 0 ms` refill).
  - `1,651 tok`: `985 → 700 ms` (`1,676 → 2,360 tok/s`, **`+40.8%`**, `767 → 0` lent; `prefill.py pp1k 1,665.8 → 2,366.1 tok/s`, **`+42.0%`** pre-P4B).
  - `6,497 tok`: `2,810 → 2,684 ms` (`2,312 → 2,421 tok/s`, **`+4.7%`**, `1,277 → 861` lent `-416`, `318.5 → 222.4 ms` refill).
  - `105K → 10K` rewind (`STRATA_KV_RESTORE_PREWARM=0`): `103,756 tok` (`2,623` KV misses) → `9,732 tok` (`ensure_direct_kv_resident` re-warms non-identity `ctl[1] != -1` slots and restores `ctl[1] == -1` → `100.00%` VRAM hit, 0 errors).
  - `q5-prod` (`P=2`, `48K` res): `short_own` cleanly skipped (`1,019 MiB` free `>= 800 MiB`); Lever 3A alone cuts `1,651 tok` to `792 ms` (`2,084 tok/s`, **`+22.8%`**).

### 5.3 Pillar 2B (`b75ce42bd`) — Native `gfx906` R23 VRAM Kernargs & L2 Code Prefetch
- **4-Arm Probe v2 Ablation (`q6-512k`, `:8089` `seeds.py --seeds 2`, `16.0 MiB` byte-ring)**:
  - `OFF` ([`probes/srv_off_seeds.json`](probes/srv_off_seeds.json)): `chat 172.3, dutch 135.2, code 282.8, edit 434.2, think 164.3` | Engine agg `190.35 tok/s`, `11.837 ms/rnd`.
  - `KARG=1` ([`probes/srv_karg_only_seeds.json`](probes/srv_karg_only_seeds.json)): `chat 180.8, dutch 151.2, code 291.7, edit 454.1 (+4.58%), think 173.2` | Engine agg `201.96 tok/s (+6.10%)`, `11.269 ms/rnd (-0.568 ms)`.
  - `CODE=1` ([`probes/srv_code_only_seeds.json`](probes/srv_code_only_seeds.json)): `chat 176.0, dutch 147.1, code 275.5, edit 449.7 (+3.57%), think 170.0` | Engine agg `197.89 tok/s (+3.96%)`.
  - `KARG+CODE` ([`probes/srv_karg_code_seeds.json`](probes/srv_karg_code_seeds.json)): `chat 184.0, dutch 146.7, code 276.7, edit 468.5 (+7.90%), think 181.3` | Engine agg `203.40 tok/s (+6.86%)`, `11.015 ms/rnd (-0.822 ms, -6.94%)`.
- **Native Integrated Verification (no `LD_PRELOAD`, [`probes/p2b_off_seeds.json`](probes/p2b_off_seeds.json) → [`probes/p2b_on_seeds.json`](probes/p2b_on_seeds.json))**:
  - `chat 171.5 → 190.1 (+10.8%)`, `dutch 135.7 → 143.8 (+6.0%)`, `code 273.1 → 293.4 (+7.4%)`, `edit 443.2 → 457.4 (+3.2%, same hash a5b707674f)`, `think 165.9 → 174.6 (+5.2%)`.
  - Engine agg: **`190.34 → 202.59 tok/s (+6.44%)`**, **`11.897 → 10.816 ms/rnd (-1.081 ms, -9.09%)`**, warmup `T2..T8`: `9 10 10 12 13 13 14 → 8 9 10 11 12 12 13 ms`, `n_vram=99.62%` (`3,254,543 / 3,266,873`), `n_stub=98.67%` (`3,223,391`), `ring_full=0` on all decode queues, `window_mib=16.0 MiB`.

### 5.4 Pillar 4B (`343ddafde`) — Zero-LDS SGPR `Q8_0` `SoA64` Prefill GEMM
- **Parity + Microbench (`gfx906_dense_q8_gemm_parity`)**: `0` failures, `bit_diff=0`, `pad_bad=0`, `T=8192`: `attn_qkv/q 36.1 TOP/s (+20.3%)`, `attn_gate 35.9 TOP/s (+20.9%)`, `ssm_out/attn_out 33.4 TOP/s (+15.2%)`.
- **Isolated `:8089` `q6-512k` paired A/B (`STRATA_PREFILL_TIMING=1`, `SGPR=0 → 1`)**:
  - `1,647 tok`: `745.1 → 722.9 ms` (`2,211 → 2,278 tok/s`, `+3.07%`)
  - `6,526 tok`: `2,681 → 2,575 ms` (`2,434 → 2,535 tok/s`, `+4.14%`)
  - `25,979 tok`: `10,162 → 9,764 ms` (`2,557 → 2,661 tok/s`, `+4.07%`)
  - **`40,503 tok`**: `15,704 → 15,065 ms` (**`2,579 → 2,689 tok/s`, `-639 ms, +4.25%`**; `gdn 2,367 → 1,968 ms [-16.9%]`, `qsa proj 735 → 625 ms [-15.0%]`, `gdn out 732 → 619 ms [-15.4%]`).
  - `hc_upmix` (`8192×256`) intentionally kept on fused `gfx906_hc_upmix_q8_64x64_kernel` to avoid an extra `8192 × T × 4` B HBM round-trip.

### 5.5 Clean No-Go Findings (Zero Regression Code Merged)
1. **Pillar 2A (`ROC_ACTIVE_WAIT_TIMEOUT` / `HSA_ENABLE_INTERRUPT=0`)**: [`probes/p2a_aw_off_seeds.json`](probes/p2a_aw_off_seeds.json) vs [`probes/p2a_aw_2000_seeds.json`](probes/p2a_aw_2000_seeds.json) — `edit` s2 `1,121 vs 1,121 ms` (`17.516 vs 17.516 ms/rnd`, `0.000 ms` delta), `code` s2 `1,733 vs 1,731 ms` (`-0.018 ms`), CLI `dflash2` `1.545 vs 1.540/1.547/1.548 ms/rnd`. Strata's HIP Graphs only sync twice per round, leaving zero active-wait leverage.
2. **Pillar 4A (`gfx906_gdn_chunk` vs Stage Q4-9 `gdn_rec_gfx906`)**: Existing `gdn_rec_gfx906` (`2.95 ms @ T=4096` `q4_lite`, `3.08 ms` `flash_next`, `115 VGPR`, `0 B` spill) already beats `mi50-ruby`'s sequential FP32 `k_gdn_pf_scan_c9` (`~3.43 ms` scaled incl. norm) via `v_dot2_f32_f16` + fused RMSNorm. Tested 8-way col-split 1-Wave64 (`256 > 240` SIMDs Pigeonhole cliff + `8×` `K/Q/TP` traffic → `+56..62%` slower) and `512T` cross-phase prefetching (`115/128` VGPR cliff → `104 B` spill, `+23..25%` slower). All 3 standalone files cleanly reverted.
3. **Pillar 5 (`Q6_K` `T=2..8` decode & safe HC decode vs `R25_ASM`/`R27_HC`)**: ISA audit of `iq_kernels.cu.o` & `fused_gr.cu.o` proved `gfx906_moe_{gu,down}_soa64_kernel<14,true>` (`0 flat_load`, `0 B` spill, `vgpr=58–64`, `sgpr=98–100`) already hits **`833.7 GB/s` (95.1% HBM2 peak)** on `Q6_K` Down; `R25_ASM` is single-token-per-CTA Down-only on Ruby's incompatible R11 layout; `R27_HC` uses disqualified `G9_R6_HC` unbounded cross-CTA spin-wait + lossy `Q8_1` HC activations (`nt<=3`, `Q4_E==2048`). Combined safe ceiling (`~0.10–0.22 ms/rnd`) sits below the `>= -0.30 ms/rnd` gate.
