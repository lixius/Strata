# Stage Q4-24 Summary — Per-Slot M-RoPE Device Slices (`STRATA_SLOT_MROPE=1`) & Zero-Drain Concurrent Multimodal `P=2` (`2026-12-30`)

## 1. Root Cause & Architecture

Under real dual-stream (`P=2`) production load on `:8082` (`--preset q6-p2-512k`), when one slot entered an ultra-long `<think>` chain (`66,056+` generated tokens over `385+ s`) and a multimodal turn (`BGENI`, conversation history containing an image) arrived on the idle second slot, Stage Q4-23's single-table M-RoPE safety barrier (`while (batch_on()) batch_step();`) forced the multimodal request to wait until the long-thinking slot finished before rewriting CUDA/HIP's single `d_mrope` table.

Stage Q4-24 eliminates this head-of-line blocking completely (`STRATA_SLOT_MROPE=1` default ON, `=0` opt-out fallback):

1. **Contiguous `[1 + batch_slots][max_cells][3]` per-slot M-RoPE device slices (`+12 MiB` VRAM for `P=2, CTX=512K`)**:
   - Slice `0` (`offset = 0`) is reserved for prompt prefill (`Prefill::run`) and non-batch solo windows.
   - Each batch slot `b` (`0 .. batch_slots - 1`) owns Slice `b + 1` at cell offset `(b + 1) * (max_context + 64)`.
   - On `q6-p2-512k`, free VRAM after full model + graph load moves from `1,269 MiB` to `1,257 MiB` (`-12 MiB`), preserving the full `1,536`-token (`415 MiB`) `short_own` scratch and leaving **`841 MiB` (`>= 800 MiB` redline)** free.
2. **Zero-VGPR, zero-graph-recapture per-slot RoPE indexing across `Verifier`, `QSA Indexer`, and `MtpDrafter`**:
   - `Verifier::stage_batch` offsets `h_pos_` (`pos_q`, `pos_k`, `pos_i`) by `(rows[t] + 1) * mrope_slot_stride_` while keeping `h_step_` and `h_commitb_` at exact sequence cell indices `pos[t]`. Because `mrope_pos(tab, pos, pair)` already indexes `tab[(size_t) pos * 3 + pair % 3]`, all `Q`, `K`, `q_idx`, fused `q_post`, and early KV prefetch RoPE kernels read each row's dedicated M-RoPE slice with **zero device instruction or VGPR changes**.
   - `QsaIndexerGroups` and `QsaIndexerCommitGroups` carry per-group scalar `uint32_t mtab_off[kWindowMaxT]` (`(slot + 1) * stride * 3`), and per-slot fallback / deferred commit calls pass optional `mtab_off` into `native_qsa_indexer_append[_steps]`.
   - `MtpDrafter` supports `set_mrope_cell_offset` for `--batch-mtp` per-slot drafters (`h_pos_` and `h_bm_pos_`).
3. **7-microsecond HBM2 `sync_slot_mrope` with physical `slot_mrope_identity` tracking**:
   - `slot_mrope_identity[b]` lives outside `BSlot` (immune to `sl = BSlot{}` resets) and tracks whether physical VRAM Slice `b + 1` holds the identity table. Pure-text -> pure-text requests copy `0 B`; multimodal requests or multimodal -> text transitions copy `6 MiB` from Slice `0` to Slice `b + 1` via device-to-device HBM2 `cudaMemcpy` (`~7 us`) on `rebind_direct_slot`, `copy_to_slot`, and `copy_slot_to_slot`, without touching any actively decoding sibling slot.

---

## 2. Quality Gates

- **Dual-geometry builds & `elf-audit-gfx906.py` (`0 B` spill gate)**:
  - `build-q4lite-mi50` (`q4_lite`): **50/50 protected kernel groups `0 B` spill PASS**.
  - `build-flash-next-mi50` (`flash_next`): **50/50 protected kernel groups `0 B` spill PASS**.
- **Unit & GPU Parity Tests**:
  - `batch_direct_slot_test`: **`853 passed, 0 failed`**.
  - `mmvq_multi_parity`: **`0 diff PASS`**.
  - `native_grouped_parity`: **`0 failures PASS`**.
  - Full Stage Q4-23 8-check multimodal & sibling-chat cache regression (`verify_multimodal_direct_slot_cache.py`): **`8/8 PASS`**.

---

## 3. Isolated `:8089` Concurrent Long-Decode + `BGENI` Verification (`verify_slot_mrope_concurrent.py`)

| Check (`--parallel 2`, `CONV_SPILL_MIB=0`) | Stage Q4-23 (`mrope_base`) | **Stage Q4-24 (`mrope_new`)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Total concurrent M-RoPE checks** | `2 / 4` | **`4 / 4 (100% PASS)`** | Zero head-of-line blocking |
| **Check 1: `BGENI` Turn 1 while sibling slot decodes 1,024 tok (`~7.55 s`)** | TTFT `3,063.3 ms` (wall `3,715.5 ms`) | **TTFT `543.4 ms` (wall `1,296.0 ms`, finishes `4.79 s` early)** | **`5.64×` faster TTFT** (`>700×` vs 66K long think) |
| **Check 2: `BGENI` Turn 2 (`3,049 / 3,082` reused) during 1,024-tok decode (`~6.26 s`)** | TTFT `2,896.9 ms` (wall `3,232.0 ms`) | **TTFT `352.4 ms` (wall `724.1 ms`, finishes `5.15 s` early)** | **`8.22×` faster TTFT / `4.46×` faster wall** |
| **Check 3: Dual concurrent multimodal (`336×112` wide + `224×224` square)** | `true / true` | **`true / true`** | Bit-exact greedy match vs solo |
| **Check 4: Subsequent pure-text identity reset on both slots** | `true / true` | **`true / true`** | Bit-exact greedy match vs solo |

---

## 4. Paired A/B Benchmarks (`:8089`, `q6-p2-512k` BF16, `CONV_SPILL_MIB=0`)

| Suite | Stage Q4-23 (`last_good`) | **Stage Q4-24 (`candidate`)** | Delta |
| :--- | :---: | :---: | :---: |
| **`short24`** (`24×256`, `temp=1.0, top_p=0.95`) | `218.09 tok/s` \| `11.82 ms/rnd` (`57.15%`) | `214.83 tok/s` \| **`11.83 ms/rnd`** (`55.90%`) | `+0.09% ms/rnd` (no latency regression) |
| **`long8`** (`8×18K`, `temp=1.0, top_p=0.95`) | `219.95 tok/s` \| `13.34 ms/rnd` (`65.12%`) | `200.84 tok/s` \| **`13.23 ms/rnd`** (`57.63%`) | **`-0.85% ms/rnd`** |
| **`suite7`** (`4 greedy + zh_t07 + 30K Agent`, `keys=T/T/T`) | `287.78 tok/s` \| `14.18 ms/rnd` (`pp 2,717.9`) | **`286.21 tok/s`** \| `14.42 ms/rnd` (**`pp 2,719.3`**, `keys=T/T/T`) | `-0.55% tok/s` (all greedy & 30K keys exact) |
