# Stage Q4-23 Summary — Multimodal Direct-Slot KV Cache, Sibling-Chat Supersede Protection & Concurrent M-RoPE Isolation (`2026-12-30`)

## 1. Root Cause & Full-Stack Cache Audit (8 Fixes)

Live production diagnosis on `:8082` (`--preset q6-p2-512k`, `SC117 UD-Q6_K_XL` + `BF16` Engram + `P=2` + `STRATA_BATCH_DIRECT_SLOT=1`) identified why conversations dropped KV cache once an image entered history (`GENI`) and uncovered seven additional cache hazards across C++ slot management, RAM/SSD conversation cache eviction, and Python `serve/server.py`:

1. **Multimodal (`GENI`/`BGENI`) full-stack slot & RAM/SSD conversation cache (`STRATA_SLOT_IMG_CACHE=1` default ON, `=0` opt-out)**:
   - `batch_direct_slot::plan_egress(..., allow_slot_images)` now retains live KV & checkpoints on slot completion when `STRATA_SLOT_IMG_CACHE!=0`.
   - `BSlot` tracks `std::vector<ImgKey> imgs`; slot lookup matches `(sl.ids, sl_imgs)` and `(ckpt.ids, ckpt.imgs)` via `ConversationCache::starts_with`, and `park_slot(b)` parks multimodal slots into RAM `ConversationCache` and the 200 GiB persistent SSD `ConversationSpill` tier.
2. **CUDA/HIP single `d_mrope` active-slot concurrency guard**:
   - Because CUDA/HIP shares one per-GPU `d_mrope` table (`[max_cells][3]`), admitting a `GENI`/`BGENI` or resetting `!mrope_identity` while another slot is actively decoding now drains active batch steps first (`batch_on() && (geni || !mrope_identity || active_has_img)`), with zero drain for concurrent pure-text `P=2`.
3. **Solo `STRATA_BATCH_DIRECT_SLOT=1` `DONE slot=<direct_slot>` -> `serve/server.py` `slot_held` sync**:
   - Engine appends `slot=<direct_slot>` on `DONE`; `server.py` updates `self.slot_held[dslot]` and `self.slot_used[dslot]` (including early EOS generator close in `finally:`), activating `SIDE_REQUEST_MIN=2048` side-request protection (preventing 844-token title/summary requests from evicting 131K chats) and 0-copy slot affinity.
4. **Multimodal `<|image_pad|>` stripping in `_remember_reasoning` & `<|vision_end|>` matching in `_reasoning_for` (`#10018`)**:
   - Stripping 1K–4K `<|image_pad|>` tokens before decoding the 160-token `ctx_tail` window preserves user text preceding a trailing image (and handles image-only turns ending in `<|vision_end|>`), keeping `STRATA_RESTORE_REASONING=1` and `EXACT_REPLY_CACHE=1` intact when OpenAI clients strip `reasoning_content` on follow-up turns.
5. **Image-aware & per-slot `ConversationKvReuse`**:
   - `ConversationKvReuse` now records `imgs` and `slot`, clamping retained host-KV reuse strictly before any diverging image hash (even when two distinct images share identical dimensions and `<|image_pad|>` token counts) and enabling retained KV byte reuse across per-slot `park_slot` transitions.
6. **`CheckpointSlotInPlace` `reply_replaced` / `pin_sibling` / `rewind_skip` / `park_worth` parity**:
   - Regenerating or editing the last turn on a `batch_direct_slot` slot now skips parking redundant multi-GB dead-reply snapshots and pins shared roots cleanly.
7. **Mid-prefill cancel checkpoint preservation under `STRATA_BATCH_DIRECT_SLOT=1`**:
   - Cancelling a long prefill preserves already-captured `root_at` and periodic checkpoints on `bs[direct_slot]` (including multimodal `keep_cancelled`) and reports the real `logged_checks_n` count instead of `0 checkpoints`.
8. **Sibling-chat false supersede fix in `conversation_rewritten_tail_held` (RAM + 200 GiB SSD)**:
   - Added `l >= deepest_len` guard to `conversation_rewritten_tail_held` (`conversation_cache.hpp`), which is shared by RAM `ConversationCache::drop_superseded` and persistent SSD `ConversationSpill::superseded_by`. Previously, sibling chats sharing a long system+tools prompt (`root_at >= 75%` of total chat length) matched `p = root_at` and falsely deleted parked sibling conversations from both RAM and SSD.

---

## 2. Build, ELF Audit, Unit Tests & GPU Parity Gates

- **Dual-geometry builds & `elf-audit-gfx906.py` (`0 B` spill gate)**:
  - `build-q4lite-mi50` (`q4_lite`): **50/50 protected kernel groups `0 B` spill PASS**.
  - `build-flash-next-mi50` (`flash_next`): **50/50 protected kernel groups `0 B` spill PASS**.
- **Unit & GPU Parity Tests**:
  - C++: `batch_direct_slot_test` (`839/839`), `conversation_cache_test` (`14,436+` checks), `conversation_spill_test`, `conv_cache_test`, `root_boundary_test`, `reply_branch_test` (`16/16`), `message_boundary_test`, `conversation_snapshot_test`, `conversation_validation_test` — **all PASS**.
  - Python `serve`: `test_restore_reasoning`, `test_slot_alloc`, `test_parallel.PickSlot`, `test_parallel.BatchDraftCounters` — **31/31 PASS**.
  - GPU parity: `mmvq_multi_parity` (**0 diff PASS**), `native_grouped_parity` (**0 failures PASS**).

---

## 3. End-to-End Multimodal & Sibling-Chat Verification (`:8089`, `P=2`, `CONV_SPILL_MIB=0`)

Script: `verify_multimodal_direct_slot_cache.py` (`mm_base.json` vs `mm_new.json`):

| Check | `strata.last_good` (`2d736c0d5`) | **Stage Q4-23 (`mm_new`)** | Speedup / Result |
| :--- | :---: | :---: | :---: |
| ** checks passed** | `1 / 8` | **`8 / 8 (100%)`** | **All invariants PASS** |
| **Turn 2 multimodal reuse (stripped `reasoning_content`)** | `0 / 4,090` reused (`2,053.0 ms`) | **`4,060 / 4,090` reused (`30` fresh, `300.5 ms`)** | **`6.83×` faster** |
| **Turn 3 multimodal reuse** | `0 / 4,166` reused (`2,176.2 ms`) | **`4,145 / 4,166` reused (`21` fresh, `364.1 ms`)** | **`5.98×` faster** |
| **Server `slot_held[0]` sync after solo `GENI`** | `0` tokens | **`4,252` tokens** | Side-request protection active |
| **Distinct 224×224 image (`img_b`) same grid** | `0 / 3,910` reused | **`3,829 / 3,910` reused** | System prompt reused, post-image KV isolated |
| **Turn 4 restore after parking across sibling Chats B/C/D** | `0 / 4,284` reused (`2,517.6 ms`) | **`4,252 / 4,282` reused (`30` fresh, `433.3 ms`)** | **`5.81×` faster** (no false sibling supersede) |
| **Regenerate Turn 4 (`reply_replaced` rewind)** | `3,829 / 4,284` reused (`714.3 ms`) | **`4,278 / 4,282` reused (`4` fresh, `266.0 ms`)** | **`2.69×` faster** (`reply_replaced` skip active) |
| **Concurrent `GENI` + pure-text `GEN` M-RoPE greedy parity** | `true / true` | **`true / true`** | Bit-exact greedy match vs solo |

---

## 4. Paired A/B Benchmarks (`:8089`, `q6-p2-512k` BF16, `CONV_SPILL_MIB=0`)

| Suite | `strata.last_good` (`2d736c0d5`) | **Stage Q4-23 (`candidate`)** | Delta |
| :--- | :---: | :---: | :---: |
| **`short24`** (`24×256`, `temp=1.0, top_p=0.95`) | `218.70 tok/s` \| `11.85 ms/rnd` (`acc 57.22%`) | `216.25 tok/s` \| **`11.74 ms/rnd`** (`acc 57.24%`) | `-1.12% tok/s` \| **`-0.95% ms/rnd`** |
| **`long8`** (`8×18K`, `temp=1.0, top_p=0.95`) | `205.52 tok/s` \| `13.22 ms/rnd` (`acc 59.28%`) | **`209.47 tok/s`** \| `13.41 ms/rnd` (`acc 59.52%`) | **`+1.92% tok/s`** \| `+1.48% ms/rnd` |
| **`suite7`** (`4 greedy + zh_t07 + 30K Agent`, `keys=T/T/T`) | `278.19 tok/s` \| `14.22 ms/rnd` (`pp 2,722.2`) | `266.57 tok/s` \| **`13.87 ms/rnd`** (`pp 2,720.9`, `agent_t3 287.8`) | **`-2.41% ms/rnd`** (`keys=True/True/True`) |
