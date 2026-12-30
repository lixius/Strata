# Stage Q4-25 Summary — UTF-8 Byte-Equivalent Token-ID Prefix Alignment, Rolling Mid-Decode GDN Checkpoints, and Mid-Line Qwen4 `ToolMarkupHold` (`2026-12-30`)

## 1. Root-Cause Diagnosis (`13:25–13:34` Alma Session)

1. **Undeclared `Edit` Tool-Name Hallucination & Mid-Line `<tool_call>` Leak**:
   - In an `8m 38s` (`48,940`-token) `XHigh` thinking turn on a 1,850-line Three.js voxel `index.html`, Qwen4-35B-A3B decided in its reasoning (`"Add via edit. Let me edit the file: ... Two small edits."`) to call Claude Code's `Edit` tool even though Alma declared only `{Read, Write, run_script, ...}`, emitting `...save it to disk, and check it.<tool_call> <function=Edit> ...` on the **same line** without a leading newline (and two `/* lights */` parameters that Alma's Markdown renderer formatted as `*italic*`).
   - Teacher-forced `LP` logprob probe right at `...and check it.<tool_call> <function=` (`raw_fn_logprob_ab.json`, `12,694` prompt tokens) and 62.5K multi-seed A/B (`fast_prod.json` vs `ref_fp16.json`) confirmed **`gfx906` fast kernels do NOT increase `Edit` probability**:
     - `fast_prod` (`STRATA_DENSE_I8=1`, all `gfx906` fast kernels): `run` `-0.0625` (`93.94%`), `Write` `-3.3800` (`3.40%`), `Edit` **`-9.3644` (`0.0086%`)**;
     - `ref_fp16` (`STRATA_DENSE_I8=0`, pure FP16/FP32 reference): `run` `-0.1411` (`86.84%`), `Write` `-3.1221` (`4.41%`), `Edit` **`-6.9988` (`0.0913%`)**.
   - `ToolMarkupHold` / `dead_markup_tail` previously required `_line_start` before `<tool_call>`, missing Qwen4's strict template (which renders `{{ content }}<tool_call>` with no `\n`).
2. **49K / 30K Full-Reply Rewind to `turn_at` (`reused=38,463` / `88,631`)**:
   - When a client returns non-empty `reasoning_content` (`170,000+` chars) with any 1-char edit/normalization, whole-message `_encode_with_exact_reply` (`ck = (prev_prompt, prev_plain, sig)`) misses and re-runs canonical BPE across the entire 49K-token reply, diverging on `temp=1.0` non-canonical sampled BPE splits (`"+p"+"el"` vs `"+"+"pel"`) or Jinja `| trim` tag whitespace; meanwhile C++ `generate.cpp` took `0` checkpoints during decode, forcing a full rewind to `turn_at`.

## 2. Architecture Implemented (100% Stateless API Compliant — Zero Payload Tampering)

- **Layer 1 — Server-Side Retokenization-Drift-Free UTF-8 Byte-Equivalent Prefix Reuse (`STRATA_BYTE_PREFIX_ALIGN=1`)**:
  - `terminal/serve/byte_prefix_align.py` (`BytePrefixCache`), integrated in `terminal/serve/server.py`: aligns cached token-ID sequences against the client's rendered prompt UTF-8 bytes at C-slice speed, bridging only interior Jinja `| trim` / `OutputParser` structural whitespace around `<think>`, `</think>`, `<tool_call>`, `<|im_end|>` (rolling back any dangling bridge if 0 tokens match after it), enforcing special/control vs `plain` (`#537`) safety, verifying exact pre-tokenizer piece stability (`split_fn(prompt[char_k:w1]) == pieces[idx:]`), and BPE-encoding strictly the client's uncached suffix (**never** overwriting or stuffing back client-edited/cleared text).
- **Layer 2 — Mid-Line Qwen4 `<tool_call>` `ToolMarkupHold` & `dead_markup_tail`**:
  - `terminal/serve/server_parts/core.py`: allows `<tool_call>` outside triple-backtick fences and inline backticks to hold and auto-retry mid-line when followed by call syntax (`<`, `{`, ```` ``` ````, `function=`) or cut off at end-of-reply, while releasing mid-line prose (`"<tool_call> opens a block"`) immediately.
- **Layer 3 — Engine Rolling Mid-Decode GDN Checkpoints (`STRATA_DECODE_CKPT_INTERVAL=16384`, `STRATA_DECODE_CKPT_KEEP=3`)**:
  - `engine/include/strata/program/decode_ckpt.hpp` + `engine/src/program/generate.cpp`: saves rolling `mid_decode=true` running-state checkpoints (`~14.6 ms` each, `0` KV copy) in both solo/`STRATA_BATCH_DIRECT_SLOT=1` decode and multi-slot `batch_step`, managed in a separate ring that **never evicts `root_at`, periodic prompt checkpoints, `pinned`, or `turn_at`**, skips redundant full-KV snapshot parking on mid-decode in-place rewind, retires automatically once superseded by the next turn's normal checkpoint, and trims excess `mid_decode` anchors on snapshot park/spill for 100% `.session` backward compatibility.

## 3. Verification & Paired A/B Gates (`q6-p2-512k` BF16, `CONV_SPILL_MIB=0`)

- **ELF 0-Spill Gate**: Dual-geometry (`build-q4lite-mi50` + `build-flash-next-mi50`) **`50/50` groups `0 B` spill PASS**.
- **Unit & Parity Tests**: `decode_ckpt_test` PASS, `batch_direct_slot_test` (`853/853` PASS), `mmvq_multi_parity` & `native_grouped_parity` (`0` failures), Python `serve` tests (`test_byte_prefix_align`, `test_tool_markup_retry`, `test_qwen4_template`, `test_parser_think_end_quotes` `47/47` PASS).
- **`:8089` Real-GPU E2E (`e2e_p2_results.json`)**:
  - `STRATA_EXACT_REPLY_CACHE=0` + `temp=1.0` `3,119`-token thinking + tool call -> Turn 2A reused **`3,709 / 3,726` tokens in place (`0 copy`, fresh read `17` tokens)**.
  - Mid-decode checkpoints saved in **`14.5–14.8 ms`**; client tail edit (`CLIENT_EDIT_ANCHOR_9481`) rewound **in place (`0 KV copy`, `0` redundant park)** to the `+2048` mid-decode checkpoint and echoed `CLIENT_EDIT_ANCHOR_9481` (`zero_tampering_verified: true`).
  - Streaming mid-line tool call emitted `0` leaked XML tags (`leaked_xml_in_content: false`).
- **Paired A/B Benchmarks vs `strata.last_good` (`d23c49c7e`)**:
  - `short24` (`24×256`, `temp=1.0`): `11.93 → 11.71 ms/rnd` (**`-1.79%`**), `219.40 → 216.03 tok/s`, `acc 56.96% → 56.96%`
  - `long8` (`8×18K`, `temp=1.0`): `13.23 → 13.04 ms/rnd` (**`-1.48%`**), `203.92 → 206.45 tok/s` (**`+1.24%`**), `acc 58.43% → 61.31%`
  - `suite7` (`7 reqs, 3306 tok`): `14.52 → 14.09 ms/rnd` (**`-2.93%`**), `acc 69.29% → 69.58%` (`code_py` `309.9`, `json_edit` `387.9`, `think_math` `371.2`, `30K pp` `2,719.2`, `agent_t3_greedy` `287.0 tok/s`)
