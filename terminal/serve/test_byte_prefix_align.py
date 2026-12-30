"""serve/test_byte_prefix_align.py - Unit & integration tests for retokenization-drift-free UTF-8 byte-equivalent
token-ID prefix alignment (`STRATA_BYTE_PREFIX_ALIGN=1`).

Verifies:
  1. Non-canonical sampled BPE splits (`"+p"+"el"` vs `"+"+"pel"`, `" " + "\\n\\n"` vs `" \\n\\n"`) are preserved across
     multi-turn agent loops even when `_encode_with_exact_reply` is disabled or misses.
  2. Qwen4 Jinja `| trim` structural whitespace around `<think>`, `</think>`, `<tool_call>`, parallel `</tool_call>\\n<tool_call>`,
     and `<|im_end|>` aligns without rewinding.
  3. Zero tampering with client payloads:
     - When a client edits or truncates `reasoning_content` mid-way (e.g. at token 300 of 400), all matching prefix
       non-canonical token IDs before the edit are preserved, the cut backs off cleanly to a pre-tokenizer boundary,
       and the edited suffix is encoded strictly from the client's text (`decode(result_tail) == client_tail`).
     - When a client intentionally clears `reasoning_content` (`""` with `STRATA_RESTORE_REASONING=0`), cached thinking
       tokens are NEVER stuffed back in.
  4. Special/control token class safety (#537):
     - Special `</think>` / `<|im_end|>` tokens never match inside `plain` literal spans.
     - Ordinary plain tokens spelling `<|im_end|>` never impersonate a template control delimiter outside `plain`.
  5. `finish == "length"` (`max_tokens` hit before `<|im_end|>`) still caches and reuses the generated token prefix.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.request
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from serve import frontend  # noqa: E402
from serve.byte_prefix_align import BytePrefixCache  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import Service, serve  # noqa: E402
from serve.test_qwen4_template import QWEN4_STRICT_TEMPLATE  # noqa: E402
import strata_tokenizer as ST  # noqa: E402


def _build_real_bpe_tokenizer() -> ST.Tokenizer:
    """Build a compact real GPT-2 byte-level BPE tokenizer with merges (`+p` + `el`, `+` + `pel`, ` \\n\\n`) and Qwen4 specials."""
    # Base 256 byte symbols in GPT-2 byte_to_unicode order
    b2u = ST.BYTE_TO_UNICODE
    tokens: list[str] = [b2u[b] for b in range(256)]
    token_types: list[int] = [1] * 256
    merges: list[str] = []

    def add_merge(a: str, b: str) -> int:
        ab = a + b
        if ab not in tokens:
            tokens.append(ab)
            token_types.append(1)
        merges.append(f"{a} {b}")
        return tokens.index(ab)

    sp = b2u[32]
    nl = b2u[10]
    # Canonical BPE merges: `p` + `e` -> `pe`, `pe` + `l` -> `pel`, `+` + `pel` -> `+pel`
    # AND include `+p` in vocab via lower-priority merge `+` + `p` -> `+p`, `e` + `l` -> `el` so `[id("+p"), id("el")]`
    # is a valid non-canonical sampled split of `"+pel"` while canonical `tok.encode("+pel")` produces `[id("+pel")]`!
    add_merge("p", "e")
    add_merge("pe", "l")
    add_merge("+", "pel")
    add_merge("+", "p")
    add_merge("e", "l")
    # Also ` \n` and ` \n\n` vs `[sp, nl, nl]`
    add_merge(sp, nl)
    add_merge(sp + nl, nl)
    add_merge(nl, nl)

    # Special tokens: type 3 (CONTROL) and type 4 (USER_DEFINED)
    for lit, ty in [
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<|endoftext|>", 3),
        ("<think>", 4),
        ("</think>", 4),
        ("<tool_call>", 4),
        ("</tool_call>", 4),
        ("<tool_response>", 4),
        ("</tool_response>", 4),
        ("<|vision_start|>", 4),
        ("<|image_pad|>", 4),
        ("<|vision_end|>", 4),
    ]:
        tokens.append(lit)
        token_types.append(ty)

    special_ids = {"eos": tokens.index("<|im_end|>")}
    return ST.Tokenizer(tokens, merges, token_types, pre="qwen35", special_ids=special_ids)


class _ScriptedIdEngine:
    max_context = 65536
    batch = 2
    info = {"conversation_cache_slots": 16}

    def __init__(self, tok: ST.Tokenizer, scripts: list[list[int]], finishes: list[str] | None = None):
        self.tok = tok
        self.scripts = list(scripts)
        self.finishes = list(finishes or ["stop"] * len(scripts))
        self.prompts: list[list[int]] = []
        self.lives: list[list[int]] = []
        self.last = None

    def alive(self) -> bool:
        return True

    def generate(self, prompt_ids, max_tokens, sampling=None, cancel=None, embeddings=None):
        p = list(prompt_ids)
        self.prompts.append(p)
        raw = list(self.scripts.pop(0))[:max_tokens]
        fin = self.finishes.pop(0)
        im_end = self.tok.encode("<|im_end|>", parse_special=True)[0]
        live_raw = raw[:-1] if (raw and raw[-1] == im_end) else raw[:-1]
        self.lives.append(p + live_raw)
        for tid in raw:
            yield tid
        self.last = {
            "finish": fin,
            "generated": len(raw),
            "reused": 0,
            "prompt_read": len(p),
            "prompt_ms": 1.0,
            "decode_ms": 1.0,
        }


class BytePrefixAlignTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tpl_path = Path(self._tmp.name) / "chat_template.jinja"
        self.tpl_path.write_text(QWEN4_STRICT_TEMPLATE, encoding="utf-8")
        self.tok = _build_real_bpe_tokenizer()

    def tearDown(self):
        frontend.use_family(None)
        self._tmp.cleanup()

    def test_noncanonical_bpe_and_trim_preserved_even_with_exact_reply_cache_off_and_edited_tail(self):
        id_plus_p = self.tok.ids["+p"]
        id_el = self.tok.ids["el"]
        id_plus_pel = self.tok.ids["+pel"]
        # Sanity check: canonical BPE produces [id("+pel")], distinct from sampled [id("+p"), id("el")]
        self.assertEqual(self.tok.encode("+pel"), [id_plus_pel])
        self.assertEqual(self.tok.decode([id_plus_p, id_el]), "+pel")

        sp_id = self.tok.ids[ST.BYTE_TO_UNICODE[32]]
        nl_id = self.tok.ids[ST.BYTE_TO_UNICODE[10]]

        # Build a long Turn 1 thinking sequence containing multiple non-canonical splits (`+p`+`el` and ` `+`\n`+`\n`),
        # leading/trailing `\n` around `</think>`, `\n\n` before `<tool_call>`, and a `Read` tool call.
        chunk_ids = (
            self.tok.encode("Step analysis for voxel model ")
            + [id_plus_p, id_el]
            + [sp_id, nl_id, nl_id]
        )
        long_thinking_ids = [nl_id] + chunk_ids * 12 + self.tok.encode("Final check before reading skill.") + [nl_id]
        raw_t1 = (
            long_thinking_ids
            + self.tok.encode(
                "</think>\n\n<tool_call>\n<function=Read>\n<parameter=file_path>\n/tmp/SKILL.md\n</parameter>\n</function>\n</tool_call><|im_end|>",
                parse_special=True,
            )
        )
        raw_t2 = self.tok.encode("Done reading.</think>All set!<|im_end|>", parse_special=True)
        raw_t3 = self.tok.encode("Edited check.</think>OK!<|im_end|>", parse_special=True)

        tools = [{
            "type": "function",
            "function": {
                "name": "Read",
                "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}},
            },
        }]
        eng = _ScriptedIdEngine(self.tok, [raw_t1, raw_t2, raw_t3])
        with mock.patch.dict(os.environ, {"STRATA_EXACT_REPLY_CACHE": "0", "STRATA_BYTE_PREFIX_ALIGN": "1", "STRATA_RESTORE_REASONING": "0"}):
            svc = Service(eng, self.tok, ChatTemplate(self.tpl_path))
            svc.set_family("qwen4")
            self.assertFalse(svc.exact_reply_cache)
            self.assertTrue(svc.byte_prefix_align)

            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            self.addCleanup(httpd.server_close)
            self.addCleanup(httpd.shutdown)

            def post(msgs):
                req = urllib.request.Request(
                    base + "/v1/chat/completions",
                    data=json.dumps({"model": "m", "reasoning_effort": "xhigh", "messages": msgs, "tools": tools, "max_tokens": 2000}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.loads(r.read().decode())["choices"][0]["message"]

            # Turn 1
            msgs = [{"role": "system", "content": "You are a voxel agent."}, {"role": "user", "content": "build scene"}]
            m1 = post(msgs)
            self.assertEqual(m1["tool_calls"][0]["function"]["name"], "Read")

            # Turn 2A: Client returns exact text (with leading/trailing whitespace trimmed by client too).
            # Even with STRATA_EXACT_REPLY_CACHE=0, BytePrefixCache MUST preserve 100% of Turn 1's live token IDs!
            msgs_exact = msgs + [
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": m1["reasoning_content"].strip(),
                    "tool_calls": m1["tool_calls"],
                },
                {"role": "tool", "tool_call_id": m1["tool_calls"][0]["id"], "content": "skill ok"},
            ]
            post(msgs_exact)
            self.assertEqual(eng.prompts[1][:len(eng.lives[0])], eng.lives[0])

            # Turn 2B (Zero-tampering test!): Client modifies/truncates the tail of `reasoning_content`!
            orig_r = m1["reasoning_content"].strip()
            edited_r = orig_r[:-33] + "CLIENT_EDITED_SUFFIX."
            msgs_edited = msgs + [
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": edited_r,
                    "tool_calls": m1["tool_calls"],
                },
                {"role": "tool", "tool_call_id": m1["tool_calls"][0]["id"], "content": "skill ok"},
            ]
            post(msgs_edited)
            p_edited = eng.prompts[2]
            # 1. Early non-canonical `[id("+p"), id("el")]` tokens before the edit MUST still be preserved (not collapsed to `id("+pel")`)!
            lcp = 0
            for a, b in zip(eng.lives[0], p_edited):
                if a != b:
                    break
                lcp += 1
            self.assertGreater(lcp, len(eng.prompts[0]) + len(chunk_ids) * 8)
            # 2. Zero tampering: decoded text of `p_edited` MUST contain `"CLIENT_EDITED_SUFFIX."` and MUST NOT contain `"Final check before reading skill."`!
            decoded_edited = self.tok.decode(p_edited)
            self.assertIn("CLIENT_EDITED_SUFFIX.", decoded_edited)
            self.assertNotIn("Final check before reading skill.", decoded_edited)

    def test_client_cleared_reasoning_is_never_stuffed_back(self):
        nl_id = self.tok.ids[ST.BYTE_TO_UNICODE[10]]
        raw_t1 = (
            [nl_id]
            + self.tok.encode("Long secret reasoning block that client pruned to save context.")
            + [nl_id]
            + self.tok.encode("</think>Short visible answer.<|im_end|>", parse_special=True)
        )
        raw_t2 = self.tok.encode("Next.</think>Reply 2.<|im_end|>", parse_special=True)
        eng = _ScriptedIdEngine(self.tok, [raw_t1, raw_t2])
        with mock.patch.dict(os.environ, {"STRATA_EXACT_REPLY_CACHE": "0", "STRATA_BYTE_PREFIX_ALIGN": "1", "STRATA_RESTORE_REASONING": "0"}):
            svc = Service(eng, self.tok, ChatTemplate(self.tpl_path))
            svc.set_family("qwen4")
            msgs1 = [{"role": "user", "content": "hello"}]
            ids1 = svc.encode_prompt(msgs1, None, {"reasoning_effort": "xhigh"})
            for _ in svc.run(ids1, True, None, 500, {}, mock.MagicMock(is_set=lambda: False)):
                pass
            # Next turn: client intentionally sends reasoning_content="" (pruned)
            msgs2 = [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "reasoning_content": "", "content": "Short visible answer."},
                {"role": "user", "content": "follow up"},
            ]
            ids2 = svc.encode_prompt(msgs2, None, {"reasoning_effort": "xhigh"})
            decoded2 = self.tok.decode(ids2)
            self.assertNotIn("Long secret reasoning block", decoded2)
            self.assertIn("<think></think>Short visible answer.", decoded2)

    def test_special_vs_plain_token_class_safety(self):
        cache = BytePrefixCache(self.tok, keep=16)
        # Cached sequence has special token `</think>` (type 4) and `<|im_end|>` (type 3)
        special_seq = self.tok.encode("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>ok</think>ans<|im_end|>", parse_special=True)
        cache.remember(special_seq)

        # Case A: In new prompt, `</think>` is marked as `plain` (literal user/assistant text, NOT special token)!
        prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>ok</think>ans<|im_end|>\n"
        idx_think_end = prompt.index("</think>")
        plain_spans = [(idx_think_end, idx_think_end + len("</think>"))]
        aligned = cache.align_and_encode(prompt, plain_spans)
        self.assertIsNotNone(aligned)
        aligned_ids, _ = aligned
        oracle_ids = self.tok.encode(prompt, parse_special=True, plain=plain_spans)
        # Special token ID for `</think>` MUST NOT appear at `idx_think_end` when marked `plain`!
        self.assertEqual(aligned_ids, oracle_ids)

        # Case B: Cached sequence has ordinary plain BPE tokens spelling `<|im_end|>`, while new prompt has `<|im_end|>` OUTSIDE `plain` (real control token)!
        plain_im_end_ids = (
            self.tok.encode("<|im_start|>user\nhi", parse_special=True)
            + self.tok.encode("<|im_end|>", parse_special=False)
            + self.tok.encode("\n<|im_start|>assistant\n<think>", parse_special=True)
        )
        cache2 = BytePrefixCache(self.tok, keep=16)
        cache2.remember(plain_im_end_ids)
        real_prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>"
        res2 = cache2.align_and_encode(real_prompt, ())
        oracle2 = self.tok.encode(real_prompt, parse_special=True)
        if res2 is not None:
            self.assertEqual(res2[0], oracle2)

    def test_finish_length_partial_reply_prefix_reused(self):
        id_plus_p = self.tok.ids["+p"]
        id_el = self.tok.ids["el"]
        # Reply cut off by max_tokens (`finish == "length"`, no `<|im_end|>`)
        raw_t1 = self.tok.encode("Thinking</think>Partial code ") + [id_plus_p, id_el] + self.tok.encode(" end")
        raw_t2 = self.tok.encode("Next</think>Done<|im_end|>", parse_special=True)
        eng = _ScriptedIdEngine(self.tok, [raw_t1, raw_t2], finishes=["length", "stop"])
        with mock.patch.dict(os.environ, {"STRATA_EXACT_REPLY_CACHE": "0", "STRATA_BYTE_PREFIX_ALIGN": "1", "STRATA_RESTORE_REASONING": "0"}):
            svc = Service(eng, self.tok, ChatTemplate(self.tpl_path))
            svc.set_family("qwen4")
            msgs1 = [{"role": "user", "content": "write"}]
            ids1 = svc.encode_prompt(msgs1, None, {"reasoning_effort": "xhigh"})
            for _ in svc.run(ids1, True, None, len(raw_t1), {}, mock.MagicMock(is_set=lambda: False)):
                pass
            msgs2 = [
                {"role": "user", "content": "write"},
                {"role": "assistant", "reasoning_content": "Thinking", "content": "Partial code +pel end"},
                {"role": "user", "content": "continue"},
            ]
            ids2 = svc.encode_prompt(msgs2, None, {"reasoning_effort": "xhigh"})
            # Even without `<|im_end|>`, non-canonical `[id("+p"), id("el")]` in Turn 1 MUST be preserved!
            self.assertIn(id_plus_p, ids2)
            # Check prefix matches up to at least the `+pel` tokens
            pos_plus_p_1 = (ids1 + raw_t1).index(id_plus_p)
            self.assertEqual(ids2[:pos_plus_p_1 + 2], (ids1 + raw_t1)[:pos_plus_p_1 + 2])


if __name__ == "__main__":
    unittest.main()
