"""serve/test_qwen4_template.py - Qwen4-35B-A3B template, effort mapping, conflict normalization, and top-only effort."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import frontend  # noqa: E402
from serve.frontend import ChatTemplate, _qwen4_template_kwargs, _qwen4_thinking_enabled  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, effort_end_args, serve  # noqa: E402

# Minimal strict Qwen4-35B-A3B template matching Qwen4's contract:
# - Rejects reasoning_effort outside ('xhigh', 'high', 'low', 'off')
# - Rejects conflicting enable_thinking + reasoning_effort pairs
# - Writes `Reasoning effort is set to <effort>.` as the sole first system turn
# - Ends with compact `<think>` (thinking on) or `<think></think>` (thinking off)
QWEN4_STRICT_TEMPLATE = r"""
{%- set enable_thinking = enable_thinking | default(none) -%}
{%- if enable_thinking is not none and enable_thinking is not boolean -%}
    {{- raise_exception('Unexpected enable_thinking') -}}
{%- endif -%}
{%- set reasoning_effort = reasoning_effort | default(none) -%}
{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}
    {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
{%- endif -%}
{%- if enable_thinking is none -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- elif enable_thinking -%}
    {%- if reasoning_effort == 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=true with reasoning_effort=off.') -}}
    {%- endif -%}
    {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
{%- else -%}
    {%- if reasoning_effort is not none and reasoning_effort != 'off' -%}
        {{- raise_exception('Conflicting thinking settings: enable_thinking=false with reasoning_effort=' ~ reasoning_effort ~ '.') -}}
    {%- endif -%}
    {%- set effort = 'off' -%}
{%- endif -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.' -}}
{%- if tools -%}
    {{- '\n\n<tool_call>\n<function={function-name}>\n</function>\n</tool_call>' -}}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- for m in messages -%}
    {%- if m.role == 'assistant' -%}
        {%- set r = (m.get('reasoning_content') or '') | trim -%}
        {%- set c = (m.content or '') | trim -%}
        {{- '<|im_start|>assistant\n<think>' + r + '</think>' + c -}}
        {%- if m.tool_calls -%}
            {%- for tc in m.tool_calls -%}
                {%- set fn = tc.function if tc.function is mapping else tc -%}
                {%- set args = fn.arguments -%}
                {%- if args is not mapping -%}
                    {{- raise_exception('Unexpected argument types. Expected dict.') -}}
                {%- endif -%}
                {{- '<tool_call>\n<function=' + fn.name + '>\n' -}}
                {%- for k, v in args.items() -%}
                    {{- '<parameter=' + k + '>\n' + (v if v is string else v | tojson) + '\n</parameter>\n' -}}
                {%- endfor -%}
                {{- '</function>\n</tool_call>' -}}
            {%- endfor -%}
        {%- endif -%}
        {{- '<|im_end|>\n' -}}
    {%- else -%}
        {{- '<|im_start|>' + m.role + '\n' + (m.content or '') + '<|im_end|>\n' -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n' -}}
    {%- if effort == 'off' -%}
        {{- '<think></think>' -}}
    {%- else -%}
        {{- '<think>' -}}
    {%- endif -%}
{%- endif -%}
""".lstrip()

MSG = [{"role": "user", "content": "hello"}]


def qwen4_level_of(prompt: str) -> str:
    for lvl in ("xhigh", "high", "low", "off"):
        if f"Reasoning effort is set to {lvl}." in prompt:
            return lvl
    raise AssertionError(f"no Qwen4 effort header in prompt: {prompt!r}")


class Qwen4TemplateNormalization(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tpl_path = Path(self._tmp.name) / "chat_template.jinja"
        self.tpl_path.write_text(QWEN4_STRICT_TEMPLATE, encoding="utf-8")
        self.tpl = ChatTemplate(self.tpl_path)

    def tearDown(self):
        frontend.use_family(None)
        self._tmp.cleanup()

    def test_detects_qwen4_strict_template(self):
        self.assertTrue(self.tpl._is_qwen4)
        self.assertTrue(self.tpl._qwen4_strict_effort)

    def test_conflict_normalization_never_crashes_jinja(self):
        cases = (
            ({"enable_thinking": True, "reasoning_effort": "off"}, "high", True, "<think>"),
            ({"enable_thinking": True, "reasoning_effort": "none"}, "high", True, "<think>"),
            ({"enable_thinking": True, "reasoning_effort": False}, "high", True, "<think>"),
            ({"enable_thinking": False, "reasoning_effort": "high"}, "off", False, "<think></think>"),
            ({"enable_thinking": False, "reasoning_effort": "xhigh"}, "off", False, "<think></think>"),
            ({"reasoning_effort": "off"}, "off", False, "<think></think>"),
            ({"reasoning_effort": False}, "off", False, "<think></think>"),
            ({"reasoning_effort": "medium"}, "high", True, "<think>"),
            ({"reasoning_effort": "high"}, "high", True, "<think>"),
            ({"reasoning_effort": "xhigh"}, "xhigh", True, "<think>"),
            ({"reasoning_effort": "low"}, "low", True, "<think>"),
            ({}, "high", True, "<think>"),
        )
        for kwargs, want_lvl, want_think, want_suffix in cases:
            with self.subTest(kwargs=kwargs):
                rendered = self.tpl.render(MSG, **kwargs)
                self.assertEqual(qwen4_level_of(rendered), want_lvl)
                self.assertTrue(rendered.endswith(want_suffix), rendered)
                self.assertEqual(_qwen4_thinking_enabled(kwargs, strict_effort=True), want_think)
                # Normalized kwargs must not carry conflicting reasoning_effort='off'
                norm = _qwen4_template_kwargs(kwargs, strict_effort=True)
                self.assertNotEqual(norm.get("reasoning_effort"), "off")

    def test_string_tool_arguments_coerced_to_dict(self):
        msgs = [
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": '{"a": 1}'}}]},
            {"role": "tool", "content": "ok"},
        ]
        rendered = self.tpl.render(msgs)
        self.assertIn("Reasoning effort is set to high.", rendered)


class Qwen4EffortEndAndHttpPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tpl_path = Path(cls._tmp.name) / "chat_template.jinja"
        cls.tpl_path.write_text(QWEN4_STRICT_TEMPLATE, encoding="utf-8")
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "ok", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(cls.tpl_path))
        cls.svc.set_family("qwen4")
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        frontend.use_family(None)
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls._tmp.cleanup()

    def setUp(self):
        self.svc.set_family("qwen4")
        self.svc.config_effort = None
        self.svc.shared = {}
        self.svc.effort_end = False

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        self.engine.last_prompt = []
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                status = r.status
                r.read()
        except urllib.error.HTTPError as e:
            with e:
                status = e.code
        return status

    def render_for(self, path, body) -> str:
        status = self.post(path, body)
        self.assertEqual(status, 200, (path, body))
        return self.tok.decode(self.engine.last_prompt)

    def test_high_stays_high_across_all_three_apis(self):
        # Regression: before the fix, Flash-Next's EFFORT mapped "high" -> "xhigh".
        for path, body, want in (
            ("/v1/chat/completions", {"messages": MSG, "reasoning_effort": "high"}, "high"),
            ("/v1/chat/completions", {"messages": MSG, "reasoning_effort": "medium"}, "high"),
            ("/v1/chat/completions", {"messages": MSG, "reasoning_effort": "xhigh"}, "xhigh"),
            ("/v1/chat/completions", {"messages": MSG, "reasoning_effort": "max"}, "xhigh"),
            ("/v1/chat/completions", {"messages": MSG, "reasoning_effort": "low"}, "low"),
            ("/v1/chat/completions", {"messages": MSG, "reasoning_effort": "off"}, "off"),
            ("/v1/chat/completions", {"messages": MSG, "reasoning_effort": "none"}, "off"),
            ("/v1/chat/completions", {"messages": MSG}, "high"),
            ("/v1/messages", {"messages": MSG, "max_tokens": 50, "output_config": {"effort": "high"}}, "high"),
            ("/v1/messages", {"messages": MSG, "max_tokens": 50, "output_config": {"effort": "medium"}}, "high"),
            ("/v1/messages", {"messages": MSG, "max_tokens": 50,
                              "thinking": {"type": "enabled", "budget_tokens": 31999}}, "high"),
            ("/v1/messages", {"messages": MSG, "max_tokens": 50,
                              "thinking": {"type": "enabled", "budget_tokens": 1000}}, "low"),
            ("/v1/messages", {"messages": MSG, "max_tokens": 50, "thinking": {"type": "disabled"}}, "off"),
            ("/v1/responses", {"input": "hello", "reasoning": {"effort": "high"}}, "high"),
            ("/v1/responses", {"input": "hello", "reasoning": {"effort": "xhigh"}}, "xhigh"),
            ("/v1/responses", {"input": "hello", "reasoning": {"effort": "low"}}, "low"),
            ("/v1/responses", {"input": "hello", "reasoning": {"effort": "none"}}, "off"),
        ):
            with self.subTest(path=path, body=body):
                prompt = self.render_for(path, body)
                self.assertEqual(qwen4_level_of(prompt), want)

    def test_unknown_effort_still_returns_400(self):
        self.assertEqual(self.post("/v1/chat/completions", {"messages": MSG, "reasoning_effort": "huge"}), 400)

    def test_effort_end_is_never_applied_to_qwen4(self):
        for cfg in (
            {"arch": "qwen4exp_q4_lite", "effort_position": "end"},
            {"arch": "qwen4exp", "exe": "/work/Strata-mi50-q4/build-q4lite-mi50/strata", "effort_position": "end"},
            {"arch": "qwen4exp", "model_name": "qwen4-35b-a3b-q5", "effort_position": "end"},
            {"arch": "qwen4exp", "tokenizer": str(self.tpl_path.parent), "effort_position": "end"},
        ):
            with self.subTest(cfg=cfg):
                self.assertIsNone(effort_end_args(cfg, cfg.get("exe", ""), self.tok))
        with self.assertRaises(ValueError):
            effort_end_args({"arch": "qwen4exp_q4_lite", "effort_position": "sideways"}, "", self.tok)

        # Even if effort_end is forced True on Service, render_prompt keeps a single top system header.
        self.svc.effort_end = True
        for eff in ("low", "off", "xhigh"):
            prompt = self.svc.render_prompt(MSG, None, {"reasoning_effort": eff})
            self.assertEqual(prompt.count("Reasoning effort is set to"), 1, prompt)
            self.assertEqual(qwen4_level_of(prompt), eff)


class _MergeTokenizer(ByteTokenizer):
    """ByteTokenizer plus Qwen4-like multi-byte merges for `' \\n\\n'` and `'\\n\\n\\n'`."""

    def __init__(self):
        super().__init__()
        self._merge_pairs = ((" \n\n", 260), ("\n\n\n", 261), ("\n\n", 262))
        self._merge_dec = {tid: txt for txt, tid in self._merge_pairs}
        self._special_map = {"<|im_start|>": 256, "<|im_end|>": 257, "<think>": 258, "</think>": 259}
        self._special_dec = {v: k for k, v in self._special_map.items()}

    @property
    def control_tokens(self) -> list[str]:
        return list(self._special_map)

    def encode(self, text: str, parse_special: bool = False, plain=()) -> list[int]:
        out: list[int] = []
        i, n = 0, len(text)
        while i < n:
            matched = False
            if parse_special and not any(a <= i < b for a, b in plain):
                for s, tid in self._special_map.items():
                    if text.startswith(s, i):
                        out.append(tid)
                        i += len(s)
                        matched = True
                        break
            if matched:
                continue
            for s, tid in self._merge_pairs:
                if text.startswith(s, i):
                    out.append(tid)
                    i += len(s)
                    matched = True
                    break
            if matched:
                continue
            out.extend(text[i].encode("utf-8"))
            i += 1
        return out

    def encode_marked(self, text: str, parse_special: bool = False, plain=()):
        return self.encode(text, parse_special=parse_special, plain=plain), []

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        parts = []
        buf = bytearray()
        for tid in ids:
            if tid in self._special_dec:
                if buf:
                    parts.append(buf.decode("utf-8", errors=errors))
                    buf.clear()
                parts.append(self._special_dec[tid])
            elif tid in self._merge_dec:
                if buf:
                    parts.append(buf.decode("utf-8", errors=errors))
                    buf.clear()
                parts.append(self._merge_dec[tid])
            else:
                buf.append(tid)
        if buf:
            parts.append(buf.decode("utf-8", errors=errors))
        return "".join(parts)

    def token_bytes(self, tid: int) -> bytes:
        if tid in self._special_dec:
            return self._special_dec[tid].encode("utf-8")
        if tid in self._merge_dec:
            return self._merge_dec[tid].encode("utf-8")
        return bytes([tid])


class _WrapUpEngine:
    """Two-pass mock engine recording exact live token IDs seen across passes."""

    def __init__(self, tok, thought: str, answer: str):
        self.tok = tok
        self.thought = thought
        self.answer = answer
        self.max_context = 8192
        self.can_hold = False
        self.prompts: list[list[int]] = []
        self.live: list[int] = []
        self.last = None

    def generate(self, prompt_ids, max_tokens, sampling=None, cancel=None, embeddings=None):
        self.prompts.append(list(prompt_ids))
        text = self.tok.decode(prompt_ids)
        after_asst = text.rsplit("<|im_start|>assistant\n", 1)[-1]
        if "</think>" in after_asst:
            tail = after_asst.rsplit("</think>", 1)[-1]
            rem = self.answer[len(tail):] if tail and self.answer.startswith(tail) else self.answer
            reply = self.tok.encode(rem, parse_special=True)
        else:
            reply = self.tok.encode(self.thought + "</think><|im_end|>", parse_special=True)
        out = reply[:max_tokens]
        # Engine live holds prompt_ids + generated tokens excluding trailing <|im_end|>
        self.live = list(prompt_ids) + [t for t in out if t != self.tok.encode("<|im_end|>", parse_special=True)[0]]
        self.last = {"prompt": len(prompt_ids), "reused": 0, "read": len(prompt_ids), "generated": len(out)}
        for t in out:
            yield t


class Qwen4WrapUpCacheContinuity(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tpl_path = Path(self._tmp.name) / "chat_template.jinja"
        self.tpl_path.write_text(QWEN4_STRICT_TEMPLATE, encoding="utf-8")

    def tearDown(self):
        frontend.use_family(None)
        self._tmp.cleanup()

    def _run_two_turns(self, thought: str, budget: int, answer: str = "42<|im_end|>",
                       tools=None, tool_choice=None):
        tok = _MergeTokenizer()
        eng = _WrapUpEngine(tok, thought, answer)
        svc = Service(eng, tok, ChatTemplate(self.tpl_path))
        svc.set_family("qwen4")
        svc.exact_reply_cache = False  # verify raw wrap-up BPE alignment even without exact_reply_cache
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        try:
            body1 = {"model": "m", "messages": [{"role": "user", "content": "q1"}],
                     "max_tokens": 500, "reasoning_budget_tokens": budget}
            if tools is not None:
                body1["tools"] = tools
            if tool_choice is not None:
                body1["tool_choice"] = tool_choice
            req1 = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body1).encode(),
                                          headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req1, timeout=30) as r:
                msg1 = json.loads(r.read().decode())["choices"][0]["message"]
            turn1_live = list(eng.live)
            turn1_passes = [list(p) for p in eng.prompts]

            asst_msg = {"role": "assistant", "content": msg1.get("content") or "",
                        "reasoning_content": msg1.get("reasoning_content") or ""}
            if msg1.get("tool_calls"):
                asst_msg["tool_calls"] = msg1["tool_calls"]
            body2 = {"model": "m", "messages": [
                {"role": "user", "content": "q1"},
                asst_msg,
                {"role": "user", "content": "q2"},
            ], "max_tokens": 200}
            if tools is not None:
                body2["tools"] = tools
            req2 = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body2).encode(),
                                          headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req2, timeout=30) as r:
                r.read()
            turn2_prompt = list(eng.prompts[len(turn1_passes)])
            return tok, msg1, turn1_passes, turn1_live, turn2_prompt
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_wrap_up_preserves_exact_token_prefix_across_turns(self):
        # 1) Normal punctuation cut: no trailing `\n` before </think> so `| trim` never breaks prefix cache.
        tok, msg1, passes, live1, prompt2 = self._run_two_turns("Step one. Step two. More thinking.", budget=9)
        self.assertEqual(len(passes), 2)
        self.assertFalse(msg1["reasoning_content"].endswith("\n"), repr(msg1["reasoning_content"]))
        self.assertEqual(prompt2[:len(live1)], live1,
                         f"Turn 2 diverged from Turn 1 live:\nlive1={tok.decode(live1)!r}\np2   ={tok.decode(prompt2[:len(live1)])!r}")

    def test_wrap_up_on_newline_cut_avoids_triple_newline_merge(self):
        # 2) Cut lands on `\n`: wrap-up strips leading `\n\n` so `\n` + `\n\n` does not merge into `\n\n\n`.
        tok, msg1, passes, live1, prompt2 = self._run_two_turns("Step one.\nStep two.", budget=10)
        self.assertEqual(len(passes), 2)
        self.assertEqual(prompt2[:len(live1)], live1)

    def test_wrap_up_on_trailing_space_cut_merges_boundary_token(self):
        # 3) Cut lands on `' '`: Pass 2 aligns `seg[-1] + wrap_up` into the merged `' \n\n'` token (260)
        # while still reusing `passes[0] + seg[:-1]`, so Turn 2 hits 100% of live1.
        tok, msg1, passes, live1, prompt2 = self._run_two_turns("Step one more thinking.", budget=9)
        self.assertEqual(len(passes), 2)
        # Pass 2 reuses everything before seg[-1] (passes[0] + 8 tokens)
        self.assertEqual(passes[1][:len(passes[0]) + 8], passes[0] + tok.encode("Step one", parse_special=True))
        self.assertIn(260, passes[1], "expected merged ' \\n\\n' token (260) in Pass 2 prompt")
        self.assertEqual(prompt2[:len(live1)], live1)

    def test_forced_tool_call_after_thinking_has_no_stray_newlines(self):
        # 4) `opens` path (tool_choice="required") after natural `</think>` emits `<tool_call>\n` directly.
        tools = [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}}]
        ans = "<tool_call>\n<function=bash>\n<parameter=cmd>\nls\n</parameter>\n</function>\n</tool_call><|im_end|>"
        tok, msg1, passes, live1, prompt2 = self._run_two_turns("Short thought.", budget=100, answer=ans,
                                                                 tools=tools, tool_choice="required")
        self.assertEqual(len(passes), 2)
        self.assertIn("</think><tool_call>\n", tok.decode(passes[1]))
        self.assertNotIn("</think>\n", tok.decode(passes[1]))
        self.assertEqual(prompt2[:len(live1)], live1)


class _RawTokenScriptEngine:
    """Engine yielding explicit scripted token IDs per turn (including non-canonical BPE splits)."""

    def __init__(self, tok, scripts: list[list[int]]):
        self.tok = tok
        self.scripts = list(scripts)
        self.max_context = 8192
        self.can_hold = False
        self.prompts: list[list[int]] = []
        self.lives: list[list[int]] = []
        self.last = None

    def generate(self, prompt_ids, max_tokens, sampling=None, cancel=None, embeddings=None):
        self.prompts.append(list(prompt_ids))
        out = self.scripts.pop(0)[:max_tokens]
        im_end = self.tok.encode("<|im_end|>", parse_special=True)[0]
        self.lives.append(list(prompt_ids) + [t for t in out if t != im_end])
        self.last = {"prompt": len(prompt_ids), "reused": 0, "read": len(prompt_ids), "generated": len(out)}
        for t in out:
            yield t


class Qwen4ExactReplyCache(unittest.TestCase):
    """Regression for faaf1c392: set_family('qwen4') must NOT disable exact_reply_cache or ToolMarkupHold."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tpl_path = Path(self._tmp.name) / "chat_template.jinja"
        self.tpl_path.write_text(QWEN4_STRICT_TEMPLATE, encoding="utf-8")

    def tearDown(self):
        frontend.use_family(None)
        self._tmp.cleanup()

    def test_qwen4_exact_reply_cache_survives_noncanonical_bpe_trim_and_json_tool_args(self):
        tok = _MergeTokenizer()
        # Turn 1: thinking with leading/trailing `\n` AND non-canonical `[32, 10, 10]` (instead of merged 260)
        # followed by a pretty-printed JSON array tool call `todo_write` whose formatting differs on re-render.
        raw_t1 = (
            [10] + tok.encode("Plan:") + [32, 10, 10] + tok.encode("ok") + [10]
            + tok.encode("</think><tool_call>\n<function=todo_write>\n<parameter=todos>\n"
                         '[\n  {"id": "1", "status": "in_progress"}\n]\n'
                         "</parameter>\n</function>\n</tool_call><|im_end|>", parse_special=True)
        )
        # Turn 2: write tool call containing a literal `<think>` and non-canonical `[10, 10]` (instead of 262)
        raw_t2 = (
            tok.encode("Writing file") + [10, 10] + tok.encode("done")
            + tok.encode("</think><tool_call>\n<function=write>\n<parameter=path>\na.py\n</parameter>\n"
                         "<parameter=content>\n# <think> comment\nprint(1)\n</parameter>\n"
                         "</function>\n</tool_call><|im_end|>", parse_special=True)
        )
        # Turn 3: final answer
        raw_t3 = tok.encode("All done.</think>Done!<|im_end|>", parse_special=True)

        tools = [
            {"type": "function", "function": {"name": "todo_write", "parameters": {"type": "object", "properties": {"todos": {"type": "array"}}}}},
            {"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}}},
        ]
        eng = _RawTokenScriptEngine(tok, [raw_t1, raw_t2, raw_t3])
        svc = Service(eng, tok, ChatTemplate(self.tpl_path))
        svc.set_family("qwen4")
        svc.exact_reply_cache = True
        self.assertTrue(svc._is_qwen_family)
        httpd = serve(svc, port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}"

        def post(msgs):
            req = urllib.request.Request(
                base + "/v1/chat/completions",
                data=json.dumps({"model": "m", "messages": msgs, "tools": tools, "max_tokens": 500}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())["choices"][0]["message"]

        try:
            # Turn 1
            msgs = [{"role": "user", "content": "build app"}]
            m1 = post(msgs)
            self.assertEqual(m1["tool_calls"][0]["function"]["name"], "todo_write")

            # Turn 2: client returns Turn 1 assistant message (compact JSON string arguments + reasoning_content) + tool result
            msgs.append({
                "role": "assistant",
                "content": m1.get("content") or "",
                "reasoning_content": m1.get("reasoning_content") or "",
                "tool_calls": m1["tool_calls"],
            })
            msgs.append({"role": "tool", "tool_call_id": m1["tool_calls"][0]["id"], "content": "ok"})
            m2 = post(msgs)
            self.assertEqual(m2["tool_calls"][0]["function"]["name"], "write")
            # Turn 2 prompt MUST start with Turn 1's EXACT live token IDs (including non-canonical [32, 10, 10] and leading/trailing `\n`)
            self.assertEqual(eng.prompts[1][:len(eng.lives[0])], eng.lives[0])

            # Turn 3: chain through Turn 2's `write` call (using `reasoning` alias key to test fallback too)
            msgs.append({
                "role": "assistant",
                "content": m2.get("content") or "",
                "reasoning": m2.get("reasoning_content") or "",
                "tool_calls": m2["tool_calls"],
            })
            msgs.append({"role": "tool", "tool_call_id": m2["tool_calls"][0]["id"], "content": "wrote a.py"})
            post(msgs)
            # Turn 3 prompt MUST start with Turn 2's EXACT live token IDs (0 rewind!)
            self.assertEqual(eng.prompts[2][:len(eng.lives[1])], eng.lives[1])
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
