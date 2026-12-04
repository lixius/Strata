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
    {%- if m.role == 'assistant' and m.tool_calls -%}
        {%- for tc in m.tool_calls -%}
            {%- set args = tc.function.arguments if tc.function is mapping else tc.arguments -%}
            {%- if args is not mapping -%}
                {{- raise_exception('Unexpected argument types. Expected dict.') -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
    {{- '<|im_start|>' + m.role + '\n' + (m.content or '') + '<|im_end|>\n' -}}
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


if __name__ == "__main__":
    unittest.main()
