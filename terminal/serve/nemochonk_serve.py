#!/usr/bin/env python3
"""Standalone OpenAI & Anthropic HTTP server for `strata-nemochonk --serve`.

Implements:
  * Exact Mistral 5 Tekken v15 (`n4-v6`, 262,144 vocab) byte-level BPE tokenizer
    using `tiktoken` when installed or an exact zero-dependency `regex` BPE
    encoder/decoder fallback (100% token-for-token identical to `tiktoken`).
  * Exact `InstructTokenizerV15` prompt formatting:
      - `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`
      - `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]` (first user message)
      - `[MODEL_SETTINGS]{"reasoning_effort": "low"|"high"|"max", ...}[/MODEL_SETTINGS]`
      - `[INST]...[/INST]`, `[THINK]...[/THINK]`, `[TOOL_CALLS]name[ARGS]{...}`,
        `[TOOL_RESULTS]...[/TOOL_RESULTS]`, `<s>`, `</s>`.
  * Streaming & non-streaming reasoning (`reasoning_content`) and native Mistral
    tool-call (`[TOOL_CALLS]name[ARGS]{...}`) parser operating on exact token IDs.
  * Async `strata-nemochonk --serve` pipe driver (`INFO`, `READY`, `GEN`, `RESUME`,
    `PP`, `T`, `DONE`, `STOP`, `QUIT`, `ERR`) with mid-request cancellation on
    client disconnect or stop-sequence match.
  * OpenAI-compatible `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`,
    `POST /v1/completions`, and Anthropic-compatible `POST /v1/messages`.

Defaults to NemoChonk model-card sampling (`temperature=1.0`, `top_p=1.0`,
`min_p=0.005`) and `reasoning_effort="high"` when unset.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import codecs
import hashlib
import json
import logging
import os
import random
import re
import signal
import string
import struct
import sys
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import parse_qs, urlsplit

_SERVE_DIR = Path(__file__).resolve().parent
_TERMINAL_DIR = _SERVE_DIR.parent
if str(_TERMINAL_DIR) not in sys.path:
    sys.path.insert(0, str(_TERMINAL_DIR))

try:
    from serve.webfiles import subtree_file as _web_subtree_file
except Exception:  # pragma: no cover
    _web_subtree_file = None

try:
    from serve.telemetry import Telemetry as _StrataTelemetry
except Exception:  # pragma: no cover
    _StrataTelemetry = None

PAGE_CSP = "frame-src 'none'"
NC_EXPERT_BYTES = 3342336  # 4096*(768/32)*17 + 768*(4096/32)*17
RATE_WINDOW_S = 2.5
MAX_REQUEST_HISTORY = 500

try:
    import regex as _regex_mod
except ImportError:  # pragma: no cover
    import re as _regex_mod  # type: ignore[no-redef]

try:
    import tiktoken as _tiktoken_mod
except ImportError:
    _tiktoken_mod = None

LOGGER = logging.getLogger("nemochonk_serve")

_ALPHANUMERIC = string.ascii_letters + string.digits
_ALLOWED_EFFORTS = ("low", "high", "max")
_EFFORT_ALIASES = {
    "low": "low",
    "minimal": "low",
    "min": "low",
    "none": "low",
    "off": "low",
    "disabled": "low",
    "false": "low",
    "medium": "high",
    "med": "high",
    "high": "high",
    "default": "high",
    "auto": "high",
    "true": "high",
    "max": "max",
    "xhigh": "max",
    "maximum": "max",
}

DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 1.0
DEFAULT_MIN_P = 0.005
DEFAULT_REASONING_EFFORT = "high"


def generate_mistral_call_id() -> str:
    """Mistral tool call IDs are 9 alphanumeric characters."""
    return "".join(random.choices(_ALPHANUMERIC, k=9))


def normalize_reasoning_effort(value: Any, default: str = DEFAULT_REASONING_EFFORT) -> str:
    """Normalize client reasoning_effort into Mistral 5's {low, high, max}."""
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return default if value else "low"
    key = str(value).strip().lower()
    if key in _EFFORT_ALIASES:
        return _EFFORT_ALIASES[key]
    raise ValueError(
        f"Unsupported reasoning_effort={value!r}; expected one of {_ALLOWED_EFFORTS}"
    )


# ---------------------------------------------------------------------------
# Tekken v15 (`n4-v6`) exact tokenizer
# ---------------------------------------------------------------------------


def _bpe_encode_piece(piece: bytes, ranks: dict[bytes, int]) -> list[int]:
    """Exact byte-pair merge matching tiktoken's `byte_pair_merge`."""
    n = len(piece)
    if n == 0:
        return []
    direct = ranks.get(piece)
    if direct is not None:
        return [direct]
    if n == 1:
        return [ranks[piece]]

    # parts holds start offsets of active byte spans; sentinel `n` at end.
    parts = list(range(n + 1))
    inf = 1 << 60

    def pair_rank(idx: int) -> int:
        if idx + 2 >= len(parts):
            return inf
        r = ranks.get(piece[parts[idx] : parts[idx + 2]])
        return inf if r is None else r

    pair_ranks = [pair_rank(i) for i in range(n - 1)]

    while True:
        best_rank = inf
        best_idx = -1
        for i, r in enumerate(pair_ranks):
            if r < best_rank:
                best_rank = r
                best_idx = i
        if best_idx < 0:
            break
        # Merge spans best_idx and best_idx + 1 by deleting parts[best_idx + 1]
        del parts[best_idx + 1]
        del pair_ranks[best_idx]
        if best_idx > 0:
            pair_ranks[best_idx - 1] = pair_rank(best_idx - 1)
        if best_idx < len(pair_ranks):
            pair_ranks[best_idx] = pair_rank(best_idx)

    return [ranks[piece[parts[i] : parts[i + 1]]] for i in range(len(parts) - 1)]


class TekkenV15Tokenizer:
    """Exact Mistral 5 Tekken v15 tokenizer (`tekken.json`)."""

    def __init__(self, tekken_path: str | Path, use_tiktoken: bool = True):
        self.path = Path(tekken_path)
        t0 = time.monotonic()
        with self.path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        cfg = data["config"]
        self.version: str = cfg.get("version", "v15")
        self.pattern_str: str = cfg["pattern"]
        self.vocab_size: int = int(cfg["default_vocab_size"])
        self.num_special_tokens: int = int(cfg["default_num_special_tokens"])
        self.inner_vocab_size: int = self.vocab_size - self.num_special_tokens
        self.model_settings_builder: dict[str, Any] = data.get("model_settings_builder") or {}

        # Special tokens 0..num_special_tokens-1
        special_list: list[dict[str, Any]] = list(data.get("special_tokens") or [])
        if len(special_list) < self.num_special_tokens:
            for i in range(len(special_list), self.num_special_tokens):
                special_list.append(
                    {"rank": i, "token_str": f"<SPECIAL_{i}>", "is_control": True}
                )
        self.special_id_to_str: dict[int, str] = {}
        self.special_str_to_id: dict[str, int] = {}
        self.special_is_control: dict[int, bool] = {}
        for st in special_list:
            rank = int(st["rank"])
            s = str(st["token_str"])
            self.special_id_to_str[rank] = s
            self.special_str_to_id[s] = rank
            self.special_is_control[rank] = bool(st.get("is_control", True))

        # Core Mistral v15 special token IDs
        self.unk_id = self.get_special_token("<unk>", 0)
        self.bos_id = self.get_special_token("<s>", 1)
        self.eos_id = self.get_special_token("</s>", 2)
        self.begin_inst = self.get_special_token("[INST]", 3)
        self.end_inst = self.get_special_token("[/INST]", 4)
        self.begin_tools = self.get_special_token("[AVAILABLE_TOOLS]", 5)
        self.end_tools = self.get_special_token("[/AVAILABLE_TOOLS]", 6)
        self.begin_tool_results = self.get_special_token("[TOOL_RESULTS]", 7)
        self.end_tool_results = self.get_special_token("[/TOOL_RESULTS]", 8)
        self.tool_calls = self.get_special_token("[TOOL_CALLS]", 9)
        self.pad_id = self.get_special_token("<pad>", 11)
        self.begin_system = self.get_special_token("[SYSTEM_PROMPT]", 17)
        self.end_system = self.get_special_token("[/SYSTEM_PROMPT]", 18)
        self.args_id = self.get_special_token("[ARGS]", 32)
        self.call_id_token = self.get_special_token("[CALL_ID]", 33)
        self.begin_think = self.get_special_token("[THINK]", 34)
        self.end_think = self.get_special_token("[/THINK]", 35)
        self.begin_model_settings = self.get_special_token("[MODEL_SETTINGS]", 36)
        self.end_model_settings = self.get_special_token("[/MODEL_SETTINGS]", 37)

        # Regular vocabulary: rank 0..inner_vocab_size-1 -> token_id = rank + num_special_tokens
        vocab_entries = data["vocab"][: self.inner_vocab_size]
        self.mergeable_ranks: dict[bytes, int] = {}
        self.id_to_bytes: list[bytes] = [b""] * self.inner_vocab_size
        for entry in vocab_entries:
            rank = int(entry["rank"])
            if rank >= self.inner_vocab_size:
                continue
            raw = base64.b64decode(entry["token_bytes"])
            self.mergeable_ranks[raw] = rank
            self.id_to_bytes[rank] = raw

        self._tiktoken = None
        if use_tiktoken and _tiktoken_mod is not None:
            self._tiktoken = _tiktoken_mod.Encoding(
                name=self.path.stem,
                pat_str=self.pattern_str,
                mergeable_ranks=self.mergeable_ranks,
                special_tokens={},
            )
            self._pat = None
        else:
            self._pat = _regex_mod.compile(self.pattern_str)

        self._piece_cache: dict[str, tuple[int, ...]] = {}
        self._piece_cache_max = 131072
        dt = time.monotonic() - t0
        backend = "tiktoken" if self._tiktoken is not None else "regex-bpe"
        LOGGER.info(
            "Loaded Tekken %s (%s, vocab=%d, specials=%d, backend=%s) in %.2fs",
            self.version,
            self.path,
            self.vocab_size,
            self.num_special_tokens,
            backend,
            dt,
        )

    def get_special_token(self, token_str: str, fallback: int | None = None) -> int:
        if token_str in self.special_str_to_id:
            return self.special_str_to_id[token_str]
        if fallback is not None:
            return fallback
        raise KeyError(f"Unknown special token: {token_str!r}")

    def is_special(self, token_id: int) -> bool:
        return 0 <= token_id < self.num_special_tokens

    def encode_ordinary(self, text: str) -> list[int]:
        """Encode plain text into shifted token IDs (no special token parsing)."""
        if not text:
            return []
        n_spec = self.num_special_tokens
        if self._tiktoken is not None:
            return [t + n_spec for t in self._tiktoken.encode_ordinary(text)]

        assert self._pat is not None
        out: list[int] = []
        cache = self._piece_cache
        ranks = self.mergeable_ranks
        for piece in self._pat.findall(text):
            cached = cache.get(piece)
            if cached is None:
                toks = tuple(t + n_spec for t in _bpe_encode_piece(piece.encode("utf-8"), ranks))
                if len(cache) >= self._piece_cache_max:
                    cache.clear()
                cache[piece] = toks
                out.extend(toks)
            else:
                out.extend(cached)
        return out

    def encode(self, text: str, bos: bool = False, eos: bool = False) -> list[int]:
        ids = self.encode_ordinary(text)
        if bos:
            ids.insert(0, self.bos_id)
        if eos:
            ids.append(self.eos_id)
        return ids

    def token_bytes(self, token_id: int) -> bytes:
        idx = token_id - self.num_special_tokens
        if 0 <= idx < self.inner_vocab_size:
            return self.id_to_bytes[idx]
        return b""

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        parts: list[str] = []
        buf = bytearray()

        def flush_buf() -> None:
            if buf:
                parts.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        n_spec = self.num_special_tokens
        for tid in token_ids:
            if tid < n_spec:
                flush_buf()
                if not skip_special_tokens and tid in self.special_id_to_str:
                    parts.append(self.special_id_to_str[tid])
            else:
                idx = tid - n_spec
                if 0 <= idx < self.inner_vocab_size:
                    buf.extend(self.id_to_bytes[idx])
        flush_buf()
        return "".join(parts)

    # ------------------------------------------------------------------
    # InstructTokenizerV15 chat formatting
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            chunks: list[str] = []
            for part in content:
                if isinstance(part, str):
                    chunks.append(part)
                elif isinstance(part, dict):
                    ptype = part.get("type")
                    if ptype == "text":
                        chunks.append(str(part.get("text", "")))
                    elif ptype == "input_text":
                        chunks.append(str(part.get("text", "")))
            return "".join(chunks)
        return str(content)

    @staticmethod
    def _normalize_tools(tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
        """Normalize OpenAI / Anthropic tool specs to Mistral Tool.model_dump()."""
        if not tools:
            return []
        norm: list[dict[str, Any]] = []
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            if "function" in tool and isinstance(tool["function"], dict):
                fn = tool["function"]
                norm.append(
                    {
                        "type": "function",
                        "function": {
                            "name": str(fn.get("name", "")),
                            "description": "" if fn.get("description") is None else str(fn.get("description", "")),
                            "parameters": {} if fn.get("parameters") is None else fn["parameters"],
                        },
                    }
                )
            elif "name" in tool:
                # Anthropic tool schema: {name, description, input_schema}
                params = tool.get("input_schema") or tool.get("parameters") or {}
                norm.append(
                    {
                        "type": "function",
                        "function": {
                            "name": str(tool["name"]),
                            "description": "" if tool.get("description") is None else str(tool.get("description", "")),
                            "parameters": params,
                        },
                    }
                )
        return norm

    @staticmethod
    def _parse_json_or_raw(val: Any) -> Any:
        if isinstance(val, str):
            try:
                return json.loads(val)
            except (ValueError, RecursionError):
                return val
        return val

    def _encode_model_settings(
        self,
        reasoning_effort: str | None,
        response_format: dict[str, Any] | None = None,
    ) -> list[int]:
        settings: dict[str, Any] = {}
        if reasoning_effort is not None:
            settings["reasoning_effort"] = reasoning_effort
        if isinstance(response_format, dict):
            rf_type = response_format.get("type")
            if rf_type == "json_schema":
                js = response_format.get("json_schema") or {}
                schema = js.get("schema") if isinstance(js, dict) else None
                if isinstance(schema, dict):
                    settings["json_schema"] = schema
            elif rf_type == "json_object":
                settings["json_schema"] = {"type": "object"}
        if not settings:
            return []
        ordered = {k: settings[k] for k in sorted(settings)}
        dumped = json.dumps(ordered, ensure_ascii=False)
        return [
            self.begin_model_settings,
            *self.encode_ordinary(dumped),
            self.end_model_settings,
        ]

    def format_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        response_format: dict[str, Any] | None = None,
        continue_final_message: bool = False,
        exact_reply_lookup: Any = None,
    ) -> list[int]:
        """Encode OpenAI-normalized messages per official `InstructTokenizerV15`."""
        eff_tools = None if tool_choice == "none" else self._normalize_tools(tools)
        settings_tokens = self._encode_model_settings(
            reasoning_effort=reasoning_effort,
            response_format=response_format,
        )
        tools_settings_tokens: list[int] = []
        if eff_tools:
            tools_json = json.dumps(eff_tools, ensure_ascii=False)
            tools_settings_tokens.extend(
                [self.begin_tools, *self.encode_ordinary(tools_json), self.end_tools]
            )
        tools_settings_tokens.extend(settings_tokens)

        first_user_idx = -1
        for i, m in enumerate(messages):
            if m.get("role") == "user":
                first_user_idx = i
                break

        tokens: list[int] = [self.bos_id]
        injected_tools_settings = False

        for idx, msg in enumerate(messages):
            role = str(msg.get("role", "user")).lower()
            is_last = idx == len(messages) - 1

            if role in ("system", "developer"):
                text = self._extract_text(msg.get("content"))
                tokens.append(self.begin_system)
                tokens.extend(self.encode_ordinary(text))
                tokens.append(self.end_system)

            elif role == "user":
                if idx == first_user_idx and not injected_tools_settings:
                    tokens.extend(tools_settings_tokens)
                    injected_tools_settings = True
                text = self._extract_text(msg.get("content"))
                tokens.append(self.begin_inst)
                tokens.extend(self.encode_ordinary(text))
                tokens.append(self.end_inst)

            elif role == "assistant":
                if not injected_tools_settings and first_user_idx < 0:
                    tokens.extend(tools_settings_tokens)
                    injected_tools_settings = True
                is_prefix = bool(msg.get("prefix")) or (continue_final_message and is_last)
                reasoning = msg.get("reasoning_content")
                content = msg.get("content")
                tool_calls = msg.get("tool_calls") or []

                # Exact-reply prefix-cache recovery: if the client echoed back our exact
                # prior assistant turn (omitting reasoning_content), reuse the exact token IDs
                # so the engine achieves a 100% KV/GDP prefix RESUME hit!
                reused_reply: list[int] | None = None
                if (
                    exact_reply_lookup is not None
                    and not is_prefix
                    and not reasoning
                ):
                    reused_reply = exact_reply_lookup(tokens, msg)

                if reused_reply is not None:
                    tokens.extend(reused_reply)
                    continue

                if isinstance(reasoning, str) and reasoning:
                    tokens.append(self.begin_think)
                    tokens.extend(self.encode_ordinary(reasoning))
                    tokens.append(self.end_think)

                if isinstance(content, list):
                    for part in content:
                        if not isinstance(part, dict):
                            continue
                        ptype = part.get("type")
                        if ptype in ("thinking", "reasoning"):
                            th = str(part.get("thinking") or part.get("text") or "")
                            if th:
                                tokens.append(self.begin_think)
                                tokens.extend(self.encode_ordinary(th))
                                if part.get("closed", True):
                                    tokens.append(self.end_think)
                        elif ptype == "text":
                            txt = str(part.get("text", ""))
                            if is_prefix:
                                txt = txt.rstrip(" ")
                            tokens.extend(self.encode_ordinary(txt))
                elif isinstance(content, str) and content:
                    txt = content.rstrip(" ") if is_prefix else content
                    tokens.extend(self.encode_ordinary(txt))

                for tc in tool_calls:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if not isinstance(fn, dict):
                        continue
                    name = str(fn.get("name", ""))
                    raw_args = fn.get("arguments", "{}")
                    parsed_args = self._parse_json_or_raw(raw_args)
                    args_str = json.dumps(parsed_args, ensure_ascii=False)
                    tokens.append(self.tool_calls)
                    tokens.extend(self.encode_ordinary(name))
                    tokens.append(self.args_id)
                    tokens.extend(self.encode_ordinary(args_str))

                if not is_prefix:
                    tokens.append(self.eos_id)

            elif role in ("tool", "tool_results"):
                content_str = self._extract_text(msg.get("content"))
                tokens.append(self.begin_tool_results)
                tokens.extend(self.encode_ordinary(content_str))
                tokens.append(self.end_tool_results)

        if not injected_tools_settings:
            tokens.extend(tools_settings_tokens)

        return tokens


# ---------------------------------------------------------------------------
# Streaming & final parser for [THINK]...[/THINK] and [TOOL_CALLS]name[ARGS]{...}
# ---------------------------------------------------------------------------


@dataclass
class ParsedToolCall:
    index: int
    id: str
    name: str = ""
    arguments: str = ""
    name_emitted: bool = False


@dataclass
class ParseEvent:
    reasoning_delta: str = ""
    content_delta: str = ""
    tool_deltas: list[dict[str, Any]] = field(default_factory=list)


class MistralV15OutputParser:
    """Exact token-ID-driven streaming parser for Mistral 5 outputs.

    Handles:
      * `[THINK]` (34) ... `[/THINK]` (35) -> `reasoning_content`
      * `[TOOL_CALLS]` (9) name `[ARGS]` (32) `{...}` -> `tool_calls`
      * Fallback `name{...}` if `[ARGS]` is omitted
      * Plain-text `<think>...</think>` fallback if emitted without special token
      * Split multi-byte UTF-8 characters across byte-level BPE tokens
    """

    def __init__(self, tokenizer: TekkenV15Tokenizer):
        self.tok = tokenizer
        self.state: str = "content"  # "content" | "thinking" | "tool_name" | "tool_args"
        self._utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")

        self.reasoning_parts: list[str] = []
        self.content_parts: list[str] = []
        self.tool_calls: list[ParsedToolCall] = []
        self._name_buf: str = ""
        self._text_think_buf: str = ""
        self._seen_special_think: bool = False

    def _flush_utf8(self, final: bool = False) -> str:
        s = self._utf8.decode(b"", final=True)
        if not final:
            self._utf8.reset()
        return s

    def _emit_to_current_bucket(self, text: str, ev: ParseEvent) -> None:
        if not text:
            return
        if self.state == "thinking":
            self.reasoning_parts.append(text)
            ev.reasoning_delta += text
        elif self.state == "content":
            self.content_parts.append(text)
            ev.content_delta += text
        elif self.state == "tool_name":
            self._name_buf += text
            brace = self._name_buf.find("{")
            if brace >= 0:
                # Fallback v11 style: [TOOL_CALLS]name{args} without [ARGS]
                tc = self.tool_calls[-1]
                tc.name = self._name_buf[:brace].strip()
                rest = self._name_buf[brace:]
                self._name_buf = ""
                self.state = "tool_args"
                tc.name_emitted = True
                tc.arguments += rest
                ev.tool_deltas.append(
                    {
                        "index": tc.index,
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": rest},
                    }
                )
        elif self.state == "tool_args":
            tc = self.tool_calls[-1]
            tc.arguments += text
            ev.tool_deltas.append(
                {
                    "index": tc.index,
                    "function": {"arguments": text},
                }
            )

    def _start_tool_call(self, ev: ParseEvent) -> None:
        # Finalize any previous tool_name without args
        if self.state == "tool_name" and self.tool_calls:
            tc = self.tool_calls[-1]
            tc.name = self._name_buf.strip()
            self._name_buf = ""
            if not tc.name_emitted:
                tc.name_emitted = True
                tc.arguments = "{}"
                ev.tool_deltas.append(
                    {
                        "index": tc.index,
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": "{}"},
                    }
                )
        new_tc = ParsedToolCall(
            index=len(self.tool_calls),
            id=generate_mistral_call_id(),
        )
        self.tool_calls.append(new_tc)
        self._name_buf = ""
        self.state = "tool_name"

    def feed_token(self, token_id: int) -> ParseEvent:
        ev = ParseEvent()

        if token_id == self.tok.begin_think:
            tail = self._flush_utf8()
            self._emit_to_current_bucket(tail, ev)
            self._seen_special_think = True
            self.state = "thinking"
            return ev

        if token_id == self.tok.end_think:
            tail = self._flush_utf8()
            self._emit_to_current_bucket(tail, ev)
            self.state = "content"
            return ev

        if token_id == self.tok.tool_calls:
            tail = self._flush_utf8()
            self._emit_to_current_bucket(tail, ev)
            self._start_tool_call(ev)
            return ev

        if token_id == self.tok.args_id:
            tail = self._flush_utf8()
            self._emit_to_current_bucket(tail, ev)
            if self.state == "tool_name" and self.tool_calls:
                tc = self.tool_calls[-1]
                tc.name = self._name_buf.strip()
                self._name_buf = ""
                tc.name_emitted = True
                self.state = "tool_args"
                ev.tool_deltas.append(
                    {
                        "index": tc.index,
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": ""},
                    }
                )
            return ev

        if token_id == self.tok.eos_id or self.tok.is_special(token_id):
            # Control token: flush any pending UTF-8 bytes and ignore control marker.
            tail = self._flush_utf8()
            self._emit_to_current_bucket(tail, ev)
            return ev

        raw = self.tok.token_bytes(token_id)
        if not raw:
            return ev
        text = self._utf8.decode(raw, final=False)
        if text:
            self._emit_to_current_bucket(text, ev)
        return ev

    def finish(self) -> ParseEvent:
        ev = ParseEvent()
        tail = self._flush_utf8(final=True)
        self._emit_to_current_bucket(tail, ev)
        if self.state == "tool_name" and self.tool_calls:
            tc = self.tool_calls[-1]
            tc.name = self._name_buf.strip()
            self._name_buf = ""
            if not tc.name_emitted and tc.name:
                tc.name_emitted = True
                tc.arguments = "{}"
                ev.tool_deltas.append(
                    {
                        "index": tc.index,
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": "{}"},
                    }
                )
        # Clean up any trailing noise after the first valid JSON value in each tool call
        for tc in self.tool_calls:
            stripped = tc.arguments.strip()
            if not stripped:
                tc.arguments = "{}"
            else:
                try:
                    _, end = json.JSONDecoder().raw_decode(stripped)
                    tc.arguments = stripped[:end]
                except json.JSONDecodeError:
                    tc.arguments = stripped
        return ev

    @property
    def reasoning_text(self) -> str:
        return "".join(self.reasoning_parts)

    @property
    def content_text(self) -> str:
        return "".join(self.content_parts)

    def openai_tool_calls(self) -> list[dict[str, Any]]:
        return [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments},
            }
            for tc in self.tool_calls
            if tc.name
        ]


# ---------------------------------------------------------------------------
# Exact-reply prefix cache (keeps multi-turn RESUME 100% hit rate)
# ---------------------------------------------------------------------------


class ExactReplyCache:
    """Remembers exact generated token IDs (including [THINK]...[/THINK] + EOS)
    keyed by `(sha256(prefix_tokens), canonical_assistant_message)` so Turn-2+
    conversations that omit `reasoning_content` still hit the engine's exact KV/GDP
    prefix cache (`RESUME`) without re-prefilling Turn-1!"""

    def __init__(self, max_entries: int = 256):
        self.max_entries = max_entries
        self._store: OrderedDict[str, list[int]] = OrderedDict()

    @staticmethod
    def _make_key(prefix_tokens: list[int], assistant_msg: dict[str, Any]) -> str:
        h = hashlib.sha256()
        h.update(f"len={len(prefix_tokens)}:".encode())
        # Hash token IDs compactly
        h.update(",".join(str(t) for t in prefix_tokens).encode())
        h.update(b"|")
        content = assistant_msg.get("content")
        if isinstance(content, list):
            content_norm = TekkenV15Tokenizer._extract_text(content)
        else:
            content_norm = content or ""
        tcs = assistant_msg.get("tool_calls") or []
        tc_norm = [
            (
                str((tc.get("function") or {}).get("name", "")),
                str((tc.get("function") or {}).get("arguments", "")),
            )
            for tc in tcs
            if isinstance(tc, dict)
        ]
        h.update(json.dumps([content_norm, tc_norm], ensure_ascii=False).encode("utf-8"))
        return h.hexdigest()

    def put(self, prefix_tokens: list[int], assistant_msg: dict[str, Any], reply_tokens: list[int]) -> None:
        if self.max_entries <= 0:
            return
        key = self._make_key(prefix_tokens, assistant_msg)
        self._store[key] = list(reply_tokens)
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def get(self, prefix_tokens: list[int], assistant_msg: dict[str, Any]) -> list[int] | None:
        if self.max_entries <= 0:
            return None
        key = self._make_key(prefix_tokens, assistant_msg)
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val


# ---------------------------------------------------------------------------
# Async `strata-nemochonk --serve` subprocess driver
# ---------------------------------------------------------------------------


@dataclass
class GenDone:
    generated: int = 0
    prompt_tokens: int = 0
    prompt_ms: float = 0.0
    decode_ms: float = 0.0
    finish: str = "stop"
    drafts_accepted: int = 0
    drafts_offered: int = 0
    reused: int = 0
    vram_hits: int = 0
    vram_lookups: int = 0
    ttft_ms: float = 0.0

    def to_timings(self) -> dict[str, Any]:
        pp_s = (
            round((self.prompt_tokens - self.reused) / (self.prompt_ms / 1000.0), 2)
            if self.prompt_ms > 0 and self.prompt_tokens > self.reused
            else (
                round(self.prompt_tokens / (self.prompt_ms / 1000.0), 2)
                if self.prompt_ms > 0 and self.prompt_tokens > 0
                else 0.0
            )
        )
        tg_s = (
            round(self.generated / (self.decode_ms / 1000.0), 2)
            if self.decode_ms > 0 and self.generated > 0
            else 0.0
        )
        ms_tok = (
            round(self.decode_ms / self.generated, 3)
            if self.generated > 0 and self.decode_ms > 0
            else 0.0
        )
        acc_rate = (
            round(self.drafts_accepted / self.drafts_offered, 4)
            if self.drafts_offered > 0
            else None
        )
        vram_rate = (
            round(self.vram_hits / self.vram_lookups, 4)
            if self.vram_lookups > 0
            else None
        )
        out: dict[str, Any] = {
            "prompt_n": self.prompt_tokens,
            "prompt_ms": round(self.prompt_ms, 2),
            "prompt_per_second": pp_s,
            "predicted_n": self.generated,
            "predicted_ms": round(self.decode_ms, 2),
            "predicted_per_second": tg_s,
            "predicted_per_token_ms": ms_tok,
            "cache_n": self.reused,
            "draft_n": self.drafts_offered,
            "draft_n_accepted": self.drafts_accepted,
            "accept_rate": acc_rate,
            "ttft_ms": round(self.ttft_ms, 2),
        }
        if vram_rate is not None:
            out["vram_hits"] = self.vram_hits
            out["vram_lookups"] = self.vram_lookups
            out["vram_hit_rate"] = vram_rate
        return out


class EngineError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Web UI telemetry, request history, conversation cache log & expert heat
# ---------------------------------------------------------------------------


def _extract_cli_arg(args: list[str], flag: str) -> str | None:
    for i, tok in enumerate(args):
        if tok == flag and i + 1 < len(args):
            return args[i + 1]
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def _parse_int_opt(val: Any) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(str(val).strip())
    except (TypeError, ValueError):
        return None


def _parse_vram_slots(raw: str | None) -> tuple[int | None, int | None]:
    if not raw:
        return None, None
    if "/" in raw:
        a, b = raw.split("/", 1)
        return _parse_int_opt(a), _parse_int_opt(b)
    return _parse_int_opt(raw), None


class NemochonkConvLog:
    """Incrementally tails `[convcache]` lines from `nemochonk-engine.log` for the Monitor card."""

    _RE_INIT = re.compile(
        r"\[convcache\]\s+RAM tier:\s*(\d+)\s*MiB\s*\((\d+)\s*slots\)\s*\|\s*SSD tier:\s*(.+?)\s*\((\d+)\s*MiB,\s*(\d+)\s*adopted"
    )
    _RE_PARK = re.compile(r"\[convcache\]\s+parked\s+(\d+)\s+tok\s+\(([\d.]+)\s+MiB\)")
    _RE_RESTORE = re.compile(r"\[convcache\]\s+restored\s+(\d+)\s+tok\s+from\s+(RAM|SSD)")
    _RE_EVICT = re.compile(r"\[convcache\]\s+evict", re.IGNORECASE)

    def __init__(self) -> None:
        self._path: str | None = None
        self._pos: int = 0
        self._state: dict[str, Any] = self._empty()

    @staticmethod
    def _empty() -> dict[str, Any]:
        return {
            "parked": 0,
            "bytes": 0,
            "parks": 0,
            "restores": 0,
            "evictions": 0,
            "ssd_adopted": 0,
            "last_event": None,
            "last_tokens": None,
            "last_at": None,
        }

    def reset(self, path: str | None, start_offset: int = 0) -> None:
        self._path = path
        self._pos = max(0, int(start_offset))
        self._state = self._empty()

    def poll(self, budget_mib: int | None = None, max_slots: int | None = None) -> dict[str, Any]:
        if not self._path:
            return dict(self._state)
        try:
            st = os.stat(self._path)
            if st.st_size < self._pos:
                self._pos = 0
                self._state = self._empty()
            if st.st_size > self._pos:
                with open(self._path, "rb") as f:
                    f.seek(self._pos)
                    chunk = f.read(min(st.st_size - self._pos, 4 << 20))
                    self._pos += len(chunk)
                now = time.time()
                for line in chunk.decode("utf-8", errors="replace").splitlines():
                    if "[convcache]" not in line:
                        continue
                    m = self._RE_INIT.search(line)
                    if m:
                        self._state["ssd_adopted"] = int(m.group(5))
                        continue
                    m = self._RE_PARK.search(line)
                    if m:
                        tok = int(m.group(1))
                        mib = float(m.group(2))
                        self._state["parks"] += 1
                        self._state["parked"] += 1
                        self._state["bytes"] += int(mib * 1048576.0)
                        if max_slots and self._state["parked"] > max_slots:
                            self._state["parked"] = max_slots
                            self._state["evictions"] += 1
                        if budget_mib and self._state["bytes"] > budget_mib * 1048576:
                            self._state["bytes"] = budget_mib * 1048576
                        self._state["last_event"] = "parked"
                        self._state["last_tokens"] = tok
                        self._state["last_at"] = now
                        continue
                    m = self._RE_RESTORE.search(line)
                    if m:
                        tok = int(m.group(1))
                        self._state["restores"] += 1
                        self._state["last_event"] = "restored"
                        self._state["last_tokens"] = tok
                        self._state["last_at"] = now
                        continue
                    if self._RE_EVICT.search(line):
                        self._state["evictions"] += 1
        except OSError:
            pass
        return dict(self._state)


class NemochonkExpertHeat:
    """Serves GET /api/expert-heat from NemoChonk's `NCPR` (or Strata `STRP`) profile file."""

    _MAX_LAYERS = 512
    _MAX_EXPERTS = 4096
    _MAX_PAIRS = 1 << 20

    def __init__(self, profile_path: str | None) -> None:
        self.profile_path = profile_path.strip() if isinstance(profile_path, str) and profile_path.strip() else None
        self._cache_key: tuple[str, int, int] | None = None
        self._cache_parsed: dict[str, Any] | None = None

    @classmethod
    def parse(cls, blob: bytes) -> dict[str, Any] | None:
        if len(blob) < 16:
            return None
        magic_u32 = struct.unpack_from("<I", blob, 0)[0]
        # NemoChonk NCPR v1: <4I (magic=0x4E435052, ver=1, nl, ne) + float32[nl*ne] EMA scores
        if magic_u32 == 0x4E435052:
            _, ver, nl, ne = struct.unpack_from("<4I", blob, 0)
            total = nl * ne
            if ver != 1 or not (0 < nl <= cls._MAX_LAYERS and 0 < ne <= cls._MAX_EXPERTS):
                return None
            if len(blob) < 16 + 4 * total:
                return None
            emas = struct.unpack_from(f"<{total}f", blob, 16)
            scored = [(ema, idx) for idx, ema in enumerate(emas) if ema > 0.0]
            scored.sort(key=lambda item: (-item[0], item[1]))
            rank = [-1] * total
            for r_idx, (_, idx) in enumerate(scored):
                rank[idx] = r_idx
            return {"layers": nl, "experts": ne, "ranked": len(scored), "rank": rank}
        # Strata STRP compatibility
        if len(blob) >= 24 and blob[:4] == b"STRP":
            _, nl, ne, _, n = struct.unpack_from("<5I", blob, 4)
            if not (0 < nl <= cls._MAX_LAYERS and 0 < ne <= cls._MAX_EXPERTS and n <= min(cls._MAX_PAIRS, nl * ne)):
                return None
            if len(blob) < 24 + 4 * n:
                return None
            rank = [-1] * (nl * ne)
            ranked = 0
            for layer, expert in struct.iter_unpack("<HH", blob[24 : 24 + 4 * n]):
                if layer < nl and expert < ne and rank[layer * ne + expert] < 0:
                    rank[layer * ne + expert] = ranked
                    ranked += 1
            return {"layers": nl, "experts": ne, "ranked": ranked, "rank": rank}
        return None

    def view(self) -> tuple[int, dict[str, Any]]:
        if not self.profile_path:
            return 404, {"error": {"message": "this model does not save its expert profile"}}
        head: dict[str, Any] = {"configured": True, "every_min": 0, "saved_at": None}
        try:
            st = os.stat(self.profile_path)
        except OSError:
            return 200, head
        max_bytes = 24 + 4 * self._MAX_PAIRS
        if st.st_size > max_bytes:
            return 200, {**head, "saved_at": st.st_mtime, "error": "the saved profile is too large to show"}
        key = (self.profile_path, st.st_size, st.st_mtime_ns)
        if self._cache_key != key:
            try:
                with open(self.profile_path, "rb") as f:
                    blob = f.read(max_bytes)
            except OSError:
                return 200, head
            self._cache_key = key
            self._cache_parsed = self.parse(blob)
        if self._cache_parsed is None:
            return 200, {**head, "saved_at": st.st_mtime, "error": "the saved file is not an expert profile"}
        return 200, {**head, "saved_at": st.st_mtime, **self._cache_parsed}


class RuntimeStats:
    """Tracks live generation progress, sliding-window tok/s, request history, and lifetime totals."""

    def __init__(self) -> None:
        now = time.time()
        self.since = now
        self.queued = 0
        self.busy = False
        self.started_wall: float | None = None
        self.started_mono: float | None = None
        self.first_token_mono: float | None = None
        self.prompt_tokens = 0
        self.prompt_read = 0
        self.prompt_total = 0
        self.reused = 0
        self.generated = 0
        self.max_tokens = 0
        self.phase: str | None = None
        self.prefill_tok_s_mean: float | None = None
        self._tok_times: deque[float] = deque()
        self._last_prompt_tokens = 0
        self._next_id = 1
        self.history: deque[dict[str, Any]] = deque(maxlen=MAX_REQUEST_HISTORY)
        self.totals: dict[str, Any] = {
            "since": now,
            "requests": 0,
            "prompt_tokens": 0,
            "reused": 0,
            "output_tokens": 0,
            "prompt_ms": 0.0,
            "decode_ms": 0.0,
            "drafts_offered": 0,
            "drafts_accepted": 0,
        }

    def enter_queue(self) -> None:
        self.queued += 1

    def leave_queue(self) -> None:
        self.queued = max(0, self.queued - 1)

    def begin_request(self, prompt_tokens: int, max_tokens: int) -> None:
        self.busy = True
        self.started_wall = time.time()
        self.started_mono = time.monotonic()
        self.first_token_mono = None
        self.prompt_tokens = int(prompt_tokens)
        self.prompt_read = 0
        self.prompt_total = int(prompt_tokens)
        self.reused = 0
        self.generated = 0
        self.max_tokens = int(max_tokens)
        self.phase = "reading"
        self.prefill_tok_s_mean = None
        self._tok_times.clear()

    def on_resume(self, reused: int) -> None:
        self.reused = int(reused)
        self.prompt_read = max(self.prompt_read, self.reused)

    def on_pp(self, read: int, total: int, ms: float, tok_s: float) -> None:
        self.prompt_read = int(read)
        self.prompt_total = int(total)
        if tok_s > 0:
            self.prefill_tok_s_mean = float(tok_s)
        elif ms > 0 and read > self.reused:
            self.prefill_tok_s_mean = (read - self.reused) / (ms / 1000.0)

    def on_token(self, phase: str | None = None) -> None:
        now = time.monotonic()
        if self.first_token_mono is None:
            self.first_token_mono = now
            self.prompt_read = self.prompt_total
            if self.prefill_tok_s_mean is None and self.started_mono is not None:
                dt = max(1e-6, now - self.started_mono)
                fresh = max(0, self.prompt_tokens - self.reused)
                if fresh > 0:
                    self.prefill_tok_s_mean = fresh / dt
        self.generated += 1
        if phase:
            self.phase = phase
        elif self.phase == "reading":
            self.phase = "generating"
        self._tok_times.append(now)
        cutoff = now - RATE_WINDOW_S
        while len(self._tok_times) > 2 and self._tok_times[0] < cutoff:
            self._tok_times.popleft()

    def set_phase(self, phase: str) -> None:
        if self.busy:
            self.phase = phase

    def live_tok_s_mean(self) -> float | None:
        if not self.busy or self.first_token_mono is None or self.generated <= 0:
            return None
        dt = time.monotonic() - self.first_token_mono
        if dt <= 0.05:
            return None
        return self.generated / dt

    def live_tok_s(self) -> float | None:
        if not self.busy or self.first_token_mono is None or self.generated <= 0:
            return None
        now = time.monotonic()
        cutoff = now - RATE_WINDOW_S
        while len(self._tok_times) > 2 and self._tok_times[0] < cutoff:
            self._tok_times.popleft()
        if len(self._tok_times) >= 2:
            span = now - self._tok_times[0]
            if span >= 0.1:
                return (len(self._tok_times) - 1) / span
        return self.live_tok_s_mean()

    def finish_request(
        self,
        done: GenDone,
        *,
        finish: str | None = None,
        gen: int = 1,
    ) -> None:
        now = time.time()
        dur = max(0.0, time.monotonic() - self.started_mono) if self.started_mono is not None else (
            (done.prompt_ms + done.decode_ms) / 1000.0
        )
        decode_tok_s = (
            round(done.generated / (done.decode_ms / 1000.0), 2)
            if done.generated > 0 and done.decode_ms > 0
            else None
        )
        hit_rate = (
            round(done.vram_hits / done.vram_lookups, 4)
            if done.vram_lookups > 0
            else None
        )
        eff_finish = finish or done.finish or "stop"
        rec: dict[str, Any] = {
            "id": self._next_id,
            "time": now,
            "finish": eff_finish,
            "prompt_tokens": done.prompt_tokens,
            "reused": done.reused,
            "output_tokens": done.generated,
            "prompt_ms": round(done.prompt_ms, 2),
            "decode_ms": round(done.decode_ms, 2),
            "decode_tok_s": decode_tok_s,
            "hit_rate": hit_rate,
            "drafts_accepted": done.drafts_accepted,
            "drafts_offered": done.drafts_offered,
            "duration_s": round(dur, 2),
            "gen": gen,
        }
        self._next_id += 1
        self.history.append(rec)
        self._last_prompt_tokens = done.prompt_tokens
        self.totals["requests"] += 1
        self.totals["prompt_tokens"] += done.prompt_tokens
        self.totals["reused"] += done.reused
        self.totals["output_tokens"] += done.generated
        self.totals["prompt_ms"] += done.prompt_ms
        self.totals["decode_ms"] += done.decode_ms
        self.totals["drafts_offered"] += done.drafts_offered
        self.totals["drafts_accepted"] += done.drafts_accepted
        self._clear_live()

    def abort_request(self, finish: str = "error", gen: int = 1) -> None:
        if not self.busy:
            return
        now = time.time()
        dur = max(0.0, time.monotonic() - self.started_mono) if self.started_mono is not None else 0.0
        decode_ms = (
            max(0.0, (time.monotonic() - self.first_token_mono) * 1000.0)
            if self.first_token_mono is not None
            else 0.0
        )
        prompt_ms = (
            max(0.0, (self.first_token_mono - self.started_mono) * 1000.0)
            if self.first_token_mono is not None and self.started_mono is not None
            else dur * 1000.0
        )
        rec = {
            "id": self._next_id,
            "time": now,
            "finish": finish,
            "prompt_tokens": self.prompt_tokens,
            "reused": self.reused,
            "output_tokens": self.generated,
            "prompt_ms": round(prompt_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "decode_tok_s": round(self.generated / (decode_ms / 1000.0), 2) if self.generated > 0 and decode_ms > 0 else None,
            "hit_rate": None,
            "drafts_accepted": 0,
            "drafts_offered": 0,
            "duration_s": round(dur, 2),
            "gen": gen,
        }
        self._next_id += 1
        self.history.append(rec)
        self.totals["requests"] += 1
        self.totals["prompt_tokens"] += self.prompt_tokens
        self.totals["reused"] += self.reused
        self.totals["output_tokens"] += self.generated
        self.totals["prompt_ms"] += prompt_ms
        self.totals["decode_ms"] += decode_ms
        self._clear_live()

    def _clear_live(self) -> None:
        self.busy = False
        self.started_wall = None
        self.started_mono = None
        self.first_token_mono = None
        self.phase = None
        self._tok_times.clear()

    def state_name(self, loaded: bool) -> str:
        if self.busy and self.first_token_mono is None:
            return "reading"
        if self.busy:
            return "generating"
        if not loaded:
            return "unloaded"
        return "idle"

    def telemetry_extra(self) -> dict[str, Any]:
        if not self.busy:
            return {"tok_s": None, "prefill_tok_s_mean": None}
        return {
            "tok_s": round(self.live_tok_s(), 2) if self.live_tok_s() is not None else None,
            "prefill_tok_s_mean": (
                round(self.prefill_tok_s_mean, 2) if self.prefill_tok_s_mean is not None else None
            ),
        }

    def live_dict(self, loaded: bool) -> dict[str, Any]:
        state = self.state_name(loaded)
        tok_s = self.live_tok_s() if state == "generating" else None
        tok_s_mean = self.live_tok_s_mean() if state == "generating" else None
        out: dict[str, Any] = {
            "state": state,
            "queued": self.queued,
            "phase": self.phase if self.busy else None,
            "prompt_tokens": self.prompt_tokens if self.busy else None,
            "prompt_read": self.prompt_read if state == "reading" else None,
            "prompt_total": self.prompt_total if state == "reading" else None,
            "generated": self.generated if self.busy else None,
            "max_tokens": self.max_tokens if self.busy else None,
            "elapsed_s": (
                round(time.monotonic() - self.started_mono, 1)
                if self.busy and self.started_mono is not None
                else None
            ),
            "tok_s": round(tok_s, 1) if tok_s is not None else None,
            "tok_s_mean": round(tok_s_mean, 1) if tok_s_mean is not None else None,
            "prefill_tok_s_mean": (
                round(self.prefill_tok_s_mean, 1)
                if self.busy and self.prefill_tok_s_mean is not None
                else None
            ),
            "reused": self.reused if self.busy else None,
            "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None,
        }
        return out

    def status_dict(self, model: str, loaded: bool) -> dict[str, Any]:
        state = self.state_name(loaded)
        tok_s = self.live_tok_s() if state == "generating" else None
        tok_s_mean = self.live_tok_s_mean() if state == "generating" else None
        out: dict[str, Any] = {
            "model": model,
            "loaded": loaded,
            "state": state,
            "busy": self.busy,
            "queued": self.queued,
            "phase": self.phase if self.busy else None,
            "prompt_tokens": self.prompt_tokens if self.busy else self._last_prompt_tokens,
            "reused": self.reused if self.busy else 0,
            "generated": self.generated if self.busy else 0,
            "max_tokens": self.max_tokens if self.busy else 0,
        }
        if self.busy and self.started_mono is not None:
            out["elapsed_s"] = round(time.monotonic() - self.started_mono, 1)
        if tok_s is not None:
            out["tokens_per_s"] = round(tok_s, 1)
        if tok_s_mean is not None:
            out["tokens_per_s_mean"] = round(tok_s_mean, 1)
        return out


def _conversation_cache_view(
    engine_meta: dict[str, Any],
    hist: list[dict[str, Any]],
    totals: dict[str, Any],
    parked: dict[str, Any],
) -> dict[str, Any]:
    mib = engine_meta.get("conversation_cache_mib")
    last = hist[-1] if hist else None
    return {
        "enabled": isinstance(mib, int) and mib > 0,
        "budget_mib": mib if isinstance(mib, int) else None,
        "slots": engine_meta.get("conversation_cache_slots"),
        **parked,
        "requests": len(hist),
        "requests_reused": sum(1 for r in hist if (r.get("reused") or 0) > 0),
        "reused_tokens": totals.get("reused", 0),
        "prompt_tokens": totals.get("prompt_tokens", 0),
        "last_reused": last.get("reused") if last else None,
        "last_prompt": last.get("prompt_tokens") if last else None,
    }


class NemochonkEngine:
    """Drives `strata-nemochonk --serve` over async stdin/stdout pipes."""

    def __init__(
        self,
        exe: str,
        engine_args: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        engine_log: str | None = None,
        ready_timeout_s: float = 900.0,
        stats: RuntimeStats | None = None,
    ):
        self.exe = exe
        self.engine_args = list(engine_args)
        self.env = env
        self.cwd = cwd
        self.engine_log = engine_log
        self.ready_timeout_s = ready_timeout_s
        self.stats = stats or RuntimeStats()
        self.conv_log = NemochonkConvLog()

        self.proc: asyncio.subprocess.Process | None = None
        self._log_file = None
        self._lock = asyncio.Lock()
        self._lifecycle_lock = asyncio.Lock()
        self.ready = False
        self.unloaded = False
        self.gen = 0
        self.max_context = _parse_int_opt(_extract_cli_arg(self.engine_args, "--ctx")) or 65536
        self.can_stop = True
        self.info: dict[str, str] = {}
        self.start_time = time.monotonic()

        self.expert_profile_path = _extract_cli_arg(self.engine_args, "--expert-profile")
        self.conv_cache_slots = _parse_int_opt(_extract_cli_arg(self.engine_args, "--conversation-cache-slots"))
        self.conv_cache_mib = _parse_int_opt(_extract_cli_arg(self.engine_args, "--conversation-cache-mib"))
        self.conv_spill_mib = _parse_int_opt(_extract_cli_arg(self.engine_args, "--conversation-spill-mib"))

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None and self.ready

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    async def start(self) -> None:
        async with self._lifecycle_lock:
            if self.alive:
                return
            await self._start_unlocked()

    async def _start_unlocked(self) -> None:
        cmd = [self.exe, "--serve", *self.engine_args]
        LOGGER.info("Starting engine: %s", " ".join(cmd))
        stderr_target: Any = sys.stderr
        log_start = 0
        if self.engine_log:
            Path(self.engine_log).parent.mkdir(parents=True, exist_ok=True)
            try:
                log_start = os.path.getsize(self.engine_log)
            except OSError:
                log_start = 0
            self._log_file = open(self.engine_log, "ab", buffering=0)
            stderr_target = self._log_file

        proc_env = os.environ.copy()
        if self.env:
            proc_env.update(self.env)

        self.proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=stderr_target,
            cwd=self.cwd,
            env=proc_env,
            limit=16 * 1024 * 1024,
        )
        assert self.proc.stdout is not None
        deadline = time.monotonic() + self.ready_timeout_s
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                await self._close_unlocked()
                raise EngineError(f"Engine did not emit READY within {self.ready_timeout_s:.0f}s")
            try:
                raw = await asyncio.wait_for(self.proc.stdout.readline(), timeout=rem)
            except asyncio.TimeoutError:
                await self._close_unlocked()
                raise EngineError(f"Engine timed out waiting for READY after {self.ready_timeout_s:.0f}s")
            if not raw:
                rc = await self.proc.wait()
                raise EngineError(f"Engine exited before READY (rc={rc})")
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            if line.startswith("INFO "):
                for tok in line[5:].split():
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        self.info[k] = v
                LOGGER.info("Engine %s", line)
            elif line.startswith("READY"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    self.max_context = int(parts[1])
                self.can_stop = "stop" in parts[2:] or len(parts) <= 2
                self.ready = True
                self.unloaded = False
                self.gen += 1
                self.conv_log.reset(self.engine_log, log_start)
                LOGGER.info("Engine READY (gen=%d, max_context=%d, can_stop=%s)", self.gen, self.max_context, self.can_stop)
                return
            elif line.startswith("ERR "):
                raise EngineError(line[4:])
            else:
                LOGGER.debug("Engine startup line: %s", line)

    async def unload(self) -> str:
        if self.busy:
            return "busy"
        async with self._lifecycle_lock:
            if self.busy:
                return "busy"
            if not self.alive:
                self.unloaded = True
                return "not loaded"
            async with self._lock:
                await self._close_unlocked()
                self.unloaded = True
            return "unloaded"

    async def load(self) -> str:
        if self.alive:
            return "loaded"
        await self.start()
        return "loaded"

    def engine_meta(self, model_name: str) -> dict[str, Any]:
        info = self.info
        vram_slots, total_slots = _parse_vram_slots(info.get("vram_slots"))
        spec_k = _parse_int_opt(info.get("spec")) or 0
        kv_res = _parse_int_opt(info.get("kv_resident")) or 0
        conv_mib = _parse_int_opt(info.get("conv_cache"))
        if conv_mib is None:
            conv_mib = self.conv_cache_mib
        conv_spill = _parse_int_opt(info.get("conv_spill"))
        if conv_spill is None:
            conv_spill = self.conv_spill_mib
        ver_raw = info.get("engine", "strata-nemochonk-0.1")
        ver = ver_raw.removeprefix("strata-")
        meta: dict[str, Any] = {
            "model": model_name,
            "version": ver,
            "arch": info.get("arch", "nemochonk95b"),
            "backend": info.get("backend", "hip-gfx906"),
            "max_context": self.max_context,
            "kv": "fp16",
            "kv_resident": kv_res if kv_res > 0 else None,
            "expert_slots": vram_slots,
            "expert_total_slots": total_slots,
            "expert_cache_mib": round(vram_slots * NC_EXPERT_BYTES / 1048576.0, 1) if vram_slots else None,
            "spec": spec_k + 1 if spec_k > 0 else 0,
            "mtp_max": spec_k + 1 if spec_k > 0 else 0,
            "drafting": "mtp" if spec_k > 0 else None,
            "draft_conf": info.get("draft_conf"),
            "pool_workers": _parse_int_opt(info.get("pool_workers")),
            "images": False,
            "gen": self.gen,
            "conversation_cache_mib": conv_mib,
            "conversation_cache_slots": self.conv_cache_slots,
            "conversation_spill_mib": conv_spill,
        }
        return meta

    async def _send_line(self, line: str) -> None:
        if self.proc is None or self.proc.stdin is None or self.proc.returncode is not None:
            raise EngineError("Engine process is not running")
        self.proc.stdin.write((line + "\n").encode("utf-8"))
        await self.proc.stdin.drain()

    async def send_stop(self) -> None:
        if self.can_stop and self.proc is not None and self.proc.stdin is not None and self.proc.returncode is None:
            try:
                self.proc.stdin.write(b"STOP\n")
                await self.proc.stdin.drain()
            except Exception:
                pass

    @staticmethod
    def _parse_done(line: str, reused_from_resume: int, ttft_ms: float) -> GenDone:
        parts = line.split()
        # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish>
        #   [<drafts_accepted> <drafts_offered> [<reused> [<vram_hits> <vram_lookups>]]]
        # or trailing `accepted/drafted`
        done = GenDone(reused=reused_from_resume, ttft_ms=ttft_ms)
        if len(parts) >= 6:
            done.generated = int(parts[1])
            done.prompt_tokens = int(parts[2])
            done.prompt_ms = float(parts[3])
            done.decode_ms = float(parts[4])
            done.finish = parts[5]
        if len(parts) >= 7:
            if "/" in parts[6]:
                a, b = parts[6].split("/", 1)
                done.drafts_accepted = int(a)
                done.drafts_offered = int(b)
            elif len(parts) >= 8:
                done.drafts_accepted = int(parts[6])
                done.drafts_offered = int(parts[7])
                if len(parts) >= 9:
                    done.reused = int(parts[8])
                if len(parts) >= 11:
                    done.vram_hits = int(parts[9])
                    done.vram_lookups = int(parts[10])
        return done

    async def generate(
        self,
        prompt_ids: list[int],
        max_new: int,
        sampling: dict[str, Any],
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Yields `('resume', n)`, `('pp', {...})`, `('token', tid)`, `('done', GenDone)`."""
        if not prompt_ids:
            raise EngineError("Empty prompt_ids")
        if len(prompt_ids) >= self.max_context:
            raise ValueError(
                f"Prompt length ({len(prompt_ids)}) exceeds max_context ({self.max_context})"
            )
        max_new = max(1, min(int(max_new), self.max_context - len(prompt_ids)))

        in_queue = True
        self.stats.enter_queue()
        try:
            async with self._lock:
                self.stats.leave_queue()
                in_queue = False
                if not self.alive:
                    if self.unloaded:
                        await self.start()
                    else:
                        raise EngineError("Engine is not alive")
                assert self.proc is not None and self.proc.stdout is not None

                kv_parts: list[str] = []
                for key in (
                    "temperature",
                    "top_p",
                    "top_k",
                    "min_p",
                    "penalty_repeat",
                    "penalty_freq",
                    "penalty_present",
                    "penalty_last_n",
                    "seed",
                    "spec",
                    "draft_conf",
                ):
                    val = sampling.get(key)
                    if val is not None:
                        kv_parts.append(f"{key}={val}")

                ids_str = ",".join(str(t) for t in prompt_ids)
                cmd = f"GEN {max_new}" + (" " + " ".join(kv_parts) if kv_parts else "") + f" {ids_str}"
                t_req0 = time.monotonic()
                self.stats.begin_request(len(prompt_ids), max_new)
                await self._send_line(cmd)

                stop_sent = False
                reused = 0
                first_token_ms = 0.0
                saw_first_token = False
                finished = False
                recorded = False

                try:
                    while True:
                        if cancel_event is not None and cancel_event.is_set() and not stop_sent:
                            stop_sent = True
                            await self.send_stop()

                        raw = await self.proc.stdout.readline()
                        if not raw:
                            self.ready = False
                            raise EngineError("Engine stdout closed unexpectedly during generation")
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        if line.startswith("T "):
                            tid = int(line[2:])
                            if not saw_first_token:
                                saw_first_token = True
                                first_token_ms = (time.monotonic() - t_req0) * 1000.0
                            self.stats.on_token()
                            yield ("token", tid)
                        elif line.startswith("RESUME "):
                            reused = int(line[7:].split()[0])
                            self.stats.on_resume(reused)
                            yield ("resume", reused)
                        elif line.startswith("PP "):
                            parts = line.split()
                            if len(parts) >= 5:
                                pp_read = int(parts[1])
                                pp_total = int(parts[2])
                                pp_ms = float(parts[3])
                                pp_tps = float(parts[4])
                                self.stats.on_pp(pp_read, pp_total, pp_ms, pp_tps)
                                yield (
                                    "pp",
                                    {
                                        "read": pp_read,
                                        "total": pp_total,
                                        "ms": pp_ms,
                                        "tok_s": pp_tps,
                                    },
                                )
                        elif line.startswith("DONE "):
                            finished = True
                            if not saw_first_token:
                                first_token_ms = (time.monotonic() - t_req0) * 1000.0
                            done = self._parse_done(line, reused, first_token_ms)
                            self.stats.finish_request(done, gen=self.gen)
                            recorded = True
                            yield ("done", done)
                            return
                        elif line.startswith("ERR "):
                            finished = True
                            self.stats.abort_request("error", gen=self.gen)
                            recorded = True
                            raise EngineError(line[4:])
                finally:
                    # If consumer exited early (e.g. client disconnect or stop-string match),
                    # send STOP and drain until DONE so the pipe never gets out of sync!
                    if not finished and self.proc is not None and self.proc.returncode is None:
                        if not stop_sent:
                            await self.send_stop()
                        drained_done: GenDone | None = None
                        try:
                            while True:
                                raw = await asyncio.wait_for(self.proc.stdout.readline(), timeout=60.0)
                                if not raw:
                                    self.ready = False
                                    break
                                ln = raw.decode("utf-8", errors="replace").strip()
                                if ln.startswith("DONE "):
                                    drained_done = self._parse_done(ln, reused, first_token_ms)
                                    break
                                if ln.startswith("ERR "):
                                    break
                        except Exception:
                            LOGGER.warning("Failed draining engine after cancel; terminating engine")
                            await self._close_unlocked()
                        if not recorded:
                            if drained_done is not None:
                                self.stats.finish_request(drained_done, finish="cancel", gen=self.gen)
                            else:
                                self.stats.abort_request("cancel", gen=self.gen)
                            recorded = True
                    elif not recorded:
                        self.stats.abort_request("error", gen=self.gen)
                        recorded = True
        finally:
            if in_queue:
                self.stats.leave_queue()

    async def close(self) -> None:
        async with self._lifecycle_lock:
            await self._close_unlocked()

    async def _close_unlocked(self) -> None:
        self.ready = False
        proc = self.proc
        self.proc = None
        if proc is not None and proc.returncode is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write(b"QUIT\n")
                    await proc.stdin.drain()
                await asyncio.wait_for(proc.wait(), timeout=15.0)
            except Exception:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                except Exception:
                    proc.kill()
                    await proc.wait()
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None


# ---------------------------------------------------------------------------
# Mock engine for offline/CI unit testing (`--mock-engine`)
# ---------------------------------------------------------------------------


class MockNemochonkEngine:
    """In-process mock implementing the exact same interface as NemochonkEngine."""

    def __init__(self, tokenizer: TekkenV15Tokenizer, *, stats: RuntimeStats | None = None, expert_profile_path: str | None = None):
        self.tok = tokenizer
        self.stats = stats or RuntimeStats()
        self.conv_log = NemochonkConvLog()
        self.max_context = 262144
        self.ready = True
        self.unloaded = False
        self.gen = 1
        self.info = {
            "engine": "mock-nemochonk-0.1",
            "arch": "nemochonk95b",
            "backend": "mock",
            "ctx": "262144",
            "kv_resident": "65536",
            "spec": "3",
            "draft_conf": "0.250",
            "vram_slots": "8100/14848",
            "pool_workers": "18",
            "conv_cache": "16384",
            "conv_spill": "102400",
        }
        self.start_time = time.monotonic()
        self._lock = asyncio.Lock()
        self._last_ids: list[int] = []
        self.expert_profile_path = expert_profile_path
        self.conv_cache_slots = 16
        self.conv_cache_mib = 16384
        self.conv_spill_mib = 102400

    @property
    def alive(self) -> bool:
        return self.ready

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    async def start(self) -> None:
        self.ready = True
        self.unloaded = False
        self.gen += 1

    async def close(self) -> None:
        self.ready = False

    async def unload(self) -> str:
        if self.busy:
            return "busy"
        if not self.ready:
            self.unloaded = True
            return "not loaded"
        self.ready = False
        self.unloaded = True
        return "unloaded"

    async def load(self) -> str:
        if self.ready:
            return "loaded"
        await self.start()
        return "loaded"

    def engine_meta(self, model_name: str) -> dict[str, Any]:
        return NemochonkEngine.engine_meta(self, model_name)  # type: ignore[arg-type]

    async def generate(
        self,
        prompt_ids: list[int],
        max_new: int,
        sampling: dict[str, Any],
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[tuple[str, Any]]:
        self.stats.enter_queue()
        async with self._lock:
            self.stats.leave_queue()
            if not self.ready and self.unloaded:
                await self.start()
            self.stats.begin_request(len(prompt_ids), max_new)
            reused = 0
            for a, b in zip(self._last_ids, prompt_ids):
                if a == b:
                    reused += 1
                else:
                    break
            if reused > 0:
                self.stats.on_resume(reused)
                yield ("resume", reused)
            self.stats.on_pp(len(prompt_ids), len(prompt_ids), 10.0, max(1.0, (len(prompt_ids) - reused) / 0.01))
            decoded_prompt = self.tok.decode(prompt_ids, skip_special_tokens=False)
            if "[AVAILABLE_TOOLS]" in decoded_prompt and "weather" in decoded_prompt.lower():
                out_ids = [
                    self.tok.begin_think,
                    *self.tok.encode_ordinary("The user wants the weather. I should call get_weather."),
                    self.tok.end_think,
                    self.tok.tool_calls,
                    *self.tok.encode_ordinary("get_weather"),
                    self.tok.args_id,
                    *self.tok.encode_ordinary('{"location": "Tokyo"}'),
                    self.tok.eos_id,
                ]
            else:
                effort = "high"
                if '"reasoning_effort": "low"' in decoded_prompt:
                    effort = "low"
                elif '"reasoning_effort": "max"' in decoded_prompt:
                    effort = "max"
                think_txt = {
                    "low": "Quick check.",
                    "high": "Let us think step by step to verify.",
                    "max": "Deep multi-step verification across all edge cases.",
                }[effort]
                out_ids = [
                    self.tok.begin_think,
                    *self.tok.encode_ordinary(think_txt),
                    self.tok.end_think,
                    *self.tok.encode_ordinary(f"Mock answer (effort={effort})."),
                    self.tok.eos_id,
                ]
            out_ids = out_ids[:max_new]
            emitted: list[int] = []
            for tid in out_ids:
                if cancel_event is not None and cancel_event.is_set():
                    break
                emitted.append(tid)
                self.stats.on_token()
                yield ("token", tid)
                await asyncio.sleep(0)
            self._last_ids = list(prompt_ids) + emitted
            done = GenDone(
                generated=len(emitted),
                prompt_tokens=len(prompt_ids),
                prompt_ms=10.0,
                decode_ms=max(1.0, len(emitted) * 5.0),
                finish="stop" if emitted and emitted[-1] == self.tok.eos_id else "length",
                drafts_accepted=max(0, len(emitted) - 2),
                drafts_offered=len(emitted),
                reused=reused,
                vram_hits=80,
                vram_lookups=100,
                ttft_ms=12.0,
            )
            self.stats.finish_request(done, gen=self.gen)
            yield ("done", done)


# ---------------------------------------------------------------------------
# Async HTTP/1.1 Server (OpenAI + Anthropic APIs)
# ---------------------------------------------------------------------------


def _build_sampling(
    body: dict[str, Any],
    *,
    default_temp: float,
    default_top_p: float,
    default_min_p: float,
) -> dict[str, Any]:
    raw_temp = body.get("temperature")
    temp = default_temp if raw_temp is None else float(raw_temp)
    raw_top_p = body.get("top_p")
    top_p = default_top_p if raw_top_p is None else float(raw_top_p)
    raw_min_p = body.get("min_p")
    if raw_min_p is not None:
        min_p: float | None = float(raw_min_p)
    elif temp == 0.0:
        min_p = 0.0
    else:
        min_p = default_min_p

    sampling: dict[str, Any] = {
        "temperature": temp,
        "top_p": top_p,
        "min_p": min_p,
    }
    if body.get("top_k") is not None:
        sampling["top_k"] = int(body["top_k"])
    if body.get("repetition_penalty") is not None:
        sampling["penalty_repeat"] = float(body["repetition_penalty"])
    if body.get("frequency_penalty") is not None:
        sampling["penalty_freq"] = float(body["frequency_penalty"])
    if body.get("presence_penalty") is not None:
        sampling["penalty_present"] = float(body["presence_penalty"])
    if body.get("penalty_last_n") is not None:
        sampling["penalty_last_n"] = int(body["penalty_last_n"])
    if body.get("seed") is not None:
        sampling["seed"] = int(body["seed"])
    if body.get("spec") is not None:
        sampling["spec"] = int(body["spec"])
    if body.get("draft_conf") is not None:
        sampling["draft_conf"] = float(body["draft_conf"])
    return sampling


def _extract_stop_strings(raw_stop: Any) -> list[str]:
    if raw_stop is None:
        return []
    if isinstance(raw_stop, str):
        return [raw_stop] if raw_stop else []
    if isinstance(raw_stop, list):
        return [str(s) for s in raw_stop if isinstance(s, str) and s]
    return []


def _extract_reasoning_effort(body: dict[str, Any], default_effort: str) -> str:
    if "reasoning_effort" in body and body["reasoning_effort"] is not None:
        return normalize_reasoning_effort(body["reasoning_effort"], default=default_effort)
    reasoning_obj = body.get("reasoning")
    if isinstance(reasoning_obj, dict) and reasoning_obj.get("effort") is not None:
        return normalize_reasoning_effort(reasoning_obj["effort"], default=default_effort)
    ctk = body.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        if ctk.get("reasoning_effort") is not None:
            return normalize_reasoning_effort(ctk["reasoning_effort"], default=default_effort)
        if ctk.get("enable_thinking") is False:
            return "low"
    # Anthropic thinking parameter
    thinking = body.get("thinking")
    if isinstance(thinking, dict):
        ttype = str(thinking.get("type", "")).lower()
        if ttype == "disabled":
            return "low"
        if ttype == "enabled":
            budget = thinking.get("budget_tokens")
            if isinstance(budget, (int, float)):
                if budget <= 2048:
                    return "low"
                if budget >= 16384:
                    return "max"
                return "high"
            return default_effort
    return default_effort


def _anthropic_to_openai_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    sys_field = body.get("system")
    if isinstance(sys_field, str) and sys_field:
        messages.append({"role": "system", "content": sys_field})
    elif isinstance(sys_field, list):
        sys_txt = "\n".join(
            str(b.get("text", ""))
            for b in sys_field
            if isinstance(b, dict) and b.get("type") == "text"
        )
        if sys_txt:
            messages.append({"role": "system", "content": sys_txt})

    for m in body.get("messages") or []:
        role = str(m.get("role", "user")).lower()
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": str(content or "")})
            continue

        if role == "assistant":
            text_parts: list[str] = []
            think_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text", "")))
                elif btype == "thinking":
                    think_parts.append(str(block.get("thinking", "")))
                elif btype == "tool_use":
                    tool_calls.append(
                        {
                            "id": str(block.get("id") or generate_mistral_call_id()),
                            "type": "function",
                            "function": {
                                "name": str(block.get("name", "")),
                                "arguments": json.dumps(block.get("input", {}), ensure_ascii=False),
                            },
                        }
                    )
            msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
            if think_parts:
                msg["reasoning_content"] = "".join(think_parts)
            if tool_calls:
                msg["tool_calls"] = tool_calls
            messages.append(msg)
        else:
            # User turn may contain tool_result blocks + text blocks
            user_text_parts: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                btype = block.get("type")
                if btype == "tool_result":
                    if user_text_parts:
                        messages.append({"role": "user", "content": "".join(user_text_parts)})
                        user_text_parts.clear()
                    res_content = block.get("content", "")
                    if isinstance(res_content, list):
                        res_content = "".join(
                            str(p.get("text", ""))
                            for p in res_content
                            if isinstance(p, dict) and p.get("type") == "text"
                        )
                    elif not isinstance(res_content, str):
                        res_content = json.dumps(res_content, ensure_ascii=False)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(block.get("tool_use_id", "")),
                            "content": res_content,
                        }
                    )
                elif btype == "text":
                    user_text_parts.append(str(block.get("text", "")))
            if user_text_parts:
                messages.append({"role": "user", "content": "".join(user_text_parts)})
    return messages


class NemochonkHTTPServer:
    """Zero-dependency asyncio HTTP/1.1 server for NemoChonk-95B + Strata Web UI."""

    def __init__(
        self,
        engine: NemochonkEngine | MockNemochonkEngine,
        tokenizer: TekkenV15Tokenizer,
        *,
        model_name: str = "nemochonk-nano-95b",
        api_key: str = "",
        default_reasoning_effort: str = DEFAULT_REASONING_EFFORT,
        default_temperature: float = DEFAULT_TEMPERATURE,
        default_top_p: float = DEFAULT_TOP_P,
        default_min_p: float = DEFAULT_MIN_P,
        exact_reply_cache: bool = True,
        web_dir: Path | None = None,
        telemetry: Any = None,
        expert_heat: NemochonkExpertHeat | None = None,
    ):
        self.engine = engine
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.api_key = api_key
        self.default_reasoning_effort = default_reasoning_effort
        self.default_temperature = default_temperature
        self.default_top_p = default_top_p
        self.default_min_p = default_min_p
        self.reply_cache = ExactReplyCache(max_entries=256 if exact_reply_cache else 0)
        self.web_dir = web_dir or (_SERVE_DIR / "web")
        self.telemetry = telemetry
        self.expert_heat = expert_heat or NemochonkExpertHeat(getattr(engine, "expert_profile_path", None))
        self.shared_defaults: dict[str, Any] = {}
        self.started_at = int(time.time())
        self._server: asyncio.AbstractServer | None = None

    async def start(self, host: str, port: int) -> None:
        self._server = await asyncio.start_server(self._handle_client, host, port, limit=16 * 1024 * 1024)
        LOGGER.info(
            "HTTP server listening on http://%s:%d (model=%s, web_ui=%s)",
            host,
            port,
            self.model_name,
            "on" if (self.web_dir / "index.html").is_file() else "missing",
        )

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self.telemetry is not None:
            try:
                self.telemetry.close()
            except Exception:
                pass
            self.telemetry = None

    # ---- HTTP/1.1 framing ----

    @staticmethod
    async def _read_http_request(
        reader: asyncio.StreamReader,
    ) -> tuple[str, str, str, dict[str, str], bytes] | None:
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=30.0)
        except asyncio.TimeoutError:
            return None
        if not req_line:
            return None
        line_str = req_line.decode("latin-1").strip()
        if not line_str:
            return None
        parts = line_str.split(" ")
        if len(parts) < 2:
            raise ValueError("Malformed HTTP request line")
        method = parts[0].upper()
        raw_target = parts[1]
        path, _, query = raw_target.partition("?")

        headers: dict[str, str] = {}
        while True:
            hline = await reader.readline()
            if not hline or hline in (b"\r\n", b"\n"):
                break
            dec = hline.decode("latin-1").strip()
            if ":" in dec:
                k, v = dec.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        body = b""
        te = headers.get("transfer-encoding", "").lower()
        if "chunked" in te:
            chunks = bytearray()
            while True:
                size_line = await reader.readline()
                if not size_line:
                    break
                size_str = size_line.decode("latin-1").strip().split(";", 1)[0]
                sz = int(size_str, 16)
                if sz == 0:
                    await reader.readline()
                    break
                chunks.extend(await reader.readexactly(sz))
                await reader.readexactly(2)  # CRLF
            body = bytes(chunks)
        elif "content-length" in headers:
            cl = int(headers["content-length"])
            if cl > 0:
                body = await reader.readexactly(cl)

        return method, path, query, headers, body

    @staticmethod
    async def _send_bytes(
        writer: asyncio.StreamWriter,
        status: int,
        reason: str,
        content_type: str,
        raw: bytes,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        lines = [
            f"HTTP/1.1 {status} {reason}",
            f"Content-Type: {content_type}",
            f"Content-Length: {len(raw)}",
        ]
        if extra_headers:
            for k, v in extra_headers.items():
                lines.append(f"{k}: {v}")
        lines.append("Connection: close")
        hdr = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
        writer.write(hdr + raw)
        await writer.drain()

    @staticmethod
    async def _send_json(
        writer: asyncio.StreamWriter, status: int, reason: str, payload: Any
    ) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        hdr = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json; charset=utf-8\r\n"
            f"Content-Length: {len(raw)}\r\n"
            f"Access-Control-Allow-Origin: *\r\n"
            f"Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key, anthropic-version\r\n"
            f"Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(hdr + raw)
        await writer.drain()

    @staticmethod
    async def _start_sse(writer: asyncio.StreamWriter) -> None:
        hdr = (
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n"
        ).encode("latin-1")
        writer.write(hdr)
        await writer.drain()

    @staticmethod
    async def _write_sse(writer: asyncio.StreamWriter, data: str, event: str | None = None) -> bool:
        try:
            if event:
                frame = f"event: {event}\ndata: {data}\n\n".encode("utf-8")
            else:
                frame = f"data: {data}\n\n".encode("utf-8")
            writer.write(frame)
            await writer.drain()
            return True
        except (ConnectionError, BrokenPipeError, OSError):
            return False

    def _check_auth(self, headers: dict[str, str]) -> bool:
        if not self.api_key:
            return True
        auth = headers.get("authorization", "")
        if auth.lower().startswith("bearer ") and auth[7:].strip() == self.api_key:
            return True
        if headers.get("x-api-key", "").strip() == self.api_key:
            return True
        return False

    @staticmethod
    def _is_own_origin(headers: dict[str, str]) -> bool:
        origin = headers.get("origin", "").strip()
        if not origin:
            return True
        host = headers.get("host", "").strip().lower()
        if not host:
            return False
        parsed = urlsplit(origin)
        return parsed.netloc.lower() == host

    def _serve_static_asset(self, path: str) -> tuple[bytes, str, dict[str, str]] | None:
        if path in ("", "/", "/index.html"):
            f = self.web_dir / "index.html"
            if f.is_file():
                return (
                    f.read_bytes(),
                    "text/html; charset=utf-8",
                    {"Content-Security-Policy": PAGE_CSP, "Cache-Control": "no-cache"},
                )
            return None
        if path == "/favicon.ico":
            f = self.web_dir / "favicon.svg"
            if f.is_file():
                return f.read_bytes(), "image/svg+xml", {"Cache-Control": "max-age=86400"}
            return None
        if path.startswith("/fonts/"):
            name = path[len("/fonts/") :]
            if "/" in name or "\\" in name or ".." in name or not name.endswith(".woff2"):
                return None
            f = self.web_dir / "fonts" / name
            if f.is_file():
                return f.read_bytes(), "font/woff2", {"Cache-Control": "max-age=86400"}
            return None
        if path.startswith(("/web/locales/", "/web/vendor/")):
            if _web_subtree_file is not None:
                sub = _web_subtree_file(path, web=self.web_dir)
                if sub is not None:
                    return sub[0].read_bytes(), sub[1], {"Cache-Control": "no-cache"}
            return None
        if path.startswith("/web/"):
            name = path[len("/web/") :]
            types = {
                ".css": "text/css; charset=utf-8",
                ".js": "text/javascript; charset=utf-8",
                ".svg": "image/svg+xml",
            }
            ext = os.path.splitext(name)[1]
            if "/" in name or "\\" in name or ".." in name or ext not in types:
                return None
            f = self.web_dir / name
            if f.is_file():
                return f.read_bytes(), types[ext], {"Cache-Control": "no-cache"}
            return None
        return None

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            req = await self._read_http_request(reader)
            if req is None:
                return
            method, path, query, headers, body_bytes = req
            norm_path = path.rstrip("/") if path != "/" else "/"

            if method == "OPTIONS":
                await self._send_json(writer, 200, "OK", {"ok": True})
                return

            if method == "GET" and norm_path in ("/health", "/healthz", "/api/health"):
                await self._handle_health(writer)
                return

            if method == "GET" and (
                norm_path in ("/", "/index.html", "/favicon.ico")
                or path.startswith(("/web/", "/fonts/"))
            ):
                asset = self._serve_static_asset(path if path.startswith(("/web/", "/fonts/")) else norm_path)
                if asset is not None:
                    raw, ctype, extra = asset
                    await self._send_bytes(writer, 200, "OK", ctype, raw, extra)
                    return
                await self._send_json(
                    writer,
                    404,
                    "Not Found",
                    {"error": {"message": f"Static asset not found: {path}", "type": "not_found"}},
                )
                return

            if not self._check_auth(headers):
                await self._send_json(
                    writer,
                    401,
                    "Unauthorized",
                    {"error": {"message": "Invalid API key", "type": "authentication_error"}},
                )
                return

            if method == "GET" and norm_path == "/metrics":
                await self._handle_metrics(writer, query)
            elif method == "GET" and norm_path == "/status":
                await self._handle_status(writer)
            elif method == "GET" and norm_path == "/slots":
                await self._handle_slots(writer)
            elif method == "GET" and norm_path == "/api/expert-heat":
                await self._handle_expert_heat(writer)
            elif method == "GET" and norm_path == "/settings":
                await self._send_json(
                    writer,
                    200,
                    "OK",
                    {"shared": bool(self.shared_defaults), "defaults": dict(self.shared_defaults)},
                )
            elif method == "POST" and norm_path == "/settings":
                await self._handle_settings_post(writer, headers, body_bytes)
            elif method == "GET" and norm_path == "/mcp":
                await self._send_json(writer, 200, "OK", {"servers": [], "tools": 0})
            elif method == "POST" and norm_path == "/unload":
                await self._handle_unload(writer, headers)
            elif method == "POST" and norm_path == "/load":
                await self._handle_load(writer, headers)
            elif method == "GET" and (
                norm_path in ("/v1/models", "/models")
                or norm_path.startswith(("/v1/models/", "/models/"))
            ):
                await self._handle_models(writer, norm_path)
            elif method == "POST" and norm_path in ("/v1/chat/completions", "/chat/completions"):
                await self._handle_chat_completions(writer, body_bytes)
            elif method == "POST" and norm_path in ("/v1/completions", "/completions"):
                await self._handle_completions(writer, body_bytes)
            elif method == "POST" and norm_path in ("/v1/messages", "/messages"):
                await self._handle_anthropic_messages(writer, body_bytes)
            else:
                await self._send_json(
                    writer,
                    404,
                    "Not Found",
                    {"error": {"message": f"Unknown route {method} {path}", "type": "not_found"}},
                )
        except ValueError as exc:
            await self._send_json(
                writer,
                400,
                "Bad Request",
                {"error": {"message": str(exc), "type": "invalid_request_error"}},
            )
        except EngineError as exc:
            LOGGER.error("Engine error: %s", exc)
            await self._send_json(
                writer,
                503,
                "Service Unavailable",
                {"error": {"message": str(exc), "type": "engine_error"}},
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("Unhandled error handling HTTP request")
            try:
                await self._send_json(
                    writer,
                    500,
                    "Internal Server Error",
                    {"error": {"message": str(exc), "type": "server_error"}},
                )
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    # ---- Route handlers ----

    async def _handle_health(self, writer: asyncio.StreamWriter) -> None:
        loaded = self.engine.alive
        healthy = loaded or bool(getattr(self.engine, "unloaded", False))
        payload = {
            "status": "ok" if healthy else "loading",
            "ok": loaded,
            "loaded": loaded,
            "service": "strata",
            "model": self.model_name,
            "family": "nemochonk",
            "arch": "nemochonk95b",
            "images": False,
            "image_generation": False,
            "api_key": bool(self.api_key),
            "tokenizer": f"tekken-{self.tokenizer.version}",
            "vocab_size": self.tokenizer.vocab_size,
            "max_context": self.engine.max_context,
            "default_reasoning_effort": self.default_reasoning_effort,
            "default_sampling": {
                "temperature": self.default_temperature,
                "top_p": self.default_top_p,
                "min_p": self.default_min_p,
            },
            "busy": self.engine.busy,
            "uptime_s": round(time.monotonic() - self.engine.start_time, 1),
            "engine": self.engine.info,
        }
        await self._send_json(
            writer,
            200 if healthy else 503,
            "OK" if healthy else "Service Unavailable",
            payload,
        )

    async def _handle_metrics(self, writer: asyncio.StreamWriter, query: str) -> None:
        qs = parse_qs(query)
        all_requests = qs.get("requests", [""])[0] == "all"
        loaded = self.engine.alive
        eng_meta = self.engine.engine_meta(self.model_name)
        stats = self.engine.stats
        hist = list(stats.history)
        totals = dict(stats.totals)
        parked = self.engine.conv_log.poll(
            budget_mib=eng_meta.get("conversation_cache_mib"),
            max_slots=eng_meta.get("conversation_cache_slots"),
        )
        tel = (
            self.telemetry.snapshot()
            if self.telemetry is not None
            else {"now": {}, "history": {}, "static": {}}
        )
        payload = {
            "engine": eng_meta,
            "live": stats.live_dict(loaded),
            "requests": hist[::-1] if all_requests else hist[::-1][:12],
            "requests_kept": len(hist),
            "totals": totals,
            "conversation_cache": _conversation_cache_view(eng_meta, hist, totals, parked),
            "hardware": tel.get("now") or {},
            "hardware_static": tel.get("static") or {},
            "history": tel.get("history") or {},
            "time": time.time(),
        }
        await self._send_json(writer, 200, "OK", payload)

    async def _handle_status(self, writer: asyncio.StreamWriter) -> None:
        await self._send_json(
            writer,
            200,
            "OK",
            self.engine.stats.status_dict(self.model_name, self.engine.alive),
        )

    async def _handle_slots(self, writer: asyncio.StreamWriter) -> None:
        if not self.engine.alive:
            await self._send_json(writer, 200, "OK", [])
            return
        st = self.engine.stats
        in_use = st.prompt_tokens if st.busy else st._last_prompt_tokens
        await self._send_json(
            writer,
            200,
            "OK",
            [
                {
                    "id": 0,
                    "n_ctx": self.engine.max_context,
                    "is_processing": st.busy,
                    "n_prompt_tokens": in_use,
                }
            ],
        )

    async def _handle_expert_heat(self, writer: asyncio.StreamWriter) -> None:
        status, payload = self.expert_heat.view()
        reason = "OK" if status == 200 else "Not Found"
        await self._send_json(writer, status, reason, payload)

    async def _handle_settings_post(
        self, writer: asyncio.StreamWriter, headers: dict[str, str], body_bytes: bytes
    ) -> None:
        if not self._is_own_origin(headers):
            await self._send_json(
                writer,
                403,
                "Forbidden",
                {"error": {"message": "Cross-origin settings update is not allowed", "type": "forbidden"}},
            )
            return
        body = self._parse_json_body(body_bytes)
        defaults = body.get("defaults")
        if defaults is None:
            self.shared_defaults = {}
        elif isinstance(defaults, dict):
            cleaned: dict[str, Any] = {}
            if defaults.get("reasoning_effort") is not None:
                cleaned["reasoning_effort"] = normalize_reasoning_effort(
                    defaults["reasoning_effort"], default=self.default_reasoning_effort
                )
            for k in ("temperature", "top_p", "min_p"):
                if defaults.get(k) is not None:
                    cleaned[k] = float(defaults[k])
            for k in ("top_k", "seed", "max_tokens"):
                if defaults.get(k) is not None:
                    cleaned[k] = int(defaults[k])
            self.shared_defaults = cleaned
        else:
            raise ValueError("`defaults` must be an object or null")
        await self._send_json(
            writer,
            200,
            "OK",
            {"shared": bool(self.shared_defaults), "defaults": dict(self.shared_defaults)},
        )

    async def _handle_unload(self, writer: asyncio.StreamWriter, headers: dict[str, str]) -> None:
        if not self._is_own_origin(headers):
            await self._send_json(
                writer,
                403,
                "Forbidden",
                {"error": {"message": "Cross-origin unload is not allowed", "type": "forbidden"}},
            )
            return
        res = await self.engine.unload()
        code, reason = (409, "Conflict") if res == "busy" else (200, "OK")
        await self._send_json(writer, code, reason, {"status": res})

    async def _handle_load(self, writer: asyncio.StreamWriter, headers: dict[str, str]) -> None:
        if not self._is_own_origin(headers):
            await self._send_json(
                writer,
                403,
                "Forbidden",
                {"error": {"message": "Cross-origin load is not allowed", "type": "forbidden"}},
            )
            return
        res = await self.engine.load()
        await self._send_json(writer, 200, "OK", {"status": res})

    def _apply_shared_defaults(self, body: dict[str, Any]) -> dict[str, Any]:
        if not self.shared_defaults:
            return body
        merged = dict(body)
        for k, v in self.shared_defaults.items():
            if k == "reasoning_effort":
                if (
                    "reasoning_effort" not in merged
                    and "reasoning" not in merged
                    and "thinking" not in merged
                    and not isinstance(merged.get("chat_template_kwargs"), dict)
                ):
                    merged[k] = v
            elif k == "max_tokens":
                if merged.get("max_tokens") is None and merged.get("max_completion_tokens") is None:
                    merged[k] = v
            elif merged.get(k) is None:
                merged[k] = v
        return merged

    async def _handle_models(self, writer: asyncio.StreamWriter, norm_path: str) -> None:
        ctx = self.engine.max_context
        model_obj = {
            "id": self.model_name,
            "object": "model",
            "created": self.started_at,
            "owned_by": "mistralai-strata-mi50",
            "status": {"value": "loaded" if self.engine.alive else "unloaded"},
            "max_model_len": ctx,
            "context_length": ctx,
            "max_context_length": ctx,
            "reasoning_efforts": list(_ALLOWED_EFFORTS),
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        }
        if norm_path in ("/v1/models", "/models"):
            await self._send_json(writer, 200, "OK", {"object": "list", "data": [model_obj]})
            return
        head = "/v1/models/" if norm_path.startswith("/v1/models/") else "/models/"
        asked = norm_path[len(head) :]
        if asked == self.model_name:
            await self._send_json(writer, 200, "OK", model_obj)
        else:
            await self._send_json(
                writer,
                404,
                "Not Found",
                {
                    "error": {
                        "message": f"The model '{asked}' does not exist",
                        "type": "invalid_request_error",
                        "param": "model",
                        "code": "model_not_found",
                    }
                },
            )

    @staticmethod
    def _parse_json_body(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            raise ValueError("Empty JSON request body")
        try:
            obj = json.loads(body_bytes.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError("JSON body must be an object")
        return obj

    async def _handle_chat_completions(
        self, writer: asyncio.StreamWriter, body_bytes: bytes
    ) -> None:
        body = self._apply_shared_defaults(self._parse_json_body(body_bytes))
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("`messages` must be a non-empty list")

        model = str(body.get("model") or self.model_name)
        stream = bool(body.get("stream", False))
        stream_opts = body.get("stream_options") or {}
        include_usage = bool(stream_opts.get("include_usage", True)) if isinstance(stream_opts, dict) else True

        max_tokens = body.get("max_completion_tokens")
        if max_tokens is None:
            max_tokens = body.get("max_tokens")
        max_new = int(max_tokens) if max_tokens is not None else 4096

        reasoning_effort = _extract_reasoning_effort(body, self.default_reasoning_effort)
        tools = body.get("tools")
        tool_choice = body.get("tool_choice")
        response_format = body.get("response_format")
        continue_final = bool(body.get("continue_final_message", False))
        stop_strings = _extract_stop_strings(body.get("stop"))
        sampling = _build_sampling(
            body,
            default_temp=self.default_temperature,
            default_top_p=self.default_top_p,
            default_min_p=self.default_min_p,
        )

        prompt_ids = self.tokenizer.format_chat(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            reasoning_effort=reasoning_effort,
            response_format=response_format,
            continue_final_message=continue_final,
            exact_reply_lookup=self.reply_cache.get,
        )

        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        parser = MistralV15OutputParser(self.tokenizer)
        cancel_ev = asyncio.Event()
        raw_generated_ids: list[int] = []
        done_info = GenDone(prompt_tokens=len(prompt_ids))
        hit_stop_str = False
        max_stop_len = max((len(s) for s in stop_strings), default=0)
        pending_content = ""

        if stream:
            await self._start_sse(writer)
            # Initial role chunk
            first_chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            if not await self._write_sse(writer, json.dumps(first_chunk, ensure_ascii=False)):
                return

        async for kind, val in self.engine.generate(prompt_ids, max_new, sampling, cancel_ev):
            if kind == "token":
                tid = int(val)
                raw_generated_ids.append(tid)
                ev = parser.feed_token(tid)
                self.engine.stats.set_phase(
                    "thinking" if parser.state == "thinking"
                    else "tool call" if parser.state in ("tool_name", "tool_args")
                    else "answering"
                )

                if stop_strings and ev.content_delta:
                    pending_content += ev.content_delta
                    cut_idx = -1
                    for s in stop_strings:
                        pos = pending_content.find(s)
                        if pos >= 0 and (cut_idx < 0 or pos < cut_idx):
                            cut_idx = pos
                    if cut_idx >= 0:
                        ev.content_delta = pending_content[:cut_idx]
                        pending_content = ""
                        hit_stop_str = True
                        cancel_ev.set()
                    elif stream and max_stop_len > 1 and len(pending_content) >= max_stop_len:
                        emit_n = len(pending_content) - (max_stop_len - 1)
                        ev.content_delta = pending_content[:emit_n]
                        pending_content = pending_content[emit_n:]
                    elif stream:
                        ev.content_delta = ""

                if stream and (ev.reasoning_delta or ev.content_delta or ev.tool_deltas):
                    delta: dict[str, Any] = {}
                    if ev.reasoning_delta:
                        delta["reasoning_content"] = ev.reasoning_delta
                    if ev.content_delta:
                        delta["content"] = ev.content_delta
                    if ev.tool_deltas:
                        delta["tool_calls"] = ev.tool_deltas
                    chunk = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    if not await self._write_sse(writer, json.dumps(chunk, ensure_ascii=False)):
                        cancel_ev.set()
                        break

                if tid == self.tokenizer.eos_id:
                    continue
            elif kind == "done":
                done_info = val

        fin_ev = parser.finish()
        if pending_content and not hit_stop_str:
            fin_ev.content_delta = pending_content + fin_ev.content_delta
            pending_content = ""

        if stream and (fin_ev.reasoning_delta or fin_ev.content_delta or fin_ev.tool_deltas):
            delta = {}
            if fin_ev.reasoning_delta:
                delta["reasoning_content"] = fin_ev.reasoning_delta
            if fin_ev.content_delta:
                delta["content"] = fin_ev.content_delta
            if fin_ev.tool_deltas:
                delta["tool_calls"] = fin_ev.tool_deltas
            chunk = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            await self._write_sse(writer, json.dumps(chunk, ensure_ascii=False))

        tool_calls_out = parser.openai_tool_calls()
        content_out = parser.content_text
        if stop_strings:
            for s in stop_strings:
                pos = content_out.find(s)
                if pos >= 0:
                    content_out = content_out[:pos]
                    hit_stop_str = True
        reasoning_out = parser.reasoning_text

        finish_reason = done_info.finish
        if hit_stop_str:
            finish_reason = "stop"
        elif tool_calls_out and finish_reason != "length":
            finish_reason = "tool_calls"
        elif finish_reason == "cancel":
            finish_reason = "stop"

        # Cache exact generated tokens (ensuring trailing EOS) for multi-turn RESUME
        if raw_generated_ids and not hit_stop_str and finish_reason in ("stop", "tool_calls"):
            cached_reply = list(raw_generated_ids)
            if cached_reply[-1] != self.tokenizer.eos_id:
                cached_reply.append(self.tokenizer.eos_id)
            assistant_snapshot: dict[str, Any] = {"role": "assistant", "content": content_out}
            if tool_calls_out:
                assistant_snapshot["tool_calls"] = tool_calls_out
            self.reply_cache.put(prompt_ids, assistant_snapshot, cached_reply)

        usage = {
            "prompt_tokens": done_info.prompt_tokens,
            "completion_tokens": done_info.generated,
            "total_tokens": done_info.prompt_tokens + done_info.generated,
            "prompt_tokens_details": {"cached_tokens": done_info.reused},
        }
        timings = done_info.to_timings()

        if stream:
            final_chunk: dict[str, Any] = {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "timings": timings,
            }
            if include_usage:
                final_chunk["usage"] = usage
            await self._write_sse(writer, json.dumps(final_chunk, ensure_ascii=False))
            await self._write_sse(writer, "[DONE]")
            return

        msg_obj: dict[str, Any] = {
            "role": "assistant",
            "content": content_out if (content_out or not tool_calls_out) else None,
        }
        if reasoning_out:
            msg_obj["reasoning_content"] = reasoning_out
        if tool_calls_out:
            msg_obj["tool_calls"] = tool_calls_out

        resp = {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
            "timings": timings,
        }
        await self._send_json(writer, 200, "OK", resp)

    async def _handle_completions(
        self, writer: asyncio.StreamWriter, body_bytes: bytes
    ) -> None:
        body = self._apply_shared_defaults(self._parse_json_body(body_bytes))
        prompt = body.get("prompt")
        if isinstance(prompt, list):
            if not prompt:
                raise ValueError("`prompt` cannot be empty")
            if all(isinstance(x, int) for x in prompt):
                prompt_ids = [int(x) for x in prompt]
            else:
                prompt = str(prompt[0])
                prompt_ids = self.tokenizer.encode(prompt, bos=bool(body.get("add_special_tokens", True)))
        elif isinstance(prompt, str):
            prompt_ids = self.tokenizer.encode(prompt, bos=bool(body.get("add_special_tokens", True)))
        else:
            raise ValueError("`prompt` must be a string or list of token IDs")

        model = str(body.get("model") or self.model_name)
        stream = bool(body.get("stream", False))
        max_new = int(body.get("max_tokens") or 512)
        stop_strings = _extract_stop_strings(body.get("stop"))
        sampling = _build_sampling(
            body,
            default_temp=self.default_temperature,
            default_top_p=self.default_top_p,
            default_min_p=self.default_min_p,
        )

        req_id = f"cmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
        cancel_ev = asyncio.Event()
        text_parts: list[str] = []
        done_info = GenDone(prompt_tokens=len(prompt_ids))
        hit_stop = False

        if stream:
            await self._start_sse(writer)

        async for kind, val in self.engine.generate(prompt_ids, max_new, sampling, cancel_ev):
            if kind == "token":
                tid = int(val)
                if tid == self.tokenizer.eos_id:
                    continue
                if self.tokenizer.is_special(tid):
                    chunk_txt = utf8.decode(b"", final=True)
                    utf8.reset()
                else:
                    chunk_txt = utf8.decode(self.tokenizer.token_bytes(tid), final=False)
                if not chunk_txt:
                    continue
                text_parts.append(chunk_txt)
                if stop_strings:
                    joined = "".join(text_parts)
                    for s in stop_strings:
                        if s in joined:
                            hit_stop = True
                            cancel_ev.set()
                            break
                if stream and not hit_stop:
                    chunk = {
                        "id": req_id,
                        "object": "text_completion",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "text": chunk_txt, "finish_reason": None}],
                    }
                    if not await self._write_sse(writer, json.dumps(chunk, ensure_ascii=False)):
                        cancel_ev.set()
                        break
            elif kind == "done":
                done_info = val

        tail = utf8.decode(b"", final=True)
        if tail:
            text_parts.append(tail)
        full_text = "".join(text_parts)
        if stop_strings:
            for s in stop_strings:
                pos = full_text.find(s)
                if pos >= 0:
                    full_text = full_text[:pos]
                    hit_stop = True

        finish_reason = "stop" if (hit_stop or done_info.finish == "cancel") else done_info.finish
        usage = {
            "prompt_tokens": done_info.prompt_tokens,
            "completion_tokens": done_info.generated,
            "total_tokens": done_info.prompt_tokens + done_info.generated,
        }
        timings = done_info.to_timings()

        if stream:
            final_chunk = {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                "usage": usage,
                "timings": timings,
            }
            await self._write_sse(writer, json.dumps(final_chunk, ensure_ascii=False))
            await self._write_sse(writer, "[DONE]")
            return

        await self._send_json(
            writer,
            200,
            "OK",
            {
                "id": req_id,
                "object": "text_completion",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "text": full_text, "finish_reason": finish_reason}],
                "usage": usage,
                "timings": timings,
            },
        )

    async def _handle_anthropic_messages(
        self, writer: asyncio.StreamWriter, body_bytes: bytes
    ) -> None:
        body = self._apply_shared_defaults(self._parse_json_body(body_bytes))
        messages = _anthropic_to_openai_messages(body)
        if not messages:
            raise ValueError("`messages` must be a non-empty list")

        model = str(body.get("model") or self.model_name)
        stream = bool(body.get("stream", False))
        max_new = int(body.get("max_tokens") or 4096)
        reasoning_effort = _extract_reasoning_effort(body, self.default_reasoning_effort)
        tools = body.get("tools")
        tc_raw = body.get("tool_choice")
        tool_choice = "none" if isinstance(tc_raw, dict) and tc_raw.get("type") == "none" else tc_raw
        stop_strings = _extract_stop_strings(body.get("stop_sequences"))
        sampling = _build_sampling(
            body,
            default_temp=self.default_temperature,
            default_top_p=self.default_top_p,
            default_min_p=self.default_min_p,
        )

        prompt_ids = self.tokenizer.format_chat(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            reasoning_effort=reasoning_effort,
            exact_reply_lookup=self.reply_cache.get,
        )

        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        parser = MistralV15OutputParser(self.tokenizer)
        cancel_ev = asyncio.Event()
        raw_generated_ids: list[int] = []
        done_info = GenDone(prompt_tokens=len(prompt_ids))
        hit_stop = False

        # Anthropic SSE block tracking
        next_block_idx = 0
        active_block_type: str | None = None  # "thinking" | "text" | "tool_use"
        active_block_idx = -1
        active_tool_idx = -1

        async def close_block() -> bool:
            nonlocal active_block_type, active_block_idx
            if active_block_type is None:
                return True
            ok = await self._write_sse(
                writer,
                json.dumps({"type": "content_block_stop", "index": active_block_idx}, ensure_ascii=False),
                event="content_block_stop",
            )
            active_block_type = None
            active_block_idx = -1
            return ok

        async def ensure_block(btype: str, extra: dict[str, Any] | None = None) -> bool:
            nonlocal next_block_idx, active_block_type, active_block_idx
            if active_block_type == btype and btype != "tool_use":
                return True
            if not await close_block():
                return False
            idx = next_block_idx
            next_block_idx += 1
            active_block_type = btype
            active_block_idx = idx
            if btype == "thinking":
                block_obj: dict[str, Any] = {"type": "thinking", "thinking": ""}
            elif btype == "text":
                block_obj = {"type": "text", "text": ""}
            else:
                block_obj = {"type": "tool_use", **(extra or {})}
            return await self._write_sse(
                writer,
                json.dumps(
                    {"type": "content_block_start", "index": idx, "content_block": block_obj},
                    ensure_ascii=False,
                ),
                event="content_block_start",
            )

        if stream:
            await self._start_sse(writer)
            msg_start = {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": model,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": len(prompt_ids), "output_tokens": 0},
                },
            }
            if not await self._write_sse(writer, json.dumps(msg_start, ensure_ascii=False), event="message_start"):
                return

        async for kind, val in self.engine.generate(prompt_ids, max_new, sampling, cancel_ev):
            if kind == "token":
                tid = int(val)
                raw_generated_ids.append(tid)
                ev = parser.feed_token(tid)
                self.engine.stats.set_phase(
                    "thinking" if parser.state == "thinking"
                    else "tool call" if parser.state in ("tool_name", "tool_args")
                    else "answering"
                )
                if stop_strings and ev.content_delta:
                    for s in stop_strings:
                        if s in parser.content_text:
                            hit_stop = True
                            cancel_ev.set()
                            break
                if stream:
                    if ev.reasoning_delta:
                        if not await ensure_block("thinking"):
                            cancel_ev.set()
                            break
                        ok = await self._write_sse(
                            writer,
                            json.dumps(
                                {
                                    "type": "content_block_delta",
                                    "index": active_block_idx,
                                    "delta": {"type": "thinking_delta", "thinking": ev.reasoning_delta},
                                },
                                ensure_ascii=False,
                            ),
                            event="content_block_delta",
                        )
                        if not ok:
                            cancel_ev.set()
                            break
                    if ev.content_delta and not hit_stop:
                        if not await ensure_block("text"):
                            cancel_ev.set()
                            break
                        ok = await self._write_sse(
                            writer,
                            json.dumps(
                                {
                                    "type": "content_block_delta",
                                    "index": active_block_idx,
                                    "delta": {"type": "text_delta", "text": ev.content_delta},
                                },
                                ensure_ascii=False,
                            ),
                            event="content_block_delta",
                        )
                        if not ok:
                            cancel_ev.set()
                            break
                    for td in ev.tool_deltas:
                        t_idx = int(td["index"])
                        fn = td.get("function") or {}
                        if "id" in td and t_idx != active_tool_idx:
                            active_tool_idx = t_idx
                            if not await ensure_block(
                                "tool_use",
                                {"id": td["id"], "name": fn.get("name", ""), "input": {}},
                            ):
                                cancel_ev.set()
                                break
                        arg_piece = fn.get("arguments", "")
                        if arg_piece:
                            ok = await self._write_sse(
                                writer,
                                json.dumps(
                                    {
                                        "type": "content_block_delta",
                                        "index": active_block_idx,
                                        "delta": {
                                            "type": "input_json_delta",
                                            "partial_json": arg_piece,
                                        },
                                    },
                                    ensure_ascii=False,
                                ),
                                event="content_block_delta",
                            )
                            if not ok:
                                cancel_ev.set()
                                break
            elif kind == "done":
                done_info = val

        parser.finish()
        content_out = parser.content_text
        stop_seq_hit: str | None = None
        if stop_strings:
            for s in stop_strings:
                pos = content_out.find(s)
                if pos >= 0:
                    content_out = content_out[:pos]
                    stop_seq_hit = s
                    hit_stop = True

        tool_calls_out = parser.openai_tool_calls()
        reasoning_out = parser.reasoning_text

        if stop_seq_hit is not None:
            stop_reason = "stop_sequence"
        elif tool_calls_out and done_info.finish != "length":
            stop_reason = "tool_use"
        elif done_info.finish == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"

        if raw_generated_ids and not hit_stop and stop_reason in ("end_turn", "tool_use"):
            cached_reply = list(raw_generated_ids)
            if cached_reply[-1] != self.tokenizer.eos_id:
                cached_reply.append(self.tokenizer.eos_id)
            snap: dict[str, Any] = {"role": "assistant", "content": content_out}
            if tool_calls_out:
                snap["tool_calls"] = tool_calls_out
            self.reply_cache.put(prompt_ids, snap, cached_reply)

        timings = done_info.to_timings()
        usage = {
            "input_tokens": done_info.prompt_tokens,
            "output_tokens": done_info.generated,
            "cache_read_input_tokens": done_info.reused,
        }

        if stream:
            await close_block()
            await self._write_sse(
                writer,
                json.dumps(
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": stop_reason, "stop_sequence": stop_seq_hit},
                        "usage": {"output_tokens": done_info.generated},
                        "timings": timings,
                    },
                    ensure_ascii=False,
                ),
                event="message_delta",
            )
            await self._write_sse(
                writer,
                json.dumps({"type": "message_stop"}, ensure_ascii=False),
                event="message_stop",
            )
            return

        blocks: list[dict[str, Any]] = []
        if reasoning_out:
            blocks.append({"type": "thinking", "thinking": reasoning_out})
        if content_out or (not tool_calls_out and not reasoning_out):
            blocks.append({"type": "text", "text": content_out})
        for tc in tool_calls_out:
            fn = tc["function"]
            try:
                inp = json.loads(fn["arguments"])
            except Exception:
                inp = {"raw": fn["arguments"]}
            blocks.append(
                {
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": fn["name"],
                    "input": inp,
                }
            )

        await self._send_json(
            writer,
            200,
            "OK",
            {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": blocks,
                "stop_reason": stop_reason,
                "stop_sequence": stop_seq_hit,
                "usage": usage,
                "timings": timings,
            },
        )


# ---------------------------------------------------------------------------
# CLI entrypoint & config loading
# ---------------------------------------------------------------------------


def _resolve_tekken_path(explicit: str | None, pack_dir: str | None) -> Path:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if pack_dir:
        candidates.append(Path(pack_dir) / "tekken.json")
    candidates.extend(
        [
            Path("/work/Strata-data/packs/nemochonk-nano-95b/tekken.json"),
            Path("/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json"),
        ]
    )
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"tekken.json not found in any of: {[str(c) for c in candidates]}")


async def _run_server(args: argparse.Namespace) -> int:
    cfg: dict[str, Any] = {}
    if args.config:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    host = args.host or cfg.get("host", "127.0.0.1")
    port = args.port if args.port is not None else int(cfg.get("port", 8082))
    model_name = args.model_name or cfg.get("model_name", "nemochonk-nano-95b")
    api_key = args.api_key if args.api_key is not None else str(cfg.get("api_key", ""))
    default_effort = normalize_reasoning_effort(
        args.reasoning_effort or cfg.get("reasoning_effort", DEFAULT_REASONING_EFFORT)
    )
    sampling_cfg = cfg.get("sampling") or {}
    default_temp = (
        args.default_temp
        if args.default_temp is not None
        else float(sampling_cfg.get("temperature", DEFAULT_TEMPERATURE))
    )
    default_top_p = float(sampling_cfg.get("top_p", DEFAULT_TOP_P))
    default_min_p = float(sampling_cfg.get("min_p", DEFAULT_MIN_P))

    pack_dir = args.pack or cfg.get("pack_dir")
    tekken_path = _resolve_tekken_path(args.tekken or cfg.get("tekken"), pack_dir)
    tokenizer = TekkenV15Tokenizer(tekken_path)

    engine: NemochonkEngine | MockNemochonkEngine
    if args.mock_engine:
        engine = MockNemochonkEngine(tokenizer)
    else:
        exe = args.exe or cfg.get("exe")
        if not exe:
            raise ValueError("Missing engine executable (`--exe` or config `exe`)")
        engine_args = list(cfg.get("args") or [])
        if args.engine_args:
            engine_args.extend(args.engine_args)
        if pack_dir and "--pack" not in engine_args and "--pack-dir" not in engine_args:
            engine_args = ["--pack", str(pack_dir), *engine_args]
        engine = NemochonkEngine(
            exe=exe,
            engine_args=engine_args,
            env=cfg.get("env"),
            cwd=cfg.get("cwd"),
            engine_log=args.engine_log or cfg.get("log"),
            ready_timeout_s=float(cfg.get("engine_ready_s", 900.0)),
        )

    exact_cache = os.environ.get("STRATA_EXACT_REPLY_CACHE", "1") != "0"
    telemetry = None
    if _StrataTelemetry is not None and not args.mock_engine:
        hip_vis = str((cfg.get("env") or {}).get("HIP_VISIBLE_DEVICES") or os.environ.get("HIP_VISIBLE_DEVICES") or "0")
        first_gpu = hip_vis.split(",")[0].strip()
        gpu_idx = int(first_gpu) if first_gpu.isdigit() else 0
        try:
            telemetry = _StrataTelemetry(
                extra=engine.stats.telemetry_extra,
                gpu_index=gpu_idx,
                amd=True,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Hardware telemetry unavailable: %s", exc)
            telemetry = None

    server = NemochonkHTTPServer(
        engine,
        tokenizer,
        model_name=model_name,
        api_key=api_key,
        default_reasoning_effort=default_effort,
        default_temperature=default_temp,
        default_top_p=default_top_p,
        default_min_p=default_min_p,
        exact_reply_cache=exact_cache,
        telemetry=telemetry,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    await engine.start()
    await server.start(host, port)
    try:
        await stop_event.wait()
    finally:
        LOGGER.info("Shutting down NemoChonk server...")
        await server.stop()
        await engine.close()
    return 0


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="NemoChonk-95B OpenAI & Anthropic HTTP Server")
    ap.add_argument("--config", help="Path to JSON server config (generated by strata-nemochonk.sh)")
    ap.add_argument("--exe", help="Path to strata-nemochonk binary")
    ap.add_argument("--pack", help="Path to NemoChonk pack directory")
    ap.add_argument("--tekken", help="Path to tekken.json (defaults to <pack>/tekken.json)")
    ap.add_argument("--engine-log", help="File path to redirect engine stderr logs")
    ap.add_argument("--host", default=None, help="Bind host (default from config or 127.0.0.1)")
    ap.add_argument("--port", type=int, default=None, help="Bind port (default from config or 8082)")
    ap.add_argument("--model-name", default=None, help="Exposed model ID")
    ap.add_argument("--api-key", default=None, help="Optional Bearer / x-api-key secret")
    ap.add_argument(
        "--reasoning-effort",
        default=None,
        choices=list(_ALLOWED_EFFORTS),
        help="Default reasoning_effort (low|high|max; default high)",
    )
    ap.add_argument("--default-temp", type=float, default=None, help="Default temperature (default 1.0)")
    ap.add_argument("--mock-engine", action="store_true", help="Run with in-process mock engine for testing")
    ap.add_argument(
        "--engine-args",
        nargs=argparse.REMAINDER,
        help="Extra CLI flags passed directly to strata-nemochonk --serve",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=os.environ.get("NEMOCHONK_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = build_argparser().parse_args(argv)
    return asyncio.run(_run_server(args))


if __name__ == "__main__":
    raise SystemExit(main())
