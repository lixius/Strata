"""serve/byte_prefix_align.py - Retokenization-drift-free UTF-8 byte-equivalent token-ID prefix reuse.

On hybrid GDN + Attention models (e.g. Qwen4-35B-A3B), sampled decode at temp > 0 frequently produces
non-canonical BPE token splits (such as `"+p" + "el"` vs `"+" + "pel"`, or `" " + "\\n\\n"` vs `" \\n\\n"`)
whose decoded UTF-8 bytes are 100% identical to the client-returned message text, yet re-running BPE on the
next turn merges them differently and forces GDN to rewind tens of thousands of tokens to an earlier checkpoint.

`BytePrefixCache` aligns cached token-ID sequences directly against the rendered prompt's UTF-8 byte stream:
  1. Zero tampering with client payloads: only prefixes whose decoded bytes match the client's rendered prompt
     (modulo optional Jinja `| trim` structural delimiter whitespace immediately adjacent to `<think>`, `</think>`,
     `<tool_call>`, and `<|im_end|>` tags) reuse their original token IDs; any edited/truncated suffix is BPE-encoded
     strictly from the client's text.
  2. Special/control token class safety: special/control token IDs never match inside `plain` literal spans (#537),
     and ordinary tokens never impersonate template control tokens (`<|im_start|>`, `<|im_end|>`, ...) outside `plain`.
  3. Cross-boundary BPE safety: when a mismatch occurs mid-text rather than after a special token, the cut point
     backs off across `max_special_len` and to a verified pre-tokenizer piece boundary before BPE-encoding the tail.
"""
from __future__ import annotations

from array import array
import bisect
from collections import OrderedDict
import re
import threading
from typing import Sequence


_ASCII_WS = frozenset(b" \t\r\n")


def _tok_bytes(tok, tid: int) -> bytes:
    if hasattr(tok, "token_bytes"):
        return tok.token_bytes(tid)
    return tok.decode([tid]).encode("utf-8")


def _common_bytes_len(a: bytes, a0: int, b: bytes, b0: int) -> int:
    """C-speed longest common byte prefix of `a[a0:]` and `b[b0:]` via doubling slice comparisons + binary search."""
    n = min(len(a) - a0, len(b) - b0)
    if n <= 0:
        return 0
    lo, step = 0, 4096
    while lo < n:
        hi = min(n, lo + step)
        if a[a0 + lo : a0 + hi] != b[b0 + lo : b0 + hi]:
            break
        lo, step = hi, min(step * 2, 1 << 20)
    else:
        return n
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[a0 + lo : a0 + mid] == b[b0 + lo : b0 + mid]:
            lo = mid
        else:
            hi = mid
    return lo


def _char_spans_to_byte_spans(text: str, text_bytes: bytes, spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not spans:
        return []
    ordered = sorted((max(0, a), min(len(text), b)) for a, b in spans if b > a)
    if not ordered:
        return []
    if len(text_bytes) == len(text):
        return ordered
    out: list[tuple[int, int]] = []
    char_pos = 0
    byte_pos = 0
    for a, b in ordered:
        if a > char_pos:
            byte_pos += len(text[char_pos:a].encode("utf-8"))
            char_pos = a
        b_start = byte_pos
        if b > char_pos:
            byte_pos += len(text[char_pos:b].encode("utf-8"))
            char_pos = b
        out.append((b_start, byte_pos))
    return out


def _overlaps_any(spans: list[tuple[int, int]], b0: int, b1: int) -> bool:
    if not spans or b1 <= b0:
        return False
    # `spans` is sorted and disjoint.
    idx = bisect.bisect_right(spans, (b0, 1 << 62)) - 1
    if idx >= 0 and spans[idx][1] > b0:
        return True
    if idx + 1 < len(spans) and spans[idx + 1][0] < b1:
        return True
    return False


def _contains_point(spans: list[tuple[int, int]], p: int) -> bool:
    if not spans:
        return False
    idx = bisect.bisect_right(spans, (p, 1 << 62)) - 1
    return idx >= 0 and spans[idx][0] <= p < spans[idx][1]


def _straddles_any_char_span(spans: Sequence[tuple[int, int]], pos: int) -> bool:
    return any(a < pos < b for a, b in spans)


class _PrefixEntry:
    __slots__ = ("ids", "raw_bytes", "byte_ends", "is_special", "is_ws", "special_spans", "control_span_set")

    def __init__(
        self,
        ids: list[int],
        raw_bytes: bytes,
        byte_ends: array,
        is_special: bytearray,
        is_ws: bytearray,
        special_spans: list[tuple[int, int, int]],
        control_span_set: frozenset[tuple[int, int]],
    ):
        self.ids = ids
        self.raw_bytes = raw_bytes
        self.byte_ends = byte_ends
        self.is_special = is_special
        self.is_ws = is_ws
        self.special_spans = special_spans
        self.control_span_set = control_span_set


class BytePrefixCache:
    """Thread-safe LRU cache of exact token-ID prefixes indexed for sub-millisecond UTF-8 byte alignment."""

    def __init__(self, tok, keep: int = 64):
        self.tok = tok
        self.keep = max(8, int(keep))
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[int, int, int, int], _PrefixEntry] = OrderedDict()

        token_types = getattr(tok, "token_types", None)
        self._token_types = token_types
        control_strs: list[str] = list(getattr(tok, "control_tokens", ()) or ())
        special_ids: set[int] = set()
        control_ids: set[int] = set()
        if token_types:
            for idx, ty in enumerate(token_types):
                if ty in (3, 4):
                    special_ids.add(idx)
                if ty == 3:
                    control_ids.add(idx)
        else:
            for marker in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>",
                           "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                           "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"):
                try:
                    enc = tok.encode(marker, parse_special=True)
                except TypeError:
                    enc = tok.encode(marker)
                if len(enc) == 1:
                    special_ids.add(int(enc[0]))
                    if marker.startswith("<|") and marker not in ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>"):
                        control_ids.add(int(enc[0]))
                        if marker not in control_strs:
                            control_strs.append(marker)

        self._special_ids = special_ids
        self._control_ids = control_ids
        self._special_re = getattr(tok, "_special_re", None)
        self._max_special_chars = max(int(getattr(tok, "max_special_len", 24) or 24), 24)
        self._control_bytes_re = (
            re.compile(b"|".join(re.escape(s.encode("utf-8")) for s in sorted(control_strs, key=len, reverse=True)))
            if control_strs else None
        )
        self._max_special_bytes = max(
            [self._max_special_chars * 4, 32]
            + [len(s.encode("utf-8")) for s in control_strs]
        )

        self._think_start_id = self._single_special_id("<think>")
        self._think_end_id = self._single_special_id("</think>")
        self._tool_call_id = self._single_special_id("<tool_call>")
        self._im_end_id = self._single_special_id("<|im_end|>")
        self._tag_bytes = {}
        for tid, lit in (
            (self._think_end_id, b"</think>"),
            (self._tool_call_id, b"<tool_call>"),
            (self._im_end_id, b"<|im_end|>"),
        ):
            if tid is not None:
                self._tag_bytes[tid] = lit

    def _single_special_id(self, literal: str) -> int | None:
        try:
            enc = self.tok.encode(literal, parse_special=True)
        except TypeError:
            return None
        if len(enc) == 1 and int(enc[0]) in self._special_ids:
            return int(enc[0])
        return None

    @staticmethod
    def _key(ids: list[int]) -> tuple[int, int, int, int]:
        n = len(ids)
        return (n, int(ids[0]), int(ids[-1]), hash(tuple(ids))) if n else (0, 0, 0, 0)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def _build_entry(self, ids: list[int]) -> _PrefixEntry:
        tok = self.tok
        special_ids = self._special_ids
        control_ids = self._control_ids
        pieces: list[bytes] = []
        byte_ends = array("I")
        is_special = bytearray(len(ids))
        is_ws = bytearray(len(ids))
        special_spans: list[tuple[int, int, int]] = []
        control_spans: list[tuple[int, int]] = []
        cur = 0
        for idx, tid in enumerate(ids):
            b = _tok_bytes(tok, tid)
            pieces.append(b)
            nxt = cur + len(b)
            byte_ends.append(nxt)
            if tid in special_ids:
                is_special[idx] = 1
                special_spans.append((cur, nxt, idx))
                if tid in control_ids:
                    control_spans.append((cur, nxt))
            elif b and all(ch in _ASCII_WS for ch in b):
                is_ws[idx] = 1
            cur = nxt
        return _PrefixEntry(
            ids=list(ids),
            raw_bytes=b"".join(pieces),
            byte_ends=byte_ends,
            is_special=is_special,
            is_ws=is_ws,
            special_spans=special_spans,
            control_span_set=frozenset(control_spans),
        )

    def remember(self, full_ids: list[int]) -> None:
        if not full_ids:
            return
        k = self._key(full_ids)
        with self._lock:
            if k in self._entries:
                self._entries.move_to_end(k)
                return
        entry = self._build_entry(full_ids)
        with self._lock:
            # Replace any strictly shorter prefix of the same conversation so cache slots hold distinct branches.
            to_drop = []
            for ok_key, old in self._entries.items():
                if (len(old.ids) < len(entry.ids)
                        and len(old.ids) >= 16
                        and entry.ids[:len(old.ids)] == old.ids):
                    to_drop.append(ok_key)
            for ok_key in to_drop:
                self._entries.pop(ok_key, None)
            self._entries[k] = entry
            self._entries.move_to_end(k)
            while len(self._entries) > self.keep:
                self._entries.popitem(last=False)

    def _clamp_segment_safety(
        self,
        entry: _PrefixEntry,
        ti: int,
        eb: int,
        pb: int,
        lcp: int,
        prompt_bytes: bytes,
        plain_byte_spans: list[tuple[int, int]],
    ) -> int:
        """Clamp `lcp` so neither special-in-plain nor plain-impersonating-control occurs in `[eb, eb + lcp)`."""
        if lcp <= 0:
            return 0
        delta = pb - eb
        # 1. Special/control tokens in `entry` must never land inside `plain_byte_spans` in `prompt_bytes`.
        if plain_byte_spans and entry.special_spans:
            lo = bisect.bisect_left(entry.special_spans, (eb, -1, -1))
            for idx in range(lo, len(entry.special_spans)):
                sb0, sb1, _ = entry.special_spans[idx]
                if sb0 >= eb + lcp:
                    break
                if sb1 <= eb + lcp and _overlaps_any(plain_byte_spans, sb0 + delta, sb1 + delta):
                    lcp = sb0 - eb
                    break
        # 2. Template control literals (`<|im_start|>`, `<|im_end|>`, ...) outside `plain_byte_spans` in `prompt_bytes`
        #    must correspond to actual single control tokens in `entry`.
        if lcp > 0 and self._control_bytes_re is not None:
            # Include a small lookahead in case `lcp` stopped mid-control-literal, though control literals only matter once complete.
            scan_end = min(len(prompt_bytes), pb + lcp + self._max_special_bytes)
            for m in self._control_bytes_re.finditer(prompt_bytes, pb, scan_end):
                mp0, mp1 = m.start(), m.end()
                if mp0 >= pb + lcp:
                    break
                if _contains_point(plain_byte_spans, mp0):
                    continue
                eb0, eb1 = mp0 - delta, mp1 - delta
                if (eb0, eb1) not in entry.control_span_set:
                    lcp = min(lcp, mp0 - pb)
                    break
        return max(0, lcp)

    def _can_skip_template_trim_ws(
        self,
        entry: _PrefixEntry,
        ti: int,
        ws_end_ti: int,
        pb: int,
        prompt_bytes: bytes,
        plain_byte_spans: list[tuple[int, int]],
    ) -> bool:
        """True iff `entry.ids[ti:ws_end_ti]` is pure ASCII whitespace stripped by Jinja `| trim` / `OutputParser`
        at one of the 4 structural assistant tag boundaries (`<think>`, `</think>`, `<tool_call>`, `<|im_end|>`)."""
        if pb >= len(prompt_bytes) or _contains_point(plain_byte_spans, pb):
            return False
        # Boundary 1 & 3: leading whitespace right after `<think>` or `</think>` when `prompt_bytes[pb]` is already trimmed.
        if ti > 0 and entry.ids[ti - 1] in (self._think_start_id, self._think_end_id):
            if prompt_bytes[pb] not in _ASCII_WS:
                return True
        # Boundary 2 & 4: trailing whitespace right before `</think>`, `<tool_call>`, or `<|im_end|>`.
        if ws_end_ti < len(entry.ids):
            nxt_id = entry.ids[ws_end_ti]
            lit = self._tag_bytes.get(nxt_id)
            if lit is not None and prompt_bytes[pb : pb + len(lit)] == lit and not _overlaps_any(plain_byte_spans, pb, pb + len(lit)):
                return True
        return False

    def _match_entry(
        self,
        entry: _PrefixEntry,
        prompt_bytes: bytes,
        plain_byte_spans: list[tuple[int, int]],
    ) -> tuple[int, list[tuple[int, int, int]], dict[int, int]]:
        """Return `(matched_token_count, anchors, skipped_ws_from)` where each anchor `(tok_idx, eb_base, pb_base)` maps
        token index `k >= tok_idx` (up to the next anchor) to `pb = (entry.byte_ends[k-1] if k else 0) - eb_base + pb_base`,
        and `skipped_ws_from[ws_end] = ws_start` records interior template-trim whitespace bridges."""
        n_ids = len(entry.ids)
        ti = 0
        eb = 0
        pb = 0
        anchors: list[tuple[int, int, int]] = [(0, 0, 0)]
        skipped_ws_from: dict[int, int] = {}

        while ti < n_ids and pb < len(prompt_bytes):
            raw_lcp = _common_bytes_len(entry.raw_bytes, eb, prompt_bytes, pb)
            safe_lcp = self._clamp_segment_safety(entry, ti, eb, pb, raw_lcp, prompt_bytes, plain_byte_spans)
            if safe_lcp > 0:
                ti_next = bisect.bisect_right(entry.byte_ends, eb + safe_lcp, lo=ti)
                if ti_next > ti:
                    new_eb = entry.byte_ends[ti_next - 1]
                    step = new_eb - eb
                    eb = new_eb
                    pb += step
                    ti = ti_next
                    continue
            # Check if we paused at Jinja `| trim` / `OutputParser` structural delimiter whitespace in `entry`.
            ws_end = ti
            while ws_end < n_ids and entry.is_ws[ws_end]:
                ws_end += 1
            if (ws_end > ti
                    and ti not in skipped_ws_from
                    and self._can_skip_template_trim_ws(entry, ti, ws_end, pb, prompt_bytes, plain_byte_spans)):
                skipped_ws_from[ws_end] = ti
                eb = entry.byte_ends[ws_end - 1]
                ti = ws_end
                anchors.append((ti, eb, pb))
                continue
            break

        # Never leave a dangling skipped-whitespace bridge at the end if zero tokens matched after it.
        if ti in skipped_ws_from:
            ti = skipped_ws_from.pop(ti)
            anchors.pop()

        return ti, anchors, skipped_ws_from

    @staticmethod
    def _pb_at_token(entry: _PrefixEntry, anchors: list[tuple[int, int, int]], k: int) -> int:
        if k <= 0:
            return 0
        eb_k = entry.byte_ends[k - 1]
        # `anchors` has at most ~10-40 elements (one per trimmed structural tag).
        a_ti, a_eb, a_pb = anchors[0]
        for cand in anchors:
            if cand[0] <= k:
                a_ti, a_eb, a_pb = cand
            else:
                break
        if k == a_ti:
            return a_pb
        return eb_k - a_eb + a_pb

    def _special_match_status(
        self,
        prompt: str,
        char_k: int,
        plain_char_spans: Sequence[tuple[int, int]],
    ) -> tuple[bool, bool]:
        """Return `(straddles_special, starts_special_at_char_k)` for non-plain special-token matches around `char_k`."""
        pat = self._special_re
        if pat is None or char_k <= 0 or char_k >= len(prompt):
            return False, False
        w0 = max(0, char_k - self._max_special_chars)
        w1 = min(len(prompt), char_k + self._max_special_chars)
        straddles = False
        starts_at = False
        for m in pat.finditer(prompt, w0, w1):
            ms, me = m.start(), m.end()
            if plain_char_spans and any(a <= ms < b for a, b in plain_char_spans):
                continue
            if ms < char_k < me:
                straddles = True
                break
            if ms == char_k:
                starts_at = True
        return straddles, starts_at

    def _is_pretok_boundary(self, prompt: str, char_k: int, char_hi: int) -> bool:
        if char_k <= 0 or char_k >= len(prompt):
            return True
        split_fn = getattr(self.tok, "_split", None)
        if split_fn is None:
            return prompt[char_k - 1] == "\n" and prompt[char_k] not in ("\r", "\n")
        w0 = max(0, char_k - 64)
        w1 = min(len(prompt), max(char_hi, char_k) + 64)
        pieces = split_fn(prompt[w0:w1])
        target = char_k - w0
        acc = 0
        for idx, piece in enumerate(pieces):
            if acc == target:
                return split_fn(prompt[char_k:w1]) == pieces[idx:]
            acc += len(piece)
            if acc > target:
                return False
        return acc == target

    def align_and_encode(
        self,
        prompt: str,
        plain_char_spans: Sequence[tuple[int, int]] = (),
        store: bool = True,
    ) -> tuple[list[int], int] | None:
        """Align `prompt` against the best cached token sequence and BPE-encode only the uncached tail.
        Returns `(full_ids, reused_char_pos)` or `None` if no non-trivial prefix matches."""
        with self._lock:
            if not self._entries:
                return None
            candidates = list(reversed(self._entries.values()))

        prompt_bytes = prompt.encode("utf-8")
        plain_byte_spans = _char_spans_to_byte_spans(prompt, prompt_bytes, plain_char_spans)

        best_entry: _PrefixEntry | None = None
        best_ti = 0
        best_anchors: list[tuple[int, int, int]] = []
        best_skipped_ws: dict[int, int] = {}

        for entry in candidates:
            ti, anchors, skipped_ws = self._match_entry(entry, prompt_bytes, plain_byte_spans)
            if ti > best_ti:
                best_ti = ti
                best_entry = entry
                best_anchors = anchors
                best_skipped_ws = skipped_ws

        # Require meaningful prefix reuse (more than just `<|im_start|>system`).
        if best_entry is None or best_ti < 8:
            return None

        pb_hi = self._pb_at_token(best_entry, best_anchors, best_ti)
        if pb_hi == len(prompt_bytes):
            if store:
                with self._lock:
                    k = self._key(best_entry.ids)
                    if k in self._entries:
                        self._entries.move_to_end(k)
            return list(best_entry.ids[:best_ti]), len(prompt)

        # Determine safe cut token `k <= best_ti` that never splits a UTF-8 codepoint, special literal, or BPE piece.
        try:
            approx_char_hi = len(prompt_bytes[:pb_hi].decode("utf-8", errors="ignore"))
        except Exception:
            approx_char_hi = 0

        k = best_ti
        char_cut: int | None = None
        while k > 0:
            if k in best_skipped_ws:
                k = best_skipped_ws[k]
                if k <= 0:
                    break
            pb_k = pb_hi if k == best_ti else self._pb_at_token(best_entry, best_anchors, k)
            try:
                s_pre = prompt_bytes[:pb_k].decode("utf-8")
            except UnicodeDecodeError:
                k -= 1
                continue
            c_k = len(s_pre)
            straddles_sp, starts_sp = self._special_match_status(prompt, c_k, plain_char_spans)
            if straddles_sp:
                k -= 1
                continue
            if best_entry.is_special[k - 1] or starts_sp:
                char_cut = c_k
                break
            # If `k == best_ti < len(best_entry.ids)`, token `best_ti` in `best_entry` diverged right at or inside
            # the current piece, so require either backing off at least 1 token OR having matched the entire cached entry
            # (`best_ti == len(best_entry.ids)`, e.g. `finish == "length"`).
            if (k < best_ti or best_ti == len(best_entry.ids)) and self._is_pretok_boundary(prompt, c_k, approx_char_hi):
                char_cut = c_k
                break
            k -= 1

        if char_cut is None or k < 8:
            return None

        if store:
            with self._lock:
                ek = self._key(best_entry.ids)
                if ek in self._entries:
                    self._entries.move_to_end(ek)

        tail_text = prompt[char_cut:]
        tail_plain = [(max(0, a - char_cut), b - char_cut) for a, b in plain_char_spans if b > char_cut]
        if tail_plain:
            tail_ids = self.tok.encode(tail_text, parse_special=True, plain=tail_plain)
        else:
            try:
                tail_ids = self.tok.encode(tail_text, parse_special=True)
            except TypeError:
                tail_ids = self.tok.encode(tail_text)
        return list(best_entry.ids[:k]) + list(tail_ids), char_cut
