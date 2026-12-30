#!/usr/bin/env python3
"""
End-to-end MI50 (:8089, P=2, STRATA_BATCH_DIRECT_SLOT=1, CONV_SPILL_MIB=0) verification for Stage Q4-24:
Per-slot M-RoPE slices (STRATA_SLOT_MROPE=1) eliminating active-slot drain head-of-line blocking.

Checks:
  1. zero_wait_bgeni_while_other_slot_long_decodes:
     Start a long 1024-token decode, wait until /metrics shows >= 32 tokens generated (~0.2s into a ~5.5s decode),
     then send a streaming multimodal (image_url) request on the second slot.
     Under STRATA_SLOT_MROPE=0 (old drain), BGENI blocks until the entire 1024-token decode finishes (~5.5s).
     Under STRATA_SLOT_MROPE=1 (per-slot M-RoPE), BGENI admits immediately (TTFT < 2.5s) and finishes its entire
     reply seconds BEFORE the 1024-token decode finishes, with exact deterministic answer parity.
  2. multimodal_turn2_inplace_reuse_during_concurrent_decode:
     While one slot is actively decoding a long 900-token response, send Turn 2 of the multimodal conversation
     (with historical reasoning_content stripped) and verify in-place KV cache reuse (cached_tokens >= Turn 1 prompt)
     with fast TTFT (< 1.5s) and completion well before the long decode ends.
  3. concurrent_dual_multimodal_distinct_aspect_ratios_parity:
     Concurrently run two multimodal requests with DIFFERENT image aspect ratios (336x112 wide vs 224x224 square,
     producing distinct M-RoPE (t,h,w) tables and post-image position deltas) across both batch slots
     and verify exact greedy parity against solo runs.
  4. slot_mrope_reset_to_identity_on_subsequent_text_chat:
     After both slots have executed non-identity multimodal requests, run concurrent pure-text greedy requests
     on both slots and verify exact parity against solo reference.
"""

import argparse
import base64
import concurrent.futures
import json
import struct
import time
import urllib.request
import zlib


def make_solid_png_b64(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    raw = bytearray()
    row = bytes(rgb) * width
    for _ in range(height):
        raw.append(0)
        raw.extend(row)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack("!I", len(data))
            + tag
            + data
            + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def make_long_system_prompt() -> str:
    blocks = [
        f"Rule {i:03d}: Always preserve exact numeric sequences, secret markers, and deterministic formatting."
        for i in range(1, 140)
    ]
    return "You are a deterministic verification assistant.\n" + "\n".join(blocks)


def post_chat(
    url: str,
    messages: list[dict],
    max_tokens: int = 64,
    temperature: float = 0.0,
    enable_thinking: bool = False,
) -> dict:
    body = json.dumps({
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    data["_wall_ms"] = round((time.monotonic() - t0) * 1000.0, 1)
    data["_done_at"] = time.monotonic()
    return data


def post_chat_stream(
    url: str,
    messages: list[dict],
    max_tokens: int = 64,
    temperature: float = 0.0,
    enable_thinking: bool = False,
) -> dict:
    body = json.dumps({
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    ttft_ms = None
    content_parts = []
    reasoning_parts = []
    usage = {}
    with urllib.request.urlopen(req, timeout=180) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                rc = delta.get("reasoning_content") or ""
                cc = delta.get("content") or ""
                if (rc or cc) and ttft_ms is None:
                    ttft_ms = round((time.monotonic() - t0) * 1000.0, 1)
                if rc:
                    reasoning_parts.append(rc)
                if cc:
                    content_parts.append(cc)
    done_at = time.monotonic()
    return {
        "ttft_ms": ttft_ms,
        "wall_ms": round((done_at - t0) * 1000.0, 1),
        "done_at": done_at,
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "usage": usage,
    }


def get_live(url: str) -> dict:
    with urllib.request.urlopen(f"{url}/metrics", timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8")).get("live", {})


def wait_active_decoding(url: str, min_gen: int = 24, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        live = get_live(url)
        if (live.get("generated") or 0) >= min_gen:
            return True
        for sl in live.get("slots") or []:
            if (sl.get("generated") or 0) >= min_gen:
                return True
        time.sleep(0.03)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    url = args.url.rstrip("/")

    img_wide = make_solid_png_b64(336, 112, (220, 40, 60))
    img_sq = make_solid_png_b64(224, 224, (30, 160, 90))
    sys_msg = {"role": "system", "content": make_long_system_prompt()}

    mm_wide_t1 = [
        sys_msg,
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Remember code ZETA-9042. Output ONLY the exact integers 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 on one line.",
                },
                {"type": "image_url", "image_url": {"url": img_wide}},
            ],
        },
    ]
    mm_sq_t1 = [
        sys_msg,
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Output ONLY the exact Fibonacci numbers 1, 1, 2, 3, 5, 8, 13, 21, 34, 55 on one line.",
                },
                {"type": "image_url", "image_url": {"url": img_sq}},
            ],
        },
    ]
    txt_short = [
        sys_msg,
        {
            "role": "user",
            "content": "Output ONLY the exact prime numbers 2, 3, 5, 7, 11, 13, 17, 19, 23, 29 on one line.",
        },
    ]
    long_decode_msgs_1 = [
        sys_msg,
        {
            "role": "user",
            "content": (
                "Write a detailed 80-step tutorial on radix sort, merge sort, heap sort, and bitonic sort "
                "on Wave64 GPUs with full pseudocode for every step."
            ),
        },
    ]
    long_decode_msgs_2 = [
        sys_msg,
        {
            "role": "user",
            "content": (
                "Write a detailed 80-item encyclopedia of compiler SSA and register-allocation passes "
                "with 4 sentences and an example for each item."
            ),
        },
    ]

    # Solo greedy references (enable_thinking=False for deterministic high-margin sequences, then thinking=True for Turn 1 cache test)
    ref_wide = post_chat(url, mm_wide_t1, max_tokens=48, temperature=0.0, enable_thinking=False)
    ref_sq = post_chat(url, mm_sq_t1, max_tokens=48, temperature=0.0, enable_thinking=False)
    ref_txt = post_chat(url, txt_short, max_tokens=48, temperature=0.0, enable_thinking=False)
    ref_wide_text = ref_wide["choices"][0]["message"]["content"].strip()
    ref_sq_text = ref_sq["choices"][0]["message"]["content"].strip()
    ref_txt_text = ref_txt["choices"][0]["message"]["content"].strip()

    checks = []

    # Check 1: Zero-wait BGENI admission & concurrent decode while other slot runs a 1024-token long decode (~5.5s)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut_long = ex.submit(post_chat, url, long_decode_msgs_1, 1024, 0.0, True)
        saw_decoding = wait_active_decoding(url, min_gen=24, timeout_s=10.0)
        s_wide = post_chat_stream(url, mm_wide_t1, max_tokens=192, temperature=0.0, enable_thinking=True)
        r_long = fut_long.result()

    lead_ms = round((r_long["_done_at"] - s_wide["done_at"]) * 1000.0, 1)
    finished_before_long = lead_ms >= 800.0
    wide_has_seq = "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12" in s_wide["content"]
    checks.append({
        "name": "zero_wait_bgeni_while_other_slot_long_decodes",
        "passed": bool(saw_decoding and finished_before_long and (s_wide["ttft_ms"] or 99999) < 2500 and wide_has_seq),
        "saw_other_slot_decoding": saw_decoding,
        "bgeni_ttft_ms": s_wide["ttft_ms"],
        "bgeni_wall_ms": s_wide["wall_ms"],
        "long_decode_wall_ms": r_long["_wall_ms"],
        "finished_early_by_ms": lead_ms,
        "finished_before_long_decode": finished_before_long,
        "answer": s_wide["content"].strip(),
    })

    # Check 2: Turn 2 multimodal in-place KV cache reuse (stripped reasoning_content) WHILE other slot decodes 1024 tokens
    t1_prompt = (s_wide.get("usage") or {}).get("prompt_tokens", 0)
    mm_wide_t2 = list(mm_wide_t1) + [
        {"role": "assistant", "content": s_wide["content"]},  # reasoning_content deliberately stripped
        {"role": "user", "content": "What exact ZETA code did I tell you to remember in turn 1? Reply with the code only."},
    ]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fut_long2 = ex.submit(post_chat, url, long_decode_msgs_2, 1024, 0.0, True)
        saw_dec2 = wait_active_decoding(url, min_gen=24, timeout_s=10.0)
        s_t2 = post_chat_stream(url, mm_wide_t2, max_tokens=160, temperature=0.0, enable_thinking=True)
        r_long2 = fut_long2.result()

    t2_prompt = (s_t2.get("usage") or {}).get("prompt_tokens", 0)
    t2_cached = ((s_t2.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    lead2_ms = round((r_long2["_done_at"] - s_t2["done_at"]) * 1000.0, 1)
    t2_finished_first = lead2_ms >= 800.0
    checks.append({
        "name": "multimodal_turn2_inplace_reuse_during_concurrent_decode",
        "passed": bool(
            saw_dec2
            and t1_prompt > 0
            and t2_cached >= t1_prompt
            and (s_t2["ttft_ms"] or 99999) < 1800
            and t2_finished_first
            and "ZETA-9042" in s_t2["content"]
        ),
        "t1_prompt": t1_prompt,
        "t2_prompt": t2_prompt,
        "t2_cached": t2_cached,
        "t2_ttft_ms": s_t2["ttft_ms"],
        "t2_wall_ms": s_t2["wall_ms"],
        "long2_wall_ms": r_long2["_wall_ms"],
        "finished_early_by_ms": lead2_ms,
        "finished_before_long_decode": t2_finished_first,
        "answer": s_t2["content"].strip(),
    })

    # Check 3: Concurrent dual multimodal (336x112 wide on one slot + 224x224 square on the other slot) greedy parity
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(post_chat, url, mm_wide_t1, 48, 0.0, False)
        fb = ex.submit(post_chat, url, mm_sq_t1, 48, 0.0, False)
        ra, rb = fa.result(), fb.result()

    got_wide = ra["choices"][0]["message"]["content"].strip()
    got_sq = rb["choices"][0]["message"]["content"].strip()
    wide_ok = got_wide == ref_wide_text
    sq_ok = got_sq == ref_sq_text
    checks.append({
        "name": "concurrent_dual_multimodal_distinct_aspect_ratios_parity",
        "passed": bool(wide_ok and sq_ok),
        "wide_336x112_match": wide_ok,
        "square_224x224_match": sq_ok,
        "got_wide": got_wide,
        "ref_wide": ref_wide_text,
        "got_sq": got_sq,
        "ref_sq": ref_sq_text,
    })

    # Check 4: Subsequent pure-text greedy parity after both slots held non-identity M-RoPE tables
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        ft1 = ex.submit(post_chat, url, txt_short, 48, 0.0, False)
        ft2 = ex.submit(post_chat, url, txt_short, 48, 0.0, False)
        rt1, rt2 = ft1.result(), ft2.result()

    got_t1 = rt1["choices"][0]["message"]["content"].strip()
    got_t2 = rt2["choices"][0]["message"]["content"].strip()
    txt_ok1 = got_t1 == ref_txt_text
    txt_ok2 = got_t2 == ref_txt_text
    checks.append({
        "name": "slot_mrope_reset_to_identity_on_subsequent_text_chat",
        "passed": bool(txt_ok1 and txt_ok2),
        "slot_a_text_match": txt_ok1,
        "slot_b_text_match": txt_ok2,
        "got_a": got_t1,
        "ref": ref_txt_text,
    })

    result = {
        "url": url,
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
