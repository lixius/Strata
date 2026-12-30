#!/usr/bin/env python3
"""End-to-end HTTP verification for Stage Q4-23 multimodal & direct-slot cache fixes.

Validates on isolated :8089 (`--preset q6-p2-512k`, `STRATA_BATCH_DIRECT_SLOT=1`, `--parallel 2`,
`--vision`, `CONV_SPILL_MIB=0`, `CONV_SPILL_PERSIST=0`):
  1. Multi-turn multimodal (`GENI`) in-place 0-copy slot cache reuse across turns, including
     OpenAI-style clients that strip `reasoning_content` after `[text, image_url]` user turns.
  2. Tiny side-request slot selection (`direct_solo_leg` -> `slot_held` sync) + 3-chat multimodal
     `park_slot` -> RAM `ConversationCache` full restore + distinct-image hash isolation.
  3. `CheckpointSlotInPlace` `reply_replaced` skip (no redundant dead-tail snapshot park on regenerate).
  4. Concurrent `GENI`/`BGENI` + pure-text `BGEN` M-RoPE rotary position safety (greedy parity vs solo).
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import struct
import time
import urllib.request
import zlib
from pathlib import Path


def make_png_data_url(width: int, height: int, pattern: int) -> str:
    """Build a valid deterministic RGB PNG in pure stdlib (no Pillow dependency)."""
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0
        for x in range(width):
            if pattern == 1:
                r = 220 if x < width // 2 else 30
                g = 40 if y < height // 2 else 210
                b = (x * 3 + y * 5) & 0xFF
            else:
                r = 20 if (x // 16 + y // 16) % 2 == 0 else 240
                g = 180 if x > y else 50
                b = 200
            raw.extend((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def post_chat(url: str, messages: list[dict], max_tokens: int = 96, temperature: float = 0.0,
              seed: int = 42, extra: dict | None = None) -> tuple[dict, float]:
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
    }
    if extra:
        body.update(extra)
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, (time.perf_counter() - t0) * 1000.0


def get_metrics(url: str) -> dict:
    with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def usage_of(resp: dict) -> tuple[int, int, int]:
    u = resp.get("usage") or {}
    p = int(u.get("prompt_tokens") or 0)
    g = int(u.get("completion_tokens") or 0)
    c = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return p, g, c


def build_system_prompt(tag: str, blocks: int = 90) -> str:
    lines = [f"You are Strata Qwen4 multimodal engineering assistant ({tag}). Be concise and accurate."]
    for i in range(blocks):
        lines.append(
            f"Reference rule #{i:03d}: module_alpha_{i} routes packet_{i * 7 + 3} to buffer_{(i * 13) % 97} "
            f"with latency_budget={10 + (i % 25)}us and checksum=0x{(i * 0x9E37 + 0x1234) & 0xFFFF:04x}."
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--engine-log", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    img_a = make_png_data_url(224, 224, pattern=1)
    img_b = make_png_data_url(224, 224, pattern=2)  # identical dimensions/patch count, different image hash!
    sys_prompt = build_system_prompt("stage-q4-23", blocks=95)  # > 3,000 tokens -> root checkpoint eligible

    results: dict = {"url": args.url, "checks": []}
    ok_all = True

    def record(name: str, passed: bool, detail: dict):
        nonlocal ok_all
        ok_all = ok_all and passed
        row = {"name": name, "passed": bool(passed), **detail}
        results["checks"].append(row)
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {json.dumps(detail, ensure_ascii=False)}", flush=True)

    # -------------------------------------------------------------------------
    # 1. Multi-turn GENI in-place reuse + OpenAI reasoning_content strip restore
    # -------------------------------------------------------------------------
    msgs_a = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [
            {"type": "text", "text": "Remember code ALPHA-7391. Briefly describe the colors in this image in one sentence."},
            {"type": "image_url", "image_url": {"url": img_a}},
        ]},
    ]
    r1, w1 = post_chat(args.url, msgs_a, max_tokens=160, temperature=0.0)
    m1 = r1["choices"][0]["message"]
    p1, g1, _ = usage_of(r1)

    # Intentionally strip `reasoning_content` (simulating standard OpenAI Vision clients)!
    msgs_a.append({"role": "assistant", "content": m1.get("content") or ""})
    msgs_a.append({"role": "user", "content": "What code did I ask you to remember in turn 1? Reply in one short line."})
    r2, w2 = post_chat(args.url, msgs_a, max_tokens=128, temperature=0.0)
    m2 = r2["choices"][0]["message"]
    p2, g2, reused2 = usage_of(r2)

    # Turn 3 on the same multimodal chat
    msgs_a.append({"role": "assistant", "content": m2.get("content") or ""})
    msgs_a.append({"role": "user", "content": "Now repeat that code backwards in one short line."})
    r3, w3 = post_chat(args.url, msgs_a, max_tokens=128, temperature=0.0)
    m3 = r3["choices"][0]["message"]
    p3, g3, reused3 = usage_of(r3)

    # Turn 2 must reuse past Turn 1's entire prompt + image (reused2 >= p1 - 4; with reasoning restored, >= p1 + g1 - 8)!
    record("multimodal_turn2_inplace_reuse_with_stripped_reasoning",
           reused2 >= p1 and (p2 - reused2) < 120,
           {"t1_prompt": p1, "t1_gen": g1, "t1_wall_ms": round(w1, 1),
            "t2_prompt": p2, "t2_reused": reused2, "t2_fresh": p2 - reused2, "t2_wall_ms": round(w2, 1),
            "t2_answer": (m2.get("content") or "")[:80]})

    record("multimodal_turn3_inplace_reuse",
           reused3 >= p2 and (p3 - reused3) < 120,
           {"t3_prompt": p3, "t3_reused": reused3, "t3_fresh": p3 - reused3, "t3_wall_ms": round(w3, 1),
            "t3_answer": (m3.get("content") or "")[:80]})

    # -------------------------------------------------------------------------
    # 2. Check slot_held sync via /metrics + 3-chat multimodal park_slot & restore
    # -------------------------------------------------------------------------
    metrics_after_a = get_metrics(args.url)
    slots_after_a = (metrics_after_a.get("live") or {}).get("slots") or metrics_after_a.get("slots") or []
    held_counts = [int(s.get("held_tokens", 0)) for s in slots_after_a]
    record("direct_slot_solo_syncs_server_slot_held",
           any(c >= p3 for c in held_counts),
           {"slots": slots_after_a})

    # Chat B (pure text, shares system prompt -> takes other free slot, Chat A stays in its slot!)
    msgs_b = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": "Pure text session B: what is 19 * 23? Answer briefly."},
    ]
    rb, wb = post_chat(args.url, msgs_b, max_tokens=96, temperature=0.0)

    # Chat C (SAME 224x224 image patch count, DIFFERENT image pixels `img_b`!):
    # Must NOT reuse Chat A's post-image tokens (must stop at pre-image system prompt <= p1 - 50),
    # AND must park the evicted slot into RAM ConversationCache!
    msgs_c = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": [
            {"type": "text", "text": "Remember code ALPHA-7391. Briefly describe the colors in this image in one sentence."},
            {"type": "image_url", "image_url": {"url": img_b}},
        ]},
    ]
    rc, wc = post_chat(args.url, msgs_c, max_tokens=96, temperature=0.0)
    pc, _, reused_c = usage_of(rc)
    record("distinct_image_same_grid_never_leaks_post_image_kv",
           0 < reused_c < p1 - 40,
           {"chat_c_prompt": pc, "chat_c_reused": reused_c, "chat_a_t1_prompt": p1})

    # Now return to Chat A (Turn 4)! Force Chat D first so BOTH slots have been cycled through B and C/D,
    # guaranteeing Chat A was parked to RAM ConversationCache and must restore its full multimodal state!
    msgs_d = [
        {"role": "system", "content": build_system_prompt("other-root-d", blocks=50)},
        {"role": "user", "content": "Independent session D: say OK."},
    ]
    _, _ = post_chat(args.url, msgs_d, max_tokens=64, temperature=0.0)

    msgs_a.append({"role": "assistant", "content": m3.get("content") or ""})
    msgs_a.append({"role": "user", "content": "Turn 4 after switching away to B, C, D: confirm the original code again."})
    r4, w4 = post_chat(args.url, msgs_a, max_tokens=96, temperature=0.0)
    m4 = r4["choices"][0]["message"]
    p4, _, reused4 = usage_of(r4)
    record("parked_multimodal_conversation_restores_full_history",
           reused4 >= p3 and (p4 - reused4) < 120,
           {"t4_prompt": p4, "t4_reused": reused4, "t4_fresh": p4 - reused4, "t4_wall_ms": round(w4, 1),
            "t4_answer": (m4.get("content") or "")[:80]})

    # -------------------------------------------------------------------------
    # 3. Regenerate Turn 4 (same user prompt, replacing last reply -> CheckpointSlotInPlace + reply_replaced)
    # -------------------------------------------------------------------------
    r4_regen, w4_regen = post_chat(args.url, msgs_a, max_tokens=96, temperature=0.6, seed=123)
    p4_regen, _, reused4_regen = usage_of(r4_regen)
    record("multimodal_regenerate_rewinds_to_turn_checkpoint",
           reused4_regen >= p3,
           {"regen_prompt": p4_regen, "regen_reused": reused4_regen,
            "regen_wall_ms": round(w4_regen, 1)})

    # -------------------------------------------------------------------------
    # 4. Concurrent multimodal + pure-text M-RoPE rotary isolation check
    # -------------------------------------------------------------------------
    solo_txt_msgs = [
        {"role": "user", "content": "List the first 8 prime numbers separated by commas, no explanation."},
    ]
    solo_img_msgs = [
        {"role": "user", "content": [
            {"type": "text", "text": "Count from 1 to 10 separated by commas after looking at this square."},
            {"type": "image_url", "image_url": {"url": img_a}},
        ]},
    ]
    solo_txt_r, _ = post_chat(args.url, solo_txt_msgs, max_tokens=96, temperature=0.0,
                              extra={"chat_template_kwargs": {"enable_thinking": False}})
    solo_img_r, _ = post_chat(args.url, solo_img_msgs, max_tokens=96, temperature=0.0,
                              extra={"chat_template_kwargs": {"enable_thinking": False}})
    ref_txt = solo_txt_r["choices"][0]["message"]["content"]
    ref_img = solo_img_r["choices"][0]["message"]["content"]

    # Fresh prompts with unique nonce so neither hits full exact answer cache, running concurrently!
    conc_txt_msgs = [
        {"role": "user", "content": "Tag-C1: List the first 8 prime numbers separated by commas, no explanation."},
    ]
    conc_img_msgs = [
        {"role": "user", "content": [
            {"type": "text", "text": "Tag-C2: Count from 1 to 10 separated by commas after looking at this square."},
            {"type": "image_url", "image_url": {"url": img_b}},
        ]},
    ]
    solo_c_txt, _ = post_chat(args.url, conc_txt_msgs, max_tokens=96, temperature=0.0,
                              extra={"chat_template_kwargs": {"enable_thinking": False}, "strata_checkpoint": False})
    solo_c_img, _ = post_chat(args.url, conc_img_msgs, max_tokens=96, temperature=0.0,
                              extra={"chat_template_kwargs": {"enable_thinking": False}, "strata_checkpoint": False})

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_img = pool.submit(post_chat, args.url, conc_img_msgs, 96, 0.0, 42,
                            {"chat_template_kwargs": {"enable_thinking": False}, "strata_checkpoint": False})
        time.sleep(0.05)
        f_txt = pool.submit(post_chat, args.url, conc_txt_msgs, 96, 0.0, 42,
                            {"chat_template_kwargs": {"enable_thinking": False}, "strata_checkpoint": False})
        par_img, _ = f_img.result()
        par_txt, _ = f_txt.result()

    got_c_txt = par_txt["choices"][0]["message"]["content"]
    got_c_img = par_img["choices"][0]["message"]["content"]
    exp_c_txt = solo_c_txt["choices"][0]["message"]["content"]
    exp_c_img = solo_c_img["choices"][0]["message"]["content"]
    record("concurrent_multimodal_and_text_mrope_parity",
           got_c_txt == exp_c_txt and got_c_img == exp_c_img,
           {"txt_match": got_c_txt == exp_c_txt, "img_match": got_c_img == exp_c_img,
            "got_txt": got_c_txt[:80], "got_img": got_c_img[:80],
            "ref_txt_sample": ref_txt[:60], "ref_img_sample": ref_img[:60]})

    if args.engine_log and Path(args.engine_log).is_file():
        log_text = Path(args.engine_log).read_text(encoding="utf-8", errors="replace")
        has_reply_replaced = "the reply this request replaces is not parked" in log_text
        has_parked_slot = "parked " in log_text and " from slot " in log_text
        has_restored = "conversation cache: restored " in log_text
        record("engine_log_invariants",
               has_reply_replaced and has_parked_slot and has_restored,
               {"has_reply_replaced_skip": has_reply_replaced,
                "has_parked_multimodal_slot": has_parked_slot,
                "has_restored_multimodal": has_restored})

    results["all_passed"] = ok_all
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"\nOVERALL: {'PASS' if ok_all else 'FAIL'} ({sum(c['passed'] for c in results['checks'])}/{len(results['checks'])} checks)",
          flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
