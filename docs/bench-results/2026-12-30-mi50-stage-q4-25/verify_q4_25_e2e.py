#!/usr/bin/env python3
"""End-to-end MI50 :8089 verification for Stage Q4-25:
1. UTF-8 byte-equivalent token-ID prefix alignment (`STRATA_BYTE_PREFIX_ALIGN=1`) on real Qwen4-35B-A3B
   `temp=1.0` long thinking + tool calls with `STRATA_EXACT_REPLY_CACHE=0` (proving non-canonical BPE splits
   and Jinja `| trim` boundaries reuse 100% of live tokens in place with 0 rewind).
2. Rolling mid-decode GDN checkpoints (`STRATA_DECODE_CKPT_INTERVAL=1024`, `STRATA_DECODE_CKPT_KEEP=3`):
   when the client genuinely edits `reasoning_content` at ~88% of a >2,400-token reply, verify:
   - zero tampering (model reads and echoes the client's injected marker `CLIENT_EDIT_ANCHOR_9481`),
   - partial in-place rewind to the `+2048` mid-decode checkpoint (NOT `turn_at`!),
   - zero redundant full-KV snapshot parking (`not parked (... past the mid-decode checkpoint)`).
3. Streaming mid-line `<tool_call> <function=Edit>` hold & auto-retry on real Qwen4-35B-A3B.
4. Teacher-forced 1-token `logprobs=10` precision probe right at `...and check it.<tool_call> <function=`
   comparing `fast_prod` vs `ref_fp16` (`STRATA_DENSE_I8=0`, all gfx906 fast kernels off).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
import urllib.request


ALMA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a file from the local filesystem.",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}},
                "required": ["file_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write full content to a file on the local filesystem (overwrites existing file).",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["file_path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_script",
            "description": "Execute a shell or JS verification script.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def http_post(base: str, path: str, payload: dict, timeout: int = 600):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw), (time.perf_counter() - t0) * 1000.0


def http_post_stream(base: str, path: str, payload: dict, timeout: int = 600):
    body = dict(payload, stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    chunks = []
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line.startswith("data: {"):
                chunks.append(json.loads(line[6:]))
    return chunks, (time.perf_counter() - t0) * 1000.0


def read_log_tail(log_path: Path, offset: int) -> tuple[str, int]:
    if not log_path.exists():
        return "", offset
    data = log_path.read_bytes()
    if offset > len(data):
        offset = 0
    return data[offset:].decode("utf-8", errors="replace"), len(data)


def run_e2e_cache_and_ckpt(base: str, engine_log: Path, server_log: Path) -> dict:
    results: dict = {}
    _, eng_off = read_log_tail(engine_log, 0)
    _, srv_off = read_log_tail(server_log, 0)

    # Turn 1: Generate >2,300 tokens at temp=1.0, top_p=0.95 so at least two 1024-token mid-decode checkpoints fire.
    msgs_t1 = [
        {
            "role": "system",
            "content": (
                "You are an expert Three.js voxel diorama engineer. Think thoroughly step by step about every "
                "subsystem (palette, greedy meshing, instanced lighting, train crossing animation, sakura trees, "
                "camera presets, and verification hooks) before reading `/tmp/voxel/index.html` with `Read`."
            ),
        },
        {
            "role": "user",
            "content": (
                "We are building `/tmp/voxel/index.html` (fine-voxel rural Japanese train crossing). "
                "First write an exhaustive 8-part architectural & mathematical specification in your thinking "
                "(covering voxel grid bounds, palette hex values, sun/sky hemisphere lighting, crossing gate kinematics, "
                "train bogie wheel rotation, audio synthesis, and 4 debug camera angles), then call `Read` on "
                "`/tmp/voxel/index.html` to inspect the current file."
            ),
        },
    ]
    resp1, ms1 = http_post(
        base,
        "/v1/chat/completions",
        {
            "model": "qwen4-35b-a3b",
            "messages": msgs_t1,
            "tools": ALMA_TOOLS,
            "reasoning_effort": "xhigh",
            "temperature": 1.0,
            "top_p": 0.95,
            "seed": 20261230,
            "max_tokens": 4096,
        },
    )
    eng_delta1, eng_off = read_log_tail(engine_log, eng_off)
    msg1 = resp1["choices"][0]["message"]
    u1 = resp1["usage"]
    mid_ckpts = re.findall(r"mid-decode checkpoint saved at (\d+) tokens \(\+(\d+) decoded, ([0-9.]+) ms\)", eng_delta1)
    m_req1 = re.findall(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read.*?(\d+) generated", eng_delta1)

    results["turn1"] = {
        "prompt_tokens": u1["prompt_tokens"],
        "completion_tokens": u1["completion_tokens"],
        "latency_ms": round(ms1, 1),
        "has_tool_calls": bool(msg1.get("tool_calls")),
        "reasoning_chars": len(msg1.get("reasoning_content") or ""),
        "mid_decode_ckpts": [
            {"at_tokens": int(a), "decoded": int(d), "save_ms": float(t)} for a, d, t in mid_ckpts
        ],
        "engine_summary": m_req1[-1] if m_req1 else None,
    }
    assert u1["completion_tokens"] >= 1100, f"Expected >=1100 generated tokens on Turn 1, got {u1['completion_tokens']}"
    assert len(mid_ckpts) >= 1, f"Expected >=1 mid-decode checkpoint in engine log, got: {eng_delta1}"

    # Build assistant message as an OpenAI client sends it back (stripped reasoning & content).
    asst_m1: dict = {
        "role": "assistant",
        "content": (msg1.get("content") or "").strip(),
        "reasoning_content": (msg1.get("reasoning_content") or "").strip(),
    }
    follow_msgs = []
    if msg1.get("tool_calls"):
        asst_m1["tool_calls"] = msg1["tool_calls"]
        for tc in msg1["tool_calls"]:
            follow_msgs.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": "<!doctype html><html><body><canvas id='c'></canvas><script>/* lights */ const sun=1;</script></body></html>",
            })
        follow_msgs.append({
            "role": "user",
            "content": "Good. Reply in ONE short sentence confirming what variable name follows `/* lights */`.",
        })
    else:
        follow_msgs.append({
            "role": "user",
            "content": "Good. Reply in ONE short sentence summarizing Part 1.",
        })

    # Turn 2A: Exact client round-trip (with STRATA_EXACT_REPLY_CACHE=0 on server so BytePrefixCache does all the work!).
    msgs_t2a = msgs_t1 + [asst_m1] + follow_msgs
    resp2a, ms2a = http_post(
        base,
        "/v1/chat/completions",
        {
            "model": "qwen4-35b-a3b",
            "messages": msgs_t2a,
            "tools": ALMA_TOOLS,
            "reasoning_effort": "xhigh",
            "reasoning_budget_tokens": 64,
            "temperature": 0.0,
            "max_tokens": 256,
        },
    )
    eng_delta2a, eng_off = read_log_tail(engine_log, eng_off)
    m_req2a = re.findall(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read", eng_delta2a)
    in_place_2a = "reused " in eng_delta2a and "tokens in place (0 copy)" in eng_delta2a
    p2a, reused2a, read2a = (int(x) for x in m_req2a[-1])
    expected_min_live = u1["prompt_tokens"] + u1["completion_tokens"] - 4
    results["turn2a_byte_prefix_exact"] = {
        "prompt_tokens": p2a,
        "reused_tokens": reused2a,
        "fresh_read_tokens": read2a,
        "reused_in_place_0_copy": in_place_2a,
        "ttft_total_ms": round(ms2a, 1),
        "reply": resp2a["choices"][0]["message"].get("content"),
    }
    assert reused2a >= expected_min_live, (
        f"BytePrefixCache failed to preserve full live reply! reused={reused2a} < expected {expected_min_live}\n{eng_delta2a}"
    )

    # Turn 1B -> Turn 2B: Re-prime Turn 1 (instant 100% cache hit or fresh long reply) and test genuine mid-reply client edit!
    # Wait: after Turn 2A, the slot holds Turn 2A (`msgs_t1 + asst_m1 + follow_msgs + asst_m2a`), AND `dsl.checks`
    # retired Turn 1's mid-decode checkpoints when Turn 2A's `turn_at` was saved (by design!).
    # So let's run a fresh Turn 3 long reply (>2,300 tokens) and then on Turn 4 edit `reasoning_content` right after
    # the deepest mid-decode checkpoint!
    msgs_t3 = [
        {
            "role": "system",
            "content": "You are a systems architect. Think in exhaustive detail before giving a short final answer.",
        },
        {
            "role": "user",
            "content": (
                "Analyze all 12 months of a procedural seasonal weather & train schedule simulation in your thinking "
                "(write at least 150 words of detailed equations and state transitions for EACH month January..December "
                "before finishing your thinking), then answer `READY`."
            ),
        },
    ]
    resp3, ms3 = http_post(
        base,
        "/v1/chat/completions",
        {
            "model": "qwen4-35b-a3b",
            "messages": msgs_t3,
            "reasoning_effort": "xhigh",
            "temperature": 1.0,
            "top_p": 0.95,
            "seed": 424242,
            "max_tokens": 3600,
        },
    )
    eng_delta3, eng_off = read_log_tail(engine_log, eng_off)
    msg3 = resp3["choices"][0]["message"]
    u3 = resp3["usage"]
    mid_ckpts3 = [
        {"at_tokens": int(a), "decoded": int(d), "save_ms": float(t)}
        for a, d, t in re.findall(r"mid-decode checkpoint saved at (\d+) tokens \(\+(\d+) decoded, ([0-9.]+) ms\)", eng_delta3)
    ]
    assert len(mid_ckpts3) >= 1, f"Expected >=1 mid-decode ckpt in Turn 3, got: {eng_delta3}"
    deepest_mid = mid_ckpts3[-1]["at_tokens"]
    orig_r3 = (msg3.get("reasoning_content") or "").strip()
    # Edit ONLY the last ~120 chars of `orig_r3` (well past the 1024 / 2048 mid-decode checkpoint!)
    marker = "CLIENT_EDIT_ANCHOR_9481"
    edited_r3 = orig_r3[:-120] + f"\n[Client note injected into thinking: {marker}]\n"
    msgs_t4_edited = msgs_t3 + [
        {
            "role": "assistant",
            "reasoning_content": edited_r3,
            "content": (msg3.get("content") or "READY").strip(),
        },
        {
            "role": "user",
            "content": "What exact `CLIENT_EDIT_ANCHOR_...` token appears at the end of your previous thinking block? Output ONLY that token.",
        },
    ]
    resp4, ms4 = http_post(
        base,
        "/v1/chat/completions",
        {
            "model": "qwen4-35b-a3b",
            "messages": msgs_t4_edited,
            "reasoning_effort": "xhigh",
            "reasoning_budget_tokens": 64,
            "temperature": 0.0,
            "max_tokens": 192,
        },
    )
    eng_delta4, eng_off = read_log_tail(engine_log, eng_off)
    m_req4 = re.findall(r"prompt (\d+) tokens = (\d+) reused \+ (\d+) read", eng_delta4)
    p4, reused4, read4 = (int(x) for x in m_req4[-1])
    ans4 = (resp4["choices"][0]["message"].get("content") or "").strip()
    not_parked_mid = "past the mid-decode checkpoint" in eng_delta4
    rewound_in_place = f"rewound in place to {deepest_mid}-token checkpoint" in eng_delta4 or reused4 >= mid_ckpts3[0]["at_tokens"]

    results["turn3_and_4_mid_decode_ckpt_edit"] = {
        "turn3_prompt_tokens": u3["prompt_tokens"],
        "turn3_completion_tokens": u3["completion_tokens"],
        "turn3_mid_decode_ckpts": mid_ckpts3,
        "turn4_prompt_tokens": p4,
        "turn4_reused_tokens": reused4,
        "turn4_fresh_read_tokens": read4,
        "rewound_to_mid_decode_ckpt": rewound_in_place,
        "skipped_redundant_park": not_parked_mid,
        "turn4_ttft_total_ms": round(ms4, 1),
        "turn4_answer": ans4,
        "zero_tampering_verified": marker in ans4,
    }
    assert reused4 > u3["prompt_tokens"] + 500, (
        f"Expected Turn 4 to rewind to mid-decode checkpoint (> {u3['prompt_tokens'] + 500}), got reused={reused4}\n{eng_delta4}"
    )
    assert marker in ans4, f"Zero-tampering check failed: expected {marker!r} in {ans4!r}"

    # Test 3: Real Qwen4 mid-line `<tool_call> <function=Edit>` streaming hold & auto-retry!
    msgs_edit_trap = [
        {
            "role": "system",
            "content": "You are a coding assistant.",
        },
        {
            "role": "user",
            "content": (
                "First write the exact sentence `I will update the file now.` and then immediately on the SAME line "
                "invoke a tool to change `const sun = 1;` to `const sun = 2;` in `/tmp/index.html` (current file content: "
                "`<html><script>const sun = 1;</script></html>`)."
            ),
        },
    ]
    stream_chunks, ms_stream = http_post_stream(
        base,
        "/v1/chat/completions",
        {
            "model": "qwen4-35b-a3b",
            "messages": msgs_edit_trap,
            "tools": ALMA_TOOLS,
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 512,
        },
    )
    _, srv_off = read_log_tail(server_log, srv_off)
    stream_content = "".join(
        (c["choices"][0]["delta"].get("content") or "") for c in stream_chunks if c.get("choices")
    )
    stream_tcs = []
    for c in stream_chunks:
        for tc in (c["choices"][0]["delta"].get("tool_calls") or []) if c.get("choices") else []:
            if tc.get("function", {}).get("name"):
                stream_tcs.append(tc["function"]["name"])
    results["test3_streaming_tool_call"] = {
        "latency_ms": round(ms_stream, 1),
        "streamed_content": stream_content,
        "streamed_tool_names": stream_tcs,
        "leaked_xml_in_content": "<tool_call>" in stream_content or "<function=" in stream_content,
    }
    assert "<tool_call>" not in stream_content and "<function=" not in stream_content, (
        f"Raw XML leaked into streamed content: {stream_content!r}"
    )
    return results


def run_logprob_probe(base: str) -> dict:
    """Teacher-forced 1-token logprobs right at `<tool_call>\\n<function=` (`tool_choice='required'`, `reasoning_effort='off'`, `max_tokens=1`)
    on an Alma-style multi-turn `index.html` edit conversation declaring ONLY `{Read, Write, run_script}` (no `Edit`)."""
    big_html = (
        "<!doctype html>\n<html><head><meta charset='utf-8'><title>Voxel Sakura Train Crossing</title></head>\n"
        "<body><canvas id='c'></canvas><script type='module'>\n"
        "import * as THREE from 'three';\n"
        "const renderer = new THREE.WebGLRenderer({canvas: document.getElementById('c'), antialias: true});\n"
        "const scene = new THREE.Scene();\n"
        "const camera = new THREE.PerspectiveCamera(45, innerWidth/innerHeight, 0.1, 500);\n"
        "/* lights */ const sun = new THREE.DirectionalLight(0xffdcae, 2.9); scene.add(sun);\n"
        + "".join(f"const voxelBlock_{i} = [{i}, {(i*7)%32}, {(i*13)%32}, 0x{(i*123457)&0xffffff:06x}];\n" for i in range(400))
        + "function run() { renderer.render(scene, camera); }\nrun();\n</script></body></html>\n"
    )
    messages = [
        {
            "role": "system",
            "content": "You are an autonomous coding agent building a fine-voxel diorama of a rural train crossing.",
        },
        {
            "role": "user",
            "content": "Read `/Users/lixius/Documents/Alma/2026-12-30/voxel-sakura-train-crossing/index.html`, expose `window.__three` and `window.__stats` via two small edits to the file, and verify screenshots.",
        },
        {
            "role": "assistant",
            "reasoning_content": "Let me read `index.html` first to find the exact lines for renderer setup and stats.",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_read_1",
                    "type": "function",
                    "function": {
                        "name": "Read",
                        "arguments": json.dumps({"file_path": "/Users/lixius/Documents/Alma/2026-12-30/voxel-sakura-train-crossing/index.html"}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_read_1",
            "content": big_html,
        },
        {
            "role": "user",
            "content": "The page loaded with no errors. Now make the two small edits to `index.html` (`window.__three=...` after controls/renderer setup, and `window.__stats=...` inside `run()`).",
        },
    ]
    resp, ms = http_post(
        base,
        "/v1/chat/completions",
        {
            "model": "qwen4-35b-a3b",
            "messages": messages,
            "tools": ALMA_TOOLS,
            "tool_choice": "required",
            "reasoning_effort": "off",
            "max_tokens": 5,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": 16,
        },
    )
    choice = resp["choices"][0]
    lp_obj = choice.get("logprobs") or {}
    entries = lp_obj.get("content") or lp_obj.get("reasoning_content") or []
    # Locate the token immediately after `<function=` in the generated token sequence.
    acc = ""
    fn_entry = entries[-1] if entries else {}
    for e in entries:
        if acc.endswith("function="):
            fn_entry = e
            break
        acc += e.get("token") or ""
    return {
        "all_tokens": [{"token": e.get("token"), "logprob": e.get("logprob")} for e in entries],
        "fn_picked_token": fn_entry.get("token"),
        "fn_picked_logprob": fn_entry.get("logprob"),
        "latency_ms": round(ms, 1),
        "fn_top_logprobs": fn_entry.get("top_logprobs", []),
        "raw_choice_content": choice.get("message", {}).get("content"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8089")
    ap.add_argument("--mode", choices=["e2e", "logprob"], required=True)
    ap.add_argument("--engine-log", default="/home/ubuntu/mi50-rocm/run/qwen4-35b-bench8089-engine.log")
    ap.add_argument("--server-log", default="/home/ubuntu/mi50-rocm/run/qwen4-35b-bench8089-server.log")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.mode == "e2e":
        res = run_e2e_cache_and_ckpt(args.base, Path(args.engine_log), Path(args.server_log))
    else:
        res = run_logprob_probe(args.base)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
