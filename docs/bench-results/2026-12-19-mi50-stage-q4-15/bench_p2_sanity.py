#!/usr/bin/env python3
import argparse, concurrent.futures, json, time, urllib.request
from pathlib import Path

def post_chat(url, prompt, max_tokens, temp, seed):
    payload = json.dumps({
        "model": "qwen4-35b-a3b-q5",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 1.0 if temp == 0.0 else 0.95,
        "seed": seed,
        "stream": False,
    }).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        body = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    u = body.get("usage", {})
    m = body["choices"][0]["message"]
    txt = (m.get("reasoning_content") or "") + (m.get("content") or "")
    return {"wall_s": round(dt, 3), "pt": u.get("prompt_tokens", 0), "ct": u.get("completion_tokens", 0), "len": len(txt)}

def run_pair(url, name, items):
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(post_chat, url, p, mt, t, s) for (p, mt, t, s) in items]
        res = [f.result() for f in futs]
    wall = round(time.perf_counter() - t0, 3)
    tot_ct = sum(r["ct"] for r in res)
    tps = round(tot_ct / max(wall, 1e-6), 2)
    print(f"[{name}] wall={wall}s tot_ct={tot_ct} agg={tps} tok/s slots={res}", flush=True)
    return {"wall_s": wall, "tot_ct": tot_ct, "agg_tok_s": tps, "slots": res}

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8089")
ap.add_argument("--tag", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

post_chat(args.url, "Say OK.", 4, 0.0, 1)
out = {}
out["pair1_short_t10"] = run_pair(args.url, f"{args.tag}:pair1_short_t10", [
    ("Explain in technical detail how lock-free ring buffers prevent false sharing in C++20.", 256, 1.0, 101),
    ("Write a concise engineering guide to diagnosing GPU HBM2 bandwidth bottlenecks on AMD gfx906.", 256, 1.0, 102),
])
out["pair3_greedy"] = run_pair(args.url, f"{args.tag}:pair3_greedy", [
    ("Write a complete, well-commented Python implementation of an LRU cache with O(1) get and put using a doubly linked list.", 256, 0.0, 201),
    ("Write a C++20 constexpr implementation of CRC32C with compile-time lookup table and unit test assertions.", 256, 0.0, 202),
])
Path(args.out).write_text(json.dumps(out, indent=2))
