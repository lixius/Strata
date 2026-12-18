#!/usr/bin/env python3
import argparse, json, time, urllib.request
from pathlib import Path

def post_chat(url, messages, max_tokens=256, temp=1.0, top_p=0.95, seed=42):
    payload = json.dumps({
        "model": "qwen4-35b-a3b-q5",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 1.0 if temp == 0.0 else top_p,
        "seed": seed,
        "stream": False,
    }).encode()
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        body = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    m = body["choices"][0]["message"]
    txt = (m.get("reasoning_content") or "") + (m.get("content") or "")
    u = body.get("usage", {})
    return {"wall_s": round(dt, 3), "prompt_tokens": u.get("prompt_tokens", 0),
            "completion_tokens": u.get("completion_tokens", 0), "text": txt}

def make_doc(target_tokens, tag):
    paras = [
        f"[{tag}-A] In GPU microarchitecture, wavefront scheduling balances vector register file occupancy against memory-level parallelism across HBM2 channels on Vega20 gfx906.",
        f"[{tag}-B] Sparse attention partitions long KV histories into fixed-size blocks and computes relevance scores with low-dimensional indexer heads before top-k page selection.",
        f"[{tag}-C] Speculative decoding verifies batched drafts in one forward pass, amortizing HBM2 weight reads while preserving exact target distributions via rejection sampling.",
        f"[{tag}-D] Mixture-of-Experts layers route each token to a small subset of feed-forward experts via a learned gating network, keeping FLOPs constant per token.",
        f"[{tag}-E] Streamed KV caches keep hot pages in HBM2 while mirroring cold pages in pinned host DRAM over PCIe Gen3 x16 using clock eviction and speculative prefetch.",
    ]
    out, cur, i = [], 0, 0
    want = int(target_tokens * 4.35)
    while cur < want:
        p = f"Sec {i}: " + paras[i % 5] + f" ckpt={tag}-{i:05d}.\n"
        out.append(p); cur += len(p); i += 1
    return "".join(out)

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8089")
ap.add_argument("--mode", choices=["exact", "ctx79k", "ctx169k", "ctx245k"], required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

post_chat(args.url, [{"role": "user", "content": "Say OK."}], 4, 0.0, 1.0, 1)
res = {}
if args.mode == "exact":
    for name, ntok in [("ctx8k", 6000), ("ctx79k", 60000)]:
        doc = make_doc(ntok, f"EX_{name}")
        r = post_chat(args.url, [{"role": "user", "content": doc + "\nSummarize the five technical themes in 3 bullet points."}], 128, 0.0, 1.0, 55)
        res[name] = r
        print(f"[exact:{name}] pt={r['prompt_tokens']} ct={r['completion_tokens']} wall={r['wall_s']}s", flush=True)
else:
    target = {"ctx79k": 60000, "ctx169k": 128000, "ctx245k": 185000}[args.mode]
    doc = make_doc(target, f"SW_{args.mode}")
    m1 = [{"role": "user", "content": doc + "\nSummarize the five technical mechanisms covered above in detail."}]
    r1 = post_chat(args.url, m1, 256, 1.0, 0.95, 201)
    print(f"[{args.mode}:t1_t10] pt={r1['prompt_tokens']} ct={r1['completion_tokens']} wall={r1['wall_s']}s", flush=True)
    m2 = m1 + [{"role": "assistant", "content": r1["text"]},
               {"role": "user", "content": "Now explain how PCIe bandwidth, HBM2 cache hit rate, and speculative window width interact."}]
    r2 = post_chat(args.url, m2, 320, 1.0, 0.95, 202)
    print(f"[{args.mode}:t2_t10] pt={r2['prompt_tokens']} ct={r2['completion_tokens']} wall={r2['wall_s']}s", flush=True)
    m3 = m1 + [{"role": "assistant", "content": r1["text"]},
               {"role": "user", "content": "List the 5 architectural components in a concise numbered list."}]
    r3 = post_chat(args.url, m3, 256, 0.0, 1.0, 203)
    print(f"[{args.mode}:t3_greedy] pt={r3['prompt_tokens']} ct={r3['completion_tokens']} wall={r3['wall_s']}s", flush=True)
    res = {k: {kk: vv for kk, vv in v.items() if kk != "text"} for k, v in [("t1", r1), ("t2", r2), ("t3", r3)]}
    res["t3_text"] = r3["text"]
Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
