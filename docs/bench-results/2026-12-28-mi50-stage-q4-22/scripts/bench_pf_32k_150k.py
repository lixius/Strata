#!/usr/bin/env python3
import argparse, json, time, urllib.request
from pathlib import Path

def post_chat(url, content, max_tokens=128, temp=0.0, seed=42):
    payload = json.dumps({
        "model": "qwen4-35b-a3b-q5",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 1.0 if temp == 0.0 else 0.95,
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
    ]
    out, cur, i = [], 0, 0
    want = int(target_tokens * 4.35)
    while cur < want:
        p = f"Sec {i}: " + paras[i % 4] + f" id={tag}-{i:05d}.\n"
        out.append(p); cur += len(p); i += 1
    return "".join(out)

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8089")
ap.add_argument("--tag", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

post_chat(args.url, "Say OK.", 4, 0.0, 1)
res = {}
for name, ntok in [("pf_32k", 32000), ("pf_150k", 150000)]:
    doc = make_doc(ntok, f"PF_{name}")
    r = post_chat(args.url, doc + "\nSummarize the four technical mechanisms above in 4 concise bullet points.", 128, 0.0, 77)
    res[name] = r
    print(f"[{args.tag}:{name}] pt={r['prompt_tokens']} ct={r['completion_tokens']} wall={r['wall_s']}s", flush=True)
Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
