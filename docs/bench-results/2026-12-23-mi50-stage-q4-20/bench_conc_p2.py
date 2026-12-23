import concurrent.futures, json, sys, time, urllib.request

url, tag, out_json = sys.argv[1], sys.argv[2], sys.argv[3]
PAIRS = [
    ("Explain quicksort, mergesort, and heapsort trade-offs in systems engineering.",
     "Explain B-trees vs LSM-trees in modern storage engines with concrete examples."),
    ("Write a concise Python implementation of an LRU cache with O(1) operations and explain it.",
     "Write a concise C++17 ring buffer class for single-producer single-consumer lock-free queues."),
    ("Describe how GPU warp/wavefront scheduling hides HBM memory latency in matrix-vector kernels.",
     "Describe how speculative decoding with rejection sampling preserves the exact target distribution."),
    ("Compare TCP congestion control algorithms: Reno, CUBIC, and BBR across high-BDP links.",
     "Compare virtual memory page tables, hugepages, and TLB shootdowns on multi-socket Linux servers."),
]

def call_one(prompt, seed, max_tokens=256):
    body = {
        "model": "qwen4-35b-a3b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 1.0,
        "top_p": 0.95,
        "seed": seed,
        "stream": False,
    }
    req = urllib.request.Request(f"{url}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=240) as r:
        d = json.loads(r.read())
    dt = time.time() - t0
    u = d.get("usage", {})
    return {"tok": int(u.get("completion_tokens", 0)), "ptok": int(u.get("prompt_tokens", 0)), "dt": round(dt, 4)}

# Warmup pair (64 tok each to populate batch graphs)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    fa = ex.submit(call_one, "Say hello in 3 languages.", 11, 64)
    fb = ex.submit(call_one, "List 5 prime numbers and why they are prime.", 22, 64)
    fa.result(); fb.result()

rows = []
tot_tok = 0
tot_wall = 0.0
for i, (pa, pb) in enumerate(PAIRS):
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(call_one, pa, 1000 + i * 2, 256)
        fb = ex.submit(call_one, pb, 1001 + i * 2, 256)
        ra, rb = fa.result(), fb.result()
    wall = time.time() - t0
    ptok = ra["tok"] + rb["tok"]
    tot_tok += ptok
    tot_wall += wall
    rows.append({"pair": i, "wall": round(wall, 4), "agg_tok_s": round(ptok / wall, 2), "a": ra, "b": rb})

agg = round(tot_tok / tot_wall, 2)
res = {"tag": tag, "pairs": len(PAIRS), "total_tokens": tot_tok, "total_wall_s": round(tot_wall, 4),
       "agg_tok_s": agg, "per_stream_tok_s": round(agg / 2.0, 2), "runs": rows}
with open(out_json, "w") as f:
    json.dump(res, f, indent=2)
print(f"[{tag}] conc_p2: {tot_tok} tok in {tot_wall:.3f}s => agg {agg:.2f} tok/s ({agg/2:.2f} tok/s/stream)")
