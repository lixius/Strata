import concurrent.futures, json, sys, time, urllib.request

URL = sys.argv[1] + "/v1/chat/completions"
TAG = sys.argv[2]
OUT = sys.argv[3]

PROMPTS = [
    ("p2_code", "Write a Python implementation of an AVL tree with insert, delete, and inorder traversal, plus unit tests."),
    ("p2_math", "Solve step by step: Find all positive integers n such that n^2 + 12n - 2007 is a perfect square. Verify every solution."),
    ("p2_json", "Output a valid JSON object describing 8 classic distributed systems algorithms with fields name, year, consensus_model, fault_tolerance, complexity, and use_case."),
    ("p2_cpp", "Write a clean C++20 lock-free single-producer single-consumer ring buffer template with acquire/release atomics and a brief usage example."),
]

def call_one(idx, name, prompt):
    body = json.dumps({
        "model": "qwen4-35b-a3b-q5",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 384,
        "temperature": 1.0,
        "top_p": 0.95,
        "seed": 1000 + idx,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    u = data.get("usage", {})
    return {"name": name, "prompt_tokens": u.get("prompt_tokens", 0), "completion_tokens": u.get("completion_tokens", 0), "wall_s": round(dt, 3)}

# Warmup 1 short request
call_one(99, "warm", "Say hi.")

t_all0 = time.perf_counter()
results = []
for pair_i in range(0, len(PROMPTS), 2):
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(call_one, pair_i + j, PROMPTS[pair_i + j][0], PROMPTS[pair_i + j][1]) for j in range(2)]
        t_p0 = time.perf_counter()
        pair_res = [f.result() for f in futs]
        t_p = time.perf_counter() - t_p0
        tot_tok = sum(x["completion_tokens"] for x in pair_res)
        results.append({"pair": pair_i // 2, "pair_wall_s": round(t_p, 3), "agg_tok_s": round(tot_tok / t_p, 2), "reqs": pair_res})
        print(f"[{TAG}] pair {pair_i//2}: {tot_tok} tok in {t_p:.2f}s -> {tot_tok/t_p:.2f} agg tok/s", flush=True)
t_all = time.perf_counter() - t_all0
total_tok = sum(r["completion_tokens"] for p in results for r in p["reqs"])
summary = {"tag": TAG, "total_tokens": total_tok, "total_wall_s": round(t_all, 3), "agg_tok_s": round(total_tok / t_all, 2), "pairs": results}
print(f"[{TAG}] TOTAL P=2: {total_tok} tok in {t_all:.2f}s -> {total_tok/t_all:.2f} agg tok/s", flush=True)
json.dump(summary, open(OUT, "w"), indent=2)
