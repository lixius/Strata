import argparse, json, time, urllib.request

def call(url, messages, max_tokens, temp, seed, top_p=0.95):
    payload = json.dumps({
        "model": "qwen4-35b-a3b-q5",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": top_p,
        "seed": seed,
        "stream": False,
    }).encode()
    t0 = time.monotonic()
    req = urllib.request.Request(url + "/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode())
    dt = time.monotonic() - t0
    msg = body["choices"][0]["message"]
    txt = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    u = body.get("usage", {})
    return dt, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), txt[:100].replace("\n", " ")

# Build a deterministic ~24K-token realistic coding repo context (same style as agent_22k)
blocks = []
for i in range(1, 95):
    extra = ""
    if i == 18:
        extra = "    # CRITICAL_BUG_ALPHA: TelemetryRing_18 alert=AGENT-ALPHA-4917 lockless wrap overwrites unread slot\n"
    elif i == 54:
        extra = "    # CRITICAL_BUG_BETA: TokenBucket_54 alert=AGENT-BETA-8821 negative refill under NTP step\n"
    elif i == 81:
        extra = "    # CRITICAL_BUG_GAMMA: CacheEvictor_81 alert=AGENT-GAMMA-3104 double-free on concurrent park\n"
    blocks.append(
        f"class ServiceModule_{i:02d}:\n"
        f"    \"\"\"Subsystem {i} handling telemetry, backpressure, and KV ring scheduling.\"\"\"\n"
        f"    def __init__(self, cap: int = {64 + i}, window_ms: int = {100 + i * 5}):\n"
        f"        self.cap = cap\n"
        f"        self.window_ms = window_ms\n"
        f"        self.stats = {{\"hits\": 0, \"misses\": 0, \"evicts\": 0, \"id\": {i}}}\n"
        f"{extra}"
        f"    def step(self, req_id: int, tokens: int, latency_ms: float) -> dict:\n"
        f"        ratio = tokens / max(latency_ms, 0.001)\n"
        f"        if ratio < 120.0:\n"
        f"            self.stats[\"misses\"] += 1\n"
        f"        else:\n"
        f"            self.stats[\"hits\"] += 1\n"
        f"        return {{\"mod\": {i}, \"req\": req_id, \"ratio\": round(ratio, 3)}}\n\n"
    )
big_ctx = "".join(blocks)

cases = [
    ("warmup", [{"role": "user", "content": "Reply OK"}], 4, 0.0, 1),
    ("zh_tech_t1_s42", [{"role": "user", "content": "请用中文深度分析 AMD MI50 (gfx906) 运行稀疏 MoE 模型时的显存带宽瓶颈、寄存器溢出问题与投机解码调优思路，分点阐述。"}], 512, 1.0, 42),
    ("zh_tech_t1_s123", [{"role": "user", "content": "请用中文深度分析 AMD MI50 (gfx906) 运行稀疏 MoE 模型时的显存带宽瓶颈、寄存器溢出问题与投机解码调优思路，分点阐述。"}], 512, 1.0, 123),
    ("code_py_t1_s42", [{"role": "user", "content": "Write a complete, production-quality Python implementation of a thread-safe LRU cache with TTL, metrics, and unit tests."}], 512, 1.0, 42),
    ("math_t1_s42", [{"role": "user", "content": "Find all integers n such that (n + 2) divides (n^3 + 2n + 3). Show every step clearly."}], 512, 1.0, 42),
    ("long_t1_t1_s42", [{"role": "user", "content": big_ctx + "\n请用中文找出代码中的三个 CRITICAL_BUG 标记，列出 alert key、模块名、根因并给出修复方案与 Python 补丁。"}], 512, 1.0, 42),
    ("long_t1_reuse_s42", [{"role": "user", "content": big_ctx + "\n请用中文找出代码中的三个 CRITICAL_BUG 标记，列出 alert key、模块名、根因并给出修复方案与 Python 补丁。"}, {"role": "assistant", "content": "已定位 TelemetryRing_18 (AGENT-ALPHA-4917)、TokenBucket_54 (AGENT-BETA-8821) 与 CacheEvictor_81 (AGENT-GAMMA-3104)。"}, {"role": "user", "content": "请进一步编写一个完整的回归测试脚本，覆盖这三处并发与时钟回拨边界条件。"}], 512, 1.0, 42),
    ("long_t06_s42", [{"role": "user", "content": big_ctx + "\n请用中文找出代码中的三个 CRITICAL_BUG 标记，列出 alert key、模块名、根因并给出修复方案与 Python 补丁。"}], 512, 0.6, 42),
]

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()

out = {"tag": args.tag, "cases": {}}
for name, msgs, mtok, temp, seed in cases:
    dt, pt, ct, head = call(args.url, msgs, mtok, temp, seed)
    if name == "warmup":
        continue
    out["cases"][name] = {"wall_s": round(dt, 3), "prompt_tokens": pt, "completion_tokens": ct, "head": head}
    print(f"[{args.tag}] {name:18s}: p={pt:5d} gen={ct:4d} wall={dt:6.2f}s", flush=True)
json.dump(out, open(args.out, "w"), indent=2, ensure_ascii=False)
