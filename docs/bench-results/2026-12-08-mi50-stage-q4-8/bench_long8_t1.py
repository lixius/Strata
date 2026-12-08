import argparse, json, urllib.request
blocks = []
for i in range(1, 95):
    extra = ""
    if i == 18: extra = "    # CRITICAL_BUG_ALPHA: TelemetryRing_18 alert=AGENT-ALPHA-4917 lockless wrap overwrites unread slot\n"
    elif i == 54: extra = "    # CRITICAL_BUG_BETA: TokenBucket_54 alert=AGENT-BETA-8821 negative refill under NTP step\n"
    elif i == 81: extra = "    # CRITICAL_BUG_GAMMA: CacheEvictor_81 alert=AGENT-GAMMA-3104 double-free on concurrent park\n"
    blocks.append(
        f"class ServiceModule_{i:02d}:\n"
        f"    \"\"\"Subsystem {i} handling telemetry, backpressure, and KV ring scheduling.\"\"\"\n"
        f"    def __init__(self, cap: int = {64 + i}, window_ms: int = {100 + i * 5}):\n"
        f"        self.cap = cap; self.window_ms = window_ms\n"
        f"        self.stats = {{\"hits\": 0, \"misses\": 0, \"evicts\": 0, \"id\": {i}}}\n"
        f"{extra}"
        f"    def step(self, req_id: int, tokens: int, latency_ms: float) -> dict:\n"
        f"        ratio = tokens / max(latency_ms, 0.001)\n"
        f"        self.stats[\"misses\" if ratio < 120.0 else \"hits\"] += 1\n"
        f"        return {{\"mod\": {i}, \"req\": req_id, \"ratio\": round(ratio, 3)}}\n\n"
    )
ctx = "".join(blocks)
qs = [
    "请用中文找出三个 CRITICAL_BUG 标记并给出修复代码。",
    "请为 TelemetryRing_18 和 TokenBucket_54 编写并发单元测试。",
    "请分析 CacheEvictor_81 的并发双重释放路径并给出无锁或分段锁改造方案。",
    "请用 JSON 格式输出三个模块的巡检清单、风险等级与监控指标。",
]
ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--tag", required=True)
args = ap.parse_args()

def run(msgs, seed, mtok=256, temp=1.0):
    p = json.dumps({"model":"qwen4-35b-a3b-q5","messages":msgs,"max_tokens":mtok,"temperature":temp,"top_p":0.95,"seed":seed,"stream":False}).encode()
    req = urllib.request.Request(args.url + "/v1/chat/completions", data=p, headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=180) as r: return json.loads(r.read().decode())

run([{"role":"user","content":"OK"}], 1, 4, 0.0)
# 8 long-context temp=1.0 turns reusing the ~18K prefix (2048 generated tokens total)
for s_i, seed in enumerate([11, 22]):
    for q in qs:
        run([{"role":"user","content": ctx + "\n" + q}], seed, 256, 1.0)
print(f"[{args.tag}] completed 8 x 18K-context temp=1.0 requests (2048 tokens)", flush=True)
