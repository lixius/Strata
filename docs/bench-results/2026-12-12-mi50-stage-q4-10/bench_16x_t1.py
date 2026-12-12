import argparse, json, time, urllib.request

prompts = [
    ("zh_moe", "请用中文详细分析 AMD MI50 运行稀疏 MoE 模型的显存带宽瓶颈与内核优化方向。"),
    ("zh_net", "请用中文解释 Linux eBPF XDP 与 DPDK 在高并发包转发场景下的原理差异与适用边界。"),
    ("zh_db", "请用中文对比 PostgreSQL MVCC 与 MySQL InnoDB Undo Log 在长事务下的存储与性能影响。"),
    ("zh_story", "请写一段 300 字左右的硬核科幻短篇：深空探测器在木卫二冰层下接收到规律的电磁脉冲。"),
    ("py_lru", "Write a clean thread-safe Python LRU cache with TTL expiration and O(1) operations."),
    ("py_async", "Write a Python asyncio rate limiter using a token bucket with burst support and tests."),
    ("cpp_ring", "Write a lock-free single-producer single-consumer ring buffer in C++20 with proper memory_order."),
    ("sql_opt", "Explain how to optimize a slow PostgreSQL query joining three 100M-row tables with composite indexes."),
    ("math_div", "Find all integers n such that (n + 2) divides (n^3 + 2n + 3). Show each step clearly."),
    ("math_prob", "You roll a fair 6-sided die repeatedly until you see two consecutive 6s. What is the expected number of rolls?"),
    ("sys_cuda", "Explain warp divergence, shared memory bank conflicts, and register spilling on GPU architectures."),
    ("json_api", "Design a clean OpenAPI 3.1 JSON schema for a distributed job scheduler supporting retries and webhooks."),
]

ap = argparse.ArgumentParser()
ap.add_argument("--url", required=True)
ap.add_argument("--tag", required=True)
args = ap.parse_args()

def run_one(prompt, seed, max_tokens=256, temp=1.0):
    payload = json.dumps({
        "model": "qwen4-35b-a3b-q5",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 0.95,
        "seed": seed,
        "stream": False,
    }).encode()
    req = urllib.request.Request(args.url + "/v1/chat/completions", data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode())

run_one("Say OK", 1, 4, 0.0)
for idx, (name, p) in enumerate(prompts):
    run_one(p, 100 + idx, 256, 1.0)
    run_one(p, 200 + idx, 256, 1.0)
print(f"[{args.tag}] completed 24 temp=1.0 requests (6144 tokens)", flush=True)
