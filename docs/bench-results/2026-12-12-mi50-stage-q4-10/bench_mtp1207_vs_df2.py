#!/usr/bin/env python3
"""Paired A/B benchmark for Qwen4-35B-A3B on MI50:
Evaluates short (code, JSON/diff edit, thinking math, Chinese prose) + realistic 22K-context
2-turn agentic coding workload against Strata's OpenAI API.
"""
import argparse, json, random, sys, time, urllib.request


CODE_MODULES = [
    '''// Module {idx}: Lock-free ring buffer for telemetry {code}
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>

template <typename T, size_t Cap>
class TelemetryRing_{idx} {{
    static_assert((Cap & (Cap - 1)) == 0, "power of two");
    alignas(64) std::atomic<uint64_t> head_{{0}};
    alignas(64) std::atomic<uint64_t> tail_{{0}};
    T slots_[Cap];
public:
    bool try_push(const T& item) noexcept {{
        const uint64_t h = head_.load(std::memory_order_relaxed);
        const uint64_t t = tail_.load(std::memory_order_acquire);
        if (h - t >= Cap) return false;
        slots_[h & (Cap - 1)] = item;
        head_.store(h + 1, std::memory_order_release);
        return true;
    }}
    bool try_pop(T& out) noexcept {{
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        const uint64_t h = head_.load(std::memory_order_acquire);
        if (t == h) return false;
        out = slots_[t & (Cap - 1)];
        tail_.store(t + 1, std::memory_order_release);
        return true;
    }}
    uint32_t signature() const noexcept {{ return 0x{code:04X}u; }}
}};
''',
    '''# Service handler {idx}: token bucket rate limiter (ref {code})
import threading
import time
from dataclasses import dataclass

@dataclass
class LimiterConfig_{idx}:
    rate_per_sec: float = 120.0
    burst_cap: int = {code}
    shard_tag: str = "shard-{idx}-{code}"

class TokenBucket_{idx}:
    def __init__(self, cfg: LimiterConfig_{idx}):
        self.cfg = cfg
        self._lock = threading.Lock()
        self._tokens = float(cfg.burst_cap)
        self._last = time.monotonic()

    def allow(self, cost: float = 1.0) -> bool:
        with self._lock:
            now = time.monotonic()
            dt = max(0.0, now - self._last)
            self._last = now
            self._tokens = min(float(self.cfg.burst_cap), self._tokens + dt * self.cfg.rate_per_sec)
            if self._tokens >= cost:
                self._tokens -= cost
                return True
            return False
''',
    '''// Kernel dispatch helper {idx} (gfx906 wave64, tag {code})
static inline float wave64_sum_{idx}(float v) {{
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}}
// Audit entry {idx}: latency_us={code}, vgprs=48, spills=0, lds_bytes=16384
''',
]


def build_22k_agent_context():
    rng = random.Random(20261208)
    parts = []
    # ~110 chunks -> ~20K-22K tokens
    for i in range(112):
        code = rng.randint(1000, 9999)
        tmpl = CODE_MODULES[i % len(CODE_MODULES)]
        parts.append(tmpl.format(idx=i, code=code))
        if i == 18:
            parts.append(
                "\n/* CRITICAL_BUG_ALPHA: In TelemetryRing_18, burst overflow counter wraps at 65535 "
                "and drops alert key AGENT-ALPHA-4917 when consumer stalls > 250ms. */\n"
            )
        elif i == 54:
            parts.append(
                "\n# CRITICAL_BUG_BETA: TokenBucket_54 misses monotonic clock jump clamp and must emit "
                "audit token AGENT-BETA-8203 on refill saturation.\n"
            )
        elif i == 89:
            parts.append(
                "\n// CRITICAL_BUG_GAMMA: wave64_sum_89 should document DPP butterfly order and tag "
                "AGENT-GAMMA-3319 in kernel metadata.\n"
            )
    return "\n".join(parts)


JSON_EDIT_SRC = """{
  "service": "strata-mi50-gateway",
  "version": "2.4.1",
  "nodes": [
    {"id": "gpu-0", "arch": "gfx906", "vram_gib": 32, "clock_mhz": 1850, "mem_mhz": 1175, "fan_curve": "balanced", "max_slots": 2},
    {"id": "gpu-1", "arch": "gfx906", "vram_gib": 32, "clock_mhz": 1725, "mem_mhz": 1000, "fan_curve": "quiet", "max_slots": 2},
    {"id": "gpu-2", "arch": "gfx906", "vram_gib": 16, "clock_mhz": 1600, "mem_mhz": 1000, "fan_curve": "aggressive", "max_slots": 1},
    {"id": "gpu-3", "arch": "gfx906", "vram_gib": 32, "clock_mhz": 1800, "mem_mhz": 1150, "fan_curve": "balanced", "max_slots": 4}
  ],
  "cache": {"ram_mib": 49152, "slots": 64, "spill_mib": 204800, "persist": true, "min_tokens": 1024},
  "speculative": {"drafter": "dflash2", "spec": 8, "conf": 0.30, "prob": true, "bypass": true}
}"""


def call_api(url, model, messages, max_tokens, temperature=0.0, enable_thinking=False):
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if temperature == 0.0:
        body["top_k"] = 1
    else:
        body["top_p"] = 0.95
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        resp = json.loads(r.read().decode("utf-8"))
    wall = time.perf_counter() - t0
    usage = resp.get("usage", {})
    timings = resp.get("timings") or {}
    if not timings:
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/v1/status", timeout=10) as sr:
                st = json.loads(sr.read().decode("utf-8"))
                timings = st.get("last_timings") or st.get("timings") or {}
        except Exception:
            timings = {}
    msg = resp["choices"][0]["message"]
    content = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    ptok = usage.get("prompt_tokens", 0)
    ctok = usage.get("completion_tokens", 0)
    dec_tps = timings.get("predicted_per_second") or (ctok / max(wall, 1e-6))
    pp_tps = timings.get("prompt_per_second") or 0.0
    pp_ms = timings.get("prompt_ms") or 0.0
    dec_ms = timings.get("predicted_ms") or (wall * 1000.0)
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "wall_s": round(wall, 3),
        "pp_tps": round(pp_tps, 1),
        "pp_ms": round(pp_ms, 1),
        "dec_tps": round(dec_tps, 2),
        "dec_ms": round(dec_ms, 1),
        "head_text": content[:140].replace("\n", " "),
        "has_alpha": "AGENT-ALPHA-4917" in content,
        "has_beta": "AGENT-BETA-8203" in content,
        "has_gamma": "AGENT-GAMMA-3319" in content,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8082")
    ap.add_argument("--model", default="qwen4-35b-a3b-q5")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    # Warmup
    _ = call_api(args.url, args.model, [{"role": "user", "content": "Reply OK."}], 16, 0.0, False)

    results = {"tag": args.tag, "cases": {}}
    cases = [
        ("code_py_greedy", [{"role": "user", "content": "Write a complete Python thread-safe LRU cache with TTL expiration and comprehensive pytest tests. Output clean code only."}], 512, 0.0, False),
        ("json_edit_greedy", [{"role": "user", "content": f"Update the following JSON config: bump version to 2.5.0, set every node's fan_curve to 'performance' and max_slots to 4, and change cache.ram_mib to 65536. Return ONLY the complete updated JSON wrapped inside a JSON tool call object {{\"tool\":\"write_file\",\"path\":\"/etc/strata.json\",\"content\":\"<escaped json>\"}}.\n\n{JSON_EDIT_SRC}"}], 512, 0.0, False),
        ("think_math_greedy", [{"role": "user", "content": "Find all positive integers n such that n^3 + 2n + 3 is divisible by n + 2, and verify every solution with explicit substitution."}], 512, 0.0, True),
        ("zh_prose_t07", [{"role": "user", "content": "请从计算机体系结构与显存带宽两个维度，详细分析 AMD Vega20 (gfx906) 运行稀疏 MoE 大语言模型时的性能瓶颈与优化策略。"}], 320, 0.7, False),
    ]

    for name, msgs, max_tok, temp, think in cases:
        r = call_api(args.url, args.model, msgs, max_tok, temp, think)
        results["cases"][name] = r
        print(f"[{args.tag}] {name:20s}: p={r['prompt_tokens']:5d} gen={r['completion_tokens']:4d} dec={r['dec_tps']:6.2f} tok/s (wall {r['wall_s']:.2f}s)", flush=True)

    # 22K realistic 2-turn agent workload (temp=0.6 + thinking, matching real production!)
    ctx22k = build_22k_agent_context()
    m1 = [
        {"role": "system", "content": "You are a senior C++/Python systems coding agent. Inspect the repository dump carefully, think concisely, and produce exact structured fixes."},
        {"role": "user", "content": f"Repository snapshot:\n\n{ctx22k}\n\nTask: Locate CRITICAL_BUG_ALPHA, CRITICAL_BUG_BETA, and CRITICAL_BUG_GAMMA in the repository above. Quote their exact alert/audit keys and emit a concise JSON patch plan plus unified diff for TelemetryRing_18 and TokenBucket_54."},
    ]
    r1 = call_api(args.url, args.model, m1, 512, 0.6, True)
    results["cases"]["agent_22k_t1_temp06"] = r1
    print(f"[{args.tag}] {'agent_22k_t1_temp06':20s}: p={r1['prompt_tokens']:5d} pp={r1['pp_tps']:7.1f} gen={r1['completion_tokens']:4d} dec={r1['dec_tps']:6.2f} tok/s keys={r1['has_alpha']}/{r1['has_beta']}/{r1['has_gamma']}", flush=True)

    # Turn 2 reusing the 22K prefix
    m2 = m1 + [
        {"role": "assistant", "content": "Found AGENT-ALPHA-4917, AGENT-BETA-8203, and AGENT-GAMMA-3319. Ready to generate the final verification script."},
        {"role": "user", "content": "Now write a standalone Python verification script and bash commands that check TelemetryRing_18, TokenBucket_54, and wave64_sum_89, including the three keys and a unit test matrix."},
    ]
    r2 = call_api(args.url, args.model, m2, 512, 0.6, True)
    results["cases"]["agent_22k_t2_reuse"] = r2
    print(f"[{args.tag}] {'agent_22k_t2_reuse':20s}: p={r2['prompt_tokens']:5d} gen={r2['completion_tokens']:4d} dec={r2['dec_tps']:6.2f} tok/s (wall {r2['wall_s']:.2f}s)", flush=True)

    # Turn 3 greedy 22K decode for deterministic comparison
    m3 = m1 + [
        {"role": "assistant", "content": "Found AGENT-ALPHA-4917, AGENT-BETA-8203, and AGENT-GAMMA-3319."},
        {"role": "user", "content": "Summarize all three bugs and output the updated TelemetryRing_18 C++ class verbatim with the overflow fix applied."},
    ]
    r3 = call_api(args.url, args.model, m3, 512, 0.0, False)
    results["cases"]["agent_22k_t3_greedy"] = r3
    print(f"[{args.tag}] {'agent_22k_t3_greedy':20s}: p={r3['prompt_tokens']:5d} gen={r3['completion_tokens']:4d} dec={r3['dec_tps']:6.2f} tok/s (wall {r3['wall_s']:.2f}s)", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
