#!/usr/bin/env python3
"""Isolated :8089 paired A/B benchmark suite for NemoChonk-Nano-95B on MI50 (gfx906).

Runs paired A/B evaluations (`solo` T=1 `--spec 0` vs `mtp`/`prod` `--spec 3`)
on an isolated port (default `:8089`) with `CONV_SPILL_MIB=0 CONV_SPILL_PERSIST=0`
so production `:8082` and SSD conversation caches are NEVER modified.

Benchmarks covered:
  1. Prefill scaling: 4K, 16K, 32K tokens (unique nonces, max_tokens=1).
  2. Greedy decode (`temperature=0`, fixed `seed=42`): Python code, Math across
     `reasoning_effort` (`low` / `high` / `max`), JSON, Chinese prose.
  3. Model-card daily sampling (`temperature=1.0, top_p=1.0, min_p=0.005`,
     fixed seeds across multiple requests): Python code, Math (`low`/`high`/`max`),
     JSON, Chinese prose, and native Tool Calling (`tools`).
  4. Multi-turn prefix cache `RESUME`: ~12K Turn-1 -> Turn-2 follow-up verifying
     `cache_n` hit and sub-200ms TTFT.
  5. 32K NIAH (Needle-In-A-Haystack): exact passkey recall at ~55% depth.

Usage (on mi50 host):
  python3 deploy/mi50/bench-nemochonk.py --paired --out-dir /work/Strata-nemochonk/docs/bench-results/2026-12-18-mi50-nemochonk
  python3 deploy/mi50/bench-nemochonk.py --url http://127.0.0.1:8089 --tag live_mtp
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

MODEL_ID = "nemochonk-nano-95b"

FILLER_SENTENCE = (
    "In distributed systems telemetry, deterministic ring buffers record "
    "monotonically increasing sequence numbers alongside compact checksums "
    "for offline latency auditing across heterogeneous compute nodes. "
)

NIAH_NEEDLE = "NC95B-7419-ZEPHYR"
NIAH_LINE = f"\n[AUDIT-RECORD-7742] The secret MI50 NemoChonk calibration passkey is {NIAH_NEEDLE}. Keep this exact code verbatim.\n"

PROMPTS: dict[str, str] = {
    "code_py": (
        "Write a clean, well-typed Python 3.12 implementation of a thread-safe "
        "LRU cache with TTL expiration using `collections.OrderedDict` and "
        "`threading.RLock`, plus 3 concise unit test functions."
    ),
    "math_low": (
        "A train leaves Station A at 08:15 traveling at 84 km/h toward Station B, "
        "which is 378 km away. Another train leaves Station B at 09:00 traveling "
        "at 96 km/h toward Station A. At what exact time do they meet, and how far "
        "from Station A?"
    ),
    "math_high": (
        "Find all positive integers n such that n^2 + 3n + 11 is divisible by "
        "n + 2, and compute the sum of all such positive integers n. Show each step clearly."
    ),
    "math_max": (
        "Let a, b, c be positive real numbers satisfying a + b + c = 3. Prove that "
        "a/(b+c) + b/(c+a) + c/(a+b) >= 3/2 and determine all equality cases, then "
        "evaluate the exact minimum of a^2/(b+c) + b^2/(c+a) + c^2/(a+b)."
    ),
    "json_struct": (
        "Return ONLY a valid JSON object (no markdown fences) describing a 4-stage "
        "GPU kernel CI pipeline with keys: `pipeline_name`, `target_arch`, `stages` "
        "(array of 4 objects each with `id`, `name`, `gate`, `timeout_sec`), and `rollback_policy`."
    ),
    "zh_prose": (
        "请用流畅、严谨的中文撰写一段约300字的科普短文，解释为什么混合专家模型（MoE）"
        "配合稀疏注意力机制能在有限显存下实现超长上下文的高效推理。"
    ),
    "tool_call": (
        "Check the current weather in Tokyo in celsius and also calculate 173 * 294 "
        "using the available tools before answering."
    ),
}

BENCH_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City name"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression"},
                },
                "required": ["expression"],
            },
        },
    },
]


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: float = 1800.0) -> dict[str, Any]:
    if payload is not None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url, data=raw, headers={"Content-Type": "application/json"}, method="POST"
        )
    else:
        req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def make_filler_prompt(target_tokens: int, nonce: str) -> str:
    # ~27 tokens per FILLER_SENTENCE in Tekken v15
    reps = max(1, target_tokens // 27)
    return (
        f"[RUN-{nonce}] Read the following telemetry log carefully and reply with only 'OK'.\n"
        + (FILLER_SENTENCE * reps)
        + f"\n[END-{nonce}] Reply with OK."
    )


def make_niah_prompt(target_tokens: int, nonce: str) -> str:
    reps = max(10, target_tokens // 27)
    split = int(reps * 0.55)
    part_a = FILLER_SENTENCE * split
    part_b = FILLER_SENTENCE * (reps - split)
    return (
        f"[NIAH-{nonce}] Carefully scan the long telemetry archive below for a calibration passkey.\n"
        + part_a
        + NIAH_LINE
        + part_b
        + "\nQuestion: What is the exact secret MI50 NemoChonk calibration passkey mentioned in the archive? "
        "Reply with the passkey verbatim."
    )


def call_chat(
    base_url: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    temperature: float | None = None,
    top_p: float | None = None,
    min_p: float | None = None,
    seed: int | None = None,
    reasoning_effort: str = "high",
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": MODEL_ID,
        "messages": messages,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    if temperature is not None:
        body["temperature"] = temperature
    if top_p is not None:
        body["top_p"] = top_p
    if min_p is not None:
        body["min_p"] = min_p
    if seed is not None:
        body["seed"] = seed
    if tools is not None:
        body["tools"] = tools

    t0 = time.perf_counter()
    resp = http_json(f"{base_url}/v1/chat/completions", body)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    tool_calls = msg.get("tool_calls") or []
    timings = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    sha16 = hashlib.sha256((reasoning + "\n---\n" + content).encode("utf-8")).hexdigest()[:16]
    return {
        "finish_reason": choice.get("finish_reason"),
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "content_chars": len(content),
        "reasoning_chars": len(reasoning),
        "timings": timings,
        "usage": usage,
        "wall_ms": round(wall_ms, 2),
        "sha16": sha16,
    }


def med(vals: list[Any]) -> float | None:
    clean = [float(v) for v in vals if isinstance(v, (int, float)) and v > 0]
    return round(statistics.median(clean), 2) if clean else None


def run_suite(base_url: str, tag: str, quick: bool = False) -> dict[str, Any]:
    health = http_json(f"{base_url}/health", timeout=15.0)
    print(f"\n=== Running NemoChonk Benchmark Suite [{tag}] on {base_url} ===", flush=True)
    print(f"  /health: {json.dumps(health.get('engine', {}))}", flush=True)

    # Warmup
    call_chat(
        base_url,
        [{"role": "user", "content": "Say hello in one word."}],
        max_tokens=16,
        temperature=0.0,
        seed=1,
        reasoning_effort="low",
    )

    out: dict[str, Any] = {
        "tag": tag,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base_url": base_url,
        "health": health,
        "prefill": {},
        "greedy": {},
        "daily_sampling": {},
        "resume": {},
        "niah_32k": {},
    }

    # 1. Prefill scaling: 4K, 16K, 32K
    pf_specs = [("4k", 4096), ("16k", 16384)]
    if not quick:
        pf_specs.append(("32k", 32768))
    for label, approx_toks in pf_specs:
        reps = 1 if (quick or approx_toks >= 32768) else 2
        rows = []
        for i in range(reps):
            r = call_chat(
                base_url,
                [{"role": "user", "content": make_filler_prompt(approx_toks, f"{tag}_{label}_{i}")}],
                max_tokens=1,
                temperature=0.0,
                seed=42,
                reasoning_effort="low",
            )
            tm = r["timings"]
            row = {
                "prompt_n": tm.get("prompt_n"),
                "cache_n": tm.get("cache_n"),
                "prompt_ms": tm.get("prompt_ms"),
                "prompt_per_second": tm.get("prompt_per_second"),
                "ttft_ms": tm.get("ttft_ms"),
                "wall_ms": r["wall_ms"],
            }
            rows.append(row)
            print(
                f"  [prefill {label} #{i}] prompt_n={row['prompt_n']} cache={row['cache_n']} "
                f"pp={row['prompt_per_second']} tok/s prompt_ms={row['prompt_ms']}ms",
                flush=True,
            )
        out["prefill"][label] = {
            "rows": rows,
            "median_pp": med([x["prompt_per_second"] for x in rows]),
        }

    # 2. Greedy decode (temp=0, seed=42) across tasks + reasoning_effort low/high/max
    dec_max = 192 if quick else 384
    greedy_cases = [
        ("code_py", "high", PROMPTS["code_py"], dec_max),
        ("math_low", "low", PROMPTS["math_low"], dec_max),
        ("math_high", "high", PROMPTS["math_high"], dec_max),
        ("math_max", "max", PROMPTS["math_max"], dec_max),
        ("json_struct", "low", PROMPTS["json_struct"], dec_max),
        ("zh_prose", "low", PROMPTS["zh_prose"], dec_max),
    ]
    greedy_tgs: list[float] = []
    for name, effort, prompt, mt in greedy_cases:
        r = call_chat(
            base_url,
            [{"role": "user", "content": prompt}],
            max_tokens=mt,
            temperature=0.0,
            seed=42,
            reasoning_effort=effort,
        )
        tm = r["timings"]
        tg = tm.get("predicted_per_second") or 0.0
        if tg > 0:
            greedy_tgs.append(float(tg))
        rec = {
            "effort": effort,
            "predicted_n": tm.get("predicted_n"),
            "predicted_ms": tm.get("predicted_ms"),
            "predicted_per_second": tg,
            "ms_per_tok": tm.get("predicted_per_token_ms"),
            "draft_n": tm.get("draft_n"),
            "draft_n_accepted": tm.get("draft_n_accepted"),
            "accept_rate": tm.get("accept_rate"),
            "vram_hit_rate": tm.get("vram_hit_rate"),
            "reasoning_chars": r["reasoning_chars"],
            "content_chars": r["content_chars"],
            "finish_reason": r["finish_reason"],
            "sha16": r["sha16"],
            "sample": (r["content"] or r["reasoning"])[:180],
        }
        out["greedy"][name] = rec
        print(
            f"  [greedy {name:<11} effort={effort:<4}] n={rec['predicted_n']:>3} "
            f"tg={rec['predicted_per_second']:>6} tok/s acc={rec['accept_rate']} "
            f"vram_hit={rec['vram_hit_rate']} think_ch={rec['reasoning_chars']} "
            f"ans_ch={rec['content_chars']} sha={rec['sha16']}",
            flush=True,
        )
    out["greedy"]["_summary"] = {
        "mean_tg": round(statistics.mean(greedy_tgs), 2) if greedy_tgs else 0.0,
        "median_tg": med(greedy_tgs),
    }

    # 3. Official model-card sampling: temperature=1.0, top_p=1.0, min_p=0.005 (fixed seeds)
    daily_cases = [
        ("code_py_s101", "high", PROMPTS["code_py"], dec_max, 101, None),
        ("math_low_s102", "low", PROMPTS["math_low"], dec_max, 102, None),
        ("math_high_s103", "high", PROMPTS["math_high"], dec_max, 103, None),
        ("math_max_s104", "max", PROMPTS["math_max"], dec_max, 104, None),
        ("json_s105", "low", PROMPTS["json_struct"], dec_max, 105, None),
        ("zh_prose_s106", "low", PROMPTS["zh_prose"], dec_max, 106, None),
        ("tool_call_s107", "low", PROMPTS["tool_call"], 256, 107, BENCH_TOOLS),
    ]
    daily_tgs: list[float] = []
    daily_accs: list[float] = []
    for name, effort, prompt, mt, seed, tools in daily_cases:
        r = call_chat(
            base_url,
            [{"role": "user", "content": prompt}],
            max_tokens=mt,
            temperature=1.0,
            top_p=1.0,
            min_p=0.005,
            seed=seed,
            reasoning_effort=effort,
            tools=tools,
        )
        tm = r["timings"]
        tg = tm.get("predicted_per_second") or 0.0
        if tg > 0:
            daily_tgs.append(float(tg))
        if isinstance(tm.get("accept_rate"), (int, float)):
            daily_accs.append(float(tm["accept_rate"]))
        rec = {
            "effort": effort,
            "seed": seed,
            "predicted_n": tm.get("predicted_n"),
            "predicted_ms": tm.get("predicted_ms"),
            "predicted_per_second": tg,
            "ms_per_tok": tm.get("predicted_per_token_ms"),
            "draft_n": tm.get("draft_n"),
            "draft_n_accepted": tm.get("draft_n_accepted"),
            "accept_rate": tm.get("accept_rate"),
            "vram_hit_rate": tm.get("vram_hit_rate"),
            "reasoning_chars": r["reasoning_chars"],
            "content_chars": r["content_chars"],
            "tool_calls": r["tool_calls"],
            "finish_reason": r["finish_reason"],
            "sha16": r["sha16"],
            "sample": (r["content"] or r["reasoning"])[:180],
        }
        out["daily_sampling"][name] = rec
        print(
            f"  [daily  {name:<14} effort={effort:<4}] n={rec['predicted_n']:>3} "
            f"tg={rec['predicted_per_second']:>6} tok/s acc={rec['accept_rate']} "
            f"tools={len(r['tool_calls'])} think_ch={rec['reasoning_chars']}",
            flush=True,
        )
    out["daily_sampling"]["_summary"] = {
        "mean_tg": round(statistics.mean(daily_tgs), 2) if daily_tgs else 0.0,
        "median_tg": med(daily_tgs),
        "mean_accept_rate": round(statistics.mean(daily_accs), 4) if daily_accs else None,
    }

    # 4. Multi-turn prefix cache RESUME test (~10K Turn-1 -> Turn-2 follow-up)
    doc_prompt = make_filler_prompt(8192 if quick else 12288, f"resume_{tag}")
    t1 = call_chat(
        base_url,
        [{"role": "user", "content": doc_prompt}],
        max_tokens=48,
        temperature=0.0,
        seed=7,
        reasoning_effort="low",
    )
    t2 = call_chat(
        base_url,
        [
            {"role": "user", "content": doc_prompt},
            {"role": "assistant", "content": t1["content"] or "OK"},
            {"role": "user", "content": "Confirm you read the telemetry log and state one key term from it."},
        ],
        max_tokens=64,
        temperature=0.0,
        seed=7,
        reasoning_effort="low",
    )
    out["resume"] = {
        "turn1": {
            "prompt_n": t1["timings"].get("prompt_n"),
            "cache_n": t1["timings"].get("cache_n"),
            "prompt_ms": t1["timings"].get("prompt_ms"),
            "ttft_ms": t1["timings"].get("ttft_ms"),
            "tg": t1["timings"].get("predicted_per_second"),
        },
        "turn2": {
            "prompt_n": t2["timings"].get("prompt_n"),
            "cache_n": t2["timings"].get("cache_n"),
            "prompt_ms": t2["timings"].get("prompt_ms"),
            "ttft_ms": t2["timings"].get("ttft_ms"),
            "tg": t2["timings"].get("predicted_per_second"),
            "sample": t2["content"][:160],
        },
    }
    print(
        f"  [resume] T1 prompt_n={out['resume']['turn1']['prompt_n']} ttft={out['resume']['turn1']['ttft_ms']}ms "
        f"-> T2 prompt_n={out['resume']['turn2']['prompt_n']} cache_n={out['resume']['turn2']['cache_n']} "
        f"ttft={out['resume']['turn2']['ttft_ms']}ms",
        flush=True,
    )

    # 5. 32K NIAH Recall
    niah_target = 16384 if quick else 32768
    niah_r = call_chat(
        base_url,
        [{"role": "user", "content": make_niah_prompt(niah_target, f"niah_{tag}")}],
        max_tokens=128,
        temperature=0.0,
        seed=99,
        reasoning_effort="low",
    )
    combined_niah = (niah_r["reasoning"] + "\n" + niah_r["content"])
    niah_ok = NIAH_NEEDLE in combined_niah
    out["niah_32k"] = {
        "target_tokens": niah_target,
        "needle": NIAH_NEEDLE,
        "pass": niah_ok,
        "prompt_n": niah_r["timings"].get("prompt_n"),
        "prompt_per_second": niah_r["timings"].get("prompt_per_second"),
        "ttft_ms": niah_r["timings"].get("ttft_ms"),
        "predicted_per_second": niah_r["timings"].get("predicted_per_second"),
        "content": niah_r["content"][:240],
    }
    print(
        f"  [NIAH {niah_target}] pass={niah_ok} prompt_n={out['niah_32k']['prompt_n']} "
        f"pp={out['niah_32k']['prompt_per_second']} tok/s tg={out['niah_32k']['predicted_per_second']} tok/s "
        f"ans={out['niah_32k']['content']!r}",
        flush=True,
    )

    return out


def run_managed_preset(
    launcher: Path,
    preset: str,
    port: int,
    extra_env: dict[str, str],
    tag: str,
    quick: bool,
) -> dict[str, Any]:
    env = os.environ.copy()
    env.update(extra_env)
    # Mandatory isolation: NEVER touch production SSD spill cache during :8089 benchmarks!
    env["CONV_SPILL_MIB"] = "0"
    env["CONV_SPILL_PERSIST"] = "0"
    # Clean paired A/B baseline unless caller explicitly supplies EXPERT_PROFILE
    env.setdefault("EXPERT_PROFILE", "")

    start_cmd = [str(launcher), "--preset", preset, "-H", "127.0.0.1", "-p", str(port), "-d"]
    stop_cmd = [str(launcher), "stop", "-p", str(port)]
    print(f"\n>>> Launching isolated benchmark server: {' '.join(start_cmd)}", flush=True)
    subprocess.run(start_cmd, env=env, check=True)
    try:
        return run_suite(f"http://127.0.0.1:{port}", tag=tag, quick=quick)
    finally:
        print(f">>> Stopping isolated benchmark server on :{port}", flush=True)
        subprocess.run(stop_cmd, env=env, check=False)
        time.sleep(2.0)


def print_paired_summary(solo: dict[str, Any], mtp: dict[str, Any]) -> None:
    print("\n" + "=" * 86)
    print("  PAIRED A/B SUMMARY: SOLO (T=1, spec=0) vs MTP (spec=3)")
    print("=" * 86)
    print(f"{'Metric':<30} | {'Solo (T=1)':>14} | {'MTP (spec=3)':>14} | {'Speedup':>10} | {'Notes'}")
    print("-" * 86)

    for k in ("4k", "16k", "32k"):
        a = (solo.get("prefill") or {}).get(k, {}).get("median_pp")
        b = (mtp.get("prefill") or {}).get(k, {}).get("median_pp")
        if a or b:
            sp = f"{b / a:.2f}x" if (a and b) else "-"
            print(f"{'Prefill ' + k + ' (tok/s)':<30} | {str(a):>14} | {str(b):>14} | {sp:>10} |")

    for sec, label in (("greedy", "Greedy"), ("daily_sampling", "Daily (t=1.0,min_p=0.005)")):
        for name, b_rec in (mtp.get(sec) or {}).items():
            if name.startswith("_"):
                continue
            a_rec = (solo.get(sec) or {}).get(name, {})
            a = a_rec.get("predicted_per_second")
            b = b_rec.get("predicted_per_second")
            sp = f"{b / a:.2f}x" if (a and b) else "-"
            note = f"acc={b_rec.get('accept_rate')}"
            if sec == "greedy" and a_rec.get("sha16") and b_rec.get("sha16"):
                note += " sha=" + ("MATCH" if a_rec["sha16"] == b_rec["sha16"] else "diff")
            print(f"{label[:6] + ' ' + name:<30} | {str(a):>14} | {str(b):>14} | {sp:>10} | {note}")

        a_m = (solo.get(sec) or {}).get("_summary", {}).get("mean_tg")
        b_m = (mtp.get(sec) or {}).get("_summary", {}).get("mean_tg")
        sp = f"{b_m / a_m:.2f}x" if (a_m and b_m) else "-"
        print(f"{label + ' MEAN (tok/s)':<30} | {str(a_m):>14} | {str(b_m):>14} | {sp:>10} |")

    r_b = (mtp.get("resume") or {}).get("turn2") or {}
    n_b = mtp.get("niah_32k") or {}
    print("-" * 86)
    print(
        f"Turn-2 RESUME (MTP): cache_n={r_b.get('cache_n')}/{r_b.get('prompt_n')} "
        f"ttft={r_b.get('ttft_ms')}ms | 32K NIAH: pass={n_b.get('pass')}"
    )
    print("=" * 86)


def main() -> int:
    ap = argparse.ArgumentParser(description="Isolated :8089 NemoChonk-95B paired A/B benchmark suite.")
    ap.add_argument("--url", help="Attach to an already-running server URL instead of launching")
    ap.add_argument("--tag", default="run", help="Tag for output JSON when using --url or --preset")
    ap.add_argument("--preset", default=None, help="Single preset to launch and benchmark (solo|mtp|prod)")
    ap.add_argument("--paired", action="store_true", help="Run paired A/B: solo (spec=0) vs mtp (spec=3)")
    ap.add_argument("--mtp-preset", default="mtp", help="Second arm preset for --paired (default: mtp)")
    ap.add_argument("--port", type=int, default=8089, help="Isolated HTTP port (default: 8089)")
    ap.add_argument("--launcher", default=None, help="Path to strata-nemochonk.sh")
    ap.add_argument("--out-dir", default=".", help="Directory to save JSON benchmark results")
    ap.add_argument("--quick", action="store_true", help="Shorter token counts for fast smoke validation")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    launcher = Path(args.launcher) if args.launcher else (Path(__file__).resolve().parent / "strata-nemochonk.sh")

    if args.url:
        res = run_suite(args.url.rstrip("/"), tag=args.tag, quick=args.quick)
        out_file = out_dir / f"bench_{args.tag}.json"
        out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved results to {out_file}")
        return 0

    if not launcher.is_file():
        print(f"ERROR: launcher not found: {launcher}", file=sys.stderr)
        return 2

    if args.paired:
        solo_res = run_managed_preset(launcher, "solo", args.port, {"SPEC": "0"}, "solo_t1", args.quick)
        (out_dir / "bench_solo_t1.json").write_text(json.dumps(solo_res, indent=2, ensure_ascii=False), encoding="utf-8")

        mtp_res = run_managed_preset(launcher, args.mtp_preset, args.port, {"SPEC": "3"}, f"{args.mtp_preset}_spec3", args.quick)
        (out_dir / f"bench_{args.mtp_preset}_spec3.json").write_text(
            json.dumps(mtp_res, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        combined = {"solo": solo_res, "mtp": mtp_res}
        (out_dir / "bench_paired_summary.json").write_text(
            json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print_paired_summary(solo_res, mtp_res)
        print(f"\nSaved paired benchmark JSONs to {out_dir}")
        return 0

    preset = args.preset or "mtp"
    res = run_managed_preset(launcher, preset, args.port, {}, args.tag if args.tag != "run" else preset, args.quick)
    out_file = out_dir / f"bench_{res['tag']}.json"
    out_file.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved results to {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
