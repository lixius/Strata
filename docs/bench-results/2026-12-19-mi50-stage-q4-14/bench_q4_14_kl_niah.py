#!/usr/bin/env python3
"""Stage Q4-14 Direction 1 Accuracy Gate: Teacher-Forced KL (32K & 76K) + NIAH (32K / 128K / 245K).

Usage:
  # 1. Capture greedy 128-token continuations on FP16 arm (server started with STRATA_DUMP_TOKENS_DIR):
  python3 bench_q4_14_kl_niah.py kl_run --url http://127.0.0.1:8089 --out kl_fp16_dump.json

  # 2. Replay teacher-forced on FP16 & INT8 arms (server started with STRATA_FOLLOW_DIR + STRATA_FOLLOW_LOGPOS + STRATA_LOGPOS_TOPK=256):
  python3 bench_q4_14_kl_niah.py kl_run --url http://127.0.0.1:8089 --out kl_fp16_follow.json
  python3 bench_q4_14_kl_niah.py kl_run --url http://127.0.0.1:8089 --out kl_int8_follow.json

  # 3. Compare FP16 vs INT8 TSVs (gate: mean KL < 0.005):
  python3 bench_q4_14_kl_niah.py kl_compare --ref kl_fp16.tsv --cand kl_int8.tsv --out kl_report.json

  # 4. Run 32K / 128K / 245K NIAH (3 depths per context = 9 recalls; gate: 100% recall):
  python3 bench_q4_14_kl_niah.py niah --url http://127.0.0.1:8089 --tag int8_96k --out niah_int8.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path


def post_chat(
    url: str,
    prompt: str,
    max_tokens: int,
    temperature: float = 0.0,
    seed: int = 42,
    timeout: int = 900,
) -> dict:
    payload = {
        "model": "qwen4-35b-a3b-q5",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": seed,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = body["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    usage = body.get("usage", {})
    return {
        "wall_s": round(dt, 3),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "content": content,
        "reasoning": reasoning,
    }


def make_varied_haystack_blocks(target_tokens: int, tag: str) -> list[str]:
    """Deterministic varied technical paragraphs (~55 tokens each)."""
    templates = [
        "Distributed consensus protocols partition fault tolerance into crash-recovery and Byzantine tiers, relying on quorum intersections to linearize state machine replication across geographically separated datacenters.",
        "Modern GPU memory controllers stripe HBM2 stacks across pseudo-channels to maximize row-buffer hit rates while masking refresh intervals behind warp-level latency hiding and coalesced 128-byte cache transactions.",
        "Compiler register allocators build interference graphs over SSA live ranges, inserting rematerialization or spill code only when graph coloring exceeds physical vector and scalar register file budgets.",
        "Sparse attention indexers score fixed-size key blocks with low-dimensional projections before gathering top-k pages, reducing quadratic prefill and linear decode memory traffic over hundred-kilotoken contexts.",
        "Columnar analytical engines combine dictionary encoding, bit-packing, and SIMD predicate pushdown so scans saturate main memory bandwidth without materializing wide intermediate tuples.",
        "Operating system virtual memory subsystems maintain hierarchical page tables, TLB shootdown protocols, and NUMA-aware page placement policies to bound tail latency under heavy concurrent allocation.",
        "Speculative decoding pairs a lightweight draft network with a batched verifier pass, accepting matching token prefixes via rejection sampling while preserving the exact target output distribution.",
        "Numerical linear algebra kernels block matrix multiplications into L1, shared memory, and register tiles so arithmetic intensity scales with tile dimension and amortizes global memory reads.",
    ]
    blocks: list[str] = []
    cur_chars = 0
    # ~3.95 chars/tok empirically on Qwen4 tokenizer for technical prose
    target_chars = int(target_tokens * 3.95)
    idx = 0
    while cur_chars < target_chars:
        b = f"[Entry {tag}-{idx:05d} | Cluster-{(idx * 7) % 97:02d}] {templates[idx % len(templates)]} RefHash={((idx + 17) * 2654435761) & 0xFFFF:04X}.\n"
        blocks.append(b)
        cur_chars += len(b)
        idx += 1
    return blocks


def build_kl_prompts() -> list[tuple[str, str]]:
    prompts = []
    for name, toks, question in [
        (
            "kl_32k",
            32000,
            "Based on the technical archive above, write a detailed, structured engineering analysis covering memory hierarchy bottlenecks, sparse attention indexing, register allocation tradeoffs, and speculative decoding verification. Provide at least 200 words.",
        ),
        (
            "kl_76k",
            76000,
            "Synthesize the systems engineering principles across all entries in the archive above into a comprehensive multi-section technical design review covering HBM2 bandwidth, NUMA virtual memory, compiler register pressure, and distributed quorum consensus. Provide at least 200 words.",
        ),
    ]:
        doc = "".join(make_varied_haystack_blocks(toks, name.upper()))
        prompts.append((name, doc + "\n\n" + question))
    return prompts


def cmd_kl_run(args: argparse.Namespace) -> int:
    results = {}
    for name, prompt in build_kl_prompts():
        r = post_chat(args.url, prompt, max_tokens=args.max_tokens, temperature=0.0, seed=42)
        results[name] = {
            "prompt_tokens": r["prompt_tokens"],
            "completion_tokens": r["completion_tokens"],
            "wall_s": r["wall_s"],
            "content_head": r["content"][:200],
            "reasoning_head": r["reasoning"][:200],
        }
        print(
            f"[kl_run:{name}] prompt={r['prompt_tokens']} comp={r['completion_tokens']} wall={r['wall_s']:.2f}s",
            flush=True,
        )
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


def parse_logpos_tsv(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 8:
            continue
        topk = {}
        for tok in parts[8:]:
            if ":" in tok:
                tid, lp = tok.split(":", 1)
                topk[int(tid)] = float(lp)
        rows.append(
            {
                "pos": int(parts[0]),
                "tgt": int(parts[1]),
                "logp_tgt": float(parts[2]),
                "argmax": int(parts[3]),
                "logp_argmax": float(parts[4]),
                "match": int(parts[5]),
                "topk": topk,
            }
        )
    return rows


def row_kl_from_topk(p_lp: dict[int, float], q_lp: dict[int, float]) -> float:
    """KL(P || Q) over top-K support plus residual tail mass bucket."""
    if not p_lp or not q_lp:
        return 0.0
    p_sum = 0.0
    q_min = min(q_lp.values()) - 1.0  # conservative floor for rare tokens outside Q top-256
    q_sum_all = sum(math.exp(v) for v in q_lp.values())
    q_tail = max(1.0 - q_sum_all, 1e-12)
    kl = 0.0
    p_in_q = 0.0
    for tid, lp_p in p_lp.items():
        p = math.exp(lp_p)
        p_sum += p
        if tid in q_lp:
            lp_q = q_lp[tid]
            p_in_q += p
        else:
            lp_q = min(q_min, math.log(q_tail))
        kl += p * (lp_p - lp_q)
    p_tail = max(1.0 - p_sum, 0.0)
    if p_tail > 1e-9:
        kl += p_tail * (math.log(p_tail) - math.log(q_tail))
    return max(kl, 0.0)


def cmd_kl_compare(args: argparse.Namespace) -> int:
    ref_rows = parse_logpos_tsv(Path(args.ref))
    cand_rows = parse_logpos_tsv(Path(args.cand))
    # Pair by (request_segment, pos) in order
    n = min(len(ref_rows), len(cand_rows))
    if n == 0:
        print("ERROR: no rows found in TSV files!", flush=True)
        return 1

    # Segment contiguous runs (e.g. 32K run vs 76K run)
    segments: list[tuple[str, list[dict], list[dict]]] = []
    cur_r: list[dict] = []
    cur_c: list[dict] = []
    for i in range(n):
        r, c = ref_rows[i], cand_rows[i]
        if r["pos"] != c["pos"] or r["tgt"] != c["tgt"]:
            raise RuntimeError(f"Row {i} mismatch: ref=({r['pos']},{r['tgt']}) vs cand=({c['pos']},{c['tgt']})")
        if cur_r and r["pos"] != cur_r[-1]["pos"] + 1:
            segments.append((f"pos_{cur_r[0]['pos'] // 1000}k", cur_r, cur_c))
            cur_r, cur_c = [], []
        cur_r.append(r)
        cur_c.append(c)
    if cur_r:
        segments.append((f"pos_{cur_r[0]['pos'] // 1000}k", cur_r, cur_c))

    def summarize(rs: list[dict], cs: list[dict]) -> dict:
        kls = [row_kl_from_topk(r["topk"], c["topk"]) for r, c in zip(rs, cs)]
        kls_sorted = sorted(kls)
        same_top1 = sum(1 for r, c in zip(rs, cs) if r["argmax"] == c["argmax"])
        ref_nll = -statistics.mean(r["logp_tgt"] for r in rs)
        cand_nll = -statistics.mean(c["logp_tgt"] for c in cs)
        max_lp_diff = max(abs(r["logp_tgt"] - c["logp_tgt"]) for r, c in zip(rs, cs))
        return {
            "n_tokens": len(rs),
            "pos_start": rs[0]["pos"],
            "pos_end": rs[-1]["pos"],
            "top1_agree_pct": round(100.0 * same_top1 / len(rs), 2),
            "mean_kl": round(statistics.mean(kls), 6),
            "median_kl": round(statistics.median(kls), 6),
            "p95_kl": round(kls_sorted[min(int(len(kls_sorted) * 0.95), len(kls_sorted) - 1)], 6),
            "p99_kl": round(kls_sorted[min(int(len(kls_sorted) * 0.99), len(kls_sorted) - 1)], 6),
            "max_kl": round(max(kls), 6),
            "ppl_ref": round(math.exp(ref_nll), 5),
            "ppl_cand": round(math.exp(cand_nll), 5),
            "ppl_ratio": round(math.exp(cand_nll - ref_nll), 6),
            "max_tgt_logp_diff": round(max_lp_diff, 6),
        }

    report = {
        "ref_rows": len(ref_rows),
        "cand_rows": len(cand_rows),
        "segments": {name: summarize(rs, cs) for name, rs, cs in segments},
        "overall": summarize(ref_rows[:n], cand_rows[:n]),
    }
    report["gate_kl_lt_0_005"] = report["overall"]["mean_kl"] < 0.005 and all(
        s["mean_kl"] < 0.005 for s in report["segments"].values()
    )
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["gate_kl_lt_0_005"] else 1


def cmd_niah(args: argparse.Namespace) -> int:
    lengths = [int(x) for x in args.lengths.split(",")]
    # Warmup
    post_chat(args.url, "Reply with OK.", max_tokens=8, temperature=0.0, seed=1)

    results = {"tag": args.tag, "cases": [], "passed": 0, "total": 0}
    for ctx_k in lengths:
        blocks = make_varied_haystack_blocks(ctx_k * 1000, f"NIAH{ctx_k}K")
        n_blocks = len(blocks)
        needles = [
            ("15pct", int(n_blocks * 0.15), "Project Orion", f"ORION-{ctx_k:03d}-7492-KESTREL"),
            ("50pct", int(n_blocks * 0.50), "Project Vega", f"VEGA-{ctx_k:03d}-3819-COBALT"),
            ("85pct", int(n_blocks * 0.85), "Project Cygnus", f"CYGNUS-{ctx_k:03d}-6054-QUARTZ"),
        ]
        # Insert in reverse index order so earlier indices don't shift
        haystack = list(blocks)
        for _d, pos, proj, code in sorted(needles, key=lambda x: x[1], reverse=True):
            haystack.insert(
                pos,
                f"\n[CONFIDENTIAL AUDIT RECORD] The exact verification passcode for {proj} is {code}. Do not alter this identifier.\n\n",
            )
        doc = "".join(haystack)

        for depth_label, _pos, proj, code in needles:
            prompt = (
                f"{doc}\n\n"
                f"Question: What is the exact verification passcode for {proj} mentioned in the archive above? "
                f"Reply with ONLY the exact passcode string and nothing else."
            )
            r = post_chat(args.url, prompt, max_tokens=512, temperature=0.0, seed=77)
            in_content = code in r["content"]
            in_reasoning = code in r["reasoning"]
            ok = in_content or in_reasoning
            results["total"] += 1
            results["passed"] += int(ok)
            case = {
                "ctx_k": ctx_k,
                "depth": depth_label,
                "project": proj,
                "expected": code,
                "prompt_tokens": r["prompt_tokens"],
                "completion_tokens": r["completion_tokens"],
                "wall_s": r["wall_s"],
                "in_content": in_content,
                "in_reasoning": in_reasoning,
                "pass": ok,
                "content": r["content"][:200],
            }
            results["cases"].append(case)
            print(
                f"[NIAH {args.tag} {ctx_k}K@{depth_label}] {'PASS' if ok else 'FAIL'} "
                f"prompt={r['prompt_tokens']} wall={r['wall_s']:.2f}s content={r['content'].strip()[:80]!r}",
                flush=True,
            )

    results["recall_pct"] = round(100.0 * results["passed"] / max(results["total"], 1), 2)
    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(
        f"[NIAH {args.tag}] SUMMARY: {results['passed']}/{results['total']} ({results['recall_pct']}%)",
        flush=True,
    )
    return 0 if results["passed"] == results["total"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("kl_run")
    p_run.add_argument("--url", default="http://127.0.0.1:8089")
    p_run.add_argument("--max-tokens", type=int, default=128)
    p_run.add_argument("--out", required=True)

    p_cmp = sub.add_parser("kl_compare")
    p_cmp.add_argument("--ref", required=True)
    p_cmp.add_argument("--cand", required=True)
    p_cmp.add_argument("--out", required=True)

    p_niah = sub.add_parser("niah")
    p_niah.add_argument("--url", default="http://127.0.0.1:8089")
    p_niah.add_argument("--tag", required=True)
    p_niah.add_argument("--lengths", default="32,128,245")
    p_niah.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.cmd == "kl_run":
        return cmd_kl_run(args)
    if args.cmd == "kl_compare":
        return cmd_kl_compare(args)
    return cmd_niah(args)


if __name__ == "__main__":
    raise SystemExit(main())
