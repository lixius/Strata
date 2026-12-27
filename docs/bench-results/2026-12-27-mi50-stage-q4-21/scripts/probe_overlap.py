#!/usr/bin/env python3
"""Send real non-repetitive C++/docs prompts (41K & 150K) to trigger STRATA_SEL_OVERLAP & STRATA_QSA_DUMP,
then analyze W=2/4/8/16 union-to-sum overlap across ALL 10 QSA layers."""
from __future__ import annotations

import argparse
import array
import json
import struct
import time
import urllib.request
from pathlib import Path


def collect_real_corpus(repo_root: Path, target_chars: int, skip_chars: int = 0) -> str:
    """Gather diverse, non-repetitive real source code & markdown from Strata repo."""
    exts = {".cpp", ".cu", ".cuh", ".hpp", ".h", ".py", ".md"}
    files = sorted(
        p for p in repo_root.rglob("*")
        if p.is_file()
        and p.suffix in exts
        and "build-" not in str(p)
        and ".git" not in p.parts
        and "bench-results" not in p.parts
        and p.stat().st_size < 600_000
    )
    chunks: list[str] = []
    seen = 0
    kept = 0
    for p in files:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if not txt.strip():
            continue
        block = f"\n// ===== FILE: {p.relative_to(repo_root)} =====\n{txt}\n"
        if seen + len(block) <= skip_chars:
            seen += len(block)
            continue
        if seen < skip_chars:
            block = block[skip_chars - seen:]
            seen = skip_chars
        chunks.append(block)
        kept += len(block)
        if kept >= target_chars:
            break
    out = "".join(chunks)[:target_chars]
    return out


def post_chat(url: str, content: str, max_tokens: int = 16) -> dict:
    payload = json.dumps({
        "model": "qwen4-35b-a3b-q6",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        body = json.loads(r.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    u = body.get("usage", {})
    return {
        "wall_s": round(dt, 3),
        "prompt_tokens": u.get("prompt_tokens", 0),
        "completion_tokens": u.get("completion_tokens", 0),
    }


def cmd_send(args: argparse.Namespace) -> int:
    repo = Path(args.repo)
    post_chat(args.url, "Say OK.", 4)
    res = {}
    # Qwen4 code/C++ averages ~3.1-3.4 chars/token
    for name, target_chars, skip_chars in [
        ("code_41k", 135_000, 0),
        ("code_150k", 500_000, 140_000),
    ]:
        doc = collect_real_corpus(repo, target_chars, skip_chars)
        r = post_chat(
            args.url,
            doc + "\n\nSummarize the top 3 architectural components shown in the codebase excerpt above in 1 sentence.",
            max_tokens=16,
        )
        res[name] = {"chars": len(doc), **r}
        print(f"[overlap_send:{name}] chars={len(doc)} pt={r['prompt_tokens']} wall={r['wall_s']}s", flush=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    dump_path = Path(args.dump)
    if not dump_path.exists():
        print(f"ERROR: {dump_path} not found", flush=True)
        return 1

    # Record format from prefill.cpp:
    #   int32 hdr[4] = {qsa_index, p0, T, cap}
    #   int32 ids[T * cap]
    #   int32 steps[T * 4]  (since STRATA_QSA_DUMP_STEPS=1, kStepCount=4, kStepWidth=3)
    records = []
    with dump_path.open("rb") as f:
        while True:
            hdr_b = f.read(16)
            if len(hdr_b) < 16:
                break
            qsa_idx, p0, T, cap = struct.unpack("<4i", hdr_b)
            ids_n = T * cap
            steps_n = T * 4
            # Skip short warmup records (p0 + T <= cap -> dense causal, not sparse)
            if p0 + T <= cap + 32:
                f.seek((ids_n + steps_n) * 4, 1)
                continue
            # Sample up to max_q queries from the tail of this chunk (aligned to 16)
            max_q = args.max_q
            q_start = max(0, T - max_q)
            q_start = (q_start // 16) * 16
            n_q = ((T - q_start) // 16) * 16
            if n_q < 16:
                f.seek((ids_n + steps_n) * 4, 1)
                continue

            # Seek to q_start inside ids, read n_q * cap ints
            f.seek(q_start * cap * 4, 1)
            ids_arr = array.array("i")
            ids_arr.frombytes(f.read(n_q * cap * 4))
            rem_ids = (T - (q_start + n_q)) * cap
            if rem_ids > 0:
                f.seek(rem_ids * 4, 1)

            # Seek to q_start inside steps, read n_q * 4 ints
            f.seek(q_start * 4 * 4, 1)
            st_arr = array.array("i")
            st_arr.frombytes(f.read(n_q * 4 * 4))
            rem_st = (T - (q_start + n_q)) * 4
            if rem_st > 0:
                f.seek(rem_st * 4, 1)

            # Bucket by prompt depth (41k vs 150k)
            bucket = f"p0_{((p0 + T) // 1000)}k"
            stats_w = {}
            # Pre-extract per-query cell sets & 4-tok block sets
            q_cells = []
            q_widths = []
            for qi in range(n_q):
                w = st_arr[qi * 4 + 3]
                base = qi * cap
                row = ids_arr[base:base + w]
                q_cells.append(set(row))
                q_widths.append(w)

            for W in (2, 4, 8, 16):
                sum_w = 0
                sum_u = 0
                sum_u_blk = 0
                n_tiles = n_q // W
                for ti in range(n_tiles):
                    u = set()
                    t0 = ti * W
                    for k in range(W):
                        sum_w += q_widths[t0 + k]
                        u.update(q_cells[t0 + k])
                    sum_u += len(u)
                    sum_u_blk += len({c >> 2 for c in u})
                mean_w = sum_w / (n_tiles * W)
                mean_u = sum_u / n_tiles
                traffic_pct = 100.0 * sum_u / max(sum_w, 1)
                compute_infl = mean_u / max(mean_w, 1e-9)
                kv_saving_x = max(sum_w, 1) / max(sum_u, 1)
                stats_w[f"W{W}"] = {
                    "mean_w": round(mean_w, 1),
                    "mean_union_cells": round(mean_u, 1),
                    "mean_union_blk4": round(sum_u_blk / n_tiles, 1),
                    "traffic_pct_vs_W1": round(traffic_pct, 2),
                    "kv_reduction_x": round(kv_saving_x, 2),
                    "compute_inflation_x": round(compute_infl, 3),
                }
            records.append({
                "bucket": bucket,
                "qsa_layer": qsa_idx,
                "p0": p0,
                "T": T,
                "q_analyzed": n_q,
                "W": stats_w,
            })

    # Aggregate across all 10 QSA layers per bucket
    by_bucket: dict[str, list[dict]] = {}
    for rec in records:
        by_bucket.setdefault(rec["bucket"], []).append(rec)

    summary = {}
    for bucket, recs in by_bucket.items():
        agg = {}
        for W in (2, 4, 8, 16):
            wk = f"W{W}"
            agg[wk] = {
                "layers": len(recs),
                "mean_union_cells": round(sum(r["W"][wk]["mean_union_cells"] for r in recs) / len(recs), 1),
                "traffic_pct_vs_W1": round(sum(r["W"][wk]["traffic_pct_vs_W1"] for r in recs) / len(recs), 2),
                "kv_reduction_x": round(sum(r["W"][wk]["kv_reduction_x"] for r in recs) / len(recs), 2),
                "compute_inflation_x": round(sum(r["W"][wk]["compute_inflation_x"] for r in recs) / len(recs), 3),
            }
        summary[bucket] = {
            "aggregate_10_layers": agg,
            "per_layer": {f"L{r['qsa_layer']}": r["W"] for r in sorted(recs, key=lambda x: x["qsa_layer"])},
        }

    out_obj = {"dump_bytes": dump_path.stat().st_size, "records": len(records), "summary": summary}
    Path(args.out).write_text(json.dumps(out_obj, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("send")
    s1.add_argument("--url", default="http://127.0.0.1:8089")
    s1.add_argument("--repo", default="/home/ubuntu/mi50-rocm/Strata-mi50-q4")
    s1.add_argument("--out", required=True)
    s2 = sub.add_parser("analyze")
    s2.add_argument("--dump", required=True)
    s2.add_argument("--max-q", type=int, default=512)
    s2.add_argument("--out", required=True)
    args = ap.parse_args()
    return cmd_send(args) if args.cmd == "send" else cmd_analyze(args)


if __name__ == "__main__":
    raise SystemExit(main())
