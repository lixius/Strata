#!/usr/bin/env python3
"""P=2 concurrent reader/writer ITL + TTFT benchmark for STRATA_PREFILL_YIELD_TOKENS.
Slot 0 streams 256 tokens (measuring per-token ITL spikes); 0.35s later Slot 1 submits
a fresh long prompt (measuring prefill TTFT).
"""
from __future__ import annotations
import argparse, concurrent.futures, json, statistics, time, urllib.request
from pathlib import Path

def stream_chat(url: str, prompt: str, max_tokens: int, temp: float, seed: int) -> dict:
    payload = {
        "model": "qwen4-35b-a3b-q5",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 1.0 if temp == 0.0 else 0.95,
        "seed": seed,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    chunk_ts = []
    chunks = 0
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            delta = obj.get("choices", [{}])[0].get("delta", {})
            if delta.get("content") or delta.get("reasoning_content"):
                chunk_ts.append(time.perf_counter())
                chunks += 1
    t_end = time.perf_counter()
    ttft_ms = (chunk_ts[0] - t_start) * 1000.0 if chunk_ts else (t_end - t_start) * 1000.0
    itls_ms = [(chunk_ts[i] - chunk_ts[i - 1]) * 1000.0 for i in range(1, len(chunk_ts))]
    itls_sorted = sorted(itls_ms)
    def pct(p: float) -> float:
        if not itls_sorted:
            return 0.0
        idx = min(int(len(itls_sorted) * p), len(itls_sorted) - 1)
        return round(itls_sorted[idx], 2)
    return {
        "wall_s": round(t_end - t_start, 3),
        "ttft_ms": round(ttft_ms, 2),
        "n_chunks": chunks,
        "itl_p50_ms": pct(0.50),
        "itl_p95_ms": pct(0.95),
        "itl_p99_ms": pct(0.99),
        "itl_max_ms": round(max(itls_ms), 2) if itls_ms else 0.0,
        "stalls_gt_200ms": sum(1 for x in itls_ms if x > 200.0),
        "stalls_gt_500ms": sum(1 for x in itls_ms if x > 500.0),
        "stalls_gt_1000ms": sum(1 for x in itls_ms if x > 1000.0),
    }

def make_unique_doc(target_tokens: int, tag: str) -> str:
    paras = [
        f"[{tag}-0] Vega20 gfx906 compute units execute 64-lane wavefronts across four SIMDs with 64 KiB LDS.",
        f"[{tag}-1] Sparse attention selects top-k key-value pages using low-dimensional indexer heads.",
        f"[{tag}-2] Speculative decoding verifies batched drafts while preserving exact target distributions.",
        f"[{tag}-3] Sub-chunk prefill yielding interrupts long prompt ingestion so active decoders stay responsive.",
    ]
    out, cur, i = [], 0, 0
    want = int(target_tokens * 4.35)
    while cur < want:
        p = f"Paragraph {i} ({tag}): " + paras[i % 4] + f" seq={tag}-{i:05d}\n"
        out.append(p)
        cur += len(p)
        i += 1
    return "".join(out)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Warmup
    stream_chat(args.url, "Say OK.", 4, 0.0, 1)

    results = {}
    for case_name, writer_toks, reader_temp, seed_base in [
        ("r_greedy_w_18k", 18000, 0.0, 100),
        ("r_t10_w_32k", 32000, 1.0, 200),
    ]:
        doc = make_unique_doc(writer_toks, f"{args.tag}_{case_name}")
        reader_prompt = "Write a detailed, comprehensive explanation of TCP congestion control (Reno, CUBIC, BBR) with equations and examples."
        writer_prompt = doc + "\nSummarize the key hardware concepts above in 2 sentences."

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            fut_r = ex.submit(stream_chat, args.url, reader_prompt, 320, reader_temp, seed_base)
            time.sleep(0.40)
            fut_w = ex.submit(stream_chat, args.url, writer_prompt, 32, 0.0, seed_base + 1)
            res_r = fut_r.result()
            res_w = fut_w.result()
        results[case_name] = {"reader": res_r, "writer": res_w}
        print(
            f"[{args.tag}:{case_name}] reader: chunks={res_r['n_chunks']} p50={res_r['itl_p50_ms']}ms "
            f"p99={res_r['itl_p99_ms']}ms max={res_r['itl_max_ms']}ms (>500ms:{res_r['stalls_gt_500ms']}, >1s:{res_r['stalls_gt_1000ms']}) | "
            f"writer: ttft={res_w['ttft_ms']}ms wall={res_w['wall_s']}s",
            flush=True,
        )
    Path(args.out).write_text(json.dumps(results, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
