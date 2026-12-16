#!/usr/bin/env python3
"""Paired A/B benchmark for Stage Q4-11: Short + 72K + 150K Long-Context (with VERIFY_PROFILE) & P=2 Concurrent.
Runs against an already-started isolated :8089 server; called once per arm (base vs cand).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
import urllib.request
from pathlib import Path


def post_chat(url: str, messages: list[dict], max_tokens: int, temperature: float,
              top_p: float, seed: int, timeout: int = 600) -> dict:
    payload = {
        "model": "qwen4-35b-a3b-q5",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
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
    choice = body["choices"][0]["message"]
    content = (choice.get("reasoning_content") or "") + (choice.get("content") or "")
    usage = body.get("usage", {})
    return {
        "wall_s": dt,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "text_head": content[:240],
        "text_full": content,
    }


def make_long_doc(target_tokens: int, seed_tag: str) -> str:
    # Deterministic varied technical prose (~140 tokens/paragraph)
    base_paras = [
        f"[{seed_tag}-A] In GPU microarchitecture, wavefront scheduling balances vector register file occupancy against memory-level parallelism across HBM2 channels. On Vega20 (gfx906), each compute unit hosts four SIMD units sharing 64 KiB of local data share and an L1 vector cache backed by an 8 MiB unified L2.",
        f"[{seed_tag}-B] Sparse attention mechanisms partition long key-value histories into fixed-size blocks and compute approximate relevance scores with low-dimensional indexer heads before gathering a fixed top-k budget of high-scoring pages into fast SRAM or L2 buffers.",
        f"[{seed_tag}-C] Speculative decoding verifies a tree or chain of draft tokens in a single batched forward pass, amortizing weight bandwidth over multiple tokens per step while preserving the exact target sampling distribution through rejection sampling.",
        f"[{seed_tag}-D] Mixture-of-Experts layers route each token to a small subset of feed-forward experts via a learned gating network, trading increased parameter capacity for constant per-token floating-point operations and memory traffic.",
        f"[{seed_tag}-E] Persistent conversation caches layer GPU VRAM, pinned host DRAM, and NVMe SSD backing pools using content-addressed prefix fingerprints so multi-turn chats resume without recomputing earlier attention states.",
    ]
    # ~48 tokens per paragraph; build until char count ~ target_tokens * 4.4
    out = []
    idx = 0
    target_chars = int(target_tokens * 4.35)
    cur_chars = 0
    while cur_chars < target_chars:
        p = f"Section {idx}: " + base_paras[idx % len(base_paras)] + f" Checkpoint ID={seed_tag}-{idx:05d}.\n"
        out.append(p)
        cur_chars += len(p)
        idx += 1
    return "".join(out)


def run_p1_long(url: str, out_path: Path) -> None:
    results = {}
    # Warmup
    post_chat(url, [{"role": "user", "content": "Reply with one word: ready."}], 8, 0.0, 1.0, 1)

    # 1. Short greedy + short temp=1.0
    r_sg = post_chat(url, [{"role": "user", "content": "Explain how quicksort works in 4 concise bullet points."}],
                     192, 0.0, 1.0, 42)
    r_st = post_chat(url, [{"role": "user", "content": "Write a detailed comparison of TCP and QUIC congestion control."}],
                     384, 1.0, 0.95, 101)
    results["short_greedy"] = {k: v for k, v in r_sg.items() if k != "text_full"}
    results["short_greedy_text"] = r_sg["text_full"]
    results["short_t10"] = {k: v for k, v in r_st.items() if k != "text_full"}
    print(f"[short_greedy] prompt={r_sg['prompt_tokens']} comp={r_sg['completion_tokens']} wall={r_sg['wall_s']:.2f}s", flush=True)
    print(f"[short_t10]    prompt={r_st['prompt_tokens']} comp={r_st['completion_tokens']} wall={r_st['wall_s']:.2f}s", flush=True)

    # 1b. ~18K deterministic greedy (4 turns sharing prefix -> zero RNG variance acceptance & speed check!)
    doc18 = make_long_doc(18000, "DOC18K")
    g_qs = [
        "Summarize the five architectural themes covered in the document above in bullet points.",
        "Explain how Vega20 wavefront scheduling interacts with sparse attention top-k gathering.",
        "Explain how speculative decoding and MoE routing affect HBM2 bandwidth utilization.",
        "Summarize the persistent conversation cache tiering strategy in 4 concise sentences.",
    ]
    for gi, gq in enumerate(g_qs):
        rg = post_chat(url, [{"role": "user", "content": doc18 + "\n" + gq}], 256, 0.0, 1.0, 50 + gi)
        results[f"ctx18k_g{gi}"] = {k: v for k, v in rg.items() if k != "text_full"}
        print(f"[ctx18k_g{gi}]    prompt={rg['prompt_tokens']} comp={rg['completion_tokens']} wall={rg['wall_s']:.2f}s", flush=True)

    # 2. ~72K context (2 consecutive turns sharing prefix cache -> 2nd turn pure decode!)
    doc72 = make_long_doc(72000, "DOC72K")
    m72_1 = [{"role": "user", "content": doc72 + "\nSummarize the five technical themes covered in the document above in detail."}]
    r72_1 = post_chat(url, m72_1, 320, 1.0, 0.95, 202)
    print(f"[ctx72k_t1]    prompt={r72_1['prompt_tokens']} comp={r72_1['completion_tokens']} wall={r72_1['wall_s']:.2f}s", flush=True)
    m72_2 = m72_1 + [
        {"role": "assistant", "content": r72_1["text_full"]},
        {"role": "user", "content": "Now explain how those five mechanisms interact under memory bandwidth constraints."},
    ]
    r72_2 = post_chat(url, m72_2, 320, 1.0, 0.95, 203)
    print(f"[ctx72k_t2]    prompt={r72_2['prompt_tokens']} comp={r72_2['completion_tokens']} wall={r72_2['wall_s']:.2f}s", flush=True)
    results["ctx72k_t1"] = {k: v for k, v in r72_1.items() if k != "text_full"}
    results["ctx72k_t2"] = {k: v for k, v in r72_2.items() if k != "text_full"}

    # 3. ~150K context (2 consecutive turns)
    doc150 = make_long_doc(150000, "DOC150K")
    m150_1 = [{"role": "user", "content": doc150 + "\nList the key architectural tradeoffs described across all sections above."}]
    r150_1 = post_chat(url, m150_1, 320, 1.0, 0.95, 303)
    print(f"[ctx150k_t1]   prompt={r150_1['prompt_tokens']} comp={r150_1['completion_tokens']} wall={r150_1['wall_s']:.2f}s", flush=True)
    m150_2 = m150_1 + [
        {"role": "assistant", "content": r150_1["text_full"]},
        {"role": "user", "content": "Which bottleneck dominates at 150K context length and why?"},
    ]
    r150_2 = post_chat(url, m150_2, 320, 1.0, 0.95, 304)
    print(f"[ctx150k_t2]   prompt={r150_2['prompt_tokens']} comp={r150_2['completion_tokens']} wall={r150_2['wall_s']:.2f}s", flush=True)
    results["ctx150k_t1"] = {k: v for k, v in r150_1.items() if k != "text_full"}
    results["ctx150k_t2"] = {k: v for k, v in r150_2.items() if k != "text_full"}

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))


def run_p2_concurrent(url: str, out_path: Path) -> None:
    results = {}
    post_chat(url, [{"role": "user", "content": "Say ok."}], 8, 0.0, 1.0, 1)

    def run_pair(name: str, reqs: list[tuple[list[dict], int, float, float, int]]) -> dict:
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [ex.submit(post_chat, url, m, mt, temp, tp, sd) for m, mt, temp, tp, sd in reqs]
            outs = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot_comp = sum(o["completion_tokens"] for o in outs)
        agg_tps = tot_comp / max(wall, 1e-6)
        print(f"[P2 {name:<14}] wall={wall:6.2f}s tot_tok={tot_comp:4d} agg={agg_tps:6.2f} tok/s "
              f"(r0={outs[0]['completion_tokens']}@{outs[0]['wall_s']:.2f}s, "
              f"r1={outs[1]['completion_tokens']}@{outs[1]['wall_s']:.2f}s)", flush=True)
        return {
            "wall_s": wall,
            "total_completion_tokens": tot_comp,
            "agg_tok_s": agg_tps,
            "reqs": [{k: v for k, v in o.items() if k != "text_full"} for o in outs],
            "texts": [o["text_full"] for o in outs] if reqs[0][2] == 0.0 else [],
        }

    results["pair1_t10"] = run_pair("pair1_t10", [
        ([{"role": "user", "content": "Write a complete Python asyncio worker pool with backpressure and graceful shutdown."}], 384, 1.0, 0.95, 1001),
        ([{"role": "user", "content": "Explain the mathematical intuition behind FlashAttention and online softmax rescaling."}], 384, 1.0, 0.95, 1002),
    ])
    results["pair2_t10"] = run_pair("pair2_t10", [
        ([{"role": "user", "content": "Implement a lock-free ring buffer in C++20 with acquire-release memory ordering and explain every barrier."}], 384, 1.0, 0.95, 2001),
        ([{"role": "user", "content": "Compare B-trees, LSM-trees, and learned indexes for write-heavy NVMe workloads."}], 384, 1.0, 0.95, 2002),
    ])
    results["pair3_greedy"] = run_pair("pair3_greedy", [
        ([{"role": "user", "content": "List the key architectural differences between GCN5 (gfx906) and RDNA3 wave execution."}], 256, 0.0, 1.0, 3001),
        ([{"role": "user", "content": "Derive the time and space complexity of merge sort and heapsort step by step."}], 256, 0.0, 1.0, 3002),
    ])
    # P=2 concurrent medium-long context (~40K each -> tests streamed KV + QSA slots + PLE slots under P=2!)
    docA = make_long_doc(42000, "P2SLOTA")
    docB = make_long_doc(42000, "P2SLOTB")
    results["pair4_42k_t10"] = run_pair("pair4_42k_t10", [
        ([{"role": "user", "content": docA + "\nExplain the memory hierarchy tradeoffs mentioned in the text above."}], 256, 1.0, 0.95, 4001),
        ([{"role": "user", "content": docB + "\nExplain the caching and speculative decoding tradeoffs mentioned above."}], 256, 1.0, 0.95, 4002),
    ])

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--mode", choices=["p1_long", "p2"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "p1_long":
        run_p1_long(args.url, Path(args.out))
    else:
        run_p2_concurrent(args.url, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
