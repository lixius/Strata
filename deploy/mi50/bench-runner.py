#!/usr/bin/env python3
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

UNIT = "The quick brown fox jumps over the lazy dog and then it rests for a while. "
FIB_PROMPT = (
    "Write a Python function that computes the nth Fibonacci number three ways: "
    "iteratively, with memoized recursion, and with matrix exponentiation. "
    "Include docstrings and a short example for each."
)

def make_prompt(approx_tokens, nonce):
    n = max(1, approx_tokens // 13)
    return f"[{nonce}] {UNIT * n}"

def http_json(url, payload=None, timeout=3600):
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    else:
        req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def wait_ready(base, proc, log_path, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early (rc={proc.returncode}); check {log_path}")
        try:
            r = http_json(base + "/health", timeout=5)
            if r.get("status") in ("ok", "ready") or r.get("ok") is True or "status" in r:
                return time.time() - t0
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"server timed out waiting for /health after {timeout}s")

def call_chat(base, prompt, max_tokens):
    t0 = time.time()
    d = http_json(base + "/v1/chat/completions", {
        "model": "qwen3.8-flash",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }, timeout=3600)
    wall = time.time() - t0
    msg = d.get("choices", [{}])[0].get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    return d.get("timings", {}), d.get("usage", {}), content, reasoning, wall

def med(vals):
    v = [x for x in vals if isinstance(x, (int, float))]
    return round(statistics.median(v), 2) if v else None

def main():
    tag = sys.argv[1]
    repo = sys.argv[2]          # /work/Strata or /work/Strata-v0145
    cfg_host = sys.argv[3]      # host path to json config
    cfg_ctr = sys.argv[4]       # container path to json config
    port = int(sys.argv[5])
    quick = ("--quick" in sys.argv[6:])
    skip_16k = ("--no-16k" in sys.argv[6:])

    is_upstream = (repo == "/work/Strata")
    pypath = "/work/Strata/terminal" if is_upstream else "/work/Strata-v0145"
    uid_gid = f"{os.getuid()}:{os.getgid()}"
    srv_log = f"/home/ubuntu/mi50-rocm/bench_logs/{tag}.server.log"
    out_json = f"/home/ubuntu/mi50-rocm/bench_logs/{tag}.json"
    base = f"http://127.0.0.1:{port}"

    # Make sure no leftover strata server is running
    subprocess.run(["docker", "exec", "strata714", "pkill", "-f", "serve.server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["docker", "exec", "strata714", "pkill", "-f", "build-714/strata"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)

    cmd = [
        "docker", "exec", "-u", uid_gid, "-e", "HOME=/tmp",
        "-e", f"PYTHONPATH={pypath}", "-w", repo, "strata714",
        "/work/Strata/.venv-714/bin/python", "-m", "serve.server",
        "--engine", "strata", "--config", cfg_ctr, "--port", str(port)
    ]
    print(f"=== [{tag}] starting server ({repo}) ===", flush=True)
    with open(srv_log, "w") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        try:
            load_s = wait_ready(base, proc, srv_log, timeout=300)
            print(f"  ready in {load_s:.1f}s", flush=True)

            # Warmup
            call_chat(base, make_prompt(64, "warmup0000000000"), 16)

            res = {"tag": tag, "repo": repo, "load_s": round(load_s, 1)}

            # Prefill 4K (~5417 tok, exact bench-strata.py unit)
            p4_reps = 2 if quick else 3
            p4_rows = []
            for i in range(p4_reps):
                t, u, c, r, w = call_chat(base, make_prompt(4096, f"pf4k_nonce_{i:04d}xx"), 1)
                row = {"prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
                       "pp": t.get("prompt_per_second"), "wall_s": round(w, 2)}
                p4_rows.append(row)
                print(f"  prefill4k[{i}]: prompt_n={row['prompt_n']} cache={row['cache_n']} pp={row['pp']} tok/s wall={w:.2f}s", flush=True)
            res["prefill4k"] = {"rows": p4_rows, "median_pp": med([r["pp"] for r in p4_rows])}

            # Prefill 16K (~16400 tok)
            if not skip_16k:
                p16_reps = 1 if quick else 2
                p16_rows = []
                for i in range(p16_reps):
                    t, u, c, r, w = call_chat(base, make_prompt(12500, f"p16k_nonce_{i:04d}xx"), 1)
                    row = {"prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
                           "pp": t.get("prompt_per_second"), "wall_s": round(w, 2)}
                    p16_rows.append(row)
                    print(f"  prefill16k[{i}]: prompt_n={row['prompt_n']} cache={row['cache_n']} pp={row['pp']} tok/s wall={w:.2f}s", flush=True)
                res["prefill16k"] = {"rows": p16_rows, "median_pp": med([r["pp"] for r in p16_rows])}

            # Short decode (512 -> 256)
            if not quick:
                sd_rows = []
                for i in range(2):
                    t, u, c, r, w = call_chat(base, make_prompt(512, f"sdec_nonce_{i:04d}xx"), 256)
                    row = {"prompt_n": t.get("prompt_n"), "pred_n": t.get("predicted_n"),
                           "pp": t.get("prompt_per_second"), "tg": t.get("predicted_per_second"), "wall_s": round(w, 2)}
                    sd_rows.append(row)
                    print(f"  short_dec[{i}]: pred_n={row['pred_n']} tg={row['tg']} tok/s wall={w:.2f}s", flush=True)
                res["short_decode"] = {"rows": sd_rows, "median_tg": med([r["tg"] for r in sd_rows])}

            # Fixed Fibonacci decode 1024 (exact bench-decode-fixed.py)
            fd_reps = 2 if quick else 3
            fd_rows = []
            for i in range(fd_reps):
                t, u, c, r, w = call_chat(base, FIB_PROMPT, 1024)
                dn, da = t.get("draft_n") or 0, t.get("draft_n_accepted") or 0
                acc = round(da / dn, 3) if dn else None
                h = hashlib.sha256((r + "\n---\n" + c).encode("utf-8")).hexdigest()[:16]
                row = {
                    "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
                    "pred_n": t.get("predicted_n"),
                    "tg": t.get("predicted_per_second"),
                    "ms_tok": t.get("predicted_per_token_ms"),
                    "draft_n": dn, "draft_acc": da, "acc": acc,
                    "wall_s": round(w, 2), "sha16": h,
                }
                if i == 0:
                    row["sample"] = (c or r)[:160]
                fd_rows.append(row)
                print(f"  fib1024[{i}]: pred_n={row['pred_n']} tg={row['tg']} tok/s ({row['ms_tok']} ms/tok) acc={acc} sha={h} wall={w:.2f}s", flush=True)
            res["fib1024"] = {
                "rows": fd_rows,
                "median_tg": med([r["tg"] for r in fd_rows]),
                "median_ms_tok": med([r["ms_tok"] for r in fd_rows]),
                "median_acc": med([r["acc"] for r in fd_rows]),
            }

            with open(out_json, "w") as f:
                json.dump(res, f, indent=2)
            print(f"=== [{tag}] SUMMARY: 4K={res['prefill4k']['median_pp']} tok/s | 16K={res.get('prefill16k',{}).get('median_pp')} tok/s | fib1024={res['fib1024']['median_tg']} tok/s (acc={res['fib1024']['median_acc']}) ===", flush=True)
        finally:
            subprocess.run(["docker", "exec", "strata714", "pkill", "-TERM", "-f", "serve.server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            subprocess.run(["docker", "exec", "strata714", "pkill", "-TERM", "-f", "build-714/strata"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                subprocess.run(["docker", "exec", "strata714", "pkill", "-KILL", "-f", "serve.server"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                subprocess.run(["docker", "exec", "strata714", "pkill", "-KILL", "-f", "build-714/strata"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                proc.kill()
                proc.wait(timeout=5)
            time.sleep(2.0)

if __name__ == "__main__":
    main()
