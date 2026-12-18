#!/usr/bin/env python3
"""Suffix/ShadowSam heavy exactness + speed benchmark for STRATA_SOLO_DF2_DEFER."""
from __future__ import annotations
import argparse, json, time, urllib.request
from pathlib import Path

def post_chat(url: str, prompt: str, max_tokens: int = 512, temp: float = 0.0, seed: int = 42) -> dict:
    payload = {
        "model": "qwen4-35b-a3b-q5",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temp,
        "top_p": 1.0 if temp == 0.0 else 0.95,
        "seed": seed,
        "stream": False,
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        body = json.loads(resp.read().decode())
    dt = time.perf_counter() - t0
    msg = body["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    u = body.get("usage", {})
    return {
        "wall_s": round(dt, 3),
        "prompt_tokens": u.get("prompt_tokens", 0),
        "completion_tokens": u.get("completion_tokens", 0),
        "text": text,
    }

code_block = "\n".join([
    f"class PipelineStage_{i:02d}:\n"
    f"    def __init__(self, batch_size: int = {16 + i}, timeout_ms: int = {250 + i * 10}):\n"
    f"        self.batch_size = batch_size\n"
    f"        self.timeout_ms = timeout_ms\n"
    f"        self.metrics = {{\"processed\": 0, \"dropped\": 0, \"stage_id\": {i}}}\n"
    f"    def execute(self, payload: dict) -> dict:\n"
    f"        self.metrics[\"processed\"] += 1\n"
    f"        return {{\"stage\": {i}, \"ok\": True, \"size\": len(payload)}}\n"
    for i in range(1, 30)
])

json_cfg = json.dumps({
    "service": "strata-router",
    "version": "4.13.0",
    "clusters": [
        {"name": f"gpu-node-{i:02d}", "arch": "gfx906", "vram_mib": 32768,
         "kv_resident": 32768, "port": 8080 + i, "enabled": True}
        for i in range(1, 25)
    ],
}, indent=2)

PROMPTS = [
    ("edit_code_copy",
     f"Repeat the following Python classes verbatim, changing ONLY `timeout_ms` to `deadline_ms` everywhere. Do not think at length, output the updated code directly:\n\n```python\n{code_block}\n```"),
    ("edit_json_copy",
     f"Copy the following JSON verbatim, changing ONLY `\"kv_resident\": 32768` to `\"kv_resident\": 49152` for every cluster. Output only the updated JSON:\n\n```json\n{json_cfg}\n```"),
    ("repeat_table",
     "Copy the following markdown table verbatim and append a `Status` column with `PASS` on every row:\n\n" +
     "| ID | Kernel | Arch | VGPR | SGPR | Spill |\n|---|---|---|---|---|---|\n" +
     "\n".join(f"| K{i:02d} | gfx906_qsa_stage_{i:02d}_kernel | gfx906 | {24 + (i % 32)} | {32 + (i % 40)} | 0 B |" for i in range(1, 35))),
]

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8089")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    post_chat(args.url, "Say OK.", 4, 0.0, 1)
    out = {}
    for idx, (name, prompt) in enumerate(PROMPTS):
        r = post_chat(args.url, prompt, 512, 0.0, 100 + idx)
        out[name] = r
        print(f"[suffix:{name}] pt={r['prompt_tokens']} ct={r['completion_tokens']} wall={r['wall_s']}s", flush=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
