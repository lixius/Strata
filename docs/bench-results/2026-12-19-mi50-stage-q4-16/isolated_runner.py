#!/usr/bin/env python3
"""Safe isolated :8089 runner for MI50 Stage Q4-14 gates.

Hard guarantees:
- NEVER touches production :8082 (caller pauses :8082 once and restores once at end).
- NEVER touches the 200 GiB shared SSD conversation spill pool:
  forces --conversation-spill-mib 0, strips --conversation-spill-dir /
  --conversation-spill-persist / --conversation-cache-min-free-mib, strips
  STRATA_SPILL_POOL_ROOT / STRATA_SPILL_SHARED_POOL, and caps RAM cache to 8192 MiB.
- Supports clean --kv-mode (fp16|int8|k8t4), --kv-resident, --parallel,
  --max-context, --conv-cache-mib, --env K=V, --unset-env K, and --extra-arg.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

RUN_HOST = Path("/home/ubuntu/mi50-rocm/run")
CTR_NAME = "strata714"
CTR_REPO = "/work/Strata-mi50-q4"
VENV_PY = "/work/Strata/.venv-714/bin/python"
BASE_CFG = RUN_HOST / "qwen4-35b-prod.cfg.json"
TMP_CFG_HOST = RUN_HOST / "bench_q4_16" / "tmp_8089.cfg.json"
TMP_CFG_CTR = "/work/run/bench_q4_16/tmp_8089.cfg.json"


def build_isolated_cfg(
    exe: str,
    log_ctr: str,
    parallel: int,
    kv_mode: str | None,
    kv_resident: int | None,
    max_context: int | None,
    conv_cache_mib: int,
    env_overrides: dict[str, str],
    env_unsets: list[str],
    extra_args: list[str],
    disable_vision: bool = True,
    no_draft: bool = False,
    pack_ctr: str | None = None,
    native_ctr: str | None = None,
    model_name: str | None = None,
) -> dict:
    cfg = json.loads(BASE_CFG.read_text())
    cfg["exe"] = exe
    cfg["host"] = "127.0.0.1"
    cfg["port"] = 8089
    cfg["log"] = log_ctr

    args = cfg["args"]
    out: list[str] = []
    i = 0
    saw_kv = False
    while i < len(args):
        a = args[i]
        if a == "--conversation-cache-mib":
            out += [a, str(conv_cache_mib)]
            i += 2
        elif a == "--conversation-cache-slots":
            out += [a, "8" if conv_cache_mib > 0 else "0"]
            i += 2
        elif a == "--conversation-spill-mib":
            out += [a, "0"]
            i += 2
        elif a == "--conversation-spill-dir":
            i += 2
        elif a == "--conversation-spill-persist":
            i += 1
        elif a == "--conversation-cache-min-free-mib":
            i += 2
        elif a == "--kv" and kv_mode is not None:
            out += [a, kv_mode]
            saw_kv = True
            i += 2
        elif a == "--pack" and pack_ctr is not None:
            out += [a, pack_ctr]
            i += 2
        elif a == "--native" and native_ctr is not None:
            out += [a, native_ctr]
            i += 2
        elif a == "--max-context" and max_context is not None:
            out += [a, str(max_context)]
            i += 2
        elif a == "--kv-resident" and kv_resident is not None:
            if kv_resident > 0:
                out += [a, str(kv_resident)]
            i += 2
        elif a == "--vision" and disable_vision:
            i += 1
        elif no_draft and a in ("--draft", "--draft-model", "--draft-tap", "--draft-fallback", "--draft-conf"):
            i += 2
        else:
            out.append(a)
            i += 1

    if kv_mode is not None and not saw_kv:
        out += ["--kv", kv_mode]
    if kv_resident is not None and kv_resident > 0 and "--kv-resident" not in out:
        out += ["--kv-resident", str(kv_resident)]
    out.extend(extra_args)
    cfg["args"] = out
    if disable_vision:
        cfg.pop("vision", None)
    if no_draft:
        cfg["drafting"] = "none"
    if model_name is not None:
        cfg["model"] = model_name

    env = dict(cfg.get("env", {}))
    env.pop("STRATA_SPILL_POOL_ROOT", None)
    env.pop("STRATA_SPILL_SHARED_POOL", None)
    if parallel <= 1:
        env.pop("STRATA_BATCH_DF2", None)
        env.pop("STRATA_BATCH_SELF_COMMIT", None)
    for k in env_unsets:
        env.pop(k, None)
    env.update(env_overrides)
    cfg["env"] = env
    return cfg


def parse_engine_log(log_path: Path) -> dict:
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    reqs = []
    tot_tok = tot_ms = tot_acc = tot_att = tot_rnd = 0
    tot_prompt_tok = tot_prompt_ms = 0
    vram_free_mib = None
    major_faults = []
    kv_lines = []
    yield_lines = []
    errors = []

    for line in text.splitlines():
        m = re.search(
            r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms.*?(\d+) generated in (\d+) ms \(([\d.]+) tok/s\), drafts accepted (\d+) of (\d+)",
            line,
        )
        if m:
            pt, reused, read_tok, pm, g, ms, tps, acc, att = (
                int(m.group(1)),
                int(m.group(2)),
                int(m.group(3)),
                int(m.group(4)),
                int(m.group(5)),
                int(m.group(6)),
                float(m.group(7)),
                int(m.group(8)),
                int(m.group(9)),
            )
            if g > 4:
                rnd = max(g - acc, 1)
                tot_tok += g
                tot_ms += ms
                tot_acc += acc
                tot_att += att
                tot_rnd += rnd
                tot_prompt_tok += read_tok
                tot_prompt_ms += pm
                reqs.append(
                    {
                        "prompt_tok": pt,
                        "reused_tok": reused,
                        "read_tok": read_tok,
                        "prompt_ms": pm,
                        "gen_tok": g,
                        "gen_ms": ms,
                        "tok_s": tps,
                        "acc": acc,
                        "att": att,
                        "rnd": rnd,
                        "ms_rnd": round(ms / rnd, 3),
                    }
                )
        mv = re.search(r"(\d+) MiB of VRAM free with everything loaded", line)
        if mv:
            vram_free_mib = int(mv.group(1))
        low = line.lower()
        if "major faults" in low or "from storage" in low:
            major_faults.append(line.strip())
        if any(k in low for k in ("kv streaming", "kv cache", "fault", "evict", "kv_mode", "int8 kv", "sdot4")):
            if "major faults" not in low:
                kv_lines.append(line.strip())
        if "prefill yield" in low or "yield" in low:
            yield_lines.append(line.strip())
        if any(k in line for k in ("ERROR", "FATAL", "SIGSEGV", "SIGABRT", "HIP error", "cudaError", "NaN")):
            errors.append(line.strip())

    agg_tps = tot_tok / (tot_ms / 1000.0) if tot_ms > 0 else 0.0
    ms_rnd = tot_ms / tot_rnd if tot_rnd > 0 else 0.0
    tok_rnd = tot_tok / tot_rnd if tot_rnd > 0 else 0.0
    acc_pct = 100.0 * tot_acc / max(tot_att, 1)
    return {
        "n_reqs": len(reqs),
        "tot_tok": tot_tok,
        "tot_ms": tot_ms,
        "tot_acc": tot_acc,
        "tot_att": tot_att,
        "tot_rnd": tot_rnd,
        "agg_tok_s": round(agg_tps, 3),
        "ms_rnd": round(ms_rnd, 3),
        "tok_rnd": round(tok_rnd, 4),
        "acc_pct": round(acc_pct, 2),
        "tot_prompt_read_tok": tot_prompt_tok,
        "tot_prompt_ms": tot_prompt_ms,
        "vram_free_mib": vram_free_mib,
        "major_faults_lines": major_faults[-5:],
        "kv_lines": kv_lines[-30:],
        "yield_lines": yield_lines[-20:],
        "error_lines": errors[-10:],
        "reqs": reqs,
    }


def stop_8089() -> None:
    subprocess.run(
        ["docker", "exec", CTR_NAME, "pkill", "-TERM", "-f", "tmp_8089.cfg.json"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(2.0)
    subprocess.run(
        ["docker", "exec", CTR_NAME, "pkill", "-KILL", "-f", "tmp_8089.cfg.json"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    time.sleep(1.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--exe", default="/work/Strata-mi50-q4/build-q4lite-mi50/strata")
    ap.add_argument("--parallel", type=int, default=1)
    ap.add_argument("--kv-mode", choices=["fp16", "int8", "k8t4"], default=None)
    ap.add_argument("--kv-resident", type=int, default=None)
    ap.add_argument("--max-context", type=int, default=None)
    ap.add_argument("--conv-cache-mib", type=int, default=8192)
    ap.add_argument("--keep-vision", action="store_true")
    ap.add_argument("--no-draft", action="store_true")
    ap.add_argument("--pack", default=None)
    ap.add_argument("--native", default=None)
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--unset-env", action="append", default=[])
    ap.add_argument("--extra-arg", action="append", default=[])
    ap.add_argument("--out-dir", default="/home/ubuntu/mi50-rocm/run/bench_q4_16")
    ap.add_argument("--cmd", required=True, help="Shell command to run against http://127.0.0.1:8089")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    TMP_CFG_HOST.parent.mkdir(parents=True, exist_ok=True)
    log_host = out_dir / f"{args.tag}.engine.log"
    srv_log_host = out_dir / f"{args.tag}.server.log"
    rel = out_dir.relative_to(RUN_HOST)
    log_ctr = f"/work/run/{rel.as_posix()}/{args.tag}.engine.log"

    env_overrides = {}
    for kv in args.env:
        k, v = kv.split("=", 1)
        env_overrides[k] = v

    cfg = build_isolated_cfg(
        exe=args.exe,
        log_ctr=log_ctr,
        parallel=args.parallel,
        kv_mode=args.kv_mode,
        kv_resident=args.kv_resident,
        max_context=args.max_context,
        conv_cache_mib=args.conv_cache_mib,
        env_overrides=env_overrides,
        env_unsets=args.unset_env,
        extra_args=args.extra_arg,
        disable_vision=not args.keep_vision,
        no_draft=args.no_draft,
        pack_ctr=args.pack,
        native_ctr=args.native,
        model_name=args.model_name,
    )
    TMP_CFG_HOST.write_text(json.dumps(cfg, indent=2))
    if log_host.exists():
        log_host.unlink()

    stop_8089()
    proc = None
    try:
        with open(srv_log_host, "w") as sf:
            proc = subprocess.Popen(
                [
                    "docker", "exec", "-u", f"{os.getuid()}:{os.getgid()}",
                    "-e", "HOME=/tmp",
                    "-e", "CONV_SPILL_MIB=0",
                    "-e", "CONV_SPILL_PERSIST=0",
                    "-e", f"PYTHONPATH={CTR_REPO}/terminal",
                    "-w", CTR_REPO, CTR_NAME,
                    VENV_PY, "-m", "serve.server",
                    "--engine", "strata",
                    "--config", TMP_CFG_CTR,
                    "--host", "127.0.0.1",
                    "--port", "8089",
                    "--parallel", str(args.parallel),
                ],
                stdout=sf,
                stderr=subprocess.STDOUT,
            )
        ready = False
        for _ in range(180):
            if proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen("http://127.0.0.1:8089/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1.0)
        if not ready:
            print(f"[{args.tag}] FAILED to start :8089!", file=sys.stderr)
            if srv_log_host.exists():
                print(srv_log_host.read_text()[-2000:], file=sys.stderr)
            if log_host.exists():
                print(log_host.read_text()[-2000:], file=sys.stderr)
            return 1

        rc = subprocess.run(args.cmd, shell=True).returncode
        time.sleep(1.0)
    finally:
        stop_8089()
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    stats = parse_engine_log(log_host)
    stats["tag"] = args.tag
    stats["kv_mode"] = args.kv_mode or "fp16"
    stats["kv_resident"] = args.kv_resident
    stats["parallel"] = args.parallel
    stats["rc"] = rc
    stats_path = out_dir / f"{args.tag}.stats.json"
    stats_path.write_text(json.dumps(stats, indent=2))
    print(
        f"[{args.tag}] rc={rc} vram_free={stats['vram_free_mib']}MiB "
        f"reqs={stats['n_reqs']} tok={stats['tot_tok']} "
        f"agg={stats['agg_tok_s']:.2f} tok/s | {stats['ms_rnd']:.2f} ms/rnd | "
        f"tok/rnd={stats['tok_rnd']:.3f} | acc={stats['tot_acc']}/{stats['tot_att']} ({stats['acc_pct']:.2f}%)",
        flush=True,
    )
    if stats["error_lines"]:
        print(f"[{args.tag}] ERRORS: {stats['error_lines']}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
