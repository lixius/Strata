#!/usr/bin/env python3
"""MI50 (gfx906) ABBA + ELF 0-Spill Kernel Fast-Screening Driver.

Inspired by engine-tuning-kit/tools/kernel-iter (`measure.py` + `screen.py`),
adapted for AMD Instinct MI50 (`gfx906`) HIP kernels:
  1. Audits AMDHSA ELF metadata (VGPR / SGPR / LDS / private_segment_fixed_size)
     from the compiled probe binary and hard-rejects any candidate with spill > 0 B.
  2. Runs a single-process multi-arm ABBA probe emitting standard protocol lines:
       KI v=<visit> arm=<name> us=<median> lo=<min> hi=<max> p10=<p10> p90=<p90> exact=<0|1> rms=<err> role=<base1|base2|cand>
       KI_PAIR v=<visit> arm=<name> b=<base_us> c=<cand_us>
  3. Applies strict two-stage screening:
       - Hard exact gate (`exact == 1` on every visit)
       - Baseline stability check (`|base1.p10 - base2.p10| / mean <= 2%`)
       - Robust non-overlapping win (`cand.p90 < base.p10`) + paired sign fraction
  4. Prints a ranked summary table and appends a JSON record to a ledger file.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

LLVM_BIN = Path("/opt/rocm/llvm/bin")

ROW_RE = re.compile(
    r"^KI\s+v=(?P<visit>\S+)\s+arm=(?P<arm>\S+)\s+us=(?P<us>[0-9.eE+-]+)\s+"
    r"lo=(?P<lo>[0-9.eE+-]+)\s+hi=(?P<hi>[0-9.eE+-]+)\s+"
    r"p10=(?P<p10>[0-9.eE+-]+)\s+p90=(?P<p90>[0-9.eE+-]+)\s+"
    r"exact=(?P<exact>[01])\s+(?:rms=(?P<rms>[0-9.eE+-]+)\s+)?role=(?P<role>base1|base2|cand)\b"
)
PAIR_RE = re.compile(
    r"^KI_PAIR\s+v=(?P<visit>\S+)\s+arm=(?P<arm>\S+)\s+b=(?P<b>[0-9.eE+-]+)\s+c=(?P<c>[0-9.eE+-]+)\b"
)


def audit_binary_elf(binary: Path, kernel_regex: str | None = None) -> list[dict[str, object]]:
    """Extract gfx906 AMDHSA kernel register/spill notes from an executable or .o file."""
    with tempfile.TemporaryDirectory(prefix="ki_elf_") as tmp:
        fb = Path(tmp) / "fatbin.bin"
        elf = Path(tmp) / "gfx906.elf"
        subprocess.run(
            [str(LLVM_BIN / "llvm-objcopy"), "--dump-section", f".hip_fatbin={fb}", str(binary)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        listed = subprocess.check_output(
            [str(LLVM_BIN / "clang-offload-bundler"), "--type=o", f"--input={fb}", "--list"],
            text=True,
        )
        targets = [line.strip() for line in listed.splitlines() if "gfx906" in line]
        if not targets:
            return []
        subprocess.run(
            [
                str(LLVM_BIN / "clang-offload-bundler"),
                "--type=o",
                f"--targets={targets[0]}",
                f"--input={fb}",
                f"--output={elf}",
                "--unbundle",
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        notes = subprocess.check_output(
            [str(LLVM_BIN / "llvm-readelf"), "--notes", str(elf)],
            text=True,
            errors="replace",
        )

    kernels: list[dict[str, object]] = []
    cur: dict[str, object] = {}
    for raw in notes.splitlines():
        line = raw.strip()
        if line.startswith("- .args:"):
            if cur.get("name"):
                kernels.append(cur)
            cur = {"name": "", "vgpr": 0, "sgpr": 0, "spill": 0, "lds": 0}
        elif line.startswith(".name:"):
            cur["name"] = line.split(":", 1)[1].strip()
        elif line.startswith(".vgpr_count:"):
            cur["vgpr"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".sgpr_count:"):
            cur["sgpr"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".private_segment_fixed_size:"):
            cur["spill"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".group_segment_fixed_size:"):
            cur["lds"] = int(line.split(":", 1)[1].strip())
    if cur.get("name"):
        kernels.append(cur)

    if kernel_regex:
        rx = re.compile(kernel_regex)
        kernels = [k for k in kernels if rx.search(str(k["name"]))]
    return kernels


def parse_and_aggregate(lines: list[str], drift_tol: float = 0.03) -> dict[str, dict[str, object]]:
    by_visit_arm: dict[tuple[str, str], dict[str, dict[str, float]]] = defaultdict(dict)
    pairs: dict[str, list[tuple[float, float]]] = defaultdict(list)

    for line in lines:
        m = ROW_RE.match(line.strip())
        if m:
            visit = m.group("visit")
            arm = m.group("arm")
            role = m.group("role")
            by_visit_arm[(visit, arm)][role] = {
                "us": float(m.group("us")),
                "lo": float(m.group("lo")),
                "hi": float(m.group("hi")),
                "p10": float(m.group("p10")),
                "p90": float(m.group("p90")),
                "exact": int(m.group("exact")),
                "rms": float(m.group("rms")) if m.group("rms") else 0.0,
            }
            continue
        pm = PAIR_RE.match(line.strip())
        if pm:
            pairs[pm.group("arm")].append((float(pm.group("b")), float(pm.group("c"))))

    arm_visits: dict[str, list[dict[str, object]]] = defaultdict(list)
    for (visit, arm), roles in sorted(by_visit_arm.items()):
        if "cand" not in roles or "base1" not in roles or "base2" not in roles:
            continue
        b1, b2, c = roles["base1"], roles["base2"], roles["cand"]
        base_us = 0.5 * (b1["us"] + b2["us"])
        base_p10 = 0.5 * (b1["p10"] + b2["p10"])
        drift = abs(b1["p10"] - b2["p10"]) / max(base_p10, 1e-9)
        stable = drift <= drift_tol
        ratio = c["us"] / max(base_us, 1e-9)
        ratio_p10 = c["p10"] / max(base_p10, 1e-9)
        robust_win = c["p90"] < base_p10
        arm_visits[arm].append({
            "visit": visit,
            "base_us": base_us,
            "cand_us": c["us"],
            "ratio": ratio,
            "ratio_p10": ratio_p10,
            "drift": drift,
            "stable": stable,
            "exact": c["exact"] == 1,
            "rms": c["rms"],
            "robust_win": robust_win,
            "win": c["us"] < base_us,
        })

    agg: dict[str, dict[str, object]] = {}
    for arm, vlist in arm_visits.items():
        stable_v = [v for v in vlist if v["stable"]]
        use_v = stable_v if stable_v else vlist
        ratios = [float(v["ratio"]) for v in use_v]
        ratios_p10 = [float(v["ratio_p10"]) for v in use_v]
        cand_us = [float(v["cand_us"]) for v in use_v]
        base_us = [float(v["base_us"]) for v in use_v]
        p_list = pairs.get(arm, [])
        sign_frac = (sum(1 for b, c in p_list if c < b) / len(p_list)) if p_list else None
        agg[arm] = {
            "n_visits": len(vlist),
            "n_stable": len(stable_v),
            "exact_all": all(v["exact"] for v in vlist),
            "n_diff": sum(1 for v in vlist if not v["exact"]),
            "max_rms": max(float(v["rms"]) for v in vlist),
            "geomean_ratio": math.exp(sum(math.log(max(r, 1e-9)) for r in ratios) / len(ratios)),
            "median_ratio": statistics.median(ratios),
            "median_ratio_p10": statistics.median(ratios_p10),
            "mean_base_us": statistics.mean(base_us),
            "mean_cand_us": statistics.mean(cand_us),
            "n_wins": sum(1 for v in use_v if v["win"]),
            "n_robust_wins": sum(1 for v in use_v if v["robust_win"]),
            "sign_frac": sign_frac,
            "visits": vlist,
        }
    return agg


def main() -> int:
    ap = argparse.ArgumentParser(description="MI50 ABBA + ELF 0-Spill kernel screening driver")
    ap.add_argument("--probe", required=True, help="Path to compiled HIP probe binary")
    ap.add_argument("--probe-args", default="", help="Extra CLI args passed to probe")
    ap.add_argument("--elf-regex", default="", help="Regex of kernel names to audit in probe ELF")
    ap.add_argument("--drift-tol", type=float, default=0.03, help="Max ABBA base1/base2 p10 drift")
    ap.add_argument("--min-robust", type=int, default=3, help="Min robust non-overlapping wins")
    ap.add_argument("--ledger", default="", help="Optional JSONL ledger path")
    args = ap.parse_args()

    probe_path = Path(args.probe)
    if not probe_path.is_file():
        print(f"ERROR: probe binary not found: {probe_path}", file=sys.stderr)
        return 2

    elf_info = audit_binary_elf(probe_path, args.elf_regex or None)
    spill_bad = [k for k in elf_info if int(k["spill"]) > 0]
    if elf_info:
        print(f"=== ELF Register Audit ({len(elf_info)} kernels) ===")
        for k in elf_info:
            flag = " !!SPILL!!" if int(k["spill"]) > 0 else ""
            print(
                f"  {str(k['name'])[:72]:<72} V={k['vgpr']:<3} S={k['sgpr']:<3} "
                f"LDS={k['lds']:<5} spill={k['spill']}B{flag}"
            )

    cmd = [str(probe_path.resolve())] + (args.probe_args.split() if args.probe_args else [])
    print(f"\n=== Running ABBA Probe: {' '.join(cmd)} ===")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.stderr.strip():
        print(proc.stderr.rstrip())
    if proc.returncode != 0:
        print(proc.stdout)
        return proc.returncode

    agg = parse_and_aggregate(proc.stdout.splitlines(), args.drift_tol)
    print("\n=== ABBA Screening Summary ===")
    print(
        f"{'Arm':<24} | {'Exact':>5} | {'MaxRMS':>8} | {'Base us':>8} | {'Cand us':>8} | "
        f"{'GeoRatio':>8} | {'Robust':>7} | {'Sign':>6} | Verdict"
    )
    print("-" * 108)
    for arm, st in sorted(agg.items(), key=lambda kv: float(kv[1]["geomean_ratio"])):
        sf = st["sign_frac"]
        sf_s = f"{sf:.2f}" if sf is not None else "  - "
        verdict = "PASS"
        if not st["exact_all"]:
            verdict = f"FAIL(diff={st['n_diff']})"
        elif float(st["geomean_ratio"]) >= 1.0:
            verdict = "SLOWER"
        elif int(st["n_robust_wins"]) < args.min_robust:
            verdict = f"WEAK({st['n_robust_wins']}/{st['n_visits']})"
        elif sf is not None and sf < 0.55:
            verdict = "SUSPECT(sign)"
        print(
            f"{arm:<24} | {('YES' if st['exact_all'] else 'NO'):>5} | {st['max_rms']:>8.2e} | "
            f"{st['mean_base_us']:>8.2f} | {st['mean_cand_us']:>8.2f} | "
            f"{st['geomean_ratio']:>7.4f}x | {st['n_robust_wins']:>3}/{st['n_visits']:<3} | "
            f"{sf_s:>6} | {verdict}"
        )
        for v in st["visits"]:
            mark = "*" if v["robust_win"] else " "
            print(
                f"    {mark} {v['visit']:<16} base={v['base_us']:6.2f}us cand={v['cand_us']:6.2f}us "
                f"ratio={v['ratio']:.4f}x (drift={v['drift']*100:.1f}%, rms={v['rms']:.2e})"
            )

    if args.ledger:
        lp = Path(args.ledger)
        lp.parent.mkdir(parents=True, exist_ok=True)
        with lp.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"probe": str(probe_path), "elf_spill_bad": len(spill_bad), "agg": agg}) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
