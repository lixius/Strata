#!/usr/bin/env python3
"""Strict gfx906 (AMD Instinct MI50) ELF 0-spill quality gate for strata-nemochonk.

Inspects every `gfx906` AMDHSA kernel embedded in one or more compiled HIP
binaries (`strata-nemochonk`, `nc_gdp_dense_test`, `nc_dsa_moe_test`) or `.o`
objects under a build directory. Handles multi-bundle `.hip_fatbin` sections in
linked ROCm binaries by splitting on `__CLANG_OFFLOAD_BUNDLE__`.

Fails (exit code 1) if ANY kernel violates the strict 0-spill gate:
  - `.vgpr_spill_count != 0`
  - `.sgpr_spill_count != 0`
  - `.private_segment_fixed_size != 0`

Usage (inside strata714 container):
  python3 deploy/mi50/elf-audit-nemochonk.py /work/Strata-nemochonk/build-nemochonk-mi50/strata-nemochonk
  python3 deploy/mi50/elf-audit-nemochonk.py /work/Strata-nemochonk/build-nemochonk-mi50 --json audit.json
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

LLVM_BIN = Path("/opt/rocm/llvm/bin")
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"


def gfx906_occupancy(vgpr: int, sgpr: int, lds: int) -> tuple[int, str]:
    """Compute MI50 (gfx906, Vega 20) theoretical max waves/SIMD (max 10)."""
    v_alloc = max(4, ((max(1, vgpr) + 3) // 4) * 4)
    s_alloc = max(16, ((max(1, sgpr) + 15) // 16) * 16)
    w_vgpr = min(10, 256 // v_alloc)
    w_sgpr = min(10, 800 // s_alloc)
    w_simd = min(w_vgpr, w_sgpr)
    lim = "V" if w_vgpr <= w_sgpr else "S"
    if lds > 0:
        # 64 KiB LDS per CU (4 SIMDs); conservative lower bound assumes >=1 wave/WG
        max_wg_cu = 65536 // max(256, ((lds + 255) // 256) * 256)
        if max_wg_cu == 0:
            w_simd = 0
            lim = "LDS"
        elif max_wg_cu < 4 * w_simd:
            # Show LDS-capped wave note only when LDS is tight (>16 KiB)
            if lds > 16384:
                lim = f"{lim}/LDS({max_wg_cu}wg)"
    return w_simd, lim


def demangle_names(names: list[str]) -> dict[str, str]:
    if not names:
        return {}
    cxxfilt = LLVM_BIN / "llvm-cxxfilt"
    if not cxxfilt.is_file():
        return {n: n for n in names}
    try:
        out = subprocess.check_output(
            [str(cxxfilt)],
            input="\n".join(names) + "\n",
            text=True,
            errors="replace",
        )
        lines = out.splitlines()
        if len(lines) == len(names):
            return dict(zip(names, lines))
    except Exception:
        pass
    return {n: n for n in names}


def parse_amdhsa_notes(notes_text: str) -> list[dict[str, Any]]:
    kernels: list[dict[str, Any]] = []
    cur: dict[str, Any] = {}

    def flush() -> None:
        if cur.get("name"):
            kernels.append(dict(cur))

    for raw_line in notes_text.splitlines():
        line = raw_line.strip()
        if line.startswith("- .args:") or line.startswith("- .group_segment_fixed_size:"):
            if cur.get("name"):
                flush()
                cur = {}
        if line.startswith(".name:"):
            if cur.get("name"):
                flush()
                cur = {}
            cur["name"] = line.split(":", 1)[1].strip()
        elif line.startswith(".vgpr_count:"):
            cur["vgpr"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".sgpr_count:"):
            cur["sgpr"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".vgpr_spill_count:"):
            cur["vgpr_spill"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".sgpr_spill_count:"):
            cur["sgpr_spill"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".private_segment_fixed_size:"):
            cur["private_bytes"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".group_segment_fixed_size:"):
            cur["lds_bytes"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".max_flat_workgroup_size:"):
            cur["max_wg"] = int(line.split(":", 1)[1].strip())
        elif line.startswith(".wavefront_size:"):
            cur["wavefront"] = int(line.split(":", 1)[1].strip())
    flush()

    for k in kernels:
        k.setdefault("vgpr", 0)
        k.setdefault("sgpr", 0)
        k.setdefault("vgpr_spill", 0)
        k.setdefault("sgpr_spill", 0)
        k.setdefault("private_bytes", 0)
        k.setdefault("lds_bytes", 0)
        k.setdefault("max_wg", 0)
        k.setdefault("wavefront", 64)
    return kernels


def extract_gfx906_kernels(elf_or_obj: Path) -> list[dict[str, Any]]:
    """Extract all gfx906 AMDHSA kernel descriptors from an ELF binary or .o file."""
    with tempfile.TemporaryDirectory(prefix="nc_elf_audit_") as tmp:
        tmp_dir = Path(tmp)
        fb = tmp_dir / "fatbin.bin"
        res = subprocess.run(
            [str(LLVM_BIN / "llvm-objcopy"), "--dump-section", f".hip_fatbin={fb}", str(elf_or_obj)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode != 0 or not fb.is_file() or fb.stat().st_size == 0:
            return []

        data = fb.read_bytes()
        offsets: list[int] = []
        pos = 0
        while True:
            idx = data.find(BUNDLE_MAGIC, pos)
            if idx < 0:
                break
            offsets.append(idx)
            pos = idx + len(BUNDLE_MAGIC)

        if not offsets:
            return []

        all_kernels: list[dict[str, Any]] = []
        seen_names: set[str] = set()

        for bi, start in enumerate(offsets):
            end = offsets[bi + 1] if bi + 1 < len(offsets) else len(data)
            bundle_path = tmp_dir / f"bundle_{bi}.bin"
            bundle_path.write_bytes(data[start:end])

            listed_res = subprocess.run(
                [str(LLVM_BIN / "clang-offload-bundler"), "--type=o", f"--input={bundle_path}", "--list"],
                capture_output=True,
                text=True,
            )
            if listed_res.returncode != 0:
                continue
            targets = [ln.strip() for ln in listed_res.stdout.splitlines() if "gfx906" in ln]
            if not targets:
                continue

            for ti, target in enumerate(targets):
                co_path = tmp_dir / f"co_{bi}_{ti}.elf"
                unb = subprocess.run(
                    [
                        str(LLVM_BIN / "clang-offload-bundler"),
                        "--type=o",
                        f"--targets={target}",
                        f"--input={bundle_path}",
                        f"--output={co_path}",
                        "--unbundle",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if unb.returncode != 0 or not co_path.is_file() or co_path.stat().st_size == 0:
                    continue
                notes = subprocess.check_output(
                    [str(LLVM_BIN / "llvm-readelf"), "--notes", str(co_path)],
                    text=True,
                    errors="replace",
                )
                for k in parse_amdhsa_notes(notes):
                    k["source"] = elf_or_obj.name
                    k["target"] = target
                    if k["name"] not in seen_names:
                        seen_names.add(k["name"])
                        all_kernels.append(k)
        return all_kernels


def collect_targets(paths: list[Path]) -> list[Path]:
    targets: list[Path] = []
    for p in paths:
        if p.is_file():
            targets.append(p)
        elif p.is_dir():
            # Prefer known Nemochonk binaries first; fall back to .o files
            known = [
                p / "strata-nemochonk",
                p / "nc_gdp_dense_test",
                p / "nc_dsa_moe_test",
            ]
            found_known = [k for k in known if k.is_file()]
            if found_known:
                targets.extend(found_known)
            else:
                targets.extend(sorted(p.rglob("*.o")))
        else:
            print(f"ERROR: path not found: {p}", file=sys.stderr)
    return targets


def shorten_demangled(s: str, width: int = 62) -> str:
    # Strip anonymous namespace / verbose prefixes before removing parameter list
    core = s.replace("(anonymous namespace)::", "")
    core = core.replace("strata::nemochonk::", "").replace("nemochonk::", "")
    # Find outermost parameter list '(' (skipping template '<...>')
    depth_angle = 0
    paren = -1
    for i, ch in enumerate(core):
        if ch == "<":
            depth_angle += 1
        elif ch == ">" and depth_angle > 0:
            depth_angle -= 1
        elif ch == "(" and depth_angle == 0:
            paren = i
            break
    if paren > 0:
        core = core[:paren]
    if core.startswith("void "):
        core = core[5:]
    if len(core) <= width:
        return core
    return core[: width - 3] + "..."


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict gfx906 0-spill ELF audit for strata-nemochonk.")
    ap.add_argument(
        "targets",
        nargs="*",
        default=["/work/Strata-nemochonk/build-nemochonk-mi50"],
        help="Binary path(s) or build directory inside strata714 container",
    )
    ap.add_argument("--json", dest="json_out", help="Optional path to write structured audit JSON")
    ap.add_argument("--full-names", action="store_true", help="Print full demangled kernel names")
    args = ap.parse_args()

    target_files = collect_targets([Path(t) for t in args.targets])
    if not target_files:
        print("ERROR: no ELF binaries or object files found to audit.", file=sys.stderr)
        return 2

    all_records: list[dict[str, Any]] = []
    per_binary: dict[str, int] = {}

    for tf in target_files:
        ks = extract_gfx906_kernels(tf)
        per_binary[str(tf)] = len(ks)
        all_records.extend(ks)

    if not all_records:
        print("ERROR: zero gfx906 kernels extracted from targets.", file=sys.stderr)
        return 2

    demangled = demangle_names([str(k["name"]) for k in all_records])
    failures: list[dict[str, Any]] = []

    print("=== MI50 (gfx906) NemoChonk Strict 0-Spill ELF Audit ===")
    for b, cnt in per_binary.items():
        print(f"  Target: {b} ({cnt} gfx906 kernels)")
    print()
    hdr = (
        f"{'Source':<20} | {'Kernel':<58} | {'VGPR':>4} | {'SGPR':>4} | "
        f"{'VSpill':>6} | {'SSpill':>6} | {'PrivB':>6} | {'LDS_B':>6} | {'Occ(w/SIMD)':<18} | {'Gate'}"
    )
    print(hdr)
    print("-" * len(hdr))

    for k in sorted(all_records, key=lambda x: (x["source"], -(x["private_bytes"] + x["vgpr_spill"] + x["sgpr_spill"]), -x["vgpr"], x["name"])):
        dm = demangled.get(k["name"], k["name"])
        k["demangled"] = dm
        w_simd, lim = gfx906_occupancy(k["vgpr"], k["sgpr"], k["lds_bytes"])
        k["occ_waves_per_simd"] = w_simd
        k["occ_pct"] = w_simd * 10
        k["occ_limiter"] = lim
        ok = (k["vgpr_spill"] == 0) and (k["sgpr_spill"] == 0) and (k["private_bytes"] == 0)
        k["pass"] = ok
        if not ok:
            failures.append(k)
        disp = dm if args.full_names else shorten_demangled(dm, 58)
        gate_str = "PASS" if ok else "FAIL(SPILL)"
        occ_str = f"{w_simd:>2}/10 ({lim})"
        print(
            f"{k['source']:<20} | {disp:<58} | {k['vgpr']:>4} | {k['sgpr']:>4} | "
            f"{k['vgpr_spill']:>6} | {k['sgpr_spill']:>6} | {k['private_bytes']:>6} | "
            f"{k['lds_bytes']:>6} | {occ_str:<18} | {gate_str}"
        )

    print("-" * len(hdr))
    max_vgpr = max(k["vgpr"] for k in all_records)
    max_sgpr = max(k["sgpr"] for k in all_records)
    max_priv = max(k["private_bytes"] for k in all_records)
    max_vspill = max(k["vgpr_spill"] for k in all_records)
    max_sspill = max(k["sgpr_spill"] for k in all_records)
    max_lds = max(k["lds_bytes"] for k in all_records)
    print(
        f"Summary: {len(all_records)} kernels | max VGPR={max_vgpr}, max SGPR={max_sgpr}, "
        f"max LDS={max_lds} B | max VSpill={max_vspill}, max SSpill={max_sspill}, max Priv={max_priv} B"
    )

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "targets": per_binary,
            "total_kernels": len(all_records),
            "passed": len(failures) == 0,
            "failures_count": len(failures),
            "summary": {
                "max_vgpr": max_vgpr,
                "max_sgpr": max_sgpr,
                "max_lds_bytes": max_lds,
                "max_vgpr_spill": max_vspill,
                "max_sgpr_spill": max_sspill,
                "max_private_bytes": max_priv,
            },
            "kernels": all_records,
        }
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Wrote audit JSON to {out_p}")

    if failures:
        print(f"\nELF AUDIT FAILED: {len(failures)}/{len(all_records)} kernels violate 0 B spill / 0 B private scratch gate!", file=sys.stderr)
        return 1

    print(f"\nELF AUDIT PASSED: ALL {len(all_records)}/{len(all_records)} gfx906 kernels have 0 B VGPR/SGPR spill and 0 B private segment scratch.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
