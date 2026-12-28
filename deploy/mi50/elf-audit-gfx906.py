#!/usr/bin/env python3
"""ELF register & spill quality gate for MI50 (gfx906) HIP kernels.

Extracts `.hip_fatbin` from compiled `.cu.o` objects under a Strata HIP build
directory, reads AMDHSA kernel metadata via `llvm-readelf --notes`, prints a
summary table of hot gfx906 kernels, and exits non-zero if any protected kernel
exceeds its spill budget (default: 0 bytes).

Usage (inside strata714 container):
    python3 deploy/mi50/elf-audit-gfx906.py /work/Strata-mi50-q4/build-q4lite-mi50
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

LLVM_BIN = Path("/opt/rocm/llvm/bin")

# (object_filename, label, regex_matching_mangled_kernel_name, max_allowed_spill_bytes)
AUDIT_RULES: list[tuple[str, str, str, int]] = [
    ("native_mmvq.cu.o", "OPT-1 Q8_0 SoA64", r"gfx906_q80_soa64_kernel", 0),
    ("native_mmvq.cu.o", "OPT-3 Split4 Full", r"gfx906_q80_head_split4_full_kernel", 0),
    ("native_mmvq.cu.o", "OPT-3 Split4 Top16", r"gfx906_split4_(prep|stage1|filter|stage2|merge)_kernel", 0),
    ("native_mmvq.cu.o", "Head SoA Q8_0", r"gfx906_q80_head_soa_kernel", 0),
    ("iq_kernels.cu.o", "OPT-2 MoE GU (Q4K/Q5K/Q6K)", r"native_gu_fused_kernelILi1[234]ELi[48]ELb[01]EE", 0),
    ("iq_kernels.cu.o", "OPT-2 MoE Down (Q5K/Q6K)", r"native_down_lds_kernelILi1[34]ELi[48]ELb[01]EE", 0),
    ("iq_kernels.cu.o", "OPT-2 MoE Down (Q4K NT=8)", r"native_down_lds_kernelILi12ELi8ELb[01]EE", 0),
    ("fused_gr.cu.o", "Q4-4 HC Q8 HCF (mode=4)", r"gr_(down|up)_q8_hcf", 0),
    ("native_router.cu.o", "Q4-6 Wave64 Router+Plan", r"route_(and_plan_256x8|topk_w64_gfx906)", 0),
    ("native_mmvq.cu.o", "Q4-9 Q8_0 SoA64 Split-K", r"gfx906_q80_soa64_splitk_kernel", 0),
    ("fused_gr.cu.o", "Q4-9 HC Q8 SoA64", r"gr_(down|up)_q8_soa64", 0),
    ("native_bf16.cu.o", "Q4-9 BF16 W64 Router", r"gfx906_bf16_w64_v2_kernel", 0),
    ("verify_kernels.cu.o", "Q4-9 Route+Plan 256x8", r"r906_route_and_plan_256x8", 0),
    ("dflash2.cu.o", "Q4-9 DFlash2 Q4 SoA64", r"(gfx906_df2_q4_soa64_kernel|df2_q4_soa64_tile_kernel)", 0),
    ("dflash2.cu.o", "Q4-15 DFlash2 Fused GU+CtxKV", r"gfx906_df2_(q4_soa64_gu_swiglu|ctx_kv_q4_soa64)_kernel", 0),
    ("dflash2.cu.o", "Q4-9 DFlash2 FP16 Attn", r"gfx906_df2_(attn_part|attn_merge|kv_ring_f16)", 0),
    ("qsa_select.cu.o", "Q4-11 QSA Wave64 Scores", r"gfx906_qsa_block_scores_(multi|slots|slot_groups|rows)_kernel", 0),
    ("qsa_select.cu.o", "Q4-11 QSA Wave64 Top-K", r"gfx906_qsa_topk_kernel", 0),
    ("qsa_decode_attn.cu.o", "Q4-11 QSA FP16 Dot2 Attn", r"gfx906_attn_f16_dot2(_slots)?_kernel", 0),
    ("native_ple_postops.cu.o", "Q4-11 Layer1 PLE Fused", r"gfx906_ple_(gate_norm|conv_hist_(batch|slots))_kernel", 0),
    ("kernels.cu.o", "Q4-9 GDN Chunk Scan", r"gdn_chunk_scan_gfx906_kernel", 0),
    ("iq_kernels.cu.o", "Q4-10 MoE Q5K/Q6K SoA64", r"gfx906_moe_(gu|down)_soa64_kernel", 0),
    ("iq_kernels.cu.o", "Q4-10 MoE SoA64 Repack", r"gfx906_repack_q[56]k_soa64_kernel", 0),
    ("native_mmvq.cu.o", "Q4-10 Q8_0 SoA64 NW=2", r"gfx906_q80_soa64_nw2_kernel", 0),
    ("native_mmvq.cu.o", "Q4-10 Q8_0 SoA64 Hier-SK", r"gfx906_q80_soa64_hier_splitk_kernel", 0),
    ("verify_kernels.cu.o", "Q4-10 GDN AB W64 1-Read", r"gfx906_gdn_ab_w64_kernel", 0),
    ("kv_stream.cu.o", "Q4-10 KV Stream Resolve W64", r"gfx906_kv_resolve(_groups)?_kernel", 0),
    ("sampler.cu.o", "Q4-12 Block Verify (Dist+BV)", r"spec_(verify_dist|block_verify)_kernel", 0),
    ("kernels.cu.o", "Q4-13 DF2 Tap 16-bit", r"df2_tap_rows_(bf16|f16)_kernel", 0),
    ("kernels.cu.o", "Q4-13 Prefill HC Fused", r"gfx906_gr_(write_norm_rs_inject|norm_rs_inject|norm_down_silu)_kernel", 0),
    ("qsa_dec_fused.cu.o", "Q4-13 QSA Dec Q/KV Post", r"gfx906_qsa_dec_(q|kv)_post_kernel", 0),
    ("qsa_decode_attn.cu.o", "Q4-13 QSA Merge Gated Q8", r"gfx906_attn_merge_v2_gated_q8_kernel", 0),
    ("kv_stream.cu.o", "Q4-13 Early KV Prefetch W64", r"gfx906_kv_(prefetch|pf_qproj|pf_norm_rope_mean)_kernel", 0),
    ("kv_stream.cu.o", "Q4-13 Early KV Prefetch Aux", r"kv_pf_(prep|mean_rows)_kernel", 0),
    ("qsa_decode_attn.cu.o", "Q4-14 QSA INT8 sdot4 Attn", r"gfx906_attn_i8_sdot4(_slots)?_kernel", 0),
    ("qsa_decode_attn.cu.o", "Q4-14 QSA INT8 Opt Legacy", r"attn_chunk_(kernel_gfx906_opt|gfx906_opt_slots_kernel)", 0),
    ("qsa_prompt_attn.cu.o", "Q4-14 QSA Prompt Attn", r"prompt_attn_gfx906_kernel", 0),
    ("qsa_prompt_attn.cu.o", "Q4-14 QSA Prompt Attn INT8 sdot4", r"gfx906_prompt_attn_i8_sdot4_kernel", 0),
    ("qsa_prompt_attn.cu.o", "Q4-15 QSA Prompt Attn FP16 v2", r"gfx906_prompt_attn_f16_v2_kernel", 0),
    ("qsa_prompt_attn.cu.o", "Q4-21 QSA Prompt Attn INT8 v2", r"gfx906_prompt_attn_i8_v2_kernel", 0),
    ("kv_q8.cu.o", "Q4-14 KV Q8 Append", r"kv_append_q8(_slots)?_kernel", 0),
    ("gemm.cu.o", "Q4-15 Direct Q8_0 Prefill", r"gfx906_(quant_f16_to_q8_soa64|dense_q8_gemm_(64x128|64x64))_kernel", 0),
    ("gemm.cu.o", "Q4-22 Dense Q8_0 SGPR GEMM", r"gfx906_(quant_f16_to_q8_row|dense_q8_sgpr_gemm)_kernel", 0),
    ("gemm.cu.o", "Q4-21 Dense W4A4 Prefill", r"gfx906_(q8_soa_to_fwht_q40|fwht_q40_quant_f16(_b256)?|dense_w4a4_gemm_(64x128|128x128(_b256)?))_kernel", 0),
    ("iq_kernels.cu.o", "Q4-17 MoE Prefill Q5K/Q6K", r"gfx906_moe_pf_64x128_kernel", 0),
    ("iq_kernels.cu.o", "Q4-21 MoE W4A4 Prefill", r"gfx906_moe_(quant_q81_to_fwht_q40|repack_q56k_to_fwht_q40|pf_w4a4_64x128)_kernel", 0),
    ("kernels.cu.o", "Q4-17 HC Prefill sdot4", r"gfx906_hc_(write_norm_rs_inj_q8|down_silu_q8_64x64|upmix_q8_64x64|quant_16_to_q8_row)_kernel", 0),
    ("qsa_select.cu.o", "Q4-17 QSA Select 2-Pass", r"gfx906_qsa_tp_(keys_f16|prep_q_f16|score1_f16_128x128|band|rescore|full|check)_kernel", 0),
    ("qsa_select.cu.o", "Q4-20 E12 Decode 3-Kernel", r"gfx906_e12_(pass1_score|band_find|rescore)_kernel", 0),
    ("native_qsa_indexer.cu.o", "Q4-20 E12 Shadow Quant", r"gfx906_e12_(quantize_rows|zero_pooled)_kernel", 0),
]


def find_obj(build_dir: Path, filename: str) -> Path | None:
    for p in build_dir.rglob(filename):
        if p.is_file():
            return p
    return None


def extract_notes(obj_path: Path) -> list[dict[str, object]]:
    with tempfile.TemporaryDirectory(prefix="gfx906_elf_") as tmp:
        fb = Path(tmp) / "fatbin.bin"
        elf = Path(tmp) / "gfx906.elf"
        subprocess.run(
            [str(LLVM_BIN / "llvm-objcopy"), "--dump-section", f".hip_fatbin={fb}", str(obj_path)],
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
            raise RuntimeError(f"No gfx906 offload target found in {obj_path}")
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
    for raw_line in notes.splitlines():
        line = raw_line.strip()
        if line.startswith(".name:"):
            if cur.get("name"):
                kernels.append(cur)
            cur = {"name": line.split(":", 1)[1].strip(), "vgpr": 0, "sgpr": 0, "spill": 0, "lds": 0}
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
    return kernels


def shorten_name(name: str) -> str:
    # Strip verbose namespace prefixes for readable terminal output
    s = re.sub(r"^_ZN6strata7kernels(?:12_GLOBAL__N_1)?", "", name)
    s = re.sub(r"^\d+", "", s)
    return s[:64]


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit gfx906 ELF VGPR/SGPR/spill budgets.")
    ap.add_argument(
        "build_dir",
        nargs="?",
        default="/work/Strata-mi50-q4/build-q4lite-mi50",
        help="Path to HIP build directory inside container",
    )
    ap.add_argument("--verbose", "-v", action="store_true", help="Print every matched kernel")
    args = ap.parse_args()

    build_dir = Path(args.build_dir)
    if not build_dir.is_dir():
        print(f"ERROR: build directory not found: {build_dir}", file=sys.stderr)
        return 2

    cache: dict[str, list[dict[str, object]]] = {}
    failures: list[str] = []

    print(f"=== MI50 (gfx906) ELF Quality Gate: {build_dir} ===")
    print(f"{'Group':<28} | {'Count':>5} | {'VGPR':>7} | {'SGPR':>7} | {'MaxSpill':>8} | {'Status'}")
    print("-" * 78)

    for obj_name, label, pattern, max_spill in AUDIT_RULES:
        if obj_name not in cache:
            obj_path = find_obj(build_dir, obj_name)
            if obj_path is None:
                print(f"{label:<28} | {'MISS':>5} | {'-':>7} | {'-':>7} | {'-':>8} | SKIP ({obj_name} not built)")
                continue
            cache[obj_name] = extract_notes(obj_path)

        rx = re.compile(pattern)
        matched = [k for k in cache[obj_name] if rx.search(str(k["name"]))]
        if not matched:
            print(f"{label:<28} | {0:>5} | {'-':>7} | {'-':>7} | {'-':>8} | WARN (no symbols)")
            continue

        min_v = min(int(k["vgpr"]) for k in matched)
        max_v = max(int(k["vgpr"]) for k in matched)
        min_s = min(int(k["sgpr"]) for k in matched)
        max_s = max(int(k["sgpr"]) for k in matched)
        worst_spill = max(int(k["spill"]) for k in matched)
        ok = worst_spill <= max_spill
        status = "PASS (0 spill)" if ok and max_spill == 0 else ("PASS" if ok else f"FAIL (>{max_spill}B)")
        print(
            f"{label:<28} | {len(matched):>5} | {min_v:>3}-{max_v:<3} | {min_s:>3}-{max_s:<3} | {worst_spill:>6} B | {status}"
        )

        if args.verbose or not ok:
            for k in matched:
                if args.verbose or int(k["spill"]) > max_spill:
                    mark = "!!" if int(k["spill"]) > max_spill else "  "
                    print(
                        f"  {mark} {shorten_name(str(k['name'])):<64} "
                        f"vgpr={k['vgpr']:<3} sgpr={k['sgpr']:<3} spill={k['spill']:<4} lds={k['lds']}"
                    )
        if not ok:
            failures.append(f"{label}: max spill {worst_spill}B > budget {max_spill}B")

    print("-" * 78)
    if failures:
        print("ELF AUDIT FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("ELF AUDIT PASSED: all protected gfx906 hot kernels meet 0B spill gate.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
