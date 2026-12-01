#!/usr/bin/env python3
"""Safe runtime PowerPlay table (pp_table) tuner for AMD Instinct MI50 32GB (Vega 20).

Modifies /sys/class/drm/card0/device/pp_table in RAM ONLY (never flashes VBIOS;
reverts to factory VBIOS automatically on reboot). Requires kernel boot flag:
  amdgpu.ppfeaturemask=0xffffffff

Only patches verified ATOM_VEGA20_POWERPLAYTABLE (size=1730, fmt_rev=11) tables
after checking stock sentinel values at every target offset, and always saves a
stock backup before the first write.

Profiles (validated on MI50 32GB VBIOS 113-D1631711-100 with 0 RAS ECC errors):
  ultra    : SCLK 1850 MHz, HBM2 MCLK 1175 MHz (877 GB/s D2D), 275 W, 1050 mV cap
  balanced : SCLK 1800 MHz, HBM2 MCLK 1150 MHz (858 GB/s D2D), 260 W, 1050 mV cap
  stock    : Restore backed-up factory pp_table (1725 / 1000 MHz, 225 W, 1137.5 mV)
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

PROFILES = {
    "ultra":    {"sclk": 1850, "mclk": 1175, "power": 275, "max_vdd_qmv": 4200},  # 1050.0 mV
    "balanced": {"sclk": 1800, "mclk": 1150, "power": 260, "max_vdd_qmv": 4200},  # 1050.0 mV
}

# Verified offsets for ATOM_VEGA20_POWERPLAYTABLE (1730 B, fmt_rev=11, VBIOS 113-D1631711-100)
# Format: (offset, struct_fmt, field_name, expected_stock_value)
STOCK_FIELDS = [
    (0x016, "<H", "SmallPowerLimit1", 225),
    (0x018, "<H", "SmallPowerLimit2", 225),
    (0x01A, "<H", "BoostPowerLimit", 225),
    (0x027, "<I", "PowerSavingClockMax.0 (GFX)", 1725),
    (0x03B, "<I", "PowerSavingClockMax.5 (UCLK)", 1000),
    (0x1E6, "<H", "smcPPTable.SocketPowerLimitAc0", 225),
    (0x1F6, "<H", "smcPPTable.SocketPowerLimitDc", 225),
    (0x22A, "<H", "smcPPTable.MaxVoltageGfx (0.25mV)", 4550),
    (0x34A, "<H", "smcPPTable.FreqTableGfx.8", 1725),
    (0x39E, "<H", "smcPPTable.FreqTableUclk.2", 1000),
    (0x3A0, "<H", "smcPPTable.FreqTableUclk.3", 1000),
    (0x4F6, "<H", "smcPPTable.XgmiUclkFreq.0", 1000),
    (0x4F8, "<H", "smcPPTable.XgmiUclkFreq.1", 1000),
]


def verify_stock(buf: bytes) -> None:
    if len(buf) != 1730:
        raise RuntimeError(f"Unsupported pp_table size {len(buf)} (expected 1730 bytes for Vega20 MI50)")
    sz, fmt_rev, _ = struct.unpack_from("<HBB", buf, 0)
    if sz != 1730 or fmt_rev != 11:
        raise RuntimeError(f"Unsupported pp_table header size={sz}, fmt_rev={fmt_rev} (expected 1730, 11)")
    for off, fmt, name, expect in STOCK_FIELDS:
        got = struct.unpack_from(fmt, buf, off)[0]
        if got != expect:
            raise RuntimeError(f"Stock sentinel mismatch at 0x{off:03x} ({name}): got {got}, expected {expect}")


def patch_table(stock: bytes, profile: str) -> bytes:
    p = PROFILES[profile]
    out = bytearray(stock)
    values = {
        0x016: ("<H", p["power"]),
        0x018: ("<H", p["power"]),
        0x01A: ("<H", p["power"]),
        0x027: ("<I", p["sclk"]),
        0x03B: ("<I", p["mclk"]),
        0x1E6: ("<H", p["power"]),
        0x1F6: ("<H", p["power"]),
        0x22A: ("<H", p["max_vdd_qmv"]),
        0x34A: ("<H", p["sclk"]),
        0x39E: ("<H", p["mclk"]),
        0x3A0: ("<H", p["mclk"]),
        0x4F6: ("<H", p["mclk"]),
        0x4F8: ("<H", p["mclk"]),
    }
    for off, (fmt, val) in values.items():
        struct.pack_into(fmt, out, off, val)
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Safe runtime MI50 Vega20 pp_table tuner")
    ap.add_argument("--profile", choices=["ultra", "balanced", "stock"], default="ultra")
    ap.add_argument("--sysfs", default="/sys/class/drm/card0/device/pp_table")
    ap.add_argument("--backup", default=str(Path.home() / "mi50-rocm/mi50_stock_pp_table.bin"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sysfs = Path(args.sysfs)
    backup = Path(args.backup)

    if not backup.exists():
        cur = sysfs.read_bytes()
        verify_stock(cur)
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(cur)
        print(f"Saved factory MI50 pp_table backup to {backup} ({len(cur)} bytes)")

    stock = backup.read_bytes()
    verify_stock(stock)

    if args.profile == "stock":
        target = stock
        desc = "factory stock (SCLK 1725 / MCLK 1000 MHz, 225 W, 1137.5 mV)"
    else:
        target = patch_table(stock, args.profile)
        p = PROFILES[args.profile]
        desc = f"{args.profile} (SCLK {p['sclk']} / MCLK {p['mclk']} MHz, {p['power']} W, {p['max_vdd_qmv'] * 0.25:.1f} mV cap)"

    if args.dry_run:
        print(f"[dry-run] Would write {len(target)} bytes to {sysfs}: {desc}")
        return 0

    with open(sysfs, "wb") as f:
        f.write(target)
    print(f"Applied MI50 pp_table -> {desc}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"mi50-pptable error: {exc}", file=sys.stderr)
        raise SystemExit(1)
