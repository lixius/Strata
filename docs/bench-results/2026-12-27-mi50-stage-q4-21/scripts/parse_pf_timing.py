#!/usr/bin/env python3
"""Parse STRATA_PREFILL_TIMING=1 blocks and prompt_read_ms from engine logs."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path


def parse_log(path: Path) -> dict:
    txt = path.read_text(errors="replace")
    prompts = []
    for m in re.finditer(
        r"strata serve: prompt (\d+) tokens = (\d+) reused \+ (\d+) read in (\d+) ms \(([\d.]+) tok/s\).*?(\d+) generated in (\d+) ms \(([\d.]+) tok/s\)",
        txt,
    ):
        read_t = int(m.group(3))
        if read_t >= 10000:
            prompts.append({
                "prompt_tok": int(m.group(1)),
                "read_tok": read_t,
                "pp_ms": int(m.group(4)),
                "pp_tps": float(m.group(5)),
                "gen_tok": int(m.group(6)),
                "gen_ms": int(m.group(7)),
                "gen_tps": float(m.group(8)),
            })

    # Parse prefill timing breakdown blocks
    # Format: "strata prefill: 41443 tokens (chunked), gpu 14999 ms ..." followed by stage lines
    timings = []
    cur = None
    for line in txt.splitlines():
        mh = re.search(r"strata prefill:\s+(\d+)\s+tokens.*?gpu\s+(\d+)\s+ms.*?wall\s+(\d+)\s+ms", line)
        if mh:
            if cur is not None:
                timings.append(cur)
            cur = {"tokens": int(mh.group(1)), "gpu_ms": int(mh.group(2)), "wall_ms": int(mh.group(3)), "stages": {}}
            continue
        if cur is not None:
            ms = re.match(r"^\s{2,}(.+?)\s+(\d+)\s+ms\s+\(\s*([\d.]+)%\)", line)
            if ms:
                cur["stages"][ms.group(1).strip()] = {"ms": int(ms.group(2)), "pct": float(ms.group(3))}
            elif line.strip().startswith("strata ") and not line.strip().startswith("strata prefill:"):
                timings.append(cur)
                cur = None
    if cur is not None:
        timings.append(cur)

    # Also grab STRATA_SEL_OVERLAP lines if present
    overlap_lines = [l.strip() for l in txt.splitlines() if "selection overlap" in l]
    return {"prompts": prompts, "timings": timings, "overlap_lines": overlap_lines}


def main() -> int:
    out = {}
    for p in sys.argv[1:]:
        path = Path(p)
        out[path.stem] = parse_log(path)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
