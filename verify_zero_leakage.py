"""
Standalone Zero-Leakage Audit CLI for Vesuvius Challenge 2027 ($150k 3D Ink Detection Prize).

Verifies that EVERY single training block in `training_manifest_17scrolls.jsonl` lies
strictly outside the reserved highest-z third `[floor(2*Z/3), Z)` of all 13 Grand Prize scrolls
with an additional safety margin (default: 64 voxels), and strictly excludes all 3 held-out
zero-shot validation scrolls (`PHerc0841`, `PHerc0306B`, `PHerc0343`).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from reserved_regions import ELIGIBLE_SCROLLS, HELD_OUT_VAL_SCROLLS, verify_manifest_zero_leakage


def main() -> None:
    p = argparse.ArgumentParser(description="Verify zero overlap with all 13 reserved regions.")
    p.add_argument(
        "--manifest",
        type=str,
        default=str(Path(__file__).resolve().parent / "manifests/training_manifest_26scrolls.jsonl"),
    )
    p.add_argument("--safety-margin", type=int, default=64)
    args = p.parse_args()

    res = verify_manifest_zero_leakage(args.manifest, safety_margin=args.safety_margin)
    counts = Counter()
    max_z_by_scroll = {}
    min_z_by_scroll = {}
    hi_ink_by_scroll = Counter()
    with open(args.manifest, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            sc = row["scroll"]
            assert sc not in HELD_OUT_VAL_SCROLLS, f"Held-out val scroll leaked: {sc}"
            counts[sc] += 1
            z0 = int(row["z0"])
            z1 = int(row["z1"])
            max_z_by_scroll[sc] = max(max_z_by_scroll.get(sc, 0), z1)
            min_z_by_scroll[sc] = min(min_z_by_scroll.get(sc, 10**9), z0)
            hi_ink_by_scroll[sc] += int(row.get("high_ink_voxels", 0))

    print(f"Manifest: {args.manifest}")
    print(f"Total training blocks: {sum(counts.values())} across {len(counts)} scrolls")
    print(f"Total high-ink supervised voxels: {sum(hi_ink_by_scroll.values()):,}")
    print(f"Safety margin enforced: {args.safety_margin} voxels below reserved_z_start\n")
    print(f"{'Scroll':<12} {'Blocks':>6} {'Z range':>15} {'Reserved z_start':>17} {'Headroom (vx)':>14} {'High-ink vx':>13}")
    print("-" * 82)
    for sc in sorted(counts):
        zr = f"[{min_z_by_scroll[sc]}, {max_z_by_scroll[sc]})"
        if sc in ELIGIBLE_SCROLLS:
            rz = ELIGIBLE_SCROLLS[sc].reserved_z_start
            headroom = rz - max_z_by_scroll[sc]
            assert headroom >= args.safety_margin
            print(f"{sc:<12} {counts[sc]:>6} {zr:>15} {rz:>17} {headroom:>14} {hi_ink_by_scroll[sc]:>13,}")
        else:
            print(f"{sc:<12} {counts[sc]:>6} {zr:>15} {'(non-GP13)':>17} {'N/A':>14} {hi_ink_by_scroll[sc]:>13,}")
    print("\nAUDIT RESULT:", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
