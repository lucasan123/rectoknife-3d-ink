"""
Strict anti-leakage guardrails for the Vesuvius Challenge 2027 3D Ink Detection Prize ($150k).

Verified live against ScrollPrize/villa/scrollprize.org/src/data/prizeEligibility.json
and public AWS S3 OME-Zarr metadata on 2026-12-26.

Rule: For each of the 13 eligible Grand Prize scrolls, the highest-z third of the original
8-9 um volume ([floor(2 * Z / 3), Z) at level 0 — same physical region in all scans)
is STRICTLY RESERVED and MUST NEVER be used for training, pretraining, distillation,
pseudo-labeling, or manual labeling.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple


@dataclass(frozen=True)
class EligibleScrollSpec:
    scroll: str
    original_volume_id: str
    shape_zyx: Tuple[int, int, int]
    reserved_z_start: int  # floor(2 * Z / 3)
    voxel_um: float


# Exact level-0 shapes verified from S3 .zarray metadata on 2026-12-26
ELIGIBLE_SCROLLS: Dict[str, EligibleScrollSpec] = {
    "PHerc0125": EligibleScrollSpec("PHerc0125", "20250821151825", (20840, 8387, 8387), 13893, 9.362),
    "PHerc0191": EligibleScrollSpec("PHerc0191", "20250821151635", (18977, 8387, 8387), 12651, 9.362),
    "PHerc0211": EligibleScrollSpec("PHerc0211", "20250821151803", (19416, 7948, 7948), 12944, 9.362),
    "PHerc0257": EligibleScrollSpec("PHerc0257", "20250821151750", (18872, 8388, 8388), 12581, 9.362),
    "PHerc0268": EligibleScrollSpec("PHerc0268", "20251110183117", (14833, 12145, 12145), 9888, 9.362),
    "PHerc0358": EligibleScrollSpec("PHerc0358", "20250821151737", (14744, 7783, 7783), 9829, 9.362),
    "PHerc0800": EligibleScrollSpec("PHerc0800", "20250521135224", (24298, 9867, 9867), 16198, 8.640),
    "PHerc0813": EligibleScrollSpec("PHerc0813", "20250821151723", (16993, 7947, 7947), 11328, 9.362),
    "PHerc0826": EligibleScrollSpec("PHerc0826", "20250821151701", (16920, 8169, 8169), 11280, 9.362),
    "PHerc1203": EligibleScrollSpec("PHerc1203", "20250820131727", (18977, 6844, 6844), 12651, 9.362),
    "PHerc1218": EligibleScrollSpec("PHerc1218", "20250521120456", (23247, 7593, 7593), 15498, 8.640),
    "PHerc1447": EligibleScrollSpec("PHerc1447", "20250521151220", (24297, 8343, 8343), 16198, 8.640),
    "PHerc1545": EligibleScrollSpec("PHerc1545", "20250821151648", (20961, 7506, 7506), 13974, 9.362),
}

# Scrolls strictly held out for unbiased zero-shot cross-scroll validation
HELD_OUT_VAL_SCROLLS = frozenset({"PHerc0841", "PHerc0306B", "PHerc0343"})

# Sanity-check our floor(2*Z/3) math at import time
for _sc, _spec in ELIGIBLE_SCROLLS.items():
    assert _spec.reserved_z_start == math.floor(2 * _spec.shape_zyx[0] / 3), f"Mismatch for {_sc}"


def normalize_scroll_name(name: str) -> str:
    s = name.strip().replace(".", "").replace(" ", "")
    for key in ELIGIBLE_SCROLLS:
        if key.lower() == s.lower():
            return key
    for key in HELD_OUT_VAL_SCROLLS:
        if key.lower() == s.lower():
            return key
    return name.strip()


def is_crop_allowed_for_training(
    scroll: str,
    z0: float,
    z1: float,
    *,
    safety_margin: int = 64,
    allow_val_scrolls: bool = False,
) -> bool:
    """Return True iff the entire [z0, z1) crop (plus safety_margin) is strictly legal for training."""
    sc = normalize_scroll_name(scroll)
    if not allow_val_scrolls and sc in HELD_OUT_VAL_SCROLLS:
        return False
    spec = ELIGIBLE_SCROLLS.get(sc)
    if spec is None:
        return True
    return (z1 + safety_margin) <= spec.reserved_z_start


def assert_crop_allowed_for_training(
    scroll: str,
    z0: float,
    z1: float,
    *,
    safety_margin: int = 64,
    allow_val_scrolls: bool = False,
) -> None:
    if not is_crop_allowed_for_training(
        scroll, z0, z1, safety_margin=safety_margin, allow_val_scrolls=allow_val_scrolls
    ):
        sc = normalize_scroll_name(scroll)
        spec = ELIGIBLE_SCROLLS.get(sc)
        cutoff = spec.reserved_z_start if spec else "HELD_OUT_VAL"
        raise ValueError(
            f"LEAKAGE BLOCKED: scroll={sc}, crop z=[{z0}, {z1}), safety_margin={safety_margin}, "
            f"reserved_z_start={cutoff}"
        )


def verify_manifest_zero_leakage(manifest_path: str | Path, safety_margin: int = 64) -> dict:
    """Audit a JSONL training manifest and assert every single record is strictly non-overlapping."""
    p = Path(manifest_path)
    total = 0
    by_scroll: Dict[str, dict] = {}
    with p.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            sc = normalize_scroll_name(rec["scroll"])
            z0, z1 = float(rec["z0"]), float(rec["z1"])
            assert_crop_allowed_for_training(sc, z0, z1, safety_margin=safety_margin)
            total += 1
            st = by_scroll.setdefault(sc, {"count": 0, "min_z": z0, "max_z": z1})
            st["count"] += 1
            st["min_z"] = min(st["min_z"], z0)
            st["max_z"] = max(st["max_z"], z1)
    return {"total_crops": total, "scrolls": by_scroll}
