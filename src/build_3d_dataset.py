"""
Fast, parallel, strictly zero-leakage 3D CT block builder for Vesuvius 3D Ink Detection ($150k).

Builds:
1. Held-out zero-shot validation pack (`~/vesuvius-work/data/blocks_val/`):
   12 chunk-aligned 256^3 blocks across 3 UNSEEN scrolls:
   - PHerc0841_w00 (6 blocks: 4 ink-rich + 2 low-ink, with 2.4um gold + reader-v4 + reader-v3 + ink9um)
   - PHerc0306B_w074 (3 blocks: 2 ink-rich + 1 low-ink)
   - PHerc0343_w047_w048 (3 blocks: 2 ink-rich + 1 low-ink)
2. Multi-scroll strictly legal training pack (`~/vesuvius-work/data/blocks_train/`):
   140 chunk-aligned 256^3 blocks across 7 legal scrolls (PHerc0139, PHerc0009B, PHerc0500P2,
   PHerc0814, plus lower-2/3 of PHerc0800, PHerc1447, PHerc0211), rasterizing ALL overlapping
   wraps per block simultaneously into sharp recto ink + hard off-recto anti-bleed-through +
   3D recto surface + unit normal targets.

Every single training block is guarded by `assert_crop_allowed_for_training(scroll, z0, z1, safety_margin=64)`
and recorded in `training_manifest.jsonl`.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import fsspec
import numpy as np
import tifffile
import torch
import torch.nn.functional as F
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reserved_regions import (
    assert_crop_allowed_for_training,
    is_crop_allowed_for_training,
    verify_manifest_zero_leakage,
)
from tifxyz_io import (
    TifxyzMesh,
    UmbilicusCurve,
    compute_surface_normals_zyx,
    load_tifxyz,
    rasterize_sheet_supervision_3d,
)

S3_HTTP = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
BLOCK_SIZE = 256
CHUNK_ALIGN = 128


def calibrate_2um(arr_u8: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Area-downsample high-res 2.2-2.4um ink TIFF to native 9um mesh shape and rescale [0.12, 0.92] -> [0, 1]."""
    t = torch.from_numpy(arr_u8.astype(np.float32))[None, None]
    out = F.interpolate(t, size=target_hw, mode="area")[0, 0].numpy()
    return np.clip((out / 255.0 - 0.12) / 0.80, 0.0, 1.0).astype(np.float32)


def calibrate_9um_reader(arr_u8: np.ndarray, target_hw: Tuple[int, int]) -> np.ndarray:
    """Official ink_9um / reader-v3 / reader-v4 rescaling: (p - 0.25) / 0.50 -> [0, 1]."""
    f = arr_u8.astype(np.float32)
    if f.shape[:2] != target_hw:
        f = F.interpolate(torch.from_numpy(f)[None, None], size=target_hw, mode="area")[0, 0].numpy()
    return np.clip((f / 255.0 - 0.25) / 0.50, 0.0, 1.0).astype(np.float32)


@dataclass
class LoadedSegment:
    scroll: str
    segment: str
    volume_zarr: str
    mesh: TifxyzMesh
    bbox_zyx: Tuple[float, float, float, float, float, float]
    ink_2d: np.ndarray  # float32 (H9, W9) in [0, 1]
    source_tag: str
    umbilicus: Optional[UmbilicusCurve] = None


def load_scroll_segments(entries: List[dict], umb: Optional[UmbilicusCurve]) -> List[LoadedSegment]:
    loaded = []
    for e in entries:
        mesh = load_tifxyz(e["mesh_dir"])
        H9, W9 = mesh.full_shape
        ink_files = e["ink_files"]
        parts = []
        tags = []
        if "ink_2um" in ink_files and Path(ink_files["ink_2um"]).exists():
            g2 = calibrate_2um(tifffile.imread(ink_files["ink_2um"]), (H9, W9))
            parts.append((0.65 if "ink_v4" in ink_files else 1.0, g2))
            tags.append("2um")
        if "ink_v4" in ink_files and Path(ink_files["ink_v4"]).exists():
            v4 = calibrate_9um_reader(tifffile.imread(ink_files["ink_v4"]), (H9, W9))
            w = 0.35 if "ink_2um" in ink_files else (0.55 if "ink_v3" in ink_files else 1.0)
            parts.append((w, v4))
            tags.append("v4")
        if "ink_v3" in ink_files and Path(ink_files["ink_v3"]).exists() and "ink_2um" not in ink_files:
            v3 = calibrate_9um_reader(tifffile.imread(ink_files["ink_v3"]), (H9, W9))
            w = 0.45 if "ink_v4" in ink_files else 1.0
            parts.append((w, v3))
            tags.append("v3")
        if not parts:
            continue
        wsum = sum(w for w, _ in parts)
        ink_2d = sum(w * arr for w, arr in parts) / wsum
        loaded.append(
            LoadedSegment(
                scroll=e["scroll"],
                segment=e["segment"],
                volume_zarr=e["volume_zarr"],
                mesh=mesh,
                bbox_zyx=mesh.bbox_zyx(),
                ink_2d=ink_2d.astype(np.float32),
                source_tag="+".join(tags),
                umbilicus=umb,
            )
        )
    return loaded


def select_candidate_blocks_for_scroll(
    scroll: str,
    segs: List[LoadedSegment],
    vol_shape: Tuple[int, int, int],
    n_ink_rich: int,
    n_low_ink: int,
    enforce_train_rules: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> List[Tuple[int, int, int, float, str]]:
    """Find chunk-aligned (z0, y0, x0) 256^3 block origins covering ink-rich & low-ink regions."""
    if rng is None:
        rng = np.random.default_rng(42)
    Z, Y, X = vol_shape
    # Map each unique aligned block origin -> max ink density across segments touching it
    block_stats: Dict[Tuple[int, int, int], List[float]] = {}

    for seg in segs:
        H9, W9 = seg.ink_2d.shape
        # Subsample mesh grid every 64 pixels (~0.6 mm) to discover candidate tiles fast
        stride = 64
        zyx_s, val_s = seg.mesh.interpolate_window(0, H9, 0, W9, stride=stride)
        hs, ws = val_s.shape
        for gy in range(1, hs - 1):
            for gx in range(1, ws - 1):
                if not val_s[gy, gx]:
                    continue
                pz, py, px = zyx_s[gy, gx]
                z0 = int(round((pz - BLOCK_SIZE * 0.5) / CHUNK_ALIGN)) * CHUNK_ALIGN
                y0 = int(round((py - BLOCK_SIZE * 0.5) / CHUNK_ALIGN)) * CHUNK_ALIGN
                x0 = int(round((px - BLOCK_SIZE * 0.5) / CHUNK_ALIGN)) * CHUNK_ALIGN
                if z0 < 0 or y0 < 0 or x0 < 0 or z0 + BLOCK_SIZE > Z or y0 + BLOCK_SIZE > Y or x0 + BLOCK_SIZE > X:
                    continue
                if enforce_train_rules and not is_crop_allowed_for_training(
                    scroll, z0, z0 + BLOCK_SIZE, safety_margin=64
                ):
                    continue
                # Measure local ink score in a 128x128 2D neighborhood
                fy0 = max(0, gy * stride - 64)
                fy1 = min(H9, gy * stride + 64)
                fx0 = max(0, gx * stride - 64)
                fx1 = min(W9, gx * stride + 64)
                patch = seg.ink_2d[fy0:fy1, fx0:fx1]
                # Score combines high-ink fraction (>0.35) and mean intensity
                score = float((patch > 0.35).mean() * 2.0 + patch.mean())
                key = (z0, y0, x0)
                block_stats.setdefault(key, []).append(score)

    if not block_stats:
        return []

    scored = [(k, max(v), len(v)) for k, v in block_stats.items()]

    # Greedy spatially diverse selection: prefer non-overlapping or well-spaced blocks
    def pick_diverse(cands: List[Tuple[Tuple[int, int, int], float, int]], n_want: int, min_dist: float, kind: str, already: List[Tuple[int, int, int]]) -> List[Tuple[int, int, int, float, str]]:
        chosen = []
        for (z0, y0, x0), sc, _cnt in cands:
            if len(chosen) >= n_want:
                break
            ok = True
            for az, ay, ax in already:
                if abs(z0 - az) < min_dist and abs(y0 - ay) < min_dist and abs(x0 - ax) < min_dist:
                    ok = False
                    break
            if ok:
                chosen.append((z0, y0, x0, sc, kind))
                already.append((z0, y0, x0))
        return chosen

    already_pts: List[Tuple[int, int, int]] = []
    # Top ink-rich candidates (sort descending by score)
    rich_sorted = sorted(scored, key=lambda t: t[1], reverse=True)
    # Shuffle slightly among top pool so we don't cluster all blocks on one wrap
    top_pool = rich_sorted[: max(n_ink_rich * 6, 40)]
    chosen_rich = pick_diverse(top_pool, n_ink_rich, min_dist=192.0, kind="ink_rich", already=already_pts)
    if len(chosen_rich) < n_ink_rich:
        chosen_rich += pick_diverse(rich_sorted, n_ink_rich - len(chosen_rich), min_dist=128.0, kind="ink_rich", already=already_pts)

    # Low-ink hard-negative papyrus blocks (score near bottom 40% but valid papyrus sheet!)
    low_sorted = sorted(scored, key=lambda t: t[1])
    low_pool = low_sorted[: max(n_low_ink * 8, 40)]
    rng.shuffle(low_pool)
    chosen_low = pick_diverse(low_pool, n_low_ink, min_dist=192.0, kind="low_ink", already=already_pts)
    if len(chosen_low) < n_low_ink:
        chosen_low += pick_diverse(low_sorted, n_low_ink - len(chosen_low), min_dist=128.0, kind="low_ink", already=already_pts)

    return chosen_rich + chosen_low


def rasterize_all_overlapping_segments(
    segs: List[LoadedSegment],
    z0: int,
    y0: int,
    x0: int,
    block_size: int = BLOCK_SIZE,
) -> Tuple[Dict[str, np.ndarray], List[str]]:
    """Rasterize ALL loaded segments intersecting [z0, z0+B) x [y0, y0+B) x [x0, x0+B)."""
    B = block_size
    z1, y1, x1 = z0 + B, y0 + B, x0 + B

    ink_sum = np.zeros((B, B, B), dtype=np.float32)
    ink_wsum = np.zeros((B, B, B), dtype=np.float32)
    ink_mask = np.zeros((B, B, B), dtype=np.float32)
    surf_occ = np.zeros((B, B, B), dtype=np.bool_)
    norm_sum = np.zeros((3, B, B, B), dtype=np.float32)
    off_neg = np.zeros((B, B, B), dtype=np.bool_)
    hit_segs = []

    pad = 12.0
    for seg in segs:
        bz0, by0, bx0, bz1, by1, bx1 = seg.bbox_zyx
        if bz1 < z0 - pad or bz0 > z1 + pad or by1 < y0 - pad or by0 > y1 + pad or bx1 < x0 - pad or bx0 > x1 + pad:
            continue
        # Coarse check on stored tifxyz nodes
        m = seg.mesh
        in_coarse = (
            m.valid
            & (m.z >= z0 - 28) & (m.z <= z1 + 28)
            & (m.y >= y0 - 28) & (m.y <= y1 + 28)
            & (m.x >= x0 - 28) & (m.x <= x1 + 28)
        )
        if not np.any(in_coarse):
            continue
        rows = np.flatnonzero(np.any(in_coarse, axis=1))
        cols = np.flatnonzero(np.any(in_coarse, axis=0))
        sy, sx = m.scale_yx
        H9, W9 = seg.ink_2d.shape
        fy0 = max(0, int(math.floor((rows[0] - 1) / sy)))
        fy1 = min(H9, int(math.ceil((rows[-1] + 2) / sy)))
        fx0 = max(0, int(math.floor((cols[0] - 1) / sx)))
        fx1 = min(W9, int(math.ceil((cols[-1] + 2) / sx)))
        if fy1 <= fy0 or fx1 <= fx0:
            continue

        zyx_w, val_w = m.interpolate_window(fy0, fy1, fx0, fx1, stride=1)
        if not np.any(val_w):
            continue
        nrm_w = compute_surface_normals_zyx(zyx_w, val_w, umbilicus=seg.umbilicus)
        ink_w = seg.ink_2d[fy0:fy1, fx0:fx1]

        res = rasterize_sheet_supervision_3d(
            crop_shape=(B, B, B),
            crop_origin_zyx=(z0, y0, x0),
            sheet_zyx=zyx_w,
            sheet_normals=nrm_w,
            sheet_valid=val_w,
            ink_2d=ink_w,
        )
        if np.any(res["ink_mask"] > 0):
            hit_segs.append(seg.segment)
            w = res["ink_mask"]
            ink_sum += res["ink_target"] * w
            ink_wsum += w
            ink_mask = np.maximum(ink_mask, w)
            surf_occ |= (res["surface_target"] > 0.5)
            norm_sum += res["normal_target"] * (res["surface_target"] > 0.5)[None]
            off_neg |= res["off_recto_neg_mask"]

    # Crucial: NEVER mark ANY annotated recto voxel from ANY overlapping wrap as off-recto negative!
    recto_any = ink_mask > 0
    off_neg &= ~recto_any

    ink_target = np.where(ink_wsum > 0, ink_sum / np.maximum(ink_wsum, 1e-6), 0.0).astype(np.float32)
    nlen = np.sqrt(np.sum(norm_sum ** 2, axis=0, keepdims=True))
    normal_target = np.where(nlen > 1e-6, norm_sum / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)

    return (
        {
            "ink_target": ink_target,
            "ink_mask": ink_mask,
            "surface_target": surf_occ.astype(np.float32),
            "normal_target": normal_target,
            "off_recto_neg_mask": off_neg,
        },
        hit_segs,
    )


def fetch_ct_block(volume_zarr: str, z0: int, y0: int, x0: int, B: int = BLOCK_SIZE) -> np.ndarray:
    url = f"{S3_HTTP}/{volume_zarr}/0"
    store = fsspec.get_mapper(url)
    arr = zarr.open(store, mode="r")
    return np.asarray(arr[z0 : z0 + B, y0 : y0 + B, x0 : x0 + B], dtype=np.uint8)


def build_validation_blocks() -> None:
    print("\n================ BUILDING HELD-OUT ZERO-SHOT VALIDATION BLOCKS ================")
    val_out = Path.home() / "vesuvius-work" / "data" / "blocks_val"
    val_out.mkdir(parents=True, exist_ok=True)
    val_specs = [
        (
            "PHerc0841",
            "PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr",
            Path.home() / "vesuvius-work/data/val/PHerc0841_w00",
            4,
            2,
        ),
        (
            "PHerc0306B",
            "PHerc0306B/volumes/20250521133212-8.640um-1.2m-116keV-masked.zarr",
            Path.home() / "vesuvius-work/data/val/PHerc0306B_w074",
            2,
            1,
        ),
        (
            "PHerc0343",
            "PHerc0343/volumes/20250521140437-8.640um-1.2m-116keV-masked.zarr",
            Path.home() / "vesuvius-work/data/val/PHerc0343_w047_w048",
            2,
            1,
        ),
    ]

    val_index = []
    for sc, vol_zarr, vdir, n_rich, n_low in val_specs:
        mesh = load_tifxyz(vdir / "mesh_9um")
        H9, W9 = mesh.full_shape
        ink_det = vdir / "ink_det"
        maps = {}
        for p in sorted(ink_det.glob("*.tif")):
            if "2.403um" in p.name or "2.399um" in p.name:
                maps["gold_2um"] = calibrate_2um(tifffile.imread(p), (H9, W9))
            elif "reader-v4" in p.name:
                maps["reader_v4"] = calibrate_9um_reader(tifffile.imread(p), (H9, W9))
            elif "reader-v3" in p.name:
                maps["reader_v3"] = calibrate_9um_reader(tifffile.imread(p), (H9, W9))
            elif "ink9um" in p.name:
                maps["ink9um"] = calibrate_9um_reader(tifffile.imread(p), (H9, W9))

        primary = maps.get("gold_2um", maps.get("reader_v4", maps["reader_v3"]))
        seg = LoadedSegment(
            scroll=sc,
            segment=vdir.name,
            volume_zarr=vol_zarr,
            mesh=mesh,
            bbox_zyx=mesh.bbox_zyx(),
            ink_2d=primary,
            source_tag="val",
        )
        # Inspect volume shape
        arr_meta = zarr.open(fsspec.get_mapper(f"{S3_HTTP}/{vol_zarr}/0"), mode="r")
        vol_shape = tuple(int(v) for v in arr_meta.shape)
        cands = select_candidate_blocks_for_scroll(
            sc, [seg], vol_shape, n_ink_rich=n_rich, n_low_ink=n_low, enforce_train_rules=False
        )
        print(f"  {sc}: selected {len(cands)} val blocks (shape={vol_shape})")

        def _fetch_and_save_val(idx_cand):
            idx, (z0, y0, x0, sc_val, kind) = idx_cand
            bid = f"{sc}_{idx:02d}_{kind}_z{z0}_y{y0}_x{x0}"
            bdir = val_out / bid
            bdir.mkdir(parents=True, exist_ok=True)
            ct_path = bdir / "ct.npy"
            if not ct_path.exists():
                ct = fetch_ct_block(vol_zarr, z0, y0, x0, BLOCK_SIZE)
                np.save(ct_path, ct)
            # Extract exact local 2D mesh window & comparison maps for instant eval!
            m = mesh
            in_c = (
                m.valid
                & (m.z >= z0 - 24) & (m.z <= z0 + BLOCK_SIZE + 24)
                & (m.y >= y0 - 24) & (m.y <= y0 + BLOCK_SIZE + 24)
                & (m.x >= x0 - 24) & (m.x <= x0 + BLOCK_SIZE + 24)
            )
            rows = np.flatnonzero(np.any(in_c, axis=1))
            cols = np.flatnonzero(np.any(in_c, axis=0))
            sy, sx = m.scale_yx
            fy0 = max(0, int(math.floor((rows[0] - 1) / sy)))
            fy1 = min(H9, int(math.ceil((rows[-1] + 2) / sy)))
            fx0 = max(0, int(math.floor((cols[0] - 1) / sx)))
            fx1 = min(W9, int(math.ceil((cols[-1] + 2) / sx)))
            zyx_w, val_w = m.interpolate_window(fy0, fy1, fx0, fx1, stride=1)
            nrm_w = compute_surface_normals_zyx(zyx_w, val_w)
            save_dict = {
                "sheet_zyx": zyx_w.astype(np.float32),
                "sheet_normals": nrm_w.astype(np.float32),
                "sheet_valid": val_w.astype(np.bool_),
            }
            for k, arr2d in maps.items():
                save_dict[k] = arr2d[fy0:fy1, fx0:fx1].astype(np.float32)
            np.savez_compressed(bdir / "val_sheet.npz", **save_dict)
            meta = {
                "block_id": bid,
                "scroll": sc,
                "volume_zarr": vol_zarr,
                "kind": kind,
                "score": round(sc_val, 4),
                "z0": z0,
                "y0": y0,
                "x0": x0,
                "z1": z0 + BLOCK_SIZE,
                "y1": y0 + BLOCK_SIZE,
                "x1": x0 + BLOCK_SIZE,
                "maps": list(maps.keys()),
                "sheet_shape": list(val_w.shape),
            }
            (bdir / "meta.json").write_text(json.dumps(meta, indent=2))
            return meta

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for meta in ex.map(_fetch_and_save_val, enumerate(cands)):
                val_index.append(meta)
                print(f"    saved val block {meta['block_id']} sheet={meta['sheet_shape']} maps={meta['maps']}")

    (val_out / "val_index.json").write_text(json.dumps(val_index, indent=2))
    print(f"VAL PACK DONE: {len(val_index)} blocks -> {val_out}")


def build_training_blocks() -> None:
    print("\n================ BUILDING STRICTLY ZERO-LEAKAGE 7-SCROLL TRAINING BLOCKS ================")
    man = json.loads((Path.home() / "vesuvius-work/data/train_segments/train_segments_manifest.json").read_text())
    train_out = Path.home() / "vesuvius-work" / "data" / "blocks_train"
    train_out.mkdir(parents=True, exist_ok=True)

    # Target (n_ink_rich, n_low_ink) per scroll -> 140 rich 256^3 blocks total!
    QUOTAS = {
        "PHerc0139": (24, 8),
        "PHerc0009B": (18, 6),
        "PHerc0500P2": (18, 6),
        "PHerc0814": (16, 6),
        "PHerc0800": (12, 4),
        "PHerc1447": (12, 4),
        "PHerc0211": (5, 1),
    }

    by_scroll: Dict[str, List[dict]] = {}
    for e in man:
        by_scroll.setdefault(e["scroll"], []).append(e)

    manifest_records = []
    t_all = time.time()

    for sc, (n_rich, n_low) in QUOTAS.items():
        entries = by_scroll.get(sc, [])
        if not entries:
            continue
        t_sc = time.time()
        umb_path = Path.home() / "vesuvius-work/data/umbilicus" / f"{sc}.json"
        umb = UmbilicusCurve.from_json(umb_path) if umb_path.exists() else None
        segs = load_scroll_segments(entries, umb)
        vol_zarr = segs[0].volume_zarr
        arr_meta = zarr.open(fsspec.get_mapper(f"{S3_HTTP}/{vol_zarr}/0"), mode="r")
        vol_shape = tuple(int(v) for v in arr_meta.shape)

        cands = select_candidate_blocks_for_scroll(
            sc, segs, vol_shape, n_ink_rich=n_rich, n_low_ink=n_low, enforce_train_rules=True
        )
        print(f"  [{sc}] loaded {len(segs)} segs (umb={umb is not None}), selected {len(cands)} blocks")

        def _build_one(idx_cand):
            idx, (z0, y0, x0, sc_val, kind) = idx_cand
            z1, y1, x1 = z0 + BLOCK_SIZE, y0 + BLOCK_SIZE, x0 + BLOCK_SIZE
            # HARD ZERO-LEAKAGE ASSERTION ON EVERY SINGLE BLOCK!
            assert_crop_allowed_for_training(sc, z0, z1, safety_margin=64)

            bid = f"{sc}_{idx:03d}_{kind}_z{z0}_y{y0}_x{x0}"
            bdir = train_out / bid
            bdir.mkdir(parents=True, exist_ok=True)
            ct_path = bdir / "ct.npy"
            tgt_path = bdir / "targets.npz"
            meta_path = bdir / "meta.json"
            if ct_path.exists() and tgt_path.exists() and meta_path.exists():
                return json.loads(meta_path.read_text())

            ct = fetch_ct_block(vol_zarr, z0, y0, x0, BLOCK_SIZE)
            targets, hit_segs = rasterize_all_overlapping_segments(segs, z0, y0, x0, BLOCK_SIZE)

            # Quantize cleanly for tiny, fast storage:
            # ink_target & ink_mask -> uint8 [0..255]; normal_target -> int8 [-127..127]
            ink_u8 = np.clip(np.rint(targets["ink_target"] * 255.0), 0, 255).astype(np.uint8)
            msk_u8 = np.clip(np.rint(targets["ink_mask"] * 255.0), 0, 255).astype(np.uint8)
            surf_u8 = (targets["surface_target"] > 0.5).astype(np.uint8)
            off_u8 = targets["off_recto_neg_mask"].astype(np.uint8)
            nrm_i8 = np.clip(np.rint(targets["normal_target"] * 127.0), -127, 127).astype(np.int8)

            np.save(ct_path, ct)
            np.savez_compressed(
                tgt_path,
                ink_target_u8=ink_u8,
                ink_mask_u8=msk_u8,
                surface_u8=surf_u8,
                off_recto_neg_u8=off_u8,
                normal_i8=nrm_i8,
            )
            sup_vox = int((msk_u8 > 0).sum())
            pos_vox = int(((msk_u8 > 0) & (ink_u8 >= 90)).sum())
            rec = {
                "block_id": bid,
                "scroll": sc,
                "volume_zarr": vol_zarr,
                "kind": kind,
                "z0": z0,
                "y0": y0,
                "x0": x0,
                "z1": z1,
                "y1": y1,
                "x1": x1,
                "has_umbilicus": umb is not None,
                "umb_angle_rad": round(umb.outward_angle_rad(z0 + 128, y0 + 128, x0 + 128), 5) if umb else None,
                "n_wraps_hit": len(hit_segs),
                "segments": hit_segs,
                "supervised_voxels": sup_vox,
                "high_ink_voxels": pos_vox,
                "ct_nonzero_frac": round(float((ct > 0).mean()), 4),
            }
            meta_path.write_text(json.dumps(rec, indent=2))
            return rec

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            recs = list(ex.map(_build_one, enumerate(cands)))
        manifest_records.extend(recs)
        tot_wraps = sum(r["n_wraps_hit"] for r in recs)
        tot_pos = sum(r["high_ink_voxels"] for r in recs)
        print(
            f"  [{sc}] DONE {len(recs)} blocks in {time.time()-t_sc:.1f}s "
            f"(avg wraps/block={tot_wraps/max(len(recs),1):.2f}, total high-ink vox={tot_pos:,})"
        )

    manifest_path = train_out / "training_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in manifest_records:
            f.write(json.dumps(r) + "\n")

    # MANDATORY POST-BUILD ZERO-LEAKAGE AUDIT!
    audit = verify_manifest_zero_leakage(manifest_path, safety_margin=64)
    print(f"\n=== ZERO-LEAKAGE MANIFEST AUDIT PASSED ({time.time()-t_all:.1f}s total) ===")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    build_validation_blocks()
    build_training_blocks()
