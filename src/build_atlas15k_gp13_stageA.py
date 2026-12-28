"""
Phase 2 Stage A (CPU + S3 only — zero GPU contention):
Fetch strictly zero-leakage 256^3 CT blocks + exact overlapping ATLAS-15k (rev fabd0c5)
recto surface meshes across ALL 10 remaining Grand Prize evaluation scrolls:
  PHerc0125, PHerc0191, PHerc0257, PHerc0268, PHerc0358,
  PHerc0813, PHerc0826, PHerc1203, PHerc1218, PHerc1545

Every single block is strictly enforced with `assert_crop_allowed_for_training(scroll, z0, z1, safety_margin=64)`.
Stage B will run allowed 2D teachers (`reader-v4.pth` + `reader-v3.pth`, both directions) on the
17-slice surface volumes sampled directly from these local CT blocks and rasterize multi-wrap
3D targets (`targets_mmap.npy`)!
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reserved_regions import (
    ELIGIBLE_SCROLLS,
    assert_crop_allowed_for_training,
    is_crop_allowed_for_training,
)

BASE_HF = "https://huggingface.co/datasets/Qualzz20/ATLAS-15k/resolve/fabd0c5/data"
BLOCK_SIZE = 256
CHUNK_ALIGN = 128

# Target 256^3 block count for each of the 10 remaining GP-13 scrolls
# (PHerc0800, PHerc1447, PHerc0211 are already in Phase 1!)
TARGET_GP10_QUOTAS = {
    "PHerc0358": 10,  # First Letters winner scroll — confirmed ink!
    "PHerc0125": 10,
    "PHerc0813": 8,
    "PHerc0826": 8,
    "PHerc1203": 8,
    "PHerc1218": 8,
    "PHerc1545": 8,
    "PHerc0191": 6,
    "PHerc0257": 6,
    "PHerc0268": 2,   # Only 3 allowed patches in ATLAS-15k
}


def main() -> None:
    t0 = time.time()
    idx_path = Path.home() / "vesuvius-work/data/atlas15k_allowed_index.parquet"
    df = pd.read_parquet(idx_path)
    df = df[df["scroll"].isin(TARGET_GP10_QUOTAS.keys())].copy()
    print(f"Loaded {len(df)} strictly-allowed ATLAS-15k patches across {df['scroll'].nunique()} remaining GP scrolls.")

    out_root = Path.home() / "vesuvius-work/data/blocks_atlas15k_gp13"
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Select best spatially diverse multi-patch 256^3 blocks per scroll
    selected_blocks: List[dict] = []
    needed_shards = set()
    needed_patch_ids = set()

    for sc, quota in TARGET_GP10_QUOTAS.items():
        sdf = df[df["scroll"] == sc]
        if len(sdf) == 0:
            continue
        scan_url = str(sdf.iloc[0]["scan"])
        # Open zarr shape once
        arr_meta = zarr.open(fsspec.get_mapper(scan_url), mode="r")
        Z, Y, X = (int(v) for v in arr_meta.shape)

        # Score candidate chunk-aligned 256^3 blocks by total patch area & patch count overlapping them
        cand_map: Dict[Tuple[int, int, int], List[Tuple[str, int, float]]] = {}
        for row in sdf.itertuples(index=False):
            bmin = row.box_min_xyz
            bmax = row.box_max_xyz
            cx = 0.5 * (float(bmin[0]) + float(bmax[0]))
            cy = 0.5 * (float(bmin[1]) + float(bmax[1]))
            cz = 0.5 * (float(bmin[2]) + float(bmax[2]))
            z0 = int(round((cz - BLOCK_SIZE * 0.5) / CHUNK_ALIGN)) * CHUNK_ALIGN
            y0 = int(round((cy - BLOCK_SIZE * 0.5) / CHUNK_ALIGN)) * CHUNK_ALIGN
            x0 = int(round((cx - BLOCK_SIZE * 0.5) / CHUNK_ALIGN)) * CHUNK_ALIGN
            if z0 < 0 or y0 < 0 or x0 < 0 or z0 + BLOCK_SIZE > Z or y0 + BLOCK_SIZE > Y or x0 + BLOCK_SIZE > X:
                continue
            if not is_crop_allowed_for_training(sc, z0, z0 + BLOCK_SIZE, safety_margin=64):
                continue
            cand_map.setdefault((z0, y0, x0), []).append((str(row.id), int(row.shard), float(row.area_cm2)))

        # Sort candidate blocks by number of patches (multi-wrap density!) then total area
        ranked = sorted(
            cand_map.items(),
            key=lambda kv: (len(kv[1]), sum(a for _, _, a in kv[1])),
            reverse=True,
        )
        chosen = []
        for (z0, y0, x0), plist in ranked:
            if len(chosen) >= quota:
                break
            # Enforce spatial separation across the scroll so we cover diverse Z/regions!
            if any(abs(z0 - c["z0"]) < 256 and abs(y0 - c["y0"]) < 256 and abs(x0 - c["x0"]) < 256 for c in chosen):
                continue
            # Also find ALL strictly-allowed patches of this scroll whose bbox intersects [z0,z0+256)x...
            z1, y1, x1 = z0 + BLOCK_SIZE, y0 + BLOCK_SIZE, x0 + BLOCK_SIZE
            assert_crop_allowed_for_training(sc, z0, z1, safety_margin=64)
            hit_ids = []
            hit_shards = set()
            for row in sdf.itertuples(index=False):
                bmin, bmax = row.box_min_xyz, row.box_max_xyz
                if (
                    float(bmax[2]) >= z0 - 8 and float(bmin[2]) <= z1 + 8
                    and float(bmax[1]) >= y0 - 8 and float(bmin[1]) <= y1 + 8
                    and float(bmax[0]) >= x0 - 8 and float(bmin[0]) <= x1 + 8
                ):
                    hit_ids.append(str(row.id))
                    hit_shards.add(int(row.shard))
            if not hit_ids:
                continue
            bid = f"{sc}_atlas_{len(chosen):02d}_z{z0}_y{y0}_x{x0}"
            rec = {
                "block_id": bid,
                "scroll": sc,
                "scan_url": scan_url,
                "z0": z0, "y0": y0, "x0": x0,
                "z1": z1, "y1": y1, "x1": x1,
                "patch_ids": hit_ids,
                "shards": sorted(hit_shards),
            }
            chosen.append(rec)
            needed_shards.update(hit_shards)
            needed_patch_ids.update(hit_ids)

        selected_blocks.extend(chosen)
        avg_p = sum(len(c["patch_ids"]) for c in chosen) / max(len(chosen), 1)
        print(f"  {sc:<10}: selected {len(chosen):2d} blocks (avg {avg_p:.1f} overlapping ATLAS patches/block, max_z={max((c['z1'] for c in chosen), default=0)} < cutoff {ELIGIBLE_SCROLLS[sc].reserved_z_start})")

    print(f"\nTotal GP-10 blocks: {len(selected_blocks)}, unique ATLAS patches needed: {len(needed_patch_ids)} across shards {sorted(needed_shards)}")

    # 2. Fetch x, y, z geometry ONLY for needed_patch_ids from the required parquet shards
    patch_geom: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    def load_shard_geom(sh_idx: int):
        url = f"{BASE_HF}/train-{sh_idx:05d}-of-00018.parquet"
        local = {}
        with fsspec.open(url, "rb") as f:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                id_col = pf.read_row_group(rg, columns=["id"]).column("id").to_pylist()
                want_pos = [i for i, pid in enumerate(id_col) if pid in needed_patch_ids]
                if not want_pos:
                    continue
                tbl = pf.read_row_group(rg, columns=["id", "x", "y", "z"]).take(want_pos)
                ids = tbl.column("id").to_pylist()
                xs = tbl.column("x").to_pylist()
                ys = tbl.column("y").to_pylist()
                zs = tbl.column("z").to_pylist()
                for pid, gx, gy, gz in zip(ids, xs, ys, zs):
                    local[pid] = (
                        np.asarray(gx, dtype=np.float32),
                        np.asarray(gy, dtype=np.float32),
                        np.asarray(gz, dtype=np.float32),
                    )
        print(f"  loaded {len(local)} patch geometries from shard {sh_idx}", flush=True)
        return local

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        for res_d in ex.map(load_shard_geom, sorted(needed_shards)):
            patch_geom.update(res_d)
    print(f"Loaded {len(patch_geom)}/{len(needed_patch_ids)} ATLAS patch grids in {time.time()-t0:.1f}s")

    # 3. Stream CT 256^3 blocks from S3 and save alongside intersecting patch geometries
    def fetch_save_block(rec: dict):
        bid = rec["block_id"]
        bdir = out_root / bid
        bdir.mkdir(parents=True, exist_ok=True)
        ct_path = bdir / "ct.npy"
        geom_path = bdir / "atlas_patches.npz"
        meta_path = bdir / "meta.json"
        if ct_path.exists() and geom_path.exists() and meta_path.exists():
            return bid

        assert_crop_allowed_for_training(rec["scroll"], rec["z0"], rec["z1"], safety_margin=64)
        arr = zarr.open(fsspec.get_mapper(rec["scan_url"]), mode="r")
        ct = np.asarray(
            arr[rec["z0"] : rec["z1"], rec["y0"] : rec["y1"], rec["x0"] : rec["x1"]],
            dtype=np.uint8,
        )
        np.save(ct_path, ct)
        save_g = {}
        kept_ids = []
        for i, pid in enumerate(rec["patch_ids"]):
            if pid not in patch_geom:
                continue
            gx, gy, gz = patch_geom[pid]
            save_g[f"p{i}_x"] = gx
            save_g[f"p{i}_y"] = gy
            save_g[f"p{i}_z"] = gz
            kept_ids.append(pid)
        np.savez_compressed(geom_path, **save_g)
        rec_out = dict(rec)
        rec_out["kept_patch_ids"] = kept_ids
        rec_out["ct_nonzero_frac"] = round(float((ct > 0).mean()), 4)
        meta_path.write_text(json.dumps(rec_out, indent=2))
        return bid

    t_s3 = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for bid in ex.map(fetch_save_block, selected_blocks):
            done += 1
            if done % 10 == 0 or done == len(selected_blocks):
                print(f"  fetched {done}/{len(selected_blocks)} GP-10 CT blocks ({time.time()-t_s3:.1f}s)", flush=True)

    (out_root / "atlas_stageA_index.json").write_text(json.dumps(selected_blocks, indent=2))
    print(f"STAGE A DONE: {len(selected_blocks)} GP-10 blocks ready in {time.time()-t0:.1f}s -> {out_root}")


if __name__ == "__main__":
    main()
