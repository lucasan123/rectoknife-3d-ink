#!/usr/bin/env python3
"""Fetch ONLY the 128^3 9.366um Zarr chunks required for all 60,213 PHerc0841 PR#2877 points (+208vx margin).

Uses 8 parallel threads and caches each chunk as a compressed .npy file under
~/vesuvius-work/data/bench_pr2877_pherc0841/ct_chunks/c_{cz}_{cy}_{cx}.npy.
"""
import concurrent.futures
import json
import os
import time
from pathlib import Path

import fsspec
import numpy as np
import zarr

BENCH_DIR = Path(os.path.expanduser("~/vesuvius-work/data/bench_pr2877_pherc0841"))
CHUNK_DIR = BENCH_DIR / "ct_chunks"
VOL_URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr/0"
SEGMENTS = (
    "20260220213127-w00",
    "20260220214732-auto_grown_20260220144552896",
    "20260221022814-auto_grown_20260220174252405",
)


def main():
    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    vol = zarr.open(fsspec.get_mapper(VOL_URL), mode="r")
    Z, Y, X = vol.shape
    CZ, CY, CX = vol.chunks
    print(f"PHerc0841 9.366um Zarr: shape={vol.shape}, chunks={vol.chunks}, dtype={vol.dtype}", flush=True)

    # Collect every active 192^3 sliding-window crop (stride 96) needed to cover all 60,213 pts +- 12vx,
    # and determine the exact set of Zarr chunks needed!
    all_pts = []
    for seg in SEGMENTS:
        d = np.load(BENCH_DIR / f"points_{seg}.npz")
        xyz = d["xyz9"]  # (x, y, z)
        all_pts.append(np.stack([xyz[:, 2], xyz[:, 1], xyz[:, 0]], axis=-1))
    pts = np.concatenate(all_pts, axis=0)  # (60213, 3) zyx
    print(f"Loaded {len(pts):,} exact benchmark points.", flush=True)

    # Exact set of chunks touched by active 192^3 (stride 96) sliding-window crops covering all pts +- 6vx
    cs, stride = 192, 96
    lo = (np.floor((pts.min(axis=0) - 6 - cs) / stride).astype(int)) * stride
    hi = np.ceil(pts.max(axis=0) + 6).astype(int)
    zs = list(range(max(0, int(lo[0])), int(hi[0]) + 1, stride))
    ys = list(range(max(0, int(lo[1])), int(hi[1]) + 1, stride))
    xs = list(range(max(0, int(lo[2])), int(hi[2]) + 1, stride))
    pz, py, px = pts[:, 0], pts[:, 1], pts[:, 2]
    needed = set()
    n_crops = 0
    for z0 in zs:
        mz = (pz >= z0 - 6) & (pz <= z0 + cs + 6)
        if not mz.any():
            continue
        py_z, px_z = py[mz], px[mz]
        for y0 in ys:
            my = (py_z >= y0 - 6) & (py_z <= y0 + cs + 6)
            if not my.any():
                continue
            px_zy = px_z[my]
            for x0 in xs:
                if ((px_zy >= x0 - 6) & (px_zy <= x0 + cs + 6)).any():
                    n_crops += 1
                    for cz in range(max(0, z0 // CZ), min((Z - 1) // CZ, (z0 + cs - 1) // CZ) + 1):
                        for cy in range(max(0, y0 // CY), min((Y - 1) // CY, (y0 + cs - 1) // CY) + 1):
                            for cx in range(max(0, x0 // CX), min((X - 1) // CX, (x0 + cs - 1) // CX) + 1):
                                needed.add((cz, cy, cx))
    print(f"Active 192^3 (stride 96) crops: {n_crops}", flush=True)

    needed = sorted(needed)
    est_mb = len(needed) * CZ * CY * CX / 1e6
    print(f"Unique {CZ}x{CY}x{CX} chunks needed: {len(needed)} (~{est_mb:.0f} MB uncompressed)", flush=True)

    todo = [c for c in needed if not (CHUNK_DIR / f"c_{c[0]}_{c[1]}_{c[2]}.npy").is_file()]
    print(f"Already cached: {len(needed) - len(todo)} | To fetch: {len(todo)}", flush=True)

    def fetch_one(c):
        cz, cy, cx = c
        out = CHUNK_DIR / f"c_{cz}_{cy}_{cx}.npy"
        z0, z1 = cz * CZ, min(Z, (cz + 1) * CZ)
        y0, y1 = cy * CY, min(Y, (cy + 1) * CY)
        x0, x1 = cx * CX, min(X, (cx + 1) * CX)
        for attempt in range(5):
            try:
                arr = np.asarray(vol[z0:z1, y0:y1, x0:x1], dtype=np.uint8)
                tmp = out.with_suffix(".tmp.npy")
                np.save(tmp, arr)
                tmp.replace(out)
                return True
            except Exception as e:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))

    t0 = time.time()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for _ in ex.map(fetch_one, todo):
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"  fetched {done}/{len(todo)} chunks ({time.time()-t0:.1f}s)", flush=True)

    (BENCH_DIR / "sparse_chunks_meta.json").write_text(json.dumps({
        "volume_shape_zyx": [int(Z), int(Y), int(X)],
        "chunk_shape_zyx": [int(CZ), int(CY), int(CX)],
        "n_chunks": len(needed),
        "total_points": int(len(pts)),
        "segments": list(SEGMENTS),
    }, indent=2))
    print(f"DONE! Cached {len(needed)} sparse chunks in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
