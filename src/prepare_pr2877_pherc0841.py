#!/usr/bin/env python3
"""Download and verify the exact ScrollPrize/villa PR #2877 PHerc0841 9.366um benchmark (60,213 strict pts).

Zero vc_reader dependency: parses tifxyz directly with tifffile + meta.json, and fetches only the
minimal 9.366um OME-Zarr bounding box covering each segment's DEFAULT_TILES (+192vx margin for 192^3/256^3 crops).
"""
import json
import os
import urllib.request
from pathlib import Path

import fsspec
import numcodecs
import numpy as np
import tifffile
import zarr

BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841"
SCANS = {
    "2.403um": ("20260319124803", f"{BUCKET}/volumes/20260319124803-2.403um-0.2m-77keV-masked.zarr"),
    "9.366um": ("20250821151531", f"{BUCKET}/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr"),
}
SEGMENTS = (
    "20260220213127-w00",
    "20260220214732-auto_grown_20260220144552896",
    "20260221022814-auto_grown_20260220174252405",
)
LABELS = "ink-labels/2.403um-volume-20260319124803/20260918"
TILE = 104
DEFAULT_TILES = {
    "20260220213127-w00": [[312, 624], [416, 624], [520, 520]],
    "20260220214732-auto_grown_20260220144552896": [[520, 312], [156, 416]],
    "20260221022814-auto_grown_20260220174252405": [[208, 468]],
}
OUT_DIR = Path(os.path.expanduser("~/vesuvius-work/data/bench_pr2877_pherc0841"))


def download(url: str, dest: Path) -> Path:
    if not dest.is_file():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            f.write(r.read())
        tmp.replace(dest)
    return dest


def fetch_mesh(segment: str, scan: str) -> Path:
    stamp = segment.split("-")[0]
    vol_id = SCANS[scan][0]
    out = OUT_DIR / "meshes" / segment / f"mesh_{scan}.tifxyz"
    for name in ("meta.json", "x.tif", "y.tif", "z.tif"):
        download(f"{BUCKET}/segments/{segment}/mesh/{stamp}-on-{vol_id}-{scan}.tifxyz/{name}", out / name)
    return out


def read_tifxyz(mesh_dir: Path) -> tuple[np.ndarray, float]:
    meta = json.loads((mesh_dir / "meta.json").read_text())
    x = tifffile.imread(mesh_dir / "x.tif").astype(np.float64)
    y = tifffile.imread(mesh_dir / "y.tif").astype(np.float64)
    z = tifffile.imread(mesh_dir / "z.tif").astype(np.float64)
    xyz = np.stack([x, y, z], axis=-1)
    # vc_reader treats <= 0 or NaN or (x==0 & y==0 & z==0) or -1 as invalid
    valid = np.isfinite(xyz).all(-1) & ((x > 0) | (y > 0) | (z > 0)) & (z >= 0) & (x >= 0) & (y >= 0)
    xyz[~valid] = np.nan
    scale = float(meta["scale"][0])
    return xyz, scale


def bilinear(grid: np.ndarray, fy: np.ndarray, fx: np.ndarray) -> np.ndarray:
    H, W = grid.shape[:2]
    y0 = np.floor(fy).astype(np.int64)
    x0 = np.floor(fx).astype(np.int64)
    inside = (y0 >= 0) & (x0 >= 0) & (y0 + 1 < H) & (x0 + 1 < W)
    y0 = np.clip(y0, 0, H - 2)
    x0 = np.clip(x0, 0, W - 2)
    wy = (fy - y0)[..., None]
    wx = (fx - x0)[..., None]
    out = (
        grid[y0, x0] * (1 - wy) * (1 - wx)
        + grid[y0 + 1, x0] * wy * (1 - wx)
        + grid[y0, x0 + 1] * (1 - wy) * wx
        + grid[y0 + 1, x0 + 1] * wy * wx
    )
    out[~inside] = np.nan
    return out


def mesh_normals(xyz: np.ndarray) -> np.ndarray:
    n = np.cross(np.gradient(xyz, axis=1), np.gradient(xyz, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


def read_zarr3_sharded_2d(base_url: str) -> np.ndarray:
    """Pure-Python reader for 2D Zarr v3 sharding_indexed uint8 arrays (blosc inner chunks)."""
    meta = json.loads(urllib.request.urlopen(f"{base_url}/zarr.json", timeout=30).read())
    H, W = meta["shape"]
    sh_h, sh_w = meta["chunk_grid"]["configuration"]["chunk_shape"]
    sc_h, sc_w = meta["codecs"][0]["configuration"]["chunk_shape"]
    out = np.zeros((H, W), dtype=np.uint8)
    n_sh_y = (H + sh_h - 1) // sh_h
    n_sh_x = (W + sh_w - 1) // sh_w
    n_sc_y = sh_h // sc_h
    n_sc_x = sh_w // sc_w
    idx_bytes = n_sc_y * n_sc_x * 16 + 4  # (offset:u64, nbytes:u64) * N + crc32c
    for sy in range(n_sh_y):
        for sx in range(n_sh_x):
            url = f"{base_url}/c/{sy}/{sx}"
            try:
                raw = urllib.request.urlopen(url, timeout=60).read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    continue
                raise
            index = np.frombuffer(raw[-idx_bytes:-4], dtype="<u8").reshape(n_sc_y, n_sc_x, 2)
            for iy in range(n_sc_y):
                for ix in range(n_sc_x):
                    off, nb = int(index[iy, ix, 0]), int(index[iy, ix, 1])
                    if nb == 0 or off == (1 << 64) - 1:
                        continue
                    chunk = np.frombuffer(numcodecs.blosc.decompress(raw[off : off + nb]), dtype=np.uint8).reshape(sc_h, sc_w)
                    y0 = sy * sh_h + iy * sc_h
                    x0 = sx * sh_w + ix * sc_w
                    y1 = min(H, y0 + sc_h)
                    x1 = min(W, x0 + sc_w)
                    if y0 < H and x0 < W:
                        out[y0:y1, x0:x1] = chunk[: y1 - y0, : x1 - x0]
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total_pts = 0
    all_bboxes = []

    for seg in SEGMENTS:
        print(f"\n=== {seg} ===", flush=True)
        m24 = fetch_mesh(seg, "2.403um")
        m9 = fetch_mesh(seg, "9.366um")
        xyz24, scale24 = read_tifxyz(m24)
        xyz9, scale9 = read_tifxyz(m9)

        lbl_cache = OUT_DIR / "labels" / f"{seg}.npz"
        if lbl_cache.is_file():
            ld = np.load(lbl_cache)
            labels = {k: ld[k] for k in ("inklabels", "supervision", "validation")}
        else:
            lbl_cache.parent.mkdir(parents=True, exist_ok=True)
            labels = {}
            for k in ("inklabels", "supervision", "validation"):
                url = f"{BUCKET}/segments/{seg}/{LABELS}/{k}.zarr/0"
                labels[k] = read_zarr3_sharded_2d(url) > 0
            np.savez_compressed(lbl_cache, **labels)

        Hc, Wc = labels["inklabels"].shape
        H, W = xyz24.shape[:2]
        H9, W9 = xyz9.shape[:2]
        iy, ix = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
        cy = np.clip(np.rint(iy / scale24).astype(np.int64), 0, Hc - 1)
        cx = np.clip(np.rint(ix / scale24).astype(np.int64), 0, Wc - 1)
        g9y, g9x = (iy + 0.5) * (H9 / H) - 0.5, (ix + 0.5) * (W9 / W) - 0.5
        xyz9_on24 = bilinear(xyz9, g9y, g9x)
        defined = np.isfinite(xyz24).all(-1) & np.isfinite(xyz9_on24).all(-1)
        strict = labels["supervision"][cy, cx] & labels["validation"][cy, cx] & defined
        ink = labels["inklabels"][cy, cx]
        n9 = mesh_normals(xyz9_on24)

        tmask = np.zeros((H, W), dtype=bool)
        for ty, tx in DEFAULT_TILES[seg]:
            tmask[ty : ty + TILE, tx : tx + TILE] = True
        pts = strict & tmask & np.isfinite(n9).all(-1)
        n_pts = int(pts.sum())
        n_ink = int((pts & ink).sum())
        total_pts += n_pts
        coords = xyz9_on24[pts]
        # coords are (x, y, z) in tifxyz!
        x0, y0, z0 = np.floor(coords.min(axis=0)).astype(int)
        x1, y1, z1 = np.ceil(coords.max(axis=0)).astype(int)
        print(f"  strict_pts={n_pts:,} ink={n_ink:,} ({100*n_ink/max(1,n_pts):.1f}%)")
        print(f"  9.366um xyz bbox: z=[{z0},{z1}] y=[{y0},{y1}] x=[{x0},{x1}] (span dz={z1-z0} dy={y1-y0} dx={x1-x0})")
        all_bboxes.append((z0, y0, x0, z1, y1, x1))

        np.savez_compressed(
            OUT_DIR / f"points_{seg}.npz",
            xyz9=xyz9_on24[pts].astype(np.float32),
            normal9=n9[pts].astype(np.float32),
            ink=ink[pts].astype(np.uint8),
            grid_yx=np.argwhere(pts).astype(np.int32),
            grid_shape=np.array([H, W], dtype=np.int32),
        )

    print(f"\nTOTAL STRICT POINTS = {total_pts:,} (PR #2877 reference = 60,213)")
    gz0 = min(b[0] for b in all_bboxes)
    gy0 = min(b[1] for b in all_bboxes)
    gx0 = min(b[2] for b in all_bboxes)
    gz1 = max(b[3] for b in all_bboxes)
    gy1 = max(b[4] for b in all_bboxes)
    gx1 = max(b[5] for b in all_bboxes)
    # Add 128-voxel margin for clean 192^3/256^3 interior crop inference + +-4 normal offsets
    pad = 128
    vol = zarr.open(fsspec.get_mapper(f"{SCANS['9.366um'][1]}/0"), mode="r")
    Z, Y, X = vol.shape
    bz0, by0, bx0 = max(0, gz0 - pad), max(0, gy0 - pad), max(0, gx0 - pad)
    bz1, by1, bx1 = min(Z, gz1 + pad), min(Y, gy1 + pad), min(X, gx1 + pad)
    shape = (bz1 - bz0, by1 - by0, bx1 - bx0)
    mb = shape[0] * shape[1] * shape[2] / 1e6
    print(f"Global padded 9.366um CT subvolume: z=[{bz0},{bz1}] y=[{by0},{by1}] x=[{bx0},{bx1}] shape={shape} ({mb:.1f} MB)")
    ct_path = OUT_DIR / "ct_9um_padded.npy"
    meta_path = OUT_DIR / "ct_9um_padded_meta.json"
    if not ct_path.is_file():
        print("Fetching 9.366um CT subvolume from S3...", flush=True)
        ct = np.asarray(vol[bz0:bz1, by0:by1, bx0:bx1], dtype=np.uint8)
        np.save(ct_path, ct)
        meta_path.write_text(json.dumps({
            "origin_zyx": [bz0, by0, bx0],
            "shape_zyx": list(shape),
            "total_points": total_pts,
            "segments": list(SEGMENTS),
        }, indent=2))
        print(f"Saved {ct_path} ({ct.nbytes/1e6:.1f} MB)")
    else:
        print(f"Already cached: {ct_path}")


if __name__ == "__main__":
    main()
