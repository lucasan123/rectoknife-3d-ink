#!/usr/bin/env python3
"""Read a 3D ink volume on a tifxyz surface: no GPU, no model. The surface must be traced on the same CT volume.

  python tools/ink_on_surface.py SURFACE.tifxyz VOLUME.zarr ink.tif                     # local folder or http(s) address
  python tools/ink_on_surface.py SURFACE.tifxyz VOLUME.zarr ink.tif --depths -4 4 --reduce max --step 2

Output: uint8 TIFF, one pixel every --step voxels along the surface (same grid as the usual segment renders for
--step 1), 0 where there is no surface. `--depths a b` reads the voxel offsets a..b along the surface normal.
Works with zarr v2 volumes (this dataset) that store uint8 chunks; requires only numpy, scipy, tifffile, numcodecs.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np
import tifffile
from scipy.ndimage import map_coordinates


def fetch(root, key):
    if not str(root).startswith("http"):
        p = Path(root) / key
        return p.read_bytes() if p.exists() else None
    for t in range(5):
        try:
            return urllib.request.urlopen(f"{str(root).rstrip('/')}/{key}", timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            if t == 4:
                raise
        except Exception:
            if t == 4:
                raise
        time.sleep(1.5 * (t + 1))


class Volume:
    """Trilinear reader that loads only the chunks touched by the requested points (missing chunks = 0)."""

    def __init__(self, root, level=0):
        self.root = f"{str(root).rstrip('/')}/{level}"; z = fetch(self.root, ".zarray")
        if z is None:
            sys.exit(f"no zarr v2 array at {self.root}")
        z = json.loads(z); assert z["dtype"] == "|u1" and z["order"] == "C" and not z.get("filters"), "expected uint8, C order"
        self.shape, self.c = np.array(z["shape"]), np.array(z["chunks"]); self.sep = z.get("dimension_separator", ".")
        self.codec = numcodecs.get_codec(z["compressor"]) if z["compressor"] else None; self.fill = z["fill_value"] or 0

    def sample(self, p, pool):
        """p: (N, 3) z, y, x voxel coordinates -> float32 values. Points outside the volume give 0."""
        out = np.zeros(len(p), np.float32); i0 = np.floor(p).astype(np.int64); f = (p - i0).astype(np.float32)
        ok = (i0 >= 0).all(1) & (i0 + 1 < self.shape).all(1); idx = np.flatnonzero(ok); i0, f = i0[ok], f[ok]
        if not len(idx):
            return out
        n = -(-self.shape // self.c); acc = np.zeros(len(idx), np.float32); parts = {}
        for d in np.ndindex(2, 2, 2):
            q = i0 + d; w = np.prod(np.where(np.array(d) == 1, f, 1 - f), axis=1); k = q // self.c
            code = (k[:, 0] * n[1] + k[:, 1]) * n[2] + k[:, 2]; o = np.argsort(code, kind="stable")
            u, s = np.unique(code[o], return_index=True)
            for c, sel in zip(u, np.split(o, s[1:])):
                parts.setdefault(int(c), []).append((sel, q[sel] % self.c, w[sel]))

        def read(c):
            k = (c // (n[1] * n[2]), c // n[2] % n[1], c % n[2]); b = fetch(self.root, self.sep.join(str(int(v)) for v in k))
            a = None if b is None else np.frombuffer(self.codec.decode(b) if self.codec else b, np.uint8).reshape(self.c)
            return [(sel, w * (self.fill if a is None else a[r[:, 0], r[:, 1], r[:, 2]])) for sel, r, w in parts[c]]
        for res in pool.map(read, parts):
            for sel, v in res:
                acc[sel] += v
        out[idx] = acc
        return out


def load_surface(root):
    meta = json.loads(fetch(root, "meta.json")); import io
    xyz = [tifffile.imread(io.BytesIO(fetch(root, f"{c}.tif"))).astype(np.float64) for c in "zyx"]
    g = np.stack(xyz, -1); ok = np.isfinite(g).all(-1) & (g > 0).all(-1); g[~ok] = np.nan
    return g, ok, [float(v) for v in meta["scale"]], meta


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("surface"); p.add_argument("volume"); p.add_argument("out")
    p.add_argument("--depths", nargs=2, type=int, default=(-1, 1)); p.add_argument("--reduce", choices=("mean", "max"), default="mean")
    p.add_argument("--step", type=int, default=1, help="voxels per output pixel"); p.add_argument("--level", type=int, default=0)
    p.add_argument("--rows", type=int, default=512, help="output rows processed at a time"); p.add_argument("--force", action="store_true")
    a = p.parse_args()
    g, ok, sc, meta = load_surface(a.surface); vol = Volume(a.volume, a.level)
    # a surface and a volume can only be combined if they come from the same CT scan
    ids = lambda s: set(re.findall(r"(?<!\d)(20\d{12})(?=-[\d.]+um)", s)); src = fetch(a.volume, ".zattrs") or b""
    s_id, v_id = ids(a.surface + json.dumps(meta)), ids(src.decode()) | ids(a.volume)
    if s_id and v_id and not s_id & v_id and not a.force:
        sys.exit(f"the surface names scan {sorted(s_id)}, the volume scan {sorted(v_id)}: different voxel grids (--force to ignore)")
    H, W = (int(round(n / s / a.step)) for n, s in zip(ok.shape, sc)); out = np.zeros((H, W), np.uint8)
    n = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
    ok &= np.isfinite(n).all(-1); G = np.nan_to_num(np.concatenate([g, n], -1)); offs = range(a.depths[0], a.depths[1] + 1); cover = 0
    with ThreadPoolExecutor(16) as pool:
        for r in range(0, H, a.rows):
            yy, xx = np.meshgrid(np.arange(r, min(H, r + a.rows)) * a.step * sc[0], np.arange(W) * a.step * sc[1], indexing="ij")
            y0, y1 = int(yy.min()), min(ok.shape[0], int(yy.max()) + 2); c = np.stack([yy - y0, xx])
            v = map_coordinates(ok[y0:y1].astype(np.float32), c, order=1, mode="nearest") > 0.999
            if not v.any():
                continue
            q = np.stack([map_coordinates(G[y0:y1, :, i], c[:, v], order=1, mode="nearest") for i in range(6)], -1)
            m = q[:, 3:] / np.linalg.norm(q[:, 3:], axis=1, keepdims=True); s = 2.0 ** -a.level
            vals = [vol.sample((q[:, :3] + o * m + 0.5) * s - 0.5 if a.level else q[:, :3] + o * m, pool) for o in offs]
            z = np.max(vals, 0) if a.reduce == "max" else np.mean(vals, 0)
            out[r:r + a.rows][v] = np.clip(np.rint(z), 0, 255); cover += int((z > 0).sum())
            print(f"rows {min(H, r + a.rows)}/{H}", end="\r", flush=True)
    if not cover:
        sys.exit("the surface does not cross the computed part of this volume: nothing written")
    tifffile.imwrite(a.out, out, compression="zlib"); print(f"\n{a.out}: {W} x {H} px, {100 * cover / max(1, int((out.size))):.1f}% of the pixels have ink values")


if __name__ == "__main__":
    main()
