"""
Fast, standalone tifxyz & ATLAS-15k surface geometry + umbilicus cylindrical canonicalization
utilities for the Vesuvius 3D Ink Detection pipeline.

Key capabilities:
1. Read Vesuvius tifxyz folders (meta.json, x.tif, y.tif, z.tif) and upsample smoothly
   to full flat-grid resolution matching ink-detection / ink-labels TIFFs.
2. Compute exact unit surface normals pointing consistently toward the umbilicus (recto inward)
   or locally smoothed sheet normal.
3. Project 2D ink maps + supervision masks into 3D voxel space with:
   - Razor-sharp recto slab supervision (|d_normal| <= recto_half_thick, e.g. 1.0 vx)
   - Explicit HARD-NEGATIVE off-recto halo (off_min <= |d_normal| <= off_max, e.g. 2.0..4.5 vx)
     where no other annotated recto sheet is present -> eliminates bleed-through onto adjacent wraps!
   - Multi-task 3D recto surface occupancy + unit normal targets for auxiliary geometry supervision.
4. Umbilicus-guided cylindrical XY canonicalization (Rule Exception 1):
   rotate every <=2.5mm 3D crop around Z by local azimuthal angle theta so radial (+Y) points
   outward (recto -> verso), tangential (+X) follows Greek text lines, and axial (+Z) follows columns.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tifffile
from scipy.ndimage import distance_transform_edt, map_coordinates, zoom


@dataclass
class TifxyzMesh:
    x: np.ndarray  # float32 (H_s, W_s)
    y: np.ndarray  # float32 (H_s, W_s)
    z: np.ndarray  # float32 (H_s, W_s)
    valid: np.ndarray  # bool (H_s, W_s)
    scale_yx: Tuple[float, float]
    bbox: Optional[Tuple[Tuple[float, float, float], Tuple[float, float, float]]] = None

    @property
    def stored_shape(self) -> Tuple[int, int]:
        return self.x.shape

    @property
    def full_shape(self) -> Tuple[int, int]:
        hs, ws = self.stored_shape
        sy, sx = self.scale_yx
        return (int(round(hs / sy)), int(round(ws / sx)))

    def bbox_zyx(self) -> Tuple[float, float, float, float, float, float]:
        v = self.valid
        return (
            float(self.z[v].min()),
            float(self.y[v].min()),
            float(self.x[v].min()),
            float(self.z[v].max()),
            float(self.y[v].max()),
            float(self.x[v].max()),
        )

    def interpolate_window(
        self,
        full_y0: int,
        full_y1: int,
        full_x0: int,
        full_x1: int,
        stride: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Interpolate stored (z, y, x) onto full-res grid window [full_y0:full_y1:stride, full_x0:full_x1:stride].

        Returns:
            zyx: float32 (H, W, 3) in native voxel coordinates
            valid: bool (H, W)
        """
        sy, sx = self.scale_yx
        ys = np.arange(full_y0, full_y1, stride, dtype=np.float32) * sy
        xs = np.arange(full_x0, full_x1, stride, dtype=np.float32) * sx
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        coords = np.stack([yy, xx], axis=0)

        # Bilinear interpolation (order=1) matching tifxyz stored grid
        zi = map_coordinates(self.z, coords, order=1, mode="nearest")
        yi = map_coordinates(self.y, coords, order=1, mode="nearest")
        xi = map_coordinates(self.x, coords, order=1, mode="nearest")

        # Require all 4 surrounding stored corners to be valid
        vf = self.valid.astype(np.float32)
        vi = map_coordinates(vf, coords, order=1, mode="constant", cval=0.0)
        valid = (vi > 0.999) & np.isfinite(zi) & np.isfinite(yi) & np.isfinite(xi) & (zi >= 0) & (yi >= 0) & (xi >= 0)
        zyx = np.stack([zi, yi, xi], axis=-1).astype(np.float32)
        return zyx, valid


def load_tifxyz(mesh_dir: str | Path) -> TifxyzMesh:
    d = Path(mesh_dir)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    x = tifffile.imread(d / "x.tif").astype(np.float32)
    y = tifffile.imread(d / "y.tif").astype(np.float32)
    z = tifffile.imread(d / "z.tif").astype(np.float32)
    valid = (x > 0) | (y > 0) | (z > 0)
    valid &= np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x >= 0) & (y >= 0) & (z >= 0)
    scale = meta.get("scale", [0.05, 0.05])
    # meta["scale"] is [scale_y, scale_x] (both 0.05 on standard meshes)
    scale_yx = (float(scale[0]), float(scale[1]))
    return TifxyzMesh(x=x, y=y, z=z, valid=valid, scale_yx=scale_yx, bbox=meta.get("bbox"))


def compute_surface_normals_zyx(
    zyx: np.ndarray,
    valid: np.ndarray,
    umbilicus: Optional["UmbilicusCurve"] = None,
) -> np.ndarray:
    """Compute smooth unit normals in ZYX coordinates on a 2D surface grid (H, W, 3).

    If umbilicus is given, orient normals consistently pointing INWARD toward the umbilicus
    (i.e. into the recto side).
    """
    H, W, _ = zyx.shape
    dz_dy = np.zeros_like(zyx)
    dz_dx = np.zeros_like(zyx)
    if H >= 3:
        dz_dy[1:-1] = 0.5 * (zyx[2:] - zyx[:-2])
        dz_dy[0] = zyx[1] - zyx[0]
        dz_dy[-1] = zyx[-1] - zyx[-2]
    if W >= 3:
        dz_dx[:, 1:-1] = 0.5 * (zyx[:, 2:] - zyx[:, :-2])
        dz_dx[:, 0] = zyx[:, 1] - zyx[:, 0]
        dz_dx[:, -1] = zyx[:, -1] - zyx[:, -2]

    # Cross product in ZYX space
    n = np.cross(dz_dy, dz_dx)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = np.where(norm > 1e-6, n / np.maximum(norm, 1e-6), 0.0).astype(np.float32)

    if umbilicus is not None and np.any(valid):
        # Orient normals so dot(n_yx, inward_radial_yx) > 0
        z_pts = zyx[valid, 0]
        y_pts = zyx[valid, 1]
        x_pts = zyx[valid, 2]
        ux, uy = umbilicus.eval_xy(z_pts)
        in_y = uy - y_pts
        in_x = ux - x_pts
        dot = n[valid, 1] * in_y + n[valid, 2] * in_x
        if np.median(dot) < 0:
            n = -n
    return n


class UmbilicusCurve:
    """Piecewise-linear scroll centerline (x(z), y(z)) loaded from Vesuvius umbilicus JSON."""

    def __init__(self, zs: np.ndarray, xs: np.ndarray, ys: np.ndarray):
        order = np.argsort(zs)
        self.zs = zs[order].astype(np.float64)
        self.xs = xs[order].astype(np.float64)
        self.ys = ys[order].astype(np.float64)

    @classmethod
    def from_json(cls, path: str | Path) -> "UmbilicusCurve":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        pts = data.get("control_points", data if isinstance(data, list) else [])
        zs = np.array([p["z"] for p in pts], dtype=np.float64)
        xs = np.array([p["x"] for p in pts], dtype=np.float64)
        ys = np.array([p["y"] for p in pts], dtype=np.float64)
        return cls(zs, xs, ys)

    def eval_xy(self, z: np.ndarray | float) -> Tuple[np.ndarray, np.ndarray]:
        z_arr = np.asarray(z, dtype=np.float64)
        x_val = np.interp(z_arr, self.zs, self.xs)
        y_val = np.interp(z_arr, self.zs, self.ys)
        return x_val, y_val

    def outward_angle_rad(self, zc: float, yc: float, xc: float) -> float:
        """Azimuthal angle of the outward radial vector (xc - ux, yc - uy) in radians."""
        ux, uy = self.eval_xy(zc)
        return float(math.atan2(yc - float(uy), xc - float(ux)))


def rasterize_sheet_supervision_3d(
    crop_shape: Tuple[int, int, int],
    crop_origin_zyx: Tuple[int, int, int],
    sheet_zyx: np.ndarray,
    sheet_normals: np.ndarray,
    sheet_valid: np.ndarray,
    ink_2d: np.ndarray,
    ink_weight_2d: Optional[np.ndarray] = None,
    recto_offsets: Tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0),
    neg_halo_offsets: Tuple[float, ...] = (-3.5, -2.5, 2.5, 3.5),
) -> Dict[str, np.ndarray]:
    """Rasterize a single 2D surface + ink map into sharp 3D voxel targets inside crop_origin_zyx.

    Returns dict of arrays of shape `crop_shape`:
      - ink_target: float32 in [0, 1]
      - ink_mask: float32 supervision weight (0 = ignore / unlabeled sheet, >0 = supervised)
      - surface_target: float32 in [0, 1] (1 on recto sheet)
      - normal_target: float32 (3, D, H, W) unit normal on recto sheet
      - off_recto_neg_mask: bool (explicit hard-negative off-recto flanking band)
    """
    D, H, W = crop_shape
    z0, y0, x0 = crop_origin_zyx

    ink_sum = np.zeros((D, H, W), dtype=np.float32)
    ink_cnt = np.zeros((D, H, W), dtype=np.float32)
    ink_wt = np.zeros((D, H, W), dtype=np.float32)
    surf_occ = np.zeros((D, H, W), dtype=np.bool_)
    norm_sum = np.zeros((3, D, H, W), dtype=np.float32)
    norm_cnt = np.zeros((D, H, W), dtype=np.float32)
    off_neg = np.zeros((D, H, W), dtype=np.bool_)

    pts = sheet_zyx[sheet_valid]
    nrm = sheet_normals[sheet_valid]
    ink_vals = ink_2d[sheet_valid].astype(np.float32)
    wt_vals = (
        ink_weight_2d[sheet_valid].astype(np.float32)
        if ink_weight_2d is not None
        else np.ones_like(ink_vals)
    )

    if pts.shape[0] == 0:
        return {
            "ink_target": ink_sum,
            "ink_mask": ink_wt,
            "surface_target": surf_occ.astype(np.float32),
            "normal_target": norm_sum,
            "off_recto_neg_mask": off_neg,
        }

    # Pre-filter to points near crop bbox (with small 6-voxel margin for normal offsets)
    m = 6.0
    near = (
        (pts[:, 0] >= z0 - m) & (pts[:, 0] < z0 + D + m)
        & (pts[:, 1] >= y0 - m) & (pts[:, 1] < y0 + H + m)
        & (pts[:, 2] >= x0 - m) & (pts[:, 2] < x0 + W + m)
    )
    pts = pts[near]
    nrm = nrm[near]
    ink_vals = ink_vals[near]
    wt_vals = wt_vals[near]
    if pts.shape[0] == 0:
        return {
            "ink_target": ink_sum,
            "ink_mask": ink_wt,
            "surface_target": surf_occ.astype(np.float32),
            "normal_target": norm_sum,
            "off_recto_neg_mask": off_neg,
        }

    origin = np.array([z0, y0, x0], dtype=np.float32)

    # 1. Recto surface occupancy + normals (exact offset=0 and +-0.5)
    for off in (-0.5, 0.0, 0.5):
        p = np.rint(pts + off * nrm - origin).astype(np.int64)
        inb = (
            (p[:, 0] >= 0) & (p[:, 0] < D)
            & (p[:, 1] >= 0) & (p[:, 1] < H)
            & (p[:, 2] >= 0) & (p[:, 2] < W)
        )
        if not np.any(inb):
            continue
        pi = p[inb]
        surf_occ[pi[:, 0], pi[:, 1], pi[:, 2]] = True
        ni = nrm[inb]
        np.add.at(norm_sum[0], (pi[:, 0], pi[:, 1], pi[:, 2]), ni[:, 0])
        np.add.at(norm_sum[1], (pi[:, 0], pi[:, 1], pi[:, 2]), ni[:, 1])
        np.add.at(norm_sum[2], (pi[:, 0], pi[:, 1], pi[:, 2]), ni[:, 2])
        np.add.at(norm_cnt, (pi[:, 0], pi[:, 1], pi[:, 2]), 1.0)

    # 2. Recto ink slab (|d_normal| <= 1.0 vx) with Gaussian depth decay so center is sharpest
    for off in recto_offsets:
        decay = math.exp(-0.5 * (off / 0.85) ** 2)
        p = np.rint(pts + off * nrm - origin).astype(np.int64)
        inb = (
            (p[:, 0] >= 0) & (p[:, 0] < D)
            & (p[:, 1] >= 0) & (p[:, 1] < H)
            & (p[:, 2] >= 0) & (p[:, 2] < W)
        )
        if not np.any(inb):
            continue
        pi = p[inb]
        vi = ink_vals[inb] * decay
        wi = wt_vals[inb]
        np.add.at(ink_sum, (pi[:, 0], pi[:, 1], pi[:, 2]), vi * wi)
        np.add.at(ink_cnt, (pi[:, 0], pi[:, 1], pi[:, 2]), wi)
        np.maximum.at(ink_wt, (pi[:, 0], pi[:, 1], pi[:, 2]), wi)

    # 3. Hard-negative off-recto flanking band (prevents sheet bleed-through!)
    for off in neg_halo_offsets:
        p = np.rint(pts + off * nrm - origin).astype(np.int64)
        inb = (
            (p[:, 0] >= 0) & (p[:, 0] < D)
            & (p[:, 1] >= 0) & (p[:, 1] < H)
            & (p[:, 2] >= 0) & (p[:, 2] < W)
        )
        if not np.any(inb):
            continue
        pi = p[inb]
        off_neg[pi[:, 0], pi[:, 1], pi[:, 2]] = True

    # Never mark actual recto voxels as off-recto negative!
    recto_slab = ink_cnt > 0
    off_neg &= ~recto_slab

    ink_target = np.where(ink_cnt > 0, ink_sum / np.maximum(ink_cnt, 1e-6), 0.0).astype(np.float32)
    # Normalize normal_target
    nlen = np.sqrt(np.sum(norm_sum ** 2, axis=0, keepdims=True))
    normal_target = np.where(nlen > 1e-6, norm_sum / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)

    return {
        "ink_target": ink_target,
        "ink_mask": ink_wt,
        "surface_target": surf_occ.astype(np.float32),
        "normal_target": normal_target,
        "off_recto_neg_mask": off_neg,
    }
