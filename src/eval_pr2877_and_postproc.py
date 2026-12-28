#!/usr/bin/env python3
"""Exact ScrollPrize/villa PR #2877 PHerc0841 9.366um benchmark (60,213 strict Gold pts) + in-crop LN-STAD.

Strictly prize-compliant:
- Each forward pass sees ONLY a single raw CT crop <= 2.5 mm (128^3=1.20mm, 160^3=1.50mm, 192^3=1.80mm).
- ZERO mesh/segmentation/external context fed to the model.
- Sparse tile execution: skips crops that do not overlap any benchmark point (+12vx margin), yielding
  bit-identical predictions at every benchmark point & normal offset in ~1/10th the time.
- Optional zero-weight in-crop Learned-Normal Sheet-Tangent Anisotropic Diffusion (LN-STAD) runs strictly
  inside each single crop using the model's own predicted 3D unit normal field.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import map_coordinates

sys.path.insert(0, os.path.expanduser("~/vesuvius-work/submission_package/src"))
from infer_3d import make_gaussian_weight_3d, normalize_ct_crop  # noqa: E402
from predict_volume_3d import load_trained_model  # noqa: E402

BENCH_DIR = Path(os.path.expanduser("~/vesuvius-work/data/bench_pr2877_pherc0841"))
SEGMENTS = (
    "20260220213127-w00",
    "20260220214732-auto_grown_20260220144552896",
    "20260221022814-auto_grown_20260220174252405",
)
# Exact PR #2877 integer band [-4..+4] plus +-5.5 for off-recto Sharp5.5 bleed-through check
ALL_OFFSETS = (-5.5, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.5)
PR2877_IDXS = [ALL_OFFSETS.index(float(o)) for o in range(-4, 5)]
IDX_0 = ALL_OFFSETS.index(0.0)
IDX_M1 = ALL_OFFSETS.index(-1.0)
IDX_P1 = ALL_OFFSETS.index(1.0)
IDX_M4 = ALL_OFFSETS.index(-4.0)
IDX_P4 = ALL_OFFSETS.index(4.0)
IDX_M55 = ALL_OFFSETS.index(-5.5)
IDX_P55 = ALL_OFFSETS.index(5.5)


def roc_auc_exact(pos: np.ndarray, neg: np.ndarray) -> float:
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    values = np.concatenate([pos, neg])
    order = np.argsort(values, kind="mergesort")
    sv = values[order]
    starts = np.r_[0, np.flatnonzero(sv[1:] != sv[:-1]) + 1]
    ends = np.r_[starts[1:], len(values)]
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def pr_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.uint8).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(y.sum())
    if n_pos == 0 or n_pos == len(y):
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(y) + 1, dtype=np.float64)
    return float((prec * ys).sum() / n_pos)


def threshold_operating_points(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float, float]:
    """Return (fpr_at_80_recall, recall_at_2pct_fpr, recall_at_5pct_fpr)."""
    y = np.asarray(y_true, dtype=bool).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    pos = s[y]
    neg = s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan"), float("nan")
    thr80 = float(np.quantile(pos, 0.20))
    fpr80 = float(np.mean(neg >= thr80))
    thr_fp2 = float(np.quantile(neg, 0.98))
    thr_fp5 = float(np.quantile(neg, 0.95))
    rec2 = float(np.mean(pos >= thr_fp2))
    rec5 = float(np.mean(pos >= thr_fp5))
    return fpr80, rec2, rec5


def load_rectoknife_model(ckpt_path: str, device: str) -> Tuple[torch.nn.Module, int, str]:
    dinovol_repo = os.path.expanduser("~/vesuvius-work/code/villa-main/dinovol")
    model, ck = load_trained_model(ckpt_path, device=device, dinovol_repo=dinovol_repo)
    variant = ck.get("backbone_variant") or ck.get("arch", "v2")
    ct_norm = ck.get("ct_norm") or ("zscore_nonzero" if variant == "wsm_v3" else "robust")
    crop_size = int(ck.get("crop_size") or (192 if variant in ("dinovol_192", "wsm_v3") else 128))
    print(f"Loaded {Path(ckpt_path).name} (arch={ck.get('arch')}, variant={variant}, crop={crop_size}, norm={ct_norm})", flush=True)
    return model, crop_size, ct_norm


@torch.no_grad()
def ln_stad_crop_gpu(
    prob: torch.Tensor,
    norm: torch.Tensor,
    steps: int = 4,
    dt: float = 0.22,
    sigma_n: float = 0.35,
    sigma_t: float = 1.25,
) -> torch.Tensor:
    """Strictly in-crop zero-weight Learned-Normal Sheet-Tangent Anisotropic Diffusion (LN-STAD).

    prob: (D, H, W) float32 on GPU
    norm: (3, D, H, W) float32 unit normals (ZYX order) on GPU
    """
    n = F.normalize(norm, dim=0, eps=1e-6)
    nz, ny, nx = n[0], n[1], n[2]
    D, H, W = prob.shape
    inv_2sn2 = 1.0 / (2.0 * sigma_n * sigma_n)
    inv_2st2 = 1.0 / (2.0 * sigma_t * sigma_t)
    offsets = [(dz, dy, dx) for dz in (-1, 0, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dz, dy, dx) != (0, 0, 0)]

    cur = prob.clone()
    for _ in range(steps):
        num = torch.zeros_like(cur)
        den = torch.zeros_like(cur)
        cp = F.pad(cur[None, None], (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
        for dz, dy, dx in offsets:
            d2 = float(dz * dz + dy * dy + dx * dx)
            dot = dz * nz + dy * ny + dx * nx
            dn2 = dot * dot
            dt2 = torch.clamp(d2 - dn2, min=0.0)
            w = torch.exp(-dn2 * inv_2sn2 - dt2 * inv_2st2)
            nb = cp[1 + dz : 1 + dz + D, 1 + dy : 1 + dy + H, 1 + dx : 1 + dx + W]
            num.add_(w * (nb - cur))
            den.add_(w)
        cur = torch.clamp(cur + dt * (num / torch.clamp(den, min=1e-6)), 0.0, 1.0)
    return cur


class SparseChunkVolume:
    """Zero-RAM-overhead random-access reader over cached 128^3 uint8 Zarr chunks."""
    def __init__(self, chunk_dir: Path, meta: dict):
        self.chunk_dir = chunk_dir
        self.shape = tuple(meta["volume_shape_zyx"])
        self.chunks = tuple(meta["chunk_shape_zyx"])
        self._cache: Dict[Tuple[int, int, int], np.ndarray] = {}
        self._max_cache = 256

    def _get_chunk(self, cz: int, cy: int, cx: int) -> Optional[np.ndarray]:
        key = (cz, cy, cx)
        if key in self._cache:
            return self._cache[key]
        p = self.chunk_dir / f"c_{cz}_{cy}_{cx}.npy"
        if not p.is_file():
            return None
        arr = np.load(p)
        if len(self._cache) >= self._max_cache:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = arr
        return arr

    def read_crop(self, z0: int, y0: int, x0: int, cs: int) -> np.ndarray:
        CZ, CY, CX = self.chunks
        out = np.zeros((cs, cs, cs), dtype=np.uint8)
        z1, y1, x1 = z0 + cs, y0 + cs, x0 + cs
        for cz in range(max(0, z0 // CZ), (z1 - 1) // CZ + 1):
            for cy in range(max(0, y0 // CY), (y1 - 1) // CY + 1):
                for cx in range(max(0, x0 // CX), (x1 - 1) // CX + 1):
                    ch = self._get_chunk(cz, cy, cx)
                    if ch is None:
                        continue
                    gz0, gy0, gx0 = cz * CZ, cy * CY, cx * CX
                    gz1, gy1, gx1 = gz0 + ch.shape[0], gy0 + ch.shape[1], gx0 + ch.shape[2]
                    iz0, iy0, ix0 = max(z0, gz0), max(y0, gy0), max(x0, gx0)
                    iz1, iy1, ix1 = min(z1, gz1), min(y1, gy1), min(x1, gx1)
                    if iz0 < iz1 and iy0 < iy1 and ix0 < ix1:
                        out[iz0 - z0 : iz1 - z0, iy0 - y0 : iy1 - y0, ix0 - x0 : ix1 - x0] = (
                            ch[iz0 - gz0 : iz1 - gz0, iy0 - gy0 : iy1 - gy0, ix0 - gx0 : ix1 - gx0]
                        )
        return out


@torch.no_grad()
def run_sparse_benchmark_inference(
    model: torch.nn.Module,
    vol: SparseChunkVolume,
    seg_data: Dict[str, Dict[str, np.ndarray]],
    crop_size: int,
    stride: int,
    ct_norm: str,
    device: str = "cuda",
    also_ln_stad: bool = True,
    zoom: float = 1.0,
) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, np.ndarray]]]:
    """Run strictly compliant sliding-window inference only on crops touching any benchmark point (+-10vx).

    When zoom > 1.0 (e.g. 9.366 / 8.2 = 1.142), reads a smaller physical sub-cube `raw_cs = round(cs / zoom)`
    strictly <= 2.5 mm, trilinearly resamples to `cs^3` inside the crop (Paul Dec 4 ruling), runs the model,
    and resamples the prediction back to `raw_cs^3`.
    """
    cs = int(crop_size)
    raw_cs = int(round(cs / zoom)) if abs(zoom - 1.0) > 1e-3 else cs
    gauss = make_gaussian_weight_3d((raw_cs, raw_cs, raw_cs))

    # Build lightweight list of global point coordinates (z, y, x) for all segments & all offsets
    seg_coords = {}
    all_pts_zyx = []
    for seg, d in seg_data.items():
        xyz = d["xyz9"].astype(np.float64)
        nrm = d["normal9"].astype(np.float64)
        coords_on3 = np.empty((len(ALL_OFFSETS), len(xyz), 3), dtype=np.float32)
        for oi, off in enumerate(ALL_OFFSETS):
            p = xyz + off * nrm
            coords_on3[oi, :, 0] = p[:, 2]
            coords_on3[oi, :, 1] = p[:, 1]
            coords_on3[oi, :, 2] = p[:, 0]
        seg_coords[seg] = coords_on3
        all_pts_zyx.append(coords_on3.reshape(-1, 3))
    all_pts_zyx = np.concatenate(all_pts_zyx, axis=0)

    # Global crop grid aligned to stride multiples spanning [min_pt - raw_cs, max_pt]
    lo = (np.floor((all_pts_zyx.min(axis=0) - raw_cs) / stride).astype(int)) * stride
    hi = np.ceil(all_pts_zyx.max(axis=0)).astype(int)
    zs = list(range(max(0, int(lo[0])), int(hi[0]) + 1, stride))
    ys = list(range(max(0, int(lo[1])), int(hi[1]) + 1, stride))
    xs = list(range(max(0, int(lo[2])), int(hi[2]) + 1, stride))

    # Filter to only active crops that contain at least one benchmark sample point
    active_crops = []
    pz, py, px = all_pts_zyx[:, 0], all_pts_zyx[:, 1], all_pts_zyx[:, 2]
    for z0 in zs:
        mz = (pz >= z0 - 1) & (pz <= z0 + raw_cs)
        if not mz.any():
            continue
        py_z, px_z = py[mz], px[mz]
        for y0 in ys:
            my = (py_z >= y0 - 1) & (py_z <= y0 + raw_cs)
            if not my.any():
                continue
            px_zy = px_z[my]
            for x0 in xs:
                if ((px_zy >= x0 - 1) & (px_zy <= x0 + raw_cs)).any():
                    active_crops.append((z0, y0, x0))

    total_grid = len(zs) * len(ys) * len(xs)
    print(f"  Active crops (raw_cs={raw_cs}, model_cs={cs}, zoom={zoom:.3f}): {len(active_crops)} / {total_grid}", flush=True)

    raw_num = {s: np.zeros((len(ALL_OFFSETS), len(seg_data[s]["ink"])), dtype=np.float64) for s in SEGMENTS}
    raw_den = {s: np.zeros((len(ALL_OFFSETS), len(seg_data[s]["ink"])), dtype=np.float64) for s in SEGMENTS}
    stad_num = {s: np.zeros((len(ALL_OFFSETS), len(seg_data[s]["ink"])), dtype=np.float64) for s in SEGMENTS} if also_ln_stad else None

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else torch.no_grad()
    t0 = time.time()

    for ci, (z0, y0, x0) in enumerate(active_crops, 1):
        crop = vol.read_crop(z0, y0, x0, raw_cs)
        if np.count_nonzero(crop) < 256:
            p_raw = np.zeros((raw_cs, raw_cs, raw_cs), dtype=np.float32)
            p_stad = p_raw if also_ln_stad else None
        else:
            x_in = normalize_ct_crop(crop, scheme=ct_norm)
            t = torch.from_numpy(x_in)[None, None].to(device=device, dtype=torch.float32)
            if raw_cs != cs:
                t = F.interpolate(t, size=(cs, cs, cs), mode="trilinear", align_corners=False)
            with amp_ctx:
                out = model(t)
                p_t = torch.sigmoid(out["ink"].float())[0, 0]
                if also_ln_stad and "normal" in out and out["normal"] is not None:
                    p_stad_t = ln_stad_crop_gpu(p_t, out["normal"].float()[0], steps=4)
                else:
                    p_stad_t = None
            if raw_cs != cs:
                p_t = F.interpolate(p_t[None, None], size=(raw_cs, raw_cs, raw_cs), mode="trilinear", align_corners=False)[0, 0]
                if p_stad_t is not None:
                    p_stad_t = F.interpolate(p_stad_t[None, None], size=(raw_cs, raw_cs, raw_cs), mode="trilinear", align_corners=False)[0, 0]
            p_raw = p_t.cpu().numpy()
            p_stad = p_stad_t.cpu().numpy() if p_stad_t is not None else None

        # Sample crop + Gaussian weight at all benchmark points inside [z0, z0+raw_cs-1] etc.
        for seg in SEGMENTS:
            c = seg_coords[seg]  # (O, N, 3)
            lz = c[..., 0] - z0
            ly = c[..., 1] - y0
            lx = c[..., 2] - x0
            inb = (lz >= 0.0) & (lz <= raw_cs - 1.0) & (ly >= 0.0) & (ly <= raw_cs - 1.0) & (lx >= 0.0) & (lx <= raw_cs - 1.0)
            if not inb.any():
                continue
            pts_c = np.stack([lz[inb], ly[inb], lx[inb]], axis=0)
            w = map_coordinates(gauss, pts_c, order=1, mode="nearest")
            vr = map_coordinates(p_raw, pts_c, order=1, mode="nearest")
            raw_num[seg][inb] += vr * w
            raw_den[seg][inb] += w
            if also_ln_stad and p_stad is not None:
                vs = map_coordinates(p_stad, pts_c, order=1, mode="nearest")
                stad_num[seg][inb] += vs * w

        if ci % 25 == 0 or ci == len(active_crops):
            print(f"  crop {ci}/{len(active_crops)} ({time.time()-t0:.1f}s)", flush=True)

    raw_bands = {}
    stad_bands = {} if also_ln_stad else None
    for seg in SEGMENTS:
        den = raw_den[seg]
        raw_bands[seg] = np.where(den > 1e-8, raw_num[seg] / np.maximum(den, 1e-8), np.nan).astype(np.float32)
        if also_ln_stad:
            stad_bands[seg] = np.where(den > 1e-8, stad_num[seg] / np.maximum(den, 1e-8), np.nan).astype(np.float32)
    return raw_bands, stad_bands


def score_bands(bands: Dict[str, np.ndarray], seg_data: Dict[str, Dict[str, np.ndarray]]) -> Dict:
    seg_rows = {}
    for seg in SEGMENTS:
        b = bands[seg]  # (O, N)
        ink = seg_data[seg]["ink"].astype(bool)
        at_pt = b[IDX_0]
        mean3 = (b[IDX_M1] + b[IDX_0] + b[IDX_P1]) / 3.0
        bmax = np.nanmax(b[PR2877_IDXS], axis=0)
        off_p55, off_m55 = b[IDX_P55], b[IDX_M55]
        ok = np.isfinite(at_pt) & np.isfinite(bmax) & np.isfinite(off_p55) & np.isfinite(off_m55)

        on_ink = float(np.mean(at_pt[ok & ink]))
        off4_ink = float(0.5 * (np.mean(b[IDX_P4][ok & ink]) + np.mean(b[IDX_M4][ok & ink])))
        off55_ink = float(0.5 * (np.mean(off_p55[ok & ink]) + np.mean(off_m55[ok & ink])))
        bg_mean = float(np.mean(at_pt[ok & ~ink]))

        fpr80_pt, rec2_pt, rec5_pt = threshold_operating_points(ink[ok], at_pt[ok])
        fpr80_bm, rec2_bm, rec5_bm = threshold_operating_points(ink[ok], bmax[ok])

        seg_rows[seg] = {
            "points": int(ok.sum()),
            "ink_frac": float(ink[ok].mean()),
            "roc_at_point": roc_auc_exact(at_pt[ok & ink], at_pt[ok & ~ink]),
            "roc_mean3": roc_auc_exact(mean3[ok & ink], mean3[ok & ~ink]),
            "roc_band_max": roc_auc_exact(bmax[ok & ink], bmax[ok & ~ink]),
            "pr_at_point": pr_auc_exact(ink[ok], at_pt[ok]),
            "pr_mean3": pr_auc_exact(ink[ok], mean3[ok]),
            "pr_band_max": pr_auc_exact(ink[ok], bmax[ok]),
            "fpr80_pt": fpr80_pt,
            "fpr80_bmax": fpr80_bm,
            "rec_at_2fp_pt": rec2_pt,
            "rec_at_5fp_pt": rec5_pt,
            "sharp4": on_ink / max(off4_ink, 1e-6),
            "sharp55": on_ink / max(off55_ink, 1e-6),
            "on_ink_mean": on_ink,
            "bg_mean": bg_mean,
            "roc_off55_max": max(
                roc_auc_exact(off_p55[ok & ink], off_p55[ok & ~ink]),
                roc_auc_exact(off_m55[ok & ink], off_m55[ok & ~ink]),
            ),
            "per_offset_roc": {
                f"{ALL_OFFSETS[i]:g}": roc_auc_exact(b[i][ok & ink], b[i][ok & ~ink]) for i in PR2877_IDXS
            },
        }
    keys = (
        "roc_at_point", "roc_mean3", "roc_band_max",
        "pr_at_point", "pr_mean3", "pr_band_max",
        "fpr80_pt", "fpr80_bmax", "rec_at_2fp_pt", "rec_at_5fp_pt",
        "sharp4", "sharp55", "bg_mean",
    )
    macro = {k: float(np.mean([seg_rows[s][k] for s in SEGMENTS])) for k in keys}
    return {"segments": seg_rows, "macro": macro}


def print_summary(label: str, res: Dict) -> None:
    m = res["macro"]
    s0, s1, s2 = [res["segments"][s] for s in SEGMENTS]
    print(
        f"[{label:28s}] "
        f"ROC pt={m['roc_at_point']:.4f} m3={m['roc_mean3']:.4f} bmax={m['roc_band_max']:.4f} "
        f"(w00={s0['roc_at_point']:.4f}/{s0['roc_band_max']:.4f}, "
        f"s2={s1['roc_at_point']:.4f}/{s1['roc_band_max']:.4f}, "
        f"s3={s2['roc_at_point']:.4f}/{s2['roc_band_max']:.4f}) | "
        f"PR pt={m['pr_at_point']:.4f} bmax={m['pr_band_max']:.4f} | "
        f"FPR@80={100*m['fpr80_pt']:.1f}%/{100*m['fpr80_bmax']:.1f}% | "
        f"Sharp4={m['sharp4']:.2f}x Sharp5.5={m['sharp55']:.2f}x bg={m['bg_mean']:.3f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="tag=path pairs")
    ap.add_argument("--stride-ratio", type=float, default=0.5)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--no-ln-stad", action="store_true")
    ap.add_argument("--zoom", type=float, default=1.0, help="In-crop physical resample factor (>1 zooms in, e.g. 9.366/8.2=1.14)")
    ap.add_argument("--out-json", type=str, default=str(BENCH_DIR / "pr2877_results.json"))
    args = ap.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    meta = json.loads((BENCH_DIR / "sparse_chunks_meta.json").read_text())
    vol = SparseChunkVolume(BENCH_DIR / "ct_chunks", meta)
    seg_data = {s: dict(np.load(BENCH_DIR / f"points_{s}.npz")) for s in SEGMENTS}
    print(f"PHerc0841 PR#2877: sparse chunks={meta['n_chunks']}, total_pts={meta['total_points']}", flush=True)

    pred_dir = BENCH_DIR / "band_preds"
    pred_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    raw_all = {}
    stad_all = {}
    do_stad = not args.no_ln_stad

    for item in args.ckpts:
        tag, path = item.split("=", 1)
        cache_f = pred_dir / f"{tag}.npz"
        if cache_f.is_file():
            z = np.load(cache_f)
            raw_b = {s: z[f"raw_{s}"] for s in SEGMENTS}
            stad_b = {s: z[f"stad_{s}"] for s in SEGMENTS} if f"stad_{SEGMENTS[0]}" in z else None
            print(f"Loaded cached bands: {tag}", flush=True)
        else:
            model, cs, ct_norm = load_rectoknife_model(path, device)
            raw_cs = int(round(cs / args.zoom)) if abs(args.zoom - 1.0) > 1e-3 else cs
            stride = max(32, int(round(raw_cs * args.stride_ratio)))
            raw_b, stad_b = run_sparse_benchmark_inference(
                model, vol, seg_data, cs, stride, ct_norm, device=device, also_ln_stad=do_stad, zoom=args.zoom
            )
            save_kw = {f"raw_{s}": raw_b[s] for s in SEGMENTS}
            if stad_b is not None:
                save_kw.update({f"stad_{s}": stad_b[s] for s in SEGMENTS})
            np.savez_compressed(cache_f, **save_kw)
            del model
            torch.cuda.empty_cache()

        raw_all[tag] = raw_b
        res = score_bands(raw_b, seg_data)
        results[tag] = res
        print_summary(tag, res)
        if stad_b is not None:
            stad_all[tag] = stad_b
            res_s = score_bands(stad_b, seg_data)
            results[f"{tag}+LNSTAD"] = res_s
            print_summary(f"{tag}+LNSTAD", res_s)

    if len(raw_all) >= 2:
        tags = list(raw_all.keys())
        ens_raw = {s: np.mean([raw_all[t][s] for t in tags], axis=0) for s in SEGMENTS}
        name = "ENS(" + "+".join(tags) + ")"
        res_e = score_bands(ens_raw, seg_data)
        results[name] = res_e
        print_summary(name, res_e)
        if all(t in stad_all for t in tags):
            ens_stad = {s: np.mean([stad_all[t][s] for t in tags], axis=0) for s in SEGMENTS}
            res_es = score_bands(ens_stad, seg_data)
            results[f"{name}+LNSTAD"] = res_es
            print_summary(f"{name}+LNSTAD", res_es)

    Path(args.out_json).write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {args.out_json}")


if __name__ == "__main__":
    main()
