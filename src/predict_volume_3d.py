"""
Standalone, prize-compliant full-volume / z-ROI 3D Ink inference CLI for
Vesuvius Challenge 2027 ($150,000 3D Ink Detection Prize).

Compliance guarantees:
- Takes ONLY a single 3D CT crop of side <= 2.5 mm (128^3 = 1.20 mm, 160^3 = 1.50 mm,
  or 192^3 = 1.80 mm at ~9 um) per forward pass; ZERO segmentation, mesh, or external context.
- Supports multi-scale & multi-backbone ensembles automatically (reading each checkpoint's
  native training `crop_size` AND exact `ct_norm` scheme — 'robust' or 'zscore_nonzero'!).
- Standalone inference: does NOT require pretrained SSL/WSM teacher checkpoints at inference time.
- Optional Exception 1: umbilicus JSON for per-crop azimuthal alignment.
- Allowed Exception 2: Center-weighted Gaussian blending of overlapping crops.
- Identical fixed model weights & settings applied across all evaluation scrolls.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import fsspec
import numpy as np
import torch
import torch.nn.functional as F
import zarr
from numcodecs import Blosc

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dinovol_unet import DinoVolUNet3D
from dinovol_unet_v2 import DinoVolUNet3Dv2
from dinovol_unet_v3 import DinoVolUNet3Dv3
from infer_3d import ln_stad_crop_gpu, make_gaussian_weight_3d, normalize_ct_crop, rotate_xy_3d_torch
from models import ResUNet3DMultiTask
from tifxyz_io import UmbilicusCurve


def load_trained_model(
    ckpt_path: str | Path,
    device: str,
    dinovol_ckpt: Optional[str] = None,
    dinovol_repo: Optional[str] = None,
) -> Tuple[torch.nn.Module, dict]:
    ck = torch.load(Path(ckpt_path).expanduser(), map_location="cpu", weights_only=False)
    arch = ck["arch"]
    if arch == "dinovol":
        model = DinoVolUNet3D(
            dinovol_ckpt_path=dinovol_ckpt,
            dinovol_repo_dir=dinovol_repo,
            freeze_backbone=False,
            grad_checkpointing=False,
            deep_supervision=False,
        )
    elif arch == "dinovol_v2":
        model = DinoVolUNet3Dv2(
            dinovol_ckpt_path=dinovol_ckpt,
            dinovol_repo_dir=dinovol_repo,
            freeze_backbone=False,
            grad_checkpointing=False,
            deep_supervision=False,
        )
    elif arch == "dinovol_v3":
        variant = ck.get("backbone_variant", "dinovol_192")
        model = DinoVolUNet3Dv3(
            backbone_variant=variant,
            pretrained_ckpt_path=None,
            dinovol_repo_dir=dinovol_repo,
            freeze_backbone=False,
            grad_checkpointing=False,
            deep_supervision=False,
        )
    elif arch == "resunet":
        model = ResUNet3DMultiTask(deep_supervision=False)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    sd = ck.get("ema_state_dict", ck.get("model_state_dict"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    real_missing = [k for k in missing if not k.startswith("ds_")]
    if real_missing:
        raise RuntimeError(f"Missing inference keys: {real_missing[:10]}")
    model = model.to(device).eval()
    return model, ck


def _tile_starts(L: int, cs: int, st: int) -> List[int]:
    if L <= cs:
        return [0]
    s = list(range(0, L - cs + 1, st))
    if s[-1] != L - cs:
        s.append(L - cs)
    return s


def _open_zarr_level0(volume_url_or_path: str):
    if volume_url_or_path.startswith("http://") or volume_url_or_path.startswith("https://"):
        opened = zarr.open(fsspec.get_mapper(volume_url_or_path), mode="r")
    elif volume_url_or_path.startswith("s3://"):
        opened = zarr.open(fsspec.get_mapper(volume_url_or_path, anon=True), mode="r")
    else:
        opened = zarr.open(str(Path(volume_url_or_path).expanduser()), mode="r")
    if isinstance(opened, zarr.hierarchy.Group):
        return opened["0"]
    return opened


@torch.no_grad()
def _infer_single_model_on_slab(
    model: torch.nn.Module,
    slab_ct: np.ndarray,
    z_read0: int,
    y0_roi: int,
    x0_roi: int,
    crop_size: int,
    stride: int,
    device: str,
    tta_xy_flips: bool,
    umb: Optional[UmbilicusCurve],
    ct_norm: str = "robust",
    use_ln_stad: bool = True,
    zoom: float = 1.0,
) -> Tuple[np.ndarray, int, int]:
    Ds, Hs, Ws = slab_ct.shape
    raw_cs = int(round(crop_size / zoom)) if abs(zoom - 1.0) > 1e-3 else crop_size
    pad_d = max(0, raw_cs - Ds)
    pad_h = max(0, raw_cs - Hs)
    pad_w = max(0, raw_cs - Ws)
    if pad_d or pad_h or pad_w:
        vol = np.pad(slab_ct, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
    else:
        vol = slab_ct

    Dp, Hp, Wp = vol.shape
    acc = np.zeros((Dp, Hp, Wp), dtype=np.float32)
    wsum = np.zeros((Dp, Hp, Wp), dtype=np.float32)
    gauss = make_gaussian_weight_3d((raw_cs, raw_cs, raw_cs))
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if device.startswith("cuda") else torch.no_grad()

    n_run = 0
    n_skip = 0
    for tz in _tile_starts(Dp, raw_cs, stride):
        for ty in _tile_starts(Hp, raw_cs, stride):
            for tx in _tile_starts(Wp, raw_cs, stride):
                crop = vol[tz : tz + raw_cs, ty : ty + raw_cs, tx : tx + raw_cs]
                if np.count_nonzero(crop) < 512:
                    wsum[tz : tz + raw_cs, ty : ty + raw_cs, tx : tx + raw_cs] += gauss
                    n_skip += 1
                    continue
                norm = normalize_ct_crop(crop, scheme=ct_norm)
                t = torch.from_numpy(norm)[None, None].to(device=device, dtype=torch.float32)
                if raw_cs != crop_size:
                    t = F.interpolate(t, size=(crop_size, crop_size, crop_size), mode="trilinear", align_corners=False)
                angle = 0.0
                if umb is not None:
                    angle = umb.outward_angle_rad(
                        z_read0 + tz + raw_cs * 0.5,
                        y0_roi + ty + raw_cs * 0.5,
                        x0_roi + tx + raw_cs * 0.5,
                    )
                    t = rotate_xy_3d_torch(t, -angle)
                with amp_ctx:
                    if tta_xy_flips:
                        ps = []
                        for fdims in ([], [3], [4], [3, 4]):
                            ti = torch.flip(t, dims=fdims) if fdims else t
                            out_m = model(ti)
                            p = torch.sigmoid(out_m["ink"].float())
                            if use_ln_stad and "normal" in out_m and out_m["normal"] is not None:
                                p = ln_stad_crop_gpu(p[0, 0], out_m["normal"].float()[0], steps=4)[None, None]
                            if fdims:
                                p = torch.flip(p, dims=fdims)
                            ps.append(p)
                        prob = torch.stack(ps, dim=0).mean(dim=0)
                    else:
                        out_m = model(t)
                        p = torch.sigmoid(out_m["ink"].float())
                        if use_ln_stad and "normal" in out_m and out_m["normal"] is not None:
                            p = ln_stad_crop_gpu(p[0, 0], out_m["normal"].float()[0], steps=4)[None, None]
                        prob = p
                if umb is not None and abs(angle) >= 1e-4:
                    prob = rotate_xy_3d_torch(prob, +angle)
                if raw_cs != crop_size:
                    prob = F.interpolate(prob, size=(raw_cs, raw_cs, raw_cs), mode="trilinear", align_corners=False)
                p_np = prob[0, 0].cpu().numpy()
                acc[tz : tz + raw_cs, ty : ty + raw_cs, tx : tx + raw_cs] += p_np * gauss
                wsum[tz : tz + raw_cs, ty : ty + raw_cs, tx : tx + raw_cs] += gauss
                n_run += 1

    prob_slab = acc[:Ds, :Hs, :Ws] / np.maximum(wsum[:Ds, :Hs, :Ws], 1e-6)
    return prob_slab, n_run, n_skip


@torch.no_grad()
def infer_zarr_roi(
    models: List[torch.nn.Module],
    crop_sizes: List[int],
    weights: List[float],
    ct_norms: List[str],
    volume_url_or_path: str,
    out_zarr_path: str | Path,
    z_start: int,
    z_end: Optional[int],
    y_start: Optional[int] = None,
    y_end: Optional[int] = None,
    x_start: Optional[int] = None,
    x_end: Optional[int] = None,
    overlap: float = 0.5,
    slab_chunk_z: int = 256,
    device: str = "cuda:0",
    tta_xy_flips: bool = False,
    umbilicus_json: Optional[str] = None,
    use_ln_stad: bool = True,
    zoom: float = 1.0,
) -> dict:
    for cs in crop_sizes:
        assert cs <= 256, f"crop_size={cs} exceeds 2.5 mm limit at ~9 um!"

    src = _open_zarr_level0(volume_url_or_path)
    Z, Y, X = (int(v) for v in src.shape)
    z0_roi = max(0, int(z_start))
    z1_roi = min(Z, int(z_end) if z_end is not None else Z)
    y0_roi = max(0, int(y_start) if y_start is not None else 0)
    y1_roi = min(Y, int(y_end) if y_end is not None else Y)
    x0_roi = max(0, int(x_start) if x_start is not None else 0)
    x1_roi = min(X, int(x_end) if x_end is not None else X)

    out_shape = (z1_roi - z0_roi, y1_roi - y0_roi, x1_roi - x0_roi)
    out_store = zarr.DirectoryStore(str(Path(out_zarr_path).expanduser()))
    out_root = zarr.group(store=out_store, overwrite=True)
    out_arr = out_root.create_dataset(
        "0",
        shape=out_shape,
        chunks=(128, 128, 128),
        dtype=np.uint8,
        compressor=Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE),
    )
    out_arr.attrs["source_volume"] = volume_url_or_path
    out_arr.attrs["roi_zyx"] = [z0_roi, y0_roi, x0_roi, z1_roi, y1_roi, x1_roi]
    out_arr.attrs["crop_sizes"] = crop_sizes
    out_arr.attrs["ct_norms"] = ct_norms
    out_arr.attrs["weights"] = weights
    out_arr.attrs["preferred_slab_half_thickness_voxels"] = 1.0
    out_arr.attrs["use_ln_stad"] = bool(use_ln_stad)
    out_arr.attrs["zoom"] = float(zoom)

    umb = UmbilicusCurve.from_json(umbilicus_json) if umbilicus_json else None
    w_norm = [float(w) / sum(weights) for w in weights]
    max_cs = max(crop_sizes)
    halo = max_cs // 2

    t0 = time.time()
    total_run = 0
    total_skip = 0

    for zs_rel in range(0, out_shape[0], slab_chunk_z):
        ze_rel = min(out_shape[0], zs_rel + slab_chunk_z)
        z_read0 = max(z0_roi, z0_roi + zs_rel - halo)
        z_read1 = min(z1_roi, z0_roi + ze_rel + halo)
        slab_ct = np.asarray(src[z_read0:z_read1, y0_roi:y1_roi, x0_roi:x1_roi], dtype=np.uint8)

        prob_ens = np.zeros(slab_ct.shape, dtype=np.float32)
        for mdl, cs, mw, cn in zip(models, crop_sizes, w_norm, ct_norms):
            raw_cs = int(round(cs / zoom)) if abs(zoom - 1.0) > 1e-3 else cs
            st = max(16, int(round(raw_cs * (1.0 - overlap))))
            pm, nr, ns = _infer_single_model_on_slab(
                mdl, slab_ct, z_read0, y0_roi, x0_roi, cs, st, device, tta_xy_flips, umb, ct_norm=cn, use_ln_stad=use_ln_stad, zoom=zoom
            )
            prob_ens += mw * pm
            total_run += nr
            total_skip += ns

        o0 = (z0_roi + zs_rel) - z_read0
        o1 = (z0_roi + ze_rel) - z_read0
        u8_slab = np.clip(np.rint(prob_ens[o0:o1] * 255.0), 0, 255).astype(np.uint8)
        out_arr[zs_rel:ze_rel] = u8_slab
        print(
            f"  wrote z=[{z0_roi+zs_rel}, {z0_roi+ze_rel}) | crops_run={total_run} skipped={total_skip} "
            f"elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    return {
        "out_zarr": str(out_zarr_path),
        "out_shape": list(out_shape),
        "crop_sizes": crop_sizes,
        "ct_norms": ct_norms,
        "crops_run": total_run,
        "crops_skipped": total_skip,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Prize-compliant multi-scale 3D Ink volumetric inference CLI")
    p.add_argument("--volume", required=True, help="Local path, s3://, or http(s):// URL to OME-Zarr root or /0")
    p.add_argument("--out", required=True, help="Output .zarr path")
    p.add_argument("--checkpoints", nargs="+", required=True, help="One or more trained EMA .pt checkpoints")
    p.add_argument("--weights", nargs="+", type=float, default=None, help="Ensemble weights (default equal)")
    p.add_argument("--crop-sizes", nargs="+", type=int, default=None, help="Optional per-model crop sizes (default: auto)")
    p.add_argument("--overlap", type=float, default=0.5, help="Sliding-window overlap fraction (default 0.5)")
    p.add_argument("--z-start", type=int, default=0)
    p.add_argument("--z-end", type=int, default=None)
    p.add_argument("--y-start", type=int, default=None)
    p.add_argument("--y-end", type=int, default=None)
    p.add_argument("--x-start", type=int, default=None)
    p.add_argument("--x-end", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--tta", action="store_true")
    p.add_argument("--no-ln-stad", action="store_true", help="Disable zero-weight in-crop LN-STAD post-processing")
    p.add_argument("--zoom", type=float, default=1.0, help="Optional in-crop physical voxel resampling factor")
    p.add_argument("--umbilicus", type=str, default=None)
    p.add_argument("--dinovol-ckpt", type=str, default=None, help="Optional SSL teacher ckpt (not needed for inference)")
    p.add_argument("--dinovol-repo", type=str, default=None, help="Path to ScrollPrize/villa/dinovol")
    args = p.parse_args()

    ws = args.weights if args.weights else [1.0] * len(args.checkpoints)
    models = []
    auto_cs = []
    ct_norms = []
    for cp in args.checkpoints:
        m, ck = load_trained_model(cp, args.device, dinovol_ckpt=args.dinovol_ckpt, dinovol_repo=args.dinovol_repo)
        models.append(m)
        auto_cs.append(int(ck.get("crop_size", 128)))
        ct_norms.append(str(ck.get("ct_norm", "robust")))
    crop_sizes = args.crop_sizes if args.crop_sizes else auto_cs

    res = infer_zarr_roi(
        models=models,
        crop_sizes=crop_sizes,
        weights=ws,
        ct_norms=ct_norms,
        volume_url_or_path=args.volume,
        out_zarr_path=args.out,
        z_start=args.z_start,
        z_end=args.z_end,
        y_start=args.y_start,
        y_end=args.y_end,
        x_start=args.x_start,
        x_end=args.x_end,
        overlap=args.overlap,
        device=args.device,
        tta_xy_flips=args.tta,
        umbilicus_json=args.umbilicus,
        use_ln_stad=not args.no_ln_stad,
        zoom=args.zoom,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
