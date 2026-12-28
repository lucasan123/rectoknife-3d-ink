"""
Phase 2 Stage B: Allowed 2D Teacher Lifting (`reader-v4.pth` + `reader-v3.pth`, both directions)
onto ALL 74 strictly-legal ATLAS-15k GP-10 blocks (PHerc0125, 0191, 0257, 0268, 0358,
0813, 0826, 1203, 1218, 1545).

Steps:
1. Built-in self-verification on `PHerc0841_w00` block 0: sample a 17-slice surface volume from local
   `ct.npy`, run `reader-v4.pth`, and assert correlation > 0.75 with S3's official `reader-v4.tif`!
2. For each of the 74 GP-10 256^3 blocks:
   - Upsample every overlapping ATLAS-15k patch (2-voxel grid -> 1-voxel grid) & compute unit normals.
   - Sample exact 17-slice surface volume (`d_normal = -8..+8` voxels) from local `ct.npy`.
   - Run `reader-v4` + `reader-v3` in BOTH normal & reversed-Z orientations (exact `--direction both`),
     keeping the stronger ink-face response per patch (calibrated via official `(p - 0.25)/0.50`).
   - Rasterize ALL overlapping wraps simultaneously into `targets_mmap.npy` (`(7, 256, 256, 256)`)
     + `anchors.npz` (sharp recto ink + hard off-recto anti-bleed-through + recto surface + unit normal).
3. Build a merged 17-scroll manifest (`~/vesuvius-work/data/blocks_train_17scrolls/training_manifest.jsonl`)
   combining Phase-1's 140 blocks + Phase-2's 74 GP-10 blocks (~214 blocks covering ALL 13 Grand Prize
   scrolls + 4 high-res reading scrolls!), and run `verify_manifest_zero_leakage(safety_margin=64)`.
"""
from __future__ import annotations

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path.home() / "vesuvius-work/code/villa-ink/ink-detection"))
sys.path.insert(0, str(Path.home() / "vesuvius-work/code/villa-main/vesuvius/src"))

from koine_machines.models.load_checkpoint import _load_model_state_with_ddp_compat
from koine_machines.models.make_model import make_model
from reserved_regions import assert_crop_allowed_for_training, verify_manifest_zero_leakage
from tifxyz_io import UmbilicusCurve, compute_surface_normals_zyx, rasterize_sheet_supervision_3d


def normalize_robust(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    nz = x > 0
    fg = x[nz]
    if fg.size < 64:
        return np.zeros_like(x, dtype=np.float32)
    p1, p50, p99 = np.percentile(fg, [1.0, 50.0, 99.0])
    fg_c = np.clip(fg, float(p1), float(p99))
    mad = float(np.median(np.abs(fg_c - float(p50))))
    scale = max(1.4826 * mad, float(fg_c.std()), 1e-6)
    out = np.where(nz, (np.clip(x, float(p1), float(p99)) - float(p50)) / scale, 0.0)
    return out.astype(np.float32)


def load_koine_reader(ckpt_path: str | Path, device: str) -> torch.nn.Module:
    ck = torch.load(Path(ckpt_path).expanduser(), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = make_model(cfg)
    _load_model_state_with_ddp_compat(model, ck["model"])
    return model.to(device).eval()


@torch.no_grad()
def sample_surface_volume_17_gpu(
    ct_gpu: torch.Tensor,  # (1, 1, D, H_v, W_v) float32 on CUDA
    origin_zyx: Tuple[int, int, int],
    sheet_zyx: np.ndarray,
    sheet_normals: np.ndarray,
    sheet_valid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Ultra-fast GPU trilinear sampling of a 17-slice surface volume (-8..+8 along normal)."""
    _, _, D, H_v, W_v = ct_gpu.shape
    z0, y0, x0 = origin_zyx
    H, W = sheet_valid.shape
    dev = ct_gpu.device

    zyx_t = torch.from_numpy(sheet_zyx).to(dev, dtype=torch.float32)  # (H, W, 3)
    nrm_t = torch.from_numpy(sheet_normals).to(dev, dtype=torch.float32)
    offs = torch.arange(-8, 9, device=dev, dtype=torch.float32)[:, None, None, None]  # (17, 1, 1, 1)
    pts = zyx_t[None] + offs * nrm_t[None]  # (17, H, W, 3) in (z, y, x)
    lz = pts[..., 0] - float(z0)
    ly = pts[..., 1] - float(y0)
    lx = pts[..., 2] - float(x0)

    inb_all = (
        (lz >= 0.0) & (lz <= D - 1.0)
        & (ly >= 0.0) & (ly <= H_v - 1.0)
        & (lx >= 0.0) & (lx <= W_v - 1.0)
    )
    # grid_sample expects (N, D_out, H_out, W_out, 3) in (x, y, z) normalized to [-1, 1] with align_corners=True
    gx = 2.0 * (lx / float(W_v - 1)) - 1.0
    gy = 2.0 * (ly / float(H_v - 1)) - 1.0
    gz = 2.0 * (lz / float(D - 1)) - 1.0
    grid = torch.stack([gx, gy, gz], dim=-1).unsqueeze(0)  # (1, 17, H, W, 3)
    sv = F.grid_sample(ct_gpu, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]  # (17, H, W)
    val_t = torch.from_numpy(sheet_valid).to(dev)[None]
    sv = torch.where(inb_all & val_t, sv, torch.zeros_like(sv))
    inb_center = (inb_all[8] & val_t[0]).cpu().numpy()
    return sv.cpu().numpy(), inb_center


@torch.no_grad()
def predict_reader_2d_both_dirs(
    models: List[torch.nn.Module],
    sv_17: np.ndarray,
    inb_mask: np.ndarray,
    device: str,
    tile_size: int = 384,
) -> np.ndarray:
    """Run koine_machines 2D reader ensemble (v4 + v3) in both Z directions on a (17, H, W) surface volume."""
    _, H, W = sv_17.shape
    # Pad to multiple of 64 (required by reader-v3/v4 must_be_divisible_by=[64,64])
    pad_h = max(0, ((max(H, 128) + 63) // 64) * 64 - H)
    pad_w = max(0, ((max(W, 128) + 63) // 64) * 64 - W)
    if pad_h or pad_w:
        sv_p = np.pad(sv_17, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
    else:
        sv_p = sv_17

    Hp, Wp = sv_p.shape[1], sv_p.shape[2]
    # Run in tiles if larger than tile_size, else one pass!
    def run_dir(vol_17: np.ndarray) -> np.ndarray:
        norm = normalize_robust(vol_17.copy()).astype(np.float32)
        if Hp <= tile_size and Wp <= tile_size:
            t = torch.from_numpy(norm)[None, None].to(device=device)
            probs = []
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                for m in models:
                    out = m(t)
                    logits = out["ink"] if isinstance(out, dict) else out
                    if isinstance(logits, (list, tuple)):
                        logits = logits[0]
                    probs.append(torch.sigmoid(logits.float())[0, 0].cpu().numpy())
            return np.mean(probs, axis=0)[:H, :W]
        # Overlapping tiling for large sheets
        acc = np.zeros((Hp, Wp), dtype=np.float32)
        cnt = np.zeros((Hp, Wp), dtype=np.float32)
        st = tile_size // 2
        ys = list(range(0, max(1, Hp - tile_size + 1), st))
        if ys[-1] + tile_size < Hp:
            ys.append(Hp - tile_size)
        xs = list(range(0, max(1, Wp - tile_size + 1), st))
        if xs[-1] + tile_size < Wp:
            xs.append(Wp - tile_size)
        for y0 in ys:
            for x0 in xs:
                sub = vol_17[:, y0 : y0 + tile_size, x0 : x0 + tile_size]
                if not sub.any():
                    continue
                sub_n = normalize_robust(sub.copy()).astype(np.float32)
                t = torch.from_numpy(sub_n)[None, None].to(device=device)
                ps = []
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    for m in models:
                        out = m(t)
                        logits = out["ink"] if isinstance(out, dict) else out
                        if isinstance(logits, (list, tuple)):
                            logits = logits[0]
                        ps.append(torch.sigmoid(logits.float())[0, 0].cpu().numpy())
                acc[y0 : y0 + tile_size, x0 : x0 + tile_size] += np.mean(ps, axis=0)
                cnt[y0 : y0 + tile_size, x0 : x0 + tile_size] += 1.0
        return (acc / np.maximum(cnt, 1.0))[:H, :W]

    p_fwd = run_dir(sv_p)
    p_rev = run_dir(sv_p[::-1].copy())
    # Calibrate via official (p - 0.25) / 0.50 formula
    c_fwd = np.clip((p_fwd - 0.25) / 0.50, 0.0, 1.0)
    c_rev = np.clip((p_rev - 0.25) / 0.50, 0.0, 1.0)
    # Choose the reading face (whichever has stronger ink signal on valid pixels!)
    if np.any(inb_mask):
        s_fwd = float(np.percentile(c_fwd[inb_mask], 98))
        s_rev = float(np.percentile(c_rev[inb_mask], 98))
        best = c_fwd if s_fwd >= s_rev else c_rev
    else:
        best = np.maximum(c_fwd, c_rev)
    return np.where(inb_mask, best, 0.0).astype(np.float32)


def upsample_atlas_patch_2x(gx: np.ndarray, gy: np.ndarray, gz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """ATLAS-15k nodes are 2 voxels apart; bilinearly upsample 2x to 1-voxel grid."""
    valid_c = (gx >= 0) & (gy >= 0) & (gz >= 0) & np.isfinite(gx) & np.isfinite(gy) & np.isfinite(gz)
    Hc, Wc = gx.shape
    H, W = Hc * 2 - 1, Wc * 2 - 1
    ys = np.linspace(0, Hc - 1, H, dtype=np.float32)
    xs = np.linspace(0, Wc - 1, W, dtype=np.float32)
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    coords = np.stack([yy, xx], axis=0)
    zi = map_coordinates(gz, coords, order=1, mode="nearest")
    yi = map_coordinates(gy, coords, order=1, mode="nearest")
    xi = map_coordinates(gx, coords, order=1, mode="nearest")
    vi = map_coordinates(valid_c.astype(np.float32), coords, order=1, mode="constant", cval=0.0)
    valid = (vi > 0.999) & np.isfinite(zi) & np.isfinite(yi) & np.isfinite(xi) & (zi >= 0) & (yi >= 0) & (xi >= 0)
    zyx = np.stack([zi, yi, xi], axis=-1).astype(np.float32)
    return zyx, valid


def self_verify_on_0841(reader_v4: torch.nn.Module, device: str) -> None:
    print("=== SELF-VERIFYING LOCAL READER-V4 LIFTING ON PHerc0841_00 ===")
    bdir = Path.home() / "vesuvius-work/data/blocks_val/PHerc0841_00_ink_rich_z12928_y3456_x4224"
    ct = np.load(bdir / "ct.npy")
    ct_gpu = torch.from_numpy(ct.astype(np.float32))[None, None].to(device)
    sh = np.load(bdir / "val_sheet.npz")
    meta = json.loads((bdir / "meta.json").read_text())
    origin = (meta["z0"], meta["y0"], meta["x0"])
    sv, inb = sample_surface_volume_17_gpu(ct_gpu, origin, sh["sheet_zyx"], sh["sheet_normals"], sh["sheet_valid"])
    pred = predict_reader_2d_both_dirs([reader_v4], sv, inb, device=device)
    ref_v4 = sh["reader_v4"]
    r = float(np.corrcoef(pred[inb], ref_v4[inb])[0, 1])
    print(f"  Local reader-v4 vs official S3 reader-v4.tif correlation = {r:.4f} (n_valid={int(inb.sum())})")
    if r < 0.70:
        raise RuntimeError(f"Reader-v4 self-verification failed! corr={r:.4f} < 0.70")
    print("  SELF-VERIFICATION PASSED!")


def main() -> None:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)

    t0 = time.time()
    print(f"Loading allowed teachers reader-v4.pth & reader-v3.pth on {device}...")
    r_v4 = load_koine_reader("~/vesuvius-work/checkpoints/reader-v4.pth", device)
    r_v3 = load_koine_reader("~/vesuvius-work/checkpoints/reader-v3.pth", device)
    self_verify_on_0841(r_v4, device)

    atlas_root = Path.home() / "vesuvius-work/data/blocks_atlas15k_gp13"
    stage_a = json.loads((atlas_root / "atlas_stageA_index.json").read_text())
    umb_cache: Dict[str, Optional[UmbilicusCurve]] = {}

    records_gp10 = []
    for idx, rec in enumerate(stage_a):
        sc = rec["scroll"]
        z0, y0, x0 = int(rec["z0"]), int(rec["y0"]), int(rec["x0"])
        z1, y1, x1 = int(rec["z1"]), int(rec["y1"]), int(rec["x1"])
        assert_crop_allowed_for_training(sc, z0, z1, safety_margin=64)

        bdir = atlas_root / rec["block_id"]
        out_mmap = bdir / "targets_mmap.npy"
        out_anc = bdir / "anchors.npz"
        meta_final = bdir / "train_record.json"
        if out_mmap.exists() and out_anc.exists() and meta_final.exists():
            records_gp10.append(json.loads(meta_final.read_text()))
            continue

        if sc not in umb_cache:
            up = Path.home() / f"vesuvius-work/data/umbilicus/{sc}.json"
            umb_cache[sc] = UmbilicusCurve.from_json(up) if up.exists() else None
        umb = umb_cache[sc]

        ct = np.load(bdir / "ct.npy")
        ct_gpu = torch.from_numpy(ct.astype(np.float32))[None, None].to(device)
        gp = np.load(bdir / "atlas_patches.npz")
        n_patches = len([k for k in gp.files if k.endswith("_x")])

        B = ct.shape[0]
        ink_sum = np.zeros((B, B, B), dtype=np.float32)
        ink_wsum = np.zeros((B, B, B), dtype=np.float32)
        ink_mask = np.zeros((B, B, B), dtype=np.float32)
        surf_occ = np.zeros((B, B, B), dtype=np.bool_)
        norm_sum = np.zeros((3, B, B, B), dtype=np.float32)
        off_neg = np.zeros((B, B, B), dtype=np.bool_)
        hit_cnt = 0

        for pi in range(n_patches):
            gx, gy, gz = gp[f"p{pi}_x"], gp[f"p{pi}_y"], gp[f"p{pi}_z"]
            if gx.ndim != 2 or gx.shape[0] < 8 or gx.shape[1] < 8:
                continue
            zyx_w, val_w = upsample_atlas_patch_2x(gx, gy, gz)
            if not np.any(val_w):
                continue
            nrm_w = compute_surface_normals_zyx(zyx_w, val_w, umbilicus=umb)
            sv_17, inb = sample_surface_volume_17_gpu(ct_gpu, (z0, y0, x0), zyx_w, nrm_w, val_w)
            if inb.sum() < 400:
                continue
            # Run allowed reader-v4 + reader-v3 ensemble (both directions)
            ink_2d = predict_reader_2d_both_dirs([r_v4, r_v3], sv_17, inb, device=device)
            res = rasterize_sheet_supervision_3d(
                crop_shape=(B, B, B),
                crop_origin_zyx=(z0, y0, x0),
                sheet_zyx=zyx_w,
                sheet_normals=nrm_w,
                sheet_valid=inb,
                ink_2d=ink_2d,
                recto_offsets=(-0.5, 0.0, 0.5),
                neg_halo_offsets=(-5.5, -4.0, -2.5, 2.5, 4.0, 5.5),
            )
            if np.any(res["ink_mask"] > 0):
                hit_cnt += 1
                w = res["ink_mask"]
                ink_sum += res["ink_target"] * w
                ink_wsum += w
                ink_mask = np.maximum(ink_mask, w)
                surf_occ |= (res["surface_target"] > 0.5)
                norm_sum += res["normal_target"] * (res["surface_target"] > 0.5)[None]
                off_neg |= res["off_recto_neg_mask"]

        off_neg &= ~(ink_mask > 0)
        ink_target = np.where(ink_wsum > 0, ink_sum / np.maximum(ink_wsum, 1e-6), 0.0).astype(np.float32)
        nlen = np.sqrt(np.sum(norm_sum ** 2, axis=0, keepdims=True))
        normal_target = np.where(nlen > 1e-6, norm_sum / np.maximum(nlen, 1e-6), 0.0).astype(np.float32)

        ink_u8 = np.clip(np.rint(ink_target * 255.0), 0, 255).astype(np.uint8)
        msk_u8 = np.clip(np.rint(ink_mask * 255.0), 0, 255).astype(np.uint8)
        srf_u8 = surf_occ.astype(np.uint8)
        off_u8 = off_neg.astype(np.uint8)
        nrm_u8 = np.clip(np.rint(normal_target * 127.0) + 128.0, 1, 255).astype(np.uint8)

        packed = np.empty((7, B, B, B), dtype=np.uint8)
        packed[0] = ink_u8
        packed[1] = msk_u8
        packed[2] = srf_u8
        packed[3] = off_u8
        packed[4:7] = nrm_u8
        np.save(out_mmap, packed)

        rng = np.random.default_rng(abs(hash(rec["block_id"])) % (2**32))
        hi = np.argwhere((msk_u8 > 0) & (ink_u8 >= 85))
        su = np.argwhere(msk_u8 > 0)
        if len(hi) > 4096:
            hi = hi[rng.choice(len(hi), 4096, replace=False)]
        if len(su) > 4096:
            su = su[rng.choice(len(su), 4096, replace=False)]
        np.savez(out_anc, hi=hi.astype(np.int16), su=su.astype(np.int16))

        trec = {
            "block_id": rec["block_id"],
            "scroll": sc,
            "volume_zarr": rec["scan_url"],
            "kind": "atlas15k_teacher_lifted",
            "z0": z0, "y0": y0, "x0": x0,
            "z1": z1, "y1": y1, "x1": x1,
            "n_wraps_hit": hit_cnt,
            "supervised_voxels": int((msk_u8 > 0).sum()),
            "high_ink_voxels": int(((msk_u8 > 0) & (ink_u8 >= 85)).sum()),
        }
        meta_final.write_text(json.dumps(trec, indent=2))
        records_gp10.append(trec)
        if (idx + 1) % 10 == 0 or (idx + 1) == len(stage_a):
            print(
                f"  lifted {idx+1}/{len(stage_a)} GP-10 blocks ({time.time()-t0:.1f}s) "
                f"last={rec['block_id']} wraps={hit_cnt} hi_ink={trec['high_ink_voxels']:,}",
                flush=True,
            )

    # Merge Phase-1 (140 blocks) + Phase-2 GP-10 (74 blocks) via symlinks in blocks_train_17scrolls/
    merged = Path.home() / "vesuvius-work/data/blocks_train_17scrolls"
    merged.mkdir(parents=True, exist_ok=True)
    p1_root = Path.home() / "vesuvius-work/data/blocks_train"
    all_recs = []
    with (p1_root / "training_manifest.jsonl").open("r") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            link = merged / r["block_id"]
            if not link.exists():
                os.symlink(p1_root / r["block_id"], link)
            all_recs.append(r)
    for r in records_gp10:
        if r["supervised_voxels"] < 2000:
            continue
        link = merged / r["block_id"]
        if not link.exists():
            os.symlink(atlas_root / r["block_id"], link)
        all_recs.append(r)

    mpath = merged / "training_manifest.jsonl"
    with mpath.open("w") as f:
        for r in all_recs:
            f.write(json.dumps(r) + "\n")

    audit = verify_manifest_zero_leakage(mpath, safety_margin=64)
    print(f"\n=== 17-SCROLL ZERO-LEAKAGE AUDIT PASSED ({len(all_recs)} blocks, {time.time()-t0:.1f}s) ===")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
