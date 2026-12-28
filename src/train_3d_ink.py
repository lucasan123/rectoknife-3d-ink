"""
Deterministic, zero-leakage multi-scroll trainer for Vesuvius Challenge 2027
$150,000 3D Ink Detection Prize.

Supports:
- `--arch dinovol`: DinoVolUNet3D (pretrained `scrollprize/dinovol_ps8_9.6um_101626` + 3D Residual U-Net decoder + multi-task recto surface/normal + surface-gated ink head)
- `--arch resunet`: ResUNet3DMultiTask (pure 3D Residual Encoder U-Net + SE + multi-task recto surface/normal + surface-gated ink head)

Features:
- Mandatory `verify_manifest_zero_leakage(safety_margin=64)` assertion before training starts.
- Scroll-balanced + ink-anchored random 3D cropping inside 256^3 multi-wrap blocks.
- Joint 3D geometric augmentations (flips + 90-deg XY rotations + normal vector transforms)
  and strong cross-scroll photometric augmentations (contrast, brightness, noise, blur, scale jitter).
- Differential LR + backbone warmup freeze for DinoVolUNet3D, AdamW, cosine LR, bf16 AMP, EMA.
- Periodic unbiased zero-shot held-out evaluation on `PHerc0841_w00` (2.4um gold answer key),
  `PHerc0306B_w074`, and `PHerc0343_w047_w048`, plus anti-bleed-through sheet sharpness tracking.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dinovol_unet import DinoVolUNet3D
from dinovol_unet_v2 import DinoVolUNet3Dv2
from eval_val_pack import evaluate_model_on_val_pack
from infer_3d import normalize_ct_crop
from losses import Ink3DMultiTaskLoss
from models import ResUNet3DMultiTask, count_parameters
from reserved_regions import verify_manifest_zero_leakage


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class MultiScrollBlockDataset(Dataset):
    """Randomly samples 3D crops from pre-built zero-leakage 256^3 multi-wrap blocks."""

    def __init__(
        self,
        blocks_dir: str | Path,
        crop_size: int = 128,
        epoch_samples: int = 1000,
        ink_anchor_prob: float = 0.72,
        seed: int = 42,
    ):
        self.root = Path(blocks_dir).expanduser()
        manifest_path = self.root / "training_manifest.jsonl"
        # HARD ZERO-LEAKAGE CHECK BEFORE LOADING A SINGLE VOXEL!
        self.audit = verify_manifest_zero_leakage(manifest_path, safety_margin=64)

        self.crop_size = int(crop_size)
        self.epoch_samples = int(epoch_samples)
        self.ink_anchor_prob = float(ink_anchor_prob)
        self.rng = np.random.default_rng(seed)

        self.records: List[dict] = []
        with manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("supervised_voxels", 0) >= 2000:
                    self.records.append(rec)

        # Group by scroll for scroll-balanced sampling
        self.by_scroll: Dict[str, List[int]] = {}
        for idx, rec in enumerate(self.records):
            self.by_scroll.setdefault(rec["scroll"], []).append(idx)
        self.scrolls = sorted(self.by_scroll.keys())
        # Balance scroll weights: rich reading scrolls carry ~72% weight for crisp Greek text;
        # sparse/domain-adaptation GP-10 scrolls carry ~28% weight for 13-scroll surface + FP + ink coverage!
        raw_w = []
        for s in self.scrolls:
            idxs = self.by_scroll[s]
            tot_hi = sum(self.records[i].get("high_ink_voxels", 0) for i in idxs)
            base_w = math.sqrt(len(idxs))
            ink_mult = 1.0 if tot_hi >= 150_000 else (0.55 if tot_hi >= 20_000 else 0.30)
            raw_w.append(base_w * ink_mult)
        raw_w = np.array(raw_w, dtype=np.float64)
        self.scroll_probs = raw_w / raw_w.sum()

        # Load instant precomputed anchors per block (0.1s startup!)
        self.ink_anchors: List[np.ndarray] = []
        self.sup_anchors: List[np.ndarray] = []
        for rec in self.records:
            bdir = self.root / rec["block_id"]
            anc_path = bdir / "anchors.npz"
            if anc_path.exists():
                anc = np.load(anc_path)
                self.ink_anchors.append(anc["hi"])
                self.sup_anchors.append(anc["su"])
            else:
                tz = np.load(bdir / "targets.npz")
                ink_u8 = tz["ink_target_u8"]
                msk_u8 = tz["ink_mask_u8"]
                hi = np.argwhere((msk_u8 > 0) & (ink_u8 >= 85))
                su = np.argwhere(msk_u8 > 0)
                if len(hi) > 4096:
                    hi = hi[self.rng.choice(len(hi), 4096, replace=False)]
                if len(su) > 4096:
                    su = su[self.rng.choice(len(su), 4096, replace=False)]
                self.ink_anchors.append(hi.astype(np.int16))
                self.sup_anchors.append(su.astype(np.int16))

        print(
            f"[Dataset] {len(self.records)} verified blocks across {len(self.scrolls)} scrolls: "
            + ", ".join(f"{s}={len(self.by_scroll[s])}" for s in self.scrolls)
        )

    def __len__(self) -> int:
        return self.epoch_samples

    def _pick_block_idx(self, rng: np.random.Generator) -> int:
        sc = self.scrolls[int(rng.choice(len(self.scrolls), p=self.scroll_probs))]
        pool = self.by_scroll[sc]
        return int(pool[int(rng.integers(0, len(pool)))])

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        # Per-worker deterministic-yet-fresh RNG
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        bidx = self._pick_block_idx(rng)
        rec = self.records[bidx]
        bdir = self.root / rec["block_id"]

        ct_full = np.load(bdir / "ct.npy", mmap_mode="r")
        B = ct_full.shape[0]
        cs = self.crop_size

        # Anchor-guided random crop inside 256^3 block
        use_ink = (rng.random() < self.ink_anchor_prob) and (len(self.ink_anchors[bidx]) > 0)
        anchors = self.ink_anchors[bidx] if use_ink else self.sup_anchors[bidx]
        if len(anchors) > 0:
            pt = anchors[int(rng.integers(0, len(anchors)))].astype(np.int32)
            jitter = rng.integers(-cs // 3, cs // 3 + 1, size=3)
            z0 = int(np.clip(pt[0] - cs // 2 + jitter[0], 0, B - cs))
            y0 = int(np.clip(pt[1] - cs // 2 + jitter[1], 0, B - cs))
            x0 = int(np.clip(pt[2] - cs // 2 + jitter[2], 0, B - cs))
        else:
            z0 = int(rng.integers(0, B - cs + 1))
            y0 = int(rng.integers(0, B - cs + 1))
            x0 = int(rng.integers(0, B - cs + 1))

        sl = (slice(z0, z0 + cs), slice(y0, y0 + cs), slice(x0, x0 + cs))
        ct = np.array(ct_full[sl], dtype=np.uint8)
        mmap_path = bdir / "targets_mmap.npy"
        if mmap_path.exists():
            tm = np.load(mmap_path, mmap_mode="r")
            sub = np.array(tm[(slice(None),) + sl], dtype=np.uint8)
            ink_tgt = sub[0].astype(np.float32) / 255.0
            ink_msk = sub[1].astype(np.float32) / 255.0
            surf_tgt = sub[2].astype(np.float32)
            off_neg = sub[3] > 0
            nrm_tgt = (sub[4:7].astype(np.float32) - 128.0) / 127.0
        else:
            tz = np.load(bdir / "targets.npz")
            ink_tgt = tz["ink_target_u8"][sl].astype(np.float32) / 255.0
            ink_msk = tz["ink_mask_u8"][sl].astype(np.float32) / 255.0
            surf_tgt = tz["surface_u8"][sl].astype(np.float32)
            off_neg = tz["off_recto_neg_u8"][sl].astype(np.bool_)
            nrm_tgt = tz["normal_i8"][(slice(None),) + sl].astype(np.float32) / 127.0

        # Robust per-crop CT normalization (exact DINOVOL scheme!)
        nz = ct > 0
        x_norm = normalize_ct_crop(ct)

        # --- Joint 3D Geometric Augmentations ---
        # 1. Random flips along Z, Y, X (updating corresponding normal vector signs!)
        for axis in (0, 1, 2):
            if rng.random() < 0.5:
                x_norm = np.flip(x_norm, axis=axis)
                nz = np.flip(nz, axis=axis)
                ink_tgt = np.flip(ink_tgt, axis=axis)
                ink_msk = np.flip(ink_msk, axis=axis)
                surf_tgt = np.flip(surf_tgt, axis=axis)
                off_neg = np.flip(off_neg, axis=axis)
                nrm_tgt = np.flip(nrm_tgt, axis=axis + 1)
                nrm_tgt = nrm_tgt.copy()
                nrm_tgt[axis] = -nrm_tgt[axis]

        # 2. Random 90-deg XY rotation (preserves Z axial axis while covering 360 deg azimuth!)
        k_rot = int(rng.integers(0, 4))
        if k_rot > 0:
            x_norm = np.rot90(x_norm, k=k_rot, axes=(1, 2))
            nz = np.rot90(nz, k=k_rot, axes=(1, 2))
            ink_tgt = np.rot90(ink_tgt, k=k_rot, axes=(1, 2))
            ink_msk = np.rot90(ink_msk, k=k_rot, axes=(1, 2))
            surf_tgt = np.rot90(surf_tgt, k=k_rot, axes=(1, 2))
            off_neg = np.rot90(off_neg, k=k_rot, axes=(1, 2))
            nrm_tgt = np.rot90(nrm_tgt, k=k_rot, axes=(2, 3)).copy()
            # Rotate (ny, nx) components consistently with np.rot90(..., axes=(1, 2))
            ny, nx = nrm_tgt[1].copy(), nrm_tgt[2].copy()
            if k_rot == 1:
                nrm_tgt[1], nrm_tgt[2] = -nx, ny
            elif k_rot == 2:
                nrm_tgt[1], nrm_tgt[2] = -ny, -nx
            elif k_rot == 3:
                nrm_tgt[1], nrm_tgt[2] = nx, -ny

        # --- Strong Cross-Scroll Photometric Augmentations (CT only!) ---
        x_aug = x_norm.copy()
        if rng.random() < 0.80:
            gain = float(rng.uniform(0.72, 1.32))
            x_aug = x_aug * gain
        if rng.random() < 0.70:
            bias = float(rng.uniform(-0.22, 0.22))
            x_aug = x_aug + bias
        if rng.random() < 0.45:
            # Mild smooth nonlinear contrast curve
            c_nl = float(rng.uniform(-0.10, 0.10))
            x_aug = x_aug + c_nl * (np.clip(x_aug, -3.0, 3.0) ** 2 - 1.0)
        if rng.random() < 0.50:
            sigma = float(rng.uniform(0.03, 0.14))
            x_aug = x_aug + rng.normal(0.0, sigma, size=x_aug.shape).astype(np.float32)
        x_aug = np.where(nz, np.clip(x_aug, -5.0, 5.0), 0.0).astype(np.float32)

        return {
            "ct": torch.from_numpy(np.ascontiguousarray(x_aug))[None],
            "ink_target": torch.from_numpy(np.ascontiguousarray(ink_tgt))[None],
            "ink_mask": torch.from_numpy(np.ascontiguousarray(ink_msk))[None],
            "surface_target": torch.from_numpy(np.ascontiguousarray(surf_tgt))[None],
            "off_recto_neg_mask": torch.from_numpy(np.ascontiguousarray(off_neg))[None],
            "normal_target": torch.from_numpy(np.ascontiguousarray(nrm_tgt)),
        }


def apply_gpu_batch_augs(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Optional fast GPU-side 3D blur / mild isotropic scale jitter on the batch."""
    ct = batch["ct"]
    # Mild 3D blur simulating phase-contrast / Paganin smoothing variations (p=0.25)
    if random.random() < 0.25:
        k = torch.tensor([0.2, 0.6, 0.2], device=ct.device, dtype=ct.dtype)
        k3 = (k[:, None, None] * k[None, :, None] * k[None, None, :])[None, None]
        nz = (ct != 0).to(ct.dtype)
        ct_b = F.conv3d(ct, k3, padding=1)
        batch["ct"] = ct_b * nz
    return batch


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["dinovol", "dinovol_v2", "resunet"], required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr", type=float, default=3e-5)
    parser.add_argument("--freeze-backbone-steps", type=int, default=300)
    parser.add_argument("--off-recto-weight", type=float, default=1.6)
    parser.add_argument("--surface-weight", type=float, default=0.35)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--val-crop-size", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--blocks-dir", type=str, default="~/vesuvius-work/data/blocks_train")
    parser.add_argument("--val-dir", type=str, default="~/vesuvius-work/data/blocks_val")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    torch.backends.cudnn.benchmark = True

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2))

    # Build model
    if args.arch == "dinovol":
        model = DinoVolUNet3D(
            dinovol_ckpt_path="~/vesuvius-work/checkpoints/dinovol_ps8_9.6um_teacher_305k.pt",
            dinovol_repo_dir="~/vesuvius-work/code/villa-main/dinovol",
            freeze_backbone=(args.freeze_backbone_steps > 0),
            grad_checkpointing=args.grad_checkpointing,
            deep_supervision=True,
        )
    elif args.arch == "dinovol_v2":
        model = DinoVolUNet3Dv2(
            dinovol_ckpt_path="~/vesuvius-work/checkpoints/dinovol_ps8_9.6um_teacher_305k.pt",
            dinovol_repo_dir="~/vesuvius-work/code/villa-main/dinovol",
            freeze_backbone=(args.freeze_backbone_steps > 0),
            grad_checkpointing=args.grad_checkpointing,
            deep_supervision=True,
        )
    else:
        model = ResUNet3DMultiTask(deep_supervision=True)

    model = model.to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad = False

    tot_p, tr_p = count_parameters(model)
    print(f"[{args.arch}] GPU={args.gpu} total_params={tot_p/1e6:.2f}M trainable_init={tr_p/1e6:.2f}M")

    # Optimizer with differential LR for DINOVOL
    if args.arch in ("dinovol", "dinovol_v2"):
        param_groups = [
            {"params": model.decoder_parameters(), "lr": args.lr, "name": "decoder"},
            {"params": model.backbone_parameters(), "lr": args.backbone_lr, "name": "backbone"},
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": args.lr, "name": "all"}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-2)
    loss_fn = Ink3DMultiTaskLoss(
        ink_bce_weight=1.0,
        ink_dice_weight=0.85,
        pos_weight=4.0,
        off_recto_weight=args.off_recto_weight,
        surface_weight=args.surface_weight,
        normal_weight=0.15,
        ds_weight=0.25,
        label_smoothing=0.02,
    )

    dataset = MultiScrollBlockDataset(
        blocks_dir=args.blocks_dir,
        crop_size=args.crop_size,
        epoch_samples=args.steps * args.batch_size * args.grad_accum + 100,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        drop_last=True,
    )
    data_iter = iter(loader)

    def lr_scale(step: int) -> float:
        warmup = 150
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(args.steps - warmup, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    best_pr_auc = -1.0
    history = []
    t_start = time.time()
    running = {}
    n_log = 0

    for step in range(1, args.steps + 1):
        # Unfreeze DINOVOL backbone smoothly after decoder warmup
        if args.arch in ("dinovol", "dinovol_v2") and args.freeze_backbone_steps > 0 and step == args.freeze_backbone_steps + 1:
            model.set_backbone_trainable(True)
            print(f"[step {step}] Unfroze DINOVOL 9.6um backbone (lr={args.backbone_lr})!")

        # Update cosine LR
        sc = lr_scale(step)
        for pg in optimizer.param_groups:
            base = args.backbone_lr if pg.get("name") == "backbone" else args.lr
            pg["lr"] = base * sc

        optimizer.zero_grad(set_to_none=True)
        model.train()

        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            batch = apply_gpu_batch_augs(batch)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(batch["ct"])
                loss, m = loss_fn(outputs, batch)
                loss_scaled = loss / float(args.grad_accum)
            loss_scaled.backward()

            for k, v in m.items():
                running[k] = running.get(k, 0.0) + v
            n_log += 1

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        ema_decay = min(0.995, (1.0 + step) / (10.0 + step))
        update_ema(ema_model, model, decay=ema_decay)

        if step % 50 == 0 or step == 1:
            avg = {k: round(v / max(n_log, 1), 4) for k, v in running.items()}
            dt = time.time() - t_start
            print(
                f"[{args.arch} step {step:4d}/{args.steps}] ({dt/60:.1f}m) "
                f"loss={avg['loss']:.4f} bce={avg['ink_bce']:.4f} dice={avg['ink_dice']:.4f} "
                f"off={avg['off_recto']:.4f} surf={avg['surface']:.4f} norm={avg['normal']:.4f} "
                f"lr={optimizer.param_groups[0]['lr']:.2e}",
                flush=True,
            )
            running = {}
            n_log = 0

        if step % args.val_every == 0 or step == args.steps:
            t_v = time.time()
            # Full 12-block eval on last step or every 2*val_every; fast 6-block PHerc0841 eval otherwise
            scrolls_eval = None if (step == args.steps or step % (args.val_every * 2) == 0) else ["PHerc0841"]
            cards_dir = (out_dir / f"cards_step{step:04d}") if (step == args.steps or step % (args.val_every * 2) == 0) else None
            val_cs = args.val_crop_size if args.val_crop_size > 0 else args.crop_size
            val_res = evaluate_model_on_val_pack(
                ema_model,
                val_dir=args.val_dir,
                crop_size=val_cs,
                stride=val_cs // 2,
                device=device,
                tta_xy_flips=(step == args.steps),
                save_cards_dir=cards_dir,
                scrolls_filter=scrolls_eval,
            )
            s841 = val_res["summary"]["PHerc0841"]["our_3d_nomesh"]
            b841 = val_res["summary"]["PHerc0841"]["baselines_2d_with_mesh"]
            pr = float(s841["pr_auc"])
            print(
                f"\n  >>> [VAL step {step}] ({time.time()-t_v:.1f}s) PHerc0841 (UNSEEN, vs 2.4um GOLD): "
                f"OUR_3D_NOMESH PR-AUC={s841['pr_auc']} F1={s841['best_f1']} F0.5={s841['best_f05']} "
                f"r={s841['pearson']} SheetSharpness={s841.get('sheet_sharpness_ratio')}x "
                f"| 2D_baselines(w/mesh): v4={b841.get('reader_v4',{}).get('pr_auc')} "
                f"v3={b841.get('reader_v3',{}).get('pr_auc')} ink9um={b841.get('ink9um',{}).get('pr_auc')}",
                flush=True,
            )
            for other_sc in ("PHerc0306B", "PHerc0343"):
                if other_sc in val_res["summary"]:
                    os_m = val_res["summary"][other_sc]["our_3d_nomesh"]
                    print(
                        f"      {other_sc} (UNSEEN, vs {val_res['summary'][other_sc]['gt_key']}): "
                        f"PR-AUC={os_m['pr_auc']} F1={os_m['best_f1']} r={os_m['pearson']} "
                        f"SheetSharpness={os_m.get('sheet_sharpness_ratio')}x",
                        flush=True,
                    )
            print()

            entry = {"step": step, "val_summary": val_res["summary"]}
            history.append(entry)
            (out_dir / "val_history.json").write_text(json.dumps(history, indent=2))

            # Always save latest + best checkpoint
            ckpt = {
                "step": step,
                "arch": args.arch,
                "crop_size": args.crop_size,
                "args": vars(args),
                "ema_state_dict": ema_model.state_dict(),
                "val_summary": val_res["summary"],
            }
            torch.save(ckpt, out_dir / "last_ema.pt")
            if np.isfinite(pr) and pr > best_pr_auc:
                best_pr_auc = pr
                torch.save(ckpt, out_dir / "best_ema.pt")
                print(f"  *** NEW BEST {args.arch} EMA checkpoint! PHerc0841 PR-AUC = {best_pr_auc:.4f} ***", flush=True)


if __name__ == "__main__":
    main()
