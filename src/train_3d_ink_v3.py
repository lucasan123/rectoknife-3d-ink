"""
RectoKnife-3D v3 Training Harness (70.8M Native 192^3, 25 Zero-Leakage Scrolls).
Supports both whitelisted 192^3 super-backbones:
  - `--variant dinovol_192` (`dinovol_8um_ps192_640k.pt`, ct_norm='robust')
  - `--variant wsm_v3`      (`wsm_v3.pt`, ct_norm='zscore_nonzero')

Key v3 upgrades:
  1. 3-way balanced anchor sampling (45% high-ink / 35% blank-papyrus recto / 20% random recto)
     + precision-calibrated loss (`pos_weight=2.0`, `tversky=(0.55, 0.45)`) -> eliminates gray
     background papyrus-fiber haze on wide 9mm panoramic pages!
  2. Native 192^3 (1.80 mm) full-letter receptive field + replicate-padded checkerboard-free decoder.
  3. Periodic unbiased zero-shot validation across ALL 3 unseen scrolls (PHerc0841 vs 2.4um Gold,
     PHerc0306B, PHerc0343) using exact matching `ct_norm` and EMA weights.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dinovol_unet_v3 import DinoVolUNet3Dv3
from eval_val_pack import evaluate_model_on_val_pack
from infer_3d import normalize_ct_crop
from losses import Ink3DMultiTaskLoss
from reserved_regions import verify_manifest_zero_leakage


class MultiScroll3DDatasetV3(Dataset):
    def __init__(
        self,
        blocks_dir: str | Path,
        crop_size: int = 192,
        epoch_samples: int = 2000,
        ink_anchor_prob: float = 0.45,
        blank_anchor_prob: float = 0.35,
        ct_norm: str = "robust",
        seed: int = 42,
    ):
        self.root = Path(blocks_dir).expanduser()
        manifest = self.root / "training_manifest.jsonl"
        audit = verify_manifest_zero_leakage(manifest, safety_margin=64)
        self.records: List[dict] = []
        with open(manifest, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.records.append(json.loads(line))
        self.crop_size = int(crop_size)
        self.epoch_samples = int(epoch_samples)
        self.ink_anchor_prob = float(ink_anchor_prob)
        self.blank_anchor_prob = float(blank_anchor_prob)
        self.ct_norm = ct_norm

        self.by_scroll: Dict[str, List[int]] = {}
        for idx, rec in enumerate(self.records):
            self.by_scroll.setdefault(rec["scroll"], []).append(idx)
        self.scrolls = sorted(self.by_scroll.keys())

        # Balanced cross-scroll sampling across all 25 scrolls (both 8.64um and 9.36um!)
        raw_w = []
        for s in self.scrolls:
            idxs = self.by_scroll[s]
            tot_hi = sum(self.records[i].get("high_ink_voxels", 0) for i in idxs)
            base_w = math.sqrt(len(idxs))
            ink_mult = 1.0 if tot_hi >= 120_000 else (0.65 if tot_hi >= 15_000 else 0.40)
            raw_w.append(base_w * ink_mult)
        raw_w = np.array(raw_w, dtype=np.float64)
        self.scroll_probs = raw_w / raw_w.sum()

        self.ink_anchors: List[np.ndarray] = []
        self.blank_anchors: List[np.ndarray] = []
        self.sup_anchors: List[np.ndarray] = []
        for rec in self.records:
            bdir = self.root / rec["block_id"]
            anc = np.load(bdir / "anchors.npz")
            self.ink_anchors.append(anc["hi"])
            self.sup_anchors.append(anc["su"])
            self.blank_anchors.append(anc["lo"] if "lo" in anc.files else anc["su"])

        print(
            f"[DatasetV3] {len(self.records)} ZERO-LEAKAGE blocks across {len(self.scrolls)} scrolls "
            f"(ct_norm={ct_norm}, ink_p={ink_anchor_prob}, blank_p={blank_anchor_prob}): "
            + ", ".join(f"{s}={len(self.by_scroll[s])}" for s in self.scrolls),
            flush=True,
        )

    def __len__(self) -> int:
        return self.epoch_samples

    def _pick_block_idx(self, rng: np.random.Generator) -> int:
        sc = self.scrolls[int(rng.choice(len(self.scrolls), p=self.scroll_probs))]
        pool = self.by_scroll[sc]
        return int(pool[int(rng.integers(0, len(pool)))])

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        bidx = self._pick_block_idx(rng)
        rec = self.records[bidx]
        bdir = self.root / rec["block_id"]

        ct_full = np.load(bdir / "ct.npy", mmap_mode="r")
        B = ct_full.shape[0]
        cs = self.crop_size

        u = rng.random()
        if u < self.ink_anchor_prob and len(self.ink_anchors[bidx]) > 0:
            anchors = self.ink_anchors[bidx]
        elif u < self.ink_anchor_prob + self.blank_anchor_prob and len(self.blank_anchors[bidx]) > 0:
            anchors = self.blank_anchors[bidx]
        else:
            anchors = self.sup_anchors[bidx]

        if len(anchors) > 0:
            pt = anchors[int(rng.integers(0, len(anchors)))].astype(np.int32)
            jitter = rng.integers(-cs // 4, cs // 4 + 1, size=3)
            z0 = int(np.clip(pt[0] - cs // 2 + jitter[0], 0, B - cs))
            y0 = int(np.clip(pt[1] - cs // 2 + jitter[1], 0, B - cs))
            x0 = int(np.clip(pt[2] - cs // 2 + jitter[2], 0, B - cs))
        else:
            z0 = int(rng.integers(0, B - cs + 1))
            y0 = int(rng.integers(0, B - cs + 1))
            x0 = int(rng.integers(0, B - cs + 1))

        sl = (slice(z0, z0 + cs), slice(y0, y0 + cs), slice(x0, x0 + cs))
        ct = np.array(ct_full[sl], dtype=np.uint8)
        tm = np.load(bdir / "targets_mmap.npy", mmap_mode="r")
        sub = np.array(tm[(slice(None),) + sl], dtype=np.uint8)
        ink_tgt = sub[0].astype(np.float32) / 255.0
        ink_msk = sub[1].astype(np.float32) / 255.0
        surf_tgt = sub[2].astype(np.float32)
        off_neg = sub[3] > 0
        nrm_tgt = (sub[4:7].astype(np.float32) - 128.0) / 127.0

        nz = ct > 0
        x_norm = normalize_ct_crop(ct, scheme=self.ct_norm)

        # Joint 3D flips (updating normal signs)
        for axis in (0, 1, 2):
            if rng.random() < 0.5:
                x_norm = np.flip(x_norm, axis=axis)
                nz = np.flip(nz, axis=axis)
                ink_tgt = np.flip(ink_tgt, axis=axis)
                ink_msk = np.flip(ink_msk, axis=axis)
                surf_tgt = np.flip(surf_tgt, axis=axis)
                off_neg = np.flip(off_neg, axis=axis)
                nrm_tgt = np.flip(nrm_tgt, axis=axis + 1).copy()
                nrm_tgt[axis] = -nrm_tgt[axis]

        # Random 90-deg XY rotation
        k_rot = int(rng.integers(0, 4))
        if k_rot > 0:
            x_norm = np.rot90(x_norm, k=k_rot, axes=(1, 2))
            nz = np.rot90(nz, k=k_rot, axes=(1, 2))
            ink_tgt = np.rot90(ink_tgt, k=k_rot, axes=(1, 2))
            ink_msk = np.rot90(ink_msk, k=k_rot, axes=(1, 2))
            surf_tgt = np.rot90(surf_tgt, k=k_rot, axes=(1, 2))
            off_neg = np.rot90(off_neg, k=k_rot, axes=(1, 2))
            nrm_tgt = np.rot90(nrm_tgt, k=k_rot, axes=(2, 3)).copy()
            ny, nx = nrm_tgt[1].copy(), nrm_tgt[2].copy()
            if k_rot == 1:
                nrm_tgt[1], nrm_tgt[2] = -nx, ny
            elif k_rot == 2:
                nrm_tgt[1], nrm_tgt[2] = -ny, -nx
            elif k_rot == 3:
                nrm_tgt[1], nrm_tgt[2] = nx, -ny

        # Cross-scroll photometric jitter (CT only)
        x_aug = x_norm.copy()
        if rng.random() < 0.80:
            x_aug = x_aug * float(rng.uniform(0.72, 1.32))
        if rng.random() < 0.70:
            x_aug = x_aug + float(rng.uniform(-0.22, 0.22))
        if rng.random() < 0.45:
            x_aug = x_aug + float(rng.uniform(-0.10, 0.10)) * (np.clip(x_aug, -3.0, 3.0) ** 2 - 1.0)
        if rng.random() < 0.50:
            x_aug = x_aug + rng.normal(0.0, float(rng.uniform(0.03, 0.14)), size=x_aug.shape).astype(np.float32)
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
    ct = batch["ct"]
    if random.random() < 0.25:
        k = torch.tensor([0.2, 0.6, 0.2], device=ct.device, dtype=ct.dtype)
        k3 = (k[:, None, None] * k[None, :, None] * k[None, None, :])[None, None]
        nz = (ct != 0).to(ct.dtype)
        batch["ct"] = F.conv3d(ct, k3, padding=1) * nz
    return batch


@torch.no_grad()
def update_ema_cpu(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    """Keep EMA shadow weights on CPU RAM (saves ~600 MB VRAM, zero WDDM pressure!)."""
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data.detach().cpu(), alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data.detach().cpu())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["dinovol_9um", "dinovol_192", "wsm_v3"], required=True)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--crop-size", type=int, default=192)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--backbone-lr", type=float, default=2.0e-5)
    p.add_argument("--freeze-backbone-steps", type=int, default=150)
    p.add_argument("--unfreeze-from-block", type=int, default=5)
    p.add_argument("--unfreeze-stem", action="store_true")
    p.add_argument("--pos-weight", type=float, default=2.0)
    p.add_argument("--off-recto-weight", type=float, default=2.2)
    p.add_argument("--surface-weight", type=float, default=0.55)
    p.add_argument("--ink-anchor-prob", type=float, default=0.45)
    p.add_argument("--blank-anchor-prob", type=float, default=0.35)
    p.add_argument("--val-every", type=int, default=400)
    p.add_argument("--seed", type=int, default=707)
    p.add_argument("--blocks-dir", type=str, default="~/vesuvius-work/data/blocks_train_25scrolls")
    p.add_argument("--val-dir", type=str, default="~/vesuvius-work/data/blocks_val")
    p.add_argument("--out-dir", type=str, required=True)
    args = p.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)

    ct_norm = "zscore_nonzero" if args.variant == "wsm_v3" else "robust"
    ckpt_map = {
        "dinovol_9um": "~/vesuvius-work/checkpoints/dinovol_ps8_9.6um_teacher_305k.pt",
        "dinovol_192": "~/vesuvius-work/checkpoints/dinovol_8um_ps192_640k.pt",
        "wsm_v3": "~/vesuvius-work/checkpoints/wsm_v3.pt",
    }

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_args.json").write_text(json.dumps({**vars(args), "ct_norm": ct_norm}, indent=2))

    model = DinoVolUNet3Dv3(
        backbone_variant=args.variant,
        pretrained_ckpt_path=ckpt_map[args.variant],
        dinovol_repo_dir="~/vesuvius-work/code/villa-main/dinovol",
        freeze_backbone=False,
        grad_checkpointing=True,
        deep_supervision=True,
    )
    # Keep EMA on CPU RAM to maximize GPU VRAM headroom on Windows WDDM!
    ema_model = copy.deepcopy(model).cpu().eval()
    for prm in ema_model.parameters():
        prm.requires_grad = False

    # Select exact backbone parameters that will be unfrozen (no optimizer states for permanently frozen stem/early blocks!)
    model.set_backbone_trainable(True, unfreeze_from_block=args.unfreeze_from_block, unfreeze_stem=args.unfreeze_stem)
    bb_trainable_params = [x for x in model.backbone_parameters() if x.requires_grad]
    dec_params = list(model.decoder_parameters())
    if args.freeze_backbone_steps > 0:
        model.set_backbone_trainable(False)
    model = model.to(device)

    n_tot = sum(x.numel() for x in model.parameters()) / 1e6
    n_bb_tr = sum(x.numel() for x in bb_trainable_params) / 1e6
    n_dec = sum(x.numel() for x in dec_params) / 1e6
    print(
        f"[v3-{args.variant}] GPU={args.gpu} total={n_tot:.2f}M dec={n_dec:.2f}M "
        f"bb_tr(blk>={args.unfreeze_from_block},stem={args.unfreeze_stem})={n_bb_tr:.2f}M crop={args.crop_size}^3 ct_norm={ct_norm} (CPU-EMA)",
        flush=True,
    )

    ds = MultiScroll3DDatasetV3(
        blocks_dir=args.blocks_dir,
        crop_size=args.crop_size,
        epoch_samples=max(args.steps * args.grad_accum + 128, 4096),
        ink_anchor_prob=args.ink_anchor_prob,
        blank_anchor_prob=args.blank_anchor_prob,
        ct_norm=ct_norm,
        seed=args.seed,
    )
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    loss_fn = Ink3DMultiTaskLoss(
        pos_weight=args.pos_weight,
        tversky_alpha=0.55,
        tversky_beta=0.45,
        off_recto_weight=args.off_recto_weight,
        surface_weight=args.surface_weight,
    )

    opt = torch.optim.AdamW(
        [
            {"params": dec_params, "lr": args.lr, "weight_decay": 1e-4},
            {"params": bb_trainable_params, "lr": args.backbone_lr, "weight_decay": 1e-4},
        ]
    )

    def lr_lambda(step: int) -> float:
        warm = 80
        if step < warm:
            return max(0.05, float(step + 1) / warm)
        prog = float(step - warm) / max(1, args.steps - warm)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    data_iter = iter(loader)
    best_score = -1.0
    history = []
    t_start = time.time()

    for step in range(1, args.steps + 1):
        if args.freeze_backbone_steps > 0 and step == args.freeze_backbone_steps + 1:
            model.set_backbone_trainable(True, unfreeze_from_block=args.unfreeze_from_block, unfreeze_stem=args.unfreeze_stem)
            print(
                f"[step {step}] Unfroze {args.variant} (blk>={args.unfreeze_from_block}, stem={args.unfreeze_stem}, "
                f"{n_bb_tr:.2f}M params, lr={args.backbone_lr})!",
                flush=True,
            )

        model.train()
        opt.zero_grad(set_to_none=True)
        step_m = {"loss": 0.0, "ink_bce": 0.0, "ink_dice": 0.0, "off_recto": 0.0, "surface": 0.0, "normal": 0.0}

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
                (loss / args.grad_accum).backward()

            for k in step_m:
                step_m[k] += m[k] / args.grad_accum

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema_cpu(ema_model, model, decay=min(0.995, 1.0 - 1.0 / (step + 10.0)))

        if step == 1 or step % 50 == 0:
            el = (time.time() - t_start) / 60.0
            print(
                f"[v3-{args.variant} step {step:4d}/{args.steps}] ({el:5.1f}m) "
                f"loss={step_m['loss']:.4f} bce={step_m['ink_bce']:.4f} dice={step_m['ink_dice']:.4f} "
                f"off={step_m['off_recto']:.4f} surf={step_m['surface']:.4f} norm={step_m['normal']:.4f} "
                f"lr={opt.param_groups[0]['lr']:.2e}",
                flush=True,
            )

        if step % args.val_every == 0 or step == args.steps:
            # Move training model temporarily to CPU while validating EMA on GPU (peak val VRAM ~4 GB!)
            model.cpu()
            torch.cuda.empty_cache()
            ema_model.to(device).eval()
            tv = time.time()
            val_res = evaluate_model_on_val_pack(
                ema_model,
                val_dir=args.val_dir,
                crop_size=args.crop_size,
                stride=args.crop_size // 2,
                device=device,
                tta_xy_flips=False,
                save_cards_dir=out_dir / f"val_cards_step{step:04d}",
                scrolls_filter=["PHerc0841", "PHerc0306B", "PHerc0343"],
                ct_norm=ct_norm,
            )
            ema_model.cpu()
            torch.cuda.empty_cache()
            model.to(device)
            s841 = val_res["summary"]["PHerc0841"]["our_3d_nomesh"]
            s306 = val_res["summary"]["PHerc0306B"]["our_3d_nomesh"]
            s343 = val_res["summary"]["PHerc0343"]["our_3d_nomesh"]
            # Composite score across all 3 unseen scrolls (primary 0841 Gold + 0306B + 0343)
            comp = 0.50 * s841["pr_auc"] + 0.25 * s306["pr_auc"] + 0.25 * s343["pr_auc"]
            print(
                f"\n  >>> [VAL step {step}] ({time.time()-tv:.1f}s) COMPOSITE={comp:.4f}\n"
                f"      PHerc0841  (vs 2.4um GOLD): PR-AUC={s841['pr_auc']:.4f} F1={s841['best_f1']:.4f} "
                f"F0.5={s841['best_f05']:.4f} r={s841['pearson']:.4f} Sharp4={s841.get('sheet_sharpness_ratio')}x\n"
                f"      PHerc0306B (vs reader_v4) : PR-AUC={s306['pr_auc']:.4f} F1={s306['best_f1']:.4f} "
                f"r={s306['pearson']:.4f} Sharp4={s306.get('sheet_sharpness_ratio')}x\n"
                f"      PHerc0343  (vs reader_v4) : PR-AUC={s343['pr_auc']:.4f} F1={s343['best_f1']:.4f} "
                f"r={s343['pearson']:.4f} Sharp4={s343.get('sheet_sharpness_ratio')}x\n",
                flush=True,
            )
            history.append({"step": step, "composite": round(comp, 4), "train": step_m, "val": val_res["summary"]})
            (out_dir / "metrics_history.json").write_text(json.dumps(history, indent=2))

            ck_payload = {
                "arch": "dinovol_v3",
                "backbone_variant": args.variant,
                "ct_norm": ct_norm,
                "step": step,
                "crop_size": args.crop_size,
                "composite_pr_auc": comp,
                "val_summary": val_res["summary"],
                "ema_state_dict": ema_model.state_dict(),
            }
            torch.save(ck_payload, out_dir / "last_ema.pt")
            if comp > best_score:
                best_score = comp
                torch.save(ck_payload, out_dir / "best_ema.pt")
                print(f"  *** NEW BEST v3-{args.variant} EMA! Composite={comp:.4f} (0841={s841['pr_auc']:.4f}) ***", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
