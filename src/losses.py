"""
Loss functions for single-sheet-localized 3D Ink Detection (v3 calibrated precision/bleed upgrade).
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
    pos_weight: float = 2.0,
    label_smoothing: float = 0.01,
) -> torch.Tensor:
    if label_smoothing > 0.0:
        targets_sm = targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
    else:
        targets_sm = targets
    pw = torch.tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits, targets_sm, pos_weight=pw, reduction="none")
    num = (bce * weights).sum()
    den = weights.sum().clamp_min(1.0)
    return num / den


def masked_tversky_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 0.55,
    beta: float = 0.45,
    eps: float = 1e-4,
) -> torch.Tensor:
    """Precision-calibrated Soft Tversky/Dice loss evaluated ONLY on masked recto voxels."""
    probs = torch.sigmoid(logits)
    m = (mask > 0).to(logits.dtype)
    p = probs * m
    t = targets * m
    tp = (p * t).sum()
    fp = (p * (1.0 - t)).sum()
    fn = ((1.0 - p) * t).sum()
    score = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return 1.0 - score


class Ink3DMultiTaskLoss(nn.Module):
    def __init__(
        self,
        ink_bce_weight: float = 1.0,
        ink_dice_weight: float = 0.8,
        pos_weight: float = 2.0,
        tversky_alpha: float = 0.55,
        tversky_beta: float = 0.45,
        off_recto_weight: float = 2.2,
        surface_weight: float = 0.55,
        normal_weight: float = 0.15,
        ds_weight: float = 0.25,
        label_smoothing: float = 0.01,
    ):
        super().__init__()
        self.ink_bce_weight = ink_bce_weight
        self.ink_dice_weight = ink_dice_weight
        self.pos_weight = pos_weight
        self.tversky_alpha = tversky_alpha
        self.tversky_beta = tversky_beta
        self.off_recto_weight = off_recto_weight
        self.surface_weight = surface_weight
        self.normal_weight = normal_weight
        self.ds_weight = ds_weight
        self.label_smoothing = label_smoothing

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        ink_logit = outputs["ink"]
        surf_logit = outputs["surface"]
        norm_pred = outputs["normal"]

        ink_tgt = batch["ink_target"]
        ink_mask = batch["ink_mask"]
        off_neg = batch["off_recto_neg_mask"]
        surf_tgt = batch["surface_target"]
        norm_tgt = batch["normal_target"]

        l_ink_bce = masked_bce_with_logits(
            ink_logit,
            ink_tgt,
            ink_mask,
            pos_weight=self.pos_weight,
            label_smoothing=self.label_smoothing,
        )
        l_ink_dice = masked_tversky_loss(
            ink_logit, ink_tgt, ink_mask, alpha=self.tversky_alpha, beta=self.tversky_beta
        )

        off_mask = off_neg.to(ink_logit.dtype)
        if off_mask.sum() > 0:
            zeros = torch.zeros_like(ink_logit)
            l_off = (
                F.binary_cross_entropy_with_logits(ink_logit, zeros, reduction="none") * off_mask
            ).sum() / off_mask.sum().clamp_min(1.0)
        else:
            l_off = ink_logit.new_zeros(())

        surf_region = ((surf_tgt > 0.5) | (off_neg > 0)).to(surf_logit.dtype)
        l_surf = masked_bce_with_logits(
            surf_logit, surf_tgt, surf_region, pos_weight=2.0, label_smoothing=0.0
        ) + 0.5 * masked_tversky_loss(surf_logit, surf_tgt, surf_region, alpha=0.5, beta=0.5)

        surf_pts = (surf_tgt > 0.5) & (norm_tgt.norm(dim=1, keepdim=True) > 0.5)
        if surf_pts.sum() > 0:
            cos = (norm_pred * norm_tgt).sum(dim=1, keepdim=True)
            l_norm = ((1.0 - cos.abs()) * surf_pts.to(norm_pred.dtype)).sum() / surf_pts.sum().clamp_min(1.0)
        else:
            l_norm = ink_logit.new_zeros(())

        l_ds = ink_logit.new_zeros(())
        if "ink_ds1" in outputs:
            for key, w_scale in (("ink_ds1", 0.67), ("ink_ds2", 0.33)):
                pred_s = outputs[key]
                sz = pred_s.shape[2:]
                tgt_s = F.interpolate(ink_tgt, size=sz, mode="area")
                msk_s = F.interpolate((ink_mask > 0).to(ink_logit.dtype), size=sz, mode="area")
                msk_bin = (msk_s > 0.1).to(ink_logit.dtype)
                l_ds = l_ds + w_scale * (
                    masked_bce_with_logits(
                        pred_s, tgt_s, msk_bin, pos_weight=self.pos_weight, label_smoothing=self.label_smoothing
                    )
                    + 0.5 * masked_tversky_loss(
                        pred_s, tgt_s, msk_bin, alpha=self.tversky_alpha, beta=self.tversky_beta
                    )
                )

        total = (
            self.ink_bce_weight * l_ink_bce
            + self.ink_dice_weight * l_ink_dice
            + self.off_recto_weight * l_off
            + self.surface_weight * l_surf
            + self.normal_weight * l_norm
            + self.ds_weight * l_ds
        )
        metrics = {
            "loss": float(total.detach().item()),
            "ink_bce": float(l_ink_bce.detach().item()),
            "ink_dice": float(l_ink_dice.detach().item()),
            "off_recto": float(l_off.detach().item()),
            "surface": float(l_surf.detach().item()),
            "normal": float(l_norm.detach().item()),
            "ds": float(l_ds.detach().item()),
        }
        return total, metrics
