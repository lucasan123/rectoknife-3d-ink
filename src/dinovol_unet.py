"""
DinoVolUNet3D (v1): Multi-Scale 3D Ink + Recto Geometry Network powered by the explicitly
permitted `scrollprize/dinovol_ps8_9.6um_101626` backbone.
Supports standalone inference (`dinovol_ckpt_path=None`) directly from trained `best_ema.pt`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from dinovol_cfg import get_default_dinovol_cfg
from models import DecoderStage3D, ResBlock3D


class DinoVolUNet3D(nn.Module):
    def __init__(
        self,
        dinovol_ckpt_path: Optional[str | Path] = None,
        dinovol_repo_dir: Optional[str | Path] = None,
        freeze_backbone: bool = False,
        grad_checkpointing: bool = False,
        deep_supervision: bool = True,
    ):
        super().__init__()
        repo_hint = dinovol_repo_dir or os.environ.get("DINOVOL_REPO")
        if repo_hint:
            repo = str(Path(repo_hint).expanduser())
            if Path(repo).exists() and repo not in sys.path:
                sys.path.insert(0, repo)
        from dinovol_2.model.backbone import build_backbone

        if dinovol_ckpt_path is not None and str(dinovol_ckpt_path).strip():
            ck = torch.load(Path(dinovol_ckpt_path).expanduser(), map_location="cpu", weights_only=False)
            model_cfg = dict(ck["config"]["model"])
            bb_sd = {k[len("backbone."):]: v for k, v in ck["teacher"].items() if k.startswith("backbone.")}
        else:
            model_cfg = get_default_dinovol_cfg()
            bb_sd = None

        model_cfg["grad_checkpointing"] = bool(grad_checkpointing)
        model_cfg["drop_path_rate"] = 0.1 if deep_supervision else 0.0

        self.backbone = build_backbone(model_cfg)
        if bb_sd is not None:
            missing, unexpected = self.backbone.load_state_dict(bb_sd, strict=False)
            if missing or unexpected:
                raise RuntimeError(f"DINOVOL load mismatch: missing={missing}, unexpected={unexpected}")

        self.backbone.return_embed_skips = True
        self.backbone.embed_skip_grid_start = 0

        self.embed_dim = int(model_cfg["embed_dim"])
        self.patch_size = tuple(int(p) for p in model_cfg["patch_size"])
        skip_chs = list(self.backbone.down_projection.skip_channels)
        assert len(skip_chs) == 3, f"Expected 3 embed skips, got {skip_chs}"
        self.skip_chs = skip_chs
        self.deep_supervision = deep_supervision

        self.vit_fuse = nn.Sequential(
            nn.Conv3d(self.embed_dim * 2, 256, kernel_size=1, bias=True),
            nn.InstanceNorm3d(256, affine=True, eps=1e-5),
            nn.LeakyReLU(0.01, inplace=True),
            ResBlock3D(256, 256, stride=1, use_se=True),
        )

        self.dec2 = DecoderStage3D(256, skip_chs[2], 128)
        self.dec1 = DecoderStage3D(128, skip_chs[1], 64)
        self.dec0 = DecoderStage3D(64, skip_chs[0], 32)

        self.surface_head = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.InstanceNorm3d(32, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(32, 1, kernel_size=1),
        )
        self.normal_head = nn.Sequential(
            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.InstanceNorm3d(32, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(32, 3, kernel_size=1),
        )

        self.ink_refine = nn.Sequential(
            ResBlock3D(32 + 4, 32, stride=1, use_se=True),
            nn.Conv3d(32, 1, kernel_size=1),
        )

        if deep_supervision:
            self.ds_ink1 = nn.Conv3d(64, 1, kernel_size=1)
            self.ds_ink2 = nn.Conv3d(128, 1, kernel_size=1)
        else:
            self.ds_ink1 = None
            self.ds_ink2 = None

        if freeze_backbone:
            self.set_backbone_trainable(False)

    def set_backbone_trainable(self, trainable: bool) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = trainable

    def backbone_parameters(self):
        return list(self.backbone.parameters())

    def decoder_parameters(self):
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    def forward(
        self,
        x: torch.Tensor,
        dino_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, C, D, H, W = x.shape
        pz, py, px = self.patch_size
        gd, gh, gw = D // pz, H // py, W // px

        feats = self.backbone.forward_features(x, taps=(5,))
        s0, s1, s2 = (s.contiguous() for s in feats["embed_skips"])

        f_final = feats["x_norm_patchtokens"].transpose(1, 2).reshape(B, self.embed_dim, gd, gh, gw)
        f_mid = feats["taps"][5].transpose(1, 2).reshape(B, self.embed_dim, gd, gh, gw)
        bneck = self.vit_fuse(torch.cat([f_final, f_mid], dim=1))

        d2 = self.dec2(bneck, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, s0)

        surf_logit = self.surface_head(d0)
        norm_unit = F.normalize(self.normal_head(d0), dim=1, eps=1e-6)
        geom_cue = torch.cat([torch.sigmoid(surf_logit), norm_unit], dim=1)
        ink_logit = self.ink_refine(torch.cat([d0, geom_cue], dim=1))

        out: Dict[str, torch.Tensor] = {
            "ink": ink_logit,
            "surface": surf_logit,
            "normal": norm_unit,
        }
        if self.training and self.deep_supervision and self.ds_ink1 is not None:
            out["ink_ds1"] = self.ds_ink1(d1)
            out["ink_ds2"] = self.ds_ink2(d2)
        return out
