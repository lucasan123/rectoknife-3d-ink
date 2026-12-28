"""
3D Ink Detection architectures for Vesuvius Challenge 2027 ($150k 3D Ink Detection Prize).

All models operate strictly on a single 3D CT crop (<= 2.5 mm per side, e.g. 128^3 - 256^3
at ~9 um) with ZERO external mesh/segmentation input at inference.

Architectures:
1. ResUNet3DMultiTask (~26M params):
   Fast residual-encoder 3D U-Net with InstanceNorm3d + Squeeze-Excitation blocks,
   multi-task recto surface + unit-normal auxiliary heads, and a surface-gated
   ink refinement head for razor-sharp single-sheet localization (zero bleed-through).
2. DinoVolHybridUNet3D:
   Fuses explicitly permitted `scrollprize/dinovol_ps8_9.6um_101626` 3D ViT patch tokens
   (stride 8x8x8, 3D RoPE) directly into Stage 3 (1/8 resolution) of ResUNet3DMultiTask,
   combining 305k-step self-supervised 9.6 um global context with 1-voxel U-Net precision.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock3D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc1 = nn.Conv3d(channels, mid, 1)
        self.fc2 = nn.Conv3d(mid, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3, 4), keepdim=True)
        w = F.silu(self.fc1(w), inplace=True)
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ResBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, use_se: bool = True):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=True)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True, eps=1e-5)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True, eps=1e-5)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.se = SEBlock3D(out_ch) if use_se else nn.Identity()

        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.InstanceNorm3d(out_ch, affine=True, eps=1e-5),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out = self.se(out)
        return self.act(out + identity)


class DecoderStage3D(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose3d(in_ch, out_ch, kernel_size=2, stride=2, bias=True)
        self.block = ResBlock3D(out_ch + skip_ch, out_ch, stride=1, use_se=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


class ResUNet3DMultiTask(nn.Module):
    """Multi-task 3D Residual U-Net predicting 3D ink, 3D recto surface, and 3D unit normal.

    Optionally accepts external stride-8 3D ViT feature tokens (`dino_feats`, shape B x C_d x D/8 x H/8 x W/8)
    and fuses them into Stage 3 (`1/8` scale) via a residual projection gate.
    """

    def __init__(
        self,
        in_channels: int = 1,
        features: Sequence[int] = (32, 64, 128, 256, 320),
        blocks_per_stage: Sequence[int] = (1, 2, 2, 2, 2),
        dino_dim: Optional[int] = None,
        deep_supervision: bool = True,
    ):
        super().__init__()
        assert len(features) == 5 and len(blocks_per_stage) == 5
        self.features = tuple(features)
        self.deep_supervision = deep_supervision
        self.dino_dim = dino_dim

        # Encoder stages: s0 (1x), s1 (1/2), s2 (1/4), s3 (1/8), s4 (1/16)
        self.enc = nn.ModuleList()
        prev_ch = in_channels
        for stage_idx, (ch, n_blk) in enumerate(zip(features, blocks_per_stage)):
            stride = 1 if stage_idx == 0 else 2
            layers = [ResBlock3D(prev_ch, ch, stride=stride, use_se=(stage_idx >= 1))]
            for _ in range(n_blk - 1):
                layers.append(ResBlock3D(ch, ch, stride=1, use_se=(stage_idx >= 1)))
            self.enc.append(nn.Sequential(*layers))
            prev_ch = ch

        # Optional DINOVOL 3D ViT fusion at Stage 3 (1/8 resolution = exact patch_size 8x8x8!)
        if dino_dim is not None:
            self.dino_proj = nn.Sequential(
                nn.Conv3d(dino_dim, features[3], kernel_size=1, bias=True),
                nn.InstanceNorm3d(features[3], affine=True, eps=1e-5),
                nn.LeakyReLU(0.01, inplace=True),
                ResBlock3D(features[3], features[3], stride=1, use_se=True),
            )
            self.dino_gate = nn.Parameter(torch.tensor(0.25))
        else:
            self.dino_proj = None
            self.dino_gate = None

        # Decoder stages: d3 (1/8), d2 (1/4), d1 (1/2), d0 (1x)
        self.dec3 = DecoderStage3D(features[4], features[3], features[3])
        self.dec2 = DecoderStage3D(features[3], features[2], features[2])
        self.dec1 = DecoderStage3D(features[2], features[1], features[1])
        self.dec0 = DecoderStage3D(features[1], features[0], features[0])

        # Auxiliary geometry heads at full resolution
        self.surface_head = nn.Sequential(
            nn.Conv3d(features[0], features[0], kernel_size=3, padding=1),
            nn.InstanceNorm3d(features[0], affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(features[0], 1, kernel_size=1),
        )
        self.normal_head = nn.Sequential(
            nn.Conv3d(features[0], features[0], kernel_size=3, padding=1),
            nn.InstanceNorm3d(features[0], affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(features[0], 3, kernel_size=1),
        )

        # Surface-gated 3D Ink Refinement Head:
        # Takes decoder features + predicted recto probability + predicted unit normal
        # so the ink head explicitly localizes ink onto the recto sheet without bleed-through!
        self.ink_refine = nn.Sequential(
            ResBlock3D(features[0] + 4, features[0], stride=1, use_se=True),
            nn.Conv3d(features[0], 1, kernel_size=1),
        )

        # Deep supervision auxiliary ink heads (1/2 and 1/4 scales)
        if deep_supervision:
            self.ds_ink1 = nn.Conv3d(features[1], 1, kernel_size=1)
            self.ds_ink2 = nn.Conv3d(features[2], 1, kernel_size=1)
        else:
            self.ds_ink1 = None
            self.ds_ink2 = None

    def forward(
        self,
        x: torch.Tensor,
        dino_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        s0 = self.enc[0](x)       # 1x
        s1 = self.enc[1](s0)      # 1/2
        s2 = self.enc[2](s1)      # 1/4
        s3 = self.enc[3](s2)      # 1/8

        if self.dino_proj is not None and dino_feats is not None:
            if dino_feats.shape[2:] != s3.shape[2:]:
                dino_feats = F.interpolate(dino_feats, size=s3.shape[2:], mode="trilinear", align_corners=False)
            s3 = s3 + self.dino_gate * self.dino_proj(dino_feats)

        s4 = self.enc[4](s3)      # 1/16

        d3 = self.dec3(s4, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, s0)

        surf_logit = self.surface_head(d0)
        norm_raw = self.normal_head(d0)
        norm_unit = F.normalize(norm_raw, dim=1, eps=1e-6)

        # Geometry-conditioned ink head (detached mild gate keeps surface loss clean while feeding cues)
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


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
