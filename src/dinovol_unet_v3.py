"""
RectoKnife-3D v3 (`DinoVolUNet3Dv3`): 68.6M-param Native 192^3 (1.80 mm) Checkerboard-Free,
Edge-Halo-Free, Recto-Gated 3D Ink Network supporting BOTH explicitly whitelisted 8-9 um
192^3 super-backbones:
  1. `dinovol_192`: `scrollprize/dinovol_8um_ps192_102126` (`teacher_step_640000.pt`,
     640k SSL steps with objects+meshes+ink prototype head, rope_type='mixed', norm='robust')
  2. `wsm_v3`: `scrollprize/winding_surface_model_v3` (`winding_surface_model_v3.pt` ema_model,
     29k supervised phase-field + fiber + recto geometry steps, rope_type='compass', qk_norm=True,
     norm='zscore_nonzero')

Key v3 Upgrades (directly informed by 9mm panoramic visual diagnostics + community insights):
1. Native 192^3 (1.80 mm) full-letter receptive field (3.38x volume of 128^3!) with
   gradient-checkpointed decoder stages -> fits cleanly in ~10.6 GB VRAM on RTX 5070 Ti!
2. Zero-Pad Edge-Halo Elimination (`padding_mode='replicate'` on all 3D decoder convolutions)
   so zero-padding artifacts never bleed inward into stitched panoramic crops.
3. 3-tap ViT bottleneck fusion (blocks 4, 7, 10: 3*480 = 1440 -> 256) + Smooth trilinear
   decoder + Multiplicative & Residual Recto-Sheet Depth Knife.
4. Standalone zero-teacher inference: full architecture config baked in (`dinovol_ckpt_path=None`).
"""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


DINOVOL_192_BASE_CFG: Dict[str, Any] = {
    "model_type": "v3",
    "attention_type": "full",
    "attention_backend": "cudnn",
    "embedding_type": "deeper",
    "embed_dim": 480,
    "depth": 10,
    "num_heads": 10,
    "patch_size": [8, 8, 8],
    "deeper_embed_stage_channels": [32, 64, 128, 256],
    "deeper_embed_stage_strides": [1, 2, 2, 2],
    "deeper_embed_depth_per_level": [1, 2, 2, 1],
    "deeper_embed_use_stem": True,
    "deeper_embed_stem_channels": 32,
    "deeper_embed_stem_type": "conv",
    "deeper_embed_final_projection": True,
    "deeper_embed_batch_chunk_size": None,
    "deeper_embed_channels_last": True,
    "global_crops_size": [192, 192, 192],
    "local_crops_size": [96, 96, 96],
    "rope_type": "mixed",
    "rope_shift_coords": 1.5,
    "rope_jitter_coords": 1.5,
    "rope_rescale_coords": 2.5,
    "untie_cls_and_patch_norms": False,
    "untie_global_and_local_cls_norm": True,
    "scale_mlp": False,
    "mlp_ratio": 7.2,
    "qkv_bias": False,
    "qk_norm": False,
    "grad_checkpointing": False,
    "input_channels": 1,
    "qkv_fused": True,
    "swiglu_mlp": True,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.1,
    "drop_path_uniform": False,
    "init_values": 1e-05,
    "use_abs_pos_emb": False,
    "use_rot_pos_emb": True,
    "num_reg_tokens": 4,
    "block_chunks": 0,
    "rope_kwargs": {
        "shift_coords": 1.5,
        "jitter_coords": 1.5,
        "rescale_coords": 2.5,
        "base": 100.0,
        "normalize_coords": "separate",
    },
    "dense_head": {
        "enabled": True,
        "hidden_dim": 384,
        "out_dim": 64,
        "ink_dim": 32,
        "region_dim": 128,
    },
}


from dinovol_cfg import get_default_dinovol_cfg


def get_v3_backbone_cfg(variant: str) -> Dict[str, Any]:
    if variant == "dinovol_9um":
        return get_default_dinovol_cfg()
    cfg = copy.deepcopy(DINOVOL_192_BASE_CFG)
    if variant == "dinovol_192":
        cfg["rope_type"] = "mixed"
        cfg["qk_norm"] = False
    elif variant == "wsm_v3":
        cfg["rope_type"] = "compass"
        cfg["qk_norm"] = True
    else:
        raise ValueError(f"Unknown v3 backbone variant: {variant}")
    return cfg


class SEBlock3D(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(ch // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(ch, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv3d(mid, ch, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class ReplicateResBlock3D(nn.Module):
    """3D Residual Block with replicate padding (eliminates zero-pad border halos!)."""

    def __init__(self, in_ch: int, out_ch: int, use_se: bool = True):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode="replicate", bias=True)
        self.norm1 = nn.InstanceNorm3d(out_ch, affine=True, eps=1e-5)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, padding_mode="replicate", bias=True)
        self.norm2 = nn.InstanceNorm3d(out_ch, affine=True, eps=1e-5)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.se = SEBlock3D(out_ch) if use_se else nn.Identity()
        self.skip = nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=True) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        h = self.se(h)
        return self.act(h + self.skip(x))


class SmoothReplicateDecoderStage3D(nn.Module):
    """Checkerboard-free, edge-halo-free 3D decoder stage (trilinear + replicate conv + SE-ResBlock)."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up_conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, padding_mode="replicate", bias=True),
            nn.InstanceNorm3d(out_ch, affine=True, eps=1e-5),
            nn.LeakyReLU(0.01, inplace=True),
        )
        self.block = ReplicateResBlock3D(out_ch + skip_ch, out_ch, use_se=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=False)
        x = self.up_conv(x)
        x = torch.cat([x, skip], dim=1)
        return self.block(x)


class DinoVolUNet3Dv3(nn.Module):
    def __init__(
        self,
        backbone_variant: str = "dinovol_192",  # "dinovol_192" or "wsm_v3"
        pretrained_ckpt_path: Optional[str | Path] = None,
        dinovol_repo_dir: Optional[str | Path] = None,
        freeze_backbone: bool = False,
        grad_checkpointing: bool = False,
        deep_supervision: bool = True,
    ):
        super().__init__()
        self.backbone_variant = backbone_variant
        self.grad_checkpointing = bool(grad_checkpointing)
        repo_hint = dinovol_repo_dir or os.environ.get("DINOVOL_REPO")
        if repo_hint:
            repo = str(Path(repo_hint).expanduser())
            if Path(repo).exists() and repo not in sys.path:
                sys.path.insert(0, repo)
        from dinovol_2.model.backbone import build_backbone

        model_cfg = get_v3_backbone_cfg(backbone_variant)
        model_cfg["grad_checkpointing"] = self.grad_checkpointing
        model_cfg["drop_path_rate"] = 0.1 if deep_supervision else 0.0

        self.backbone = build_backbone(model_cfg)
        if pretrained_ckpt_path is not None and str(pretrained_ckpt_path).strip():
            ck = torch.load(Path(pretrained_ckpt_path).expanduser(), map_location="cpu", weights_only=False)
            if backbone_variant == "wsm_v3":
                src_sd = ck.get("ema_model", ck.get("model"))
            else:
                src_sd = ck.get("teacher", ck.get("model"))
            bb_sd = {k[len("backbone."):]: v for k, v in src_sd.items() if k.startswith("backbone.")}
            missing, unexpected = self.backbone.load_state_dict(bb_sd, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    f"[{backbone_variant}] backbone load mismatch: missing={missing[:8]}, unexpected={unexpected[:8]}"
                )

        self.backbone.return_embed_skips = True
        self.backbone.embed_skip_grid_start = 0

        self.embed_dim = int(model_cfg["embed_dim"])  # 480
        self.patch_size = tuple(int(p) for p in model_cfg["patch_size"])  # (8, 8, 8)
        skip_chs = list(self.backbone.down_projection.skip_channels)  # [32, 64, 128]
        self.deep_supervision = deep_supervision

        # 3-tap 3D ViT fusion: block 4 (strokes) + block 7 (letters) + block 10 (lines/context)
        self.vit_fuse = nn.Sequential(
            nn.Conv3d(self.embed_dim * 3, 256, kernel_size=1, bias=True),
            nn.InstanceNorm3d(256, affine=True, eps=1e-5),
            nn.LeakyReLU(0.01, inplace=True),
            ReplicateResBlock3D(256, 256, use_se=True),
        )

        # Smooth, checkerboard-free, replicate-padded 3D decoder
        self.dec2 = SmoothReplicateDecoderStage3D(256, skip_chs[2], 128)
        self.dec1 = SmoothReplicateDecoderStage3D(128, skip_chs[1], 64)
        self.dec0 = SmoothReplicateDecoderStage3D(64, skip_chs[0], 24)

        # Full-res auxiliary recto surface & unit normal heads
        self.surface_head = nn.Sequential(
            ReplicateResBlock3D(24, 24, use_se=False),
            nn.Conv3d(24, 1, kernel_size=1),
        )
        self.normal_head = nn.Sequential(
            nn.Conv3d(24, 24, kernel_size=3, padding=1, padding_mode="replicate"),
            nn.InstanceNorm3d(24, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(24, 3, kernel_size=1),
        )

        # Multiplicative + Residual Recto-Sheet Depth Knife
        self.ink_refine = nn.Sequential(
            ReplicateResBlock3D(24 + 4, 24, use_se=True),
            nn.Conv3d(24, 1, kernel_size=1),
        )
        self.surf_knife_alpha = nn.Parameter(torch.tensor(0.30))

        if deep_supervision:
            self.ds_ink1 = nn.Conv3d(64, 1, kernel_size=1)
            self.ds_ink2 = nn.Conv3d(128, 1, kernel_size=1)
        else:
            self.ds_ink1 = None
            self.ds_ink2 = None

        if freeze_backbone:
            self.set_backbone_trainable(False)

    def set_backbone_trainable(
        self,
        trainable: bool,
        unfreeze_from_block: int = 0,
        unfreeze_stem: bool = False,
    ) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = False
        if not trainable:
            return
        if unfreeze_from_block <= 0:
            for p in self.backbone.parameters():
                p.requires_grad = True
            return
        # Partial unfreeze: top ViT blocks + norm, plus optionally the stride-1/2/4 3D CNN stem (`down_projection`)
        for name, p in self.backbone.named_parameters():
            if name.startswith("norm.") or name.startswith("fc_norm."):
                p.requires_grad = True
            elif unfreeze_stem and (name.startswith("down_projection.") or name.startswith("patch_embed.")):
                p.requires_grad = True
            elif name.startswith("blocks."):
                parts = name.split(".")
                if len(parts) > 1 and parts[1].isdigit() and int(parts[1]) >= unfreeze_from_block:
                    p.requires_grad = True

    def backbone_parameters(self):
        return list(self.backbone.parameters())

    def decoder_parameters(self):
        bb_ids = {id(p) for p in self.backbone.parameters()}
        return [p for p in self.parameters() if id(p) not in bb_ids]

    def _norm_forward(self, d0: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.normal_head(d0), dim=1, eps=1e-6)

    def _ink_forward(self, d0: torch.Tensor, surf_logit: torch.Tensor, norm_unit: torch.Tensor) -> torch.Tensor:
        surf_prob = torch.sigmoid(surf_logit)
        d0_gated = d0 * (0.20 + 0.80 * surf_prob)
        ink_logit = self.ink_refine(torch.cat([d0_gated, surf_prob, norm_unit], dim=1))
        return ink_logit + self.surf_knife_alpha * (surf_prob - 0.5) * 2.0

    def forward(
        self,
        x: torch.Tensor,
        dino_feats: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        B, C, D, H, W = x.shape
        pz, py, px = self.patch_size
        gd, gh, gw = D // pz, H // py, W // px

        feats = self.backbone.forward_features(x, taps=(4, 7))
        s0, s1, s2 = (s.contiguous() for s in feats["embed_skips"])

        f_fin = feats["x_norm_patchtokens"].transpose(1, 2).reshape(B, self.embed_dim, gd, gh, gw)
        f_mid = feats["taps"][7].transpose(1, 2).reshape(B, self.embed_dim, gd, gh, gw)
        f_loc = feats["taps"][4].transpose(1, 2).reshape(B, self.embed_dim, gd, gh, gw)
        bneck = self.vit_fuse(torch.cat([f_fin, f_mid, f_loc], dim=1))

        d2 = self.dec2(bneck, s2)
        if self.training and self.grad_checkpointing:
            d1 = checkpoint(self.dec1, d2, s1, use_reentrant=False)
            d0 = checkpoint(self.dec0, d1, s0, use_reentrant=False)
            surf_logit = checkpoint(self.surface_head, d0, use_reentrant=False)
            norm_unit = checkpoint(self._norm_forward, d0, use_reentrant=False)
            ink_logit = checkpoint(self._ink_forward, d0, surf_logit, norm_unit, use_reentrant=False)
        else:
            d1 = self.dec1(d2, s1)
            d0 = self.dec0(d1, s0)
            surf_logit = self.surface_head(d0)
            norm_unit = self._norm_forward(d0)
            ink_logit = self._ink_forward(d0, surf_logit, norm_unit)

        out: Dict[str, torch.Tensor] = {
            "ink": ink_logit,
            "surface": surf_logit,
            "normal": norm_unit,
        }
        if self.training and self.deep_supervision and self.ds_ink1 is not None:
            out["ink_ds1"] = self.ds_ink1(d1)
            out["ink_ds2"] = self.ds_ink2(d2)
        return out
