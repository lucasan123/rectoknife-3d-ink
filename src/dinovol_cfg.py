"""
Exact architecture config dict for `scrollprize/dinovol_ps8_9.6um_101626` (`teacher_305k.pt`).
Used so standalone inference from trained `best_ema.pt` checkpoints does NOT require
downloading the 459 MB SSL teacher checkpoint separately.
"""
from __future__ import annotations

import copy
from typing import Any, Dict

DEFAULT_DINOVOL_9P6UM_CFG: Dict[str, Any] = {
    "model_type": "v3",
    "attention_type": "full",
    "attention_backend": "cudnn",
    "embedding_type": "deeper",
    "embed_dim": 288,
    "depth": 10,
    "num_heads": 6,
    "patch_size": [8, 8, 8],
    "deeper_embed_stage_channels": [16, 48, 128, 192],
    "deeper_embed_stage_strides": [1, 2, 2, 2],
    "deeper_embed_depth_per_level": [1, 2, 2, 1],
    "deeper_embed_use_stem": True,
    "deeper_embed_stem_channels": 16,
    "deeper_embed_stem_type": "conv",
    "deeper_embed_final_projection": True,
    "deeper_embed_batch_chunk_size": None,
    "deeper_embed_channels_last": True,
    "global_crops_size": [128, 128, 128],
    "local_crops_size": [64, 64, 64],
    "rope_type": "mixed",
    "rope_shift_coords": 1.5,
    "rope_jitter_coords": 1.5,
    "rope_rescale_coords": 2.5,
    "untie_cls_and_patch_norms": False,
    "untie_global_and_local_cls_norm": True,
    "scale_mlp": False,
    "mlp_ratio": 7.111111111111111,
    "qkv_bias": False,
    "grad_checkpointing": False,
    "input_channels": 1,
    "qkv_fused": True,
    "swiglu_mlp": True,
    "scale_attn_inner": False,
    "proj_drop_rate": 0.0,
    "attn_drop_rate": 0.0,
    "drop_path_rate": 0.3,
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
        "hidden_dim": 256,
        "out_dim": 64,
        "ink_dim": 32,
        "region_dim": 128,
    },
}


def get_default_dinovol_cfg() -> Dict[str, Any]:
    return copy.deepcopy(DEFAULT_DINOVOL_9P6UM_CFG)
