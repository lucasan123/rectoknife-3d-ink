"""
One-command downloader for RectoKnife-3D MIT EMA checkpoints from Hugging Face Hub.

Usage:
    python download_weights.py --repo-id lucasan123/rectoknife-3d-ink
    python download_weights.py --repo-id lucasan123/rectoknife-3d-ink --preset allstar3   # 8.64 um scans
"""
from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

PRESETS = {
    # best single model on ~9.4 um scans in the clean evaluation (README, Table 0)
    "single9um": [
        "checkpoints/rectoknife_v4.1_dino9um_160_26sc_ema.pt",
    ],
    "allstar3": [
        "checkpoints/rectoknife_v4_wsm3_160_26sc_ema.pt",
        "checkpoints/rectoknife_v4_dino9um_160_26sc_ema.pt",
        "checkpoints/rectoknife_v2_dino9um_160_17sc_ema.pt",
    ],
    "9um": [
        "checkpoints/rectoknife_v2_dino9um_160_17sc_ema.pt",
        "checkpoints/rectoknife_v4_dino9um_160_26sc_ema.pt",
    ],
    "wsm3": [
        "checkpoints/rectoknife_v4_wsm3_160_26sc_ema.pt",
        "checkpoints/rectoknife_v3_wsm3_192_26sc_ema.pt",
    ],
    "all": [
        "checkpoints/rectoknife_v4.1_dino9um_160_26sc_ema.pt",
        "checkpoints/rectoknife_v4_wsm3_160_26sc_ema.pt",
        "checkpoints/rectoknife_v4_dino9um_160_26sc_ema.pt",
        "checkpoints/rectoknife_v2_dino9um_160_17sc_ema.pt",
        "checkpoints/rectoknife_v3_wsm3_192_26sc_ema.pt",
        "checkpoints/rectoknife_v2_dino9um_128_17sc_ema.pt",
    ],
}


def main() -> None:
    p = argparse.ArgumentParser(description="Download RectoKnife-3D MIT checkpoints from Hugging Face.")
    p.add_argument("--repo-id", default="lucasan123/rectoknife-3d-ink")
    p.add_argument("--preset", choices=list(PRESETS.keys()), default="single9um")
    p.add_argument("--out-dir", default=str(Path(__file__).resolve().parent))
    args = p.parse_args()

    out_dir = Path(args.out_dir).expanduser()
    for rel in PRESETS[args.preset]:
        dst = hf_hub_download(repo_id=args.repo_id, filename=rel, local_dir=str(out_dir))
        print(f"Downloaded: {dst}")
    print("\nReady! Run src/predict_volume_3d.py with --checkpoints " + " ".join(PRESETS[args.preset]))


if __name__ == "__main__":
    main()
