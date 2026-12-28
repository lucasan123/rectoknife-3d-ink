"""
Final Head-to-Head Benchmark & Multi-Scale Ensemble Evaluation on ALL 12 held-out zero-shot blocks
across 3 completely unseen scrolls (PHerc0841 vs 2.4um Gold, PHerc0306B, PHerc0343).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_ensemble_and_cli import evaluate_ensemble


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:1")
    args = p.parse_args()

    runs = Path.home() / "vesuvius-work/runs"
    p_v1_128 = str(runs / "phase1_dinovol_128/best_ema.pt")
    p_v2_128 = str(runs / "phase2_dinovol_v2_128_17sc/best_ema.pt")
    p_v2_160 = str(runs / "phase2_dinovol_v2_160_17sc/best_ema.pt")
    p_v2_160_last = str(runs / "phase2_dinovol_v2_160_17sc/last_ema.pt")

    results = {}
    configs = [
        ("single_v1_128_7sc_tta", [( "v1_128_7sc", p_v1_128, 128, 1.0 )], None),
        ("single_v2_128_17sc_tta", [( "v2_128_17sc", p_v2_128, 128, 1.0 )], None),
        ("single_v2_160_17sc_tta", [( "v2_160_17sc", p_v2_160, 160, 1.0 )], None),
        (
            "ensemble_v2_17sc_multiscale_tta",
            [
                ("v2_128_17sc", p_v2_128, 128, 0.55),
                ("v2_160_17sc", p_v2_160, 160, 0.45),
            ],
            str(runs / "final_cards_v2_multiscale"),
        ),
        (
            "ensemble_3model_multiscale_tta",
            [
                ("v2_128_17sc", p_v2_128, 128, 0.45),
                ("v2_160_17sc", p_v2_160, 160, 0.35),
                ("v1_128_7sc", p_v1_128, 128, 0.20),
            ],
            str(runs / "final_cards_3model"),
        ),
    ]

    for name, specs, cards in configs:
        print(f"\n================ {name} ================", flush=True)
        res = evaluate_ensemble(specs, device=args.device, tta=True, save_cards_dir=cards)
        results[name] = res
        for sc, sd in res["summary"].items():
            m = sd["our_3d_nomesh"]
            print(
                f"  {sc:<10} (vs {sd['gt_key']:<9}): PR-AUC={m['pr_auc']:.4f} F1={m['best_f1']:.4f} "
                f"F0.5={m['best_f05']:.4f} r={m['pearson']:.4f} Sharp4={m.get('sharp4')}x Sharp5.5={m.get('sharp6')}x",
                flush=True,
            )

    out_path = runs / "final_ensemble_benchmark.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nALL DONE -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
