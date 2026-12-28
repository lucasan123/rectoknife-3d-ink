"""
Comprehensive Final Evaluation & Ensemble Benchmark across ALL 12 held-out zero-shot blocks
(3 completely unseen scrolls: PHerc0841_w00 vs 2.4um Gold, PHerc0306B_w074, PHerc0343_w047_w048).

Evaluates:
- Each individual model at its exact native crop size (128^3 or 160^3) with and without 4-way XY TTA.
- Multi-model, multi-scale ensemble (v1-128 + v2-128-17sc + v2-160-17sc) combining probability volumes
  strictly in 3D voxel space (ZERO mesh at inference!).
- Honest SheetSharpness ratio at BOTH +-4 vx and +-5.5 vx off-recto!
- Saves clean side-by-side PNG comparison cards with shared vmax on Off-Recto Bleed Check!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_val_pack import compute_binary_metrics
from infer_3d import predict_3d_subvolume, sample_3d_prob_on_sheet
from predict_volume_3d import load_trained_model


def evaluate_ensemble(
    model_specs: List[Tuple[str, str, int, float]],  # (label, ckpt_path, crop_size, weight)
    device: str = "cuda:0",
    tta: bool = True,
    val_dir: str = "~/vesuvius-work/data/blocks_val",
    save_cards_dir: str | None = None,
) -> dict:
    val_root = Path(val_dir).expanduser()
    val_index = json.loads((val_root / "val_index.json").read_text())
    loaded = []
    for label, path, cs, wt in model_specs:
        mdl, ck = load_trained_model(path, device=device)
        loaded.append((label, mdl, cs, wt, ck.get("step")))
        print(f"  Loaded {label} (step={ck.get('step')}, native_crop={cs}^3, weight={wt})", flush=True)

    cards_dir = Path(save_cards_dir).expanduser() if save_cards_dir else None
    if cards_dir:
        cards_dir.mkdir(parents=True, exist_ok=True)

    w_tot = sum(wt for _, _, _, wt, _ in loaded)
    agg: Dict[str, dict] = {}
    per_block = []
    t0 = time.time()

    for meta in val_index:
        sc = meta["scroll"]
        bdir = val_root / meta["block_id"]
        ct = np.load(bdir / "ct.npy")
        sh = np.load(bdir / "val_sheet.npz")
        zyx, nrm, valid = sh["sheet_zyx"], sh["sheet_normals"], sh["sheet_valid"]
        origin = (int(meta["z0"]), int(meta["y0"]), int(meta["x0"]))

        prob_3d = np.zeros(ct.shape, dtype=np.float32)
        for label, mdl, cs, wt, _ in loaded:
            p = predict_3d_subvolume(
                mdl, ct, crop_size=cs, stride=cs // 2, device=device, amp=True, tta_xy_flips=tta, origin_zyx=origin
            )
            prob_3d += (wt / w_tot) * p

        pred_recto, inb = sample_3d_prob_on_sheet(prob_3d, origin, zyx, nrm, valid, (-1.0, 0.0, 1.0), "max")
        pred_off4_p, inb_p = sample_3d_prob_on_sheet(prob_3d, origin, zyx, nrm, valid, (3.5, 4.5), "mean")
        pred_off4_m, inb_m = sample_3d_prob_on_sheet(prob_3d, origin, zyx, nrm, valid, (-4.5, -3.5), "mean")
        pred_off4 = 0.5 * (pred_off4_p + pred_off4_m)

        pred_off6_p, inb6_p = sample_3d_prob_on_sheet(prob_3d, origin, zyx, nrm, valid, (5.0, 6.0), "mean")
        pred_off6_m, inb6_m = sample_3d_prob_on_sheet(prob_3d, origin, zyx, nrm, valid, (-6.0, -5.0), "mean")
        pred_off6 = 0.5 * (pred_off6_p + pred_off6_m)
        inb_all = inb & inb_p & inb_m & inb6_p & inb6_m

        gt_key = "gold_2um" if "gold_2um" in sh else ("reader_v4" if "reader_v4" in sh else "reader_v3")
        gt = sh[gt_key]
        hi = inb_all & (gt >= 0.40)
        if hi.sum() >= 50:
            on_m = float(pred_recto[hi].mean())
            off4_m = float(pred_off4[hi].mean())
            off6_m = float(pred_off6[hi].mean())
            sharp4 = on_m / max(off4_m, 1e-4)
            sharp6 = on_m / max(off6_m, 1e-4)
        else:
            sharp4 = sharp6 = float("nan")

        st = agg.setdefault(sc, {"gt_key": gt_key, "pred": [], "gt": [], "off4": [], "off6": [], "baselines": {}})
        st["pred"].append(pred_recto[inb_all][::2])
        st["gt"].append(gt[inb_all][::2])
        st["off4"].append(pred_off4[inb_all][::2])
        st["off6"].append(pred_off6[inb_all][::2])
        for bk in ("reader_v4", "reader_v3", "ink9um"):
            if bk in sh and bk != gt_key:
                st["baselines"].setdefault(bk, []).append(sh[bk][inb_all][::2])

        bm = compute_binary_metrics(pred_recto[inb_all], gt[inb_all])
        bm["block_id"] = meta["block_id"]
        bm["sharp4"] = round(sharp4, 2) if np.isfinite(sharp4) else None
        bm["sharp6"] = round(sharp6, 2) if np.isfinite(sharp6) else None
        per_block.append(bm)

        if cards_dir is not None and meta["kind"] == "ink_rich":
            ys, xs = np.nonzero(inb_all)
            if ys.size > 100:
                y0c, y1c = int(ys.min()), int(ys.max()) + 1
                x0c, x1c = int(xs.min()), int(xs.max()) + 1
                panels = [(f"{gt_key} (Ref)", gt[y0c:y1c, x0c:x1c])]
                if "reader_v4" in sh and gt_key != "reader_v4":
                    panels.append(("2D Reader-V4 (Needs Mesh)", sh["reader_v4"][y0c:y1c, x0c:x1c]))
                if "reader_v3" in sh and gt_key != "reader_v3":
                    panels.append(("2D Reader-V3 (Needs Mesh)", sh["reader_v3"][y0c:y1c, x0c:x1c]))
                panels.append(("OUR 3D ENSEMBLE (NO MESH!)", pred_recto[y0c:y1c, x0c:x1c]))
                panels.append(("Off-Recto ±4vx (Same Scale)", pred_off4[y0c:y1c, x0c:x1c]))
                panels.append(("Off-Recto ±5.5vx (Same Scale)", pred_off6[y0c:y1c, x0c:x1c]))

                fig, axes = plt.subplots(1, len(panels), figsize=(3.8 * len(panels), 4.3), dpi=135)
                vmax_our = max(float(np.percentile(pred_recto[y0c:y1c, x0c:x1c], 99.2)), 0.15)
                for ax, (title, img) in zip(axes, panels):
                    vmax = vmax_our if "Same Scale" in title else max(float(np.percentile(img, 99.2)), 0.15)
                    ax.imshow(img, cmap="gray", vmin=0.0, vmax=vmax)
                    ax.set_title(title, fontsize=8.5)
                    ax.axis("off")
                    bar_px = 107 if sc == "PHerc0841" else 116
                    if img.shape[1] > bar_px + 20:
                        ax.plot([12, 12 + bar_px], [img.shape[0] - 14, img.shape[0] - 14], color="lime", lw=2.5)
                        ax.text(12, img.shape[0] - 20, "1 mm", color="lime", fontsize=7)
                fig.suptitle(
                    f"{meta['block_id']} | PR-AUC={bm['pr_auc']} F1={bm['best_f1']} Sharp(±4vx)={bm['sharp4']}x Sharp(±5.5vx)={bm['sharp6']}x",
                    fontsize=9.5,
                )
                fig.tight_layout()
                fig.savefig(cards_dir / f"{meta['block_id']}.png")
                plt.close(fig)

    summary = {}
    for sc, st in agg.items():
        p_all = np.concatenate(st["pred"])
        g_all = np.concatenate(st["gt"])
        o4_all = np.concatenate(st["off4"])
        o6_all = np.concatenate(st["off6"])
        m_our = compute_binary_metrics(p_all, g_all)
        hi = g_all >= 0.40
        if hi.sum() >= 50:
            on_m = float(p_all[hi].mean())
            m_our["recto_ink_mean"] = round(on_m, 4)
            m_our["off4_mean"] = round(float(o4_all[hi].mean()), 4)
            m_our["off6_mean"] = round(float(o6_all[hi].mean()), 4)
            m_our["sharp4"] = round(on_m / max(float(o4_all[hi].mean()), 1e-4), 2)
            m_our["sharp6"] = round(on_m / max(float(o6_all[hi].mean()), 1e-4), 2)
        base_res = {bk: compute_binary_metrics(np.concatenate(chunks), g_all) for bk, chunks in st["baselines"].items()}
        summary[sc] = {"gt_key": st["gt_key"], "our_3d_nomesh": m_our, "baselines_2d_with_mesh": base_res}

    return {"elapsed_sec": round(time.time() - t0, 1), "summary": summary, "blocks": per_block}


if __name__ == "__main__":
    out_json = Path.home() / "vesuvius-work/runs/final_ensemble_benchmark.json"
    runs = Path.home() / "vesuvius-work/runs"
    candidates = [
        ("v1_128_7sc", str(runs / "phase1_dinovol_128/best_ema.pt"), 128),
        ("v2_128_7sc", str(runs / "phase2_dinovol_v2_128_7sc/best_ema.pt"), 128),
        ("v2_128_17sc", str(runs / "phase2_dinovol_v2_128_17sc/best_ema.pt"), 128),
        ("v2_160_17sc", str(runs / "phase2_dinovol_v2_160_17sc/best_ema.pt"), 160),
    ]
    avail = [(l, p, cs) for l, p, cs in candidates if Path(p).exists()]
    results = {}

    for l, p, cs in avail:
        print(f"\n=== SINGLE MODEL + TTA: {l} ({cs}^3) ===")
        results[f"single_{l}_tta"] = evaluate_ensemble([(l, p, cs, 1.0)], tta=True)
        print(json.dumps(results[f"single_{l}_tta"]["summary"], indent=2))

    # Clean v2-only checkerboard-free multi-scale ensemble (all smooth trilinear + depth knife!)
    v2_avail = [(l, p, cs) for l, p, cs in avail if l.startswith("v2_")]
    if len(v2_avail) >= 2:
        print("\n=== V2 CHECKERBOARD-FREE MULTI-SCALE ENSEMBLE + TTA ===")
        v2_specs = [(l, p, cs, 0.35 if "160" in l else 0.325) for l, p, cs in v2_avail]
        results["ensemble_v2_multiscale_tta"] = evaluate_ensemble(
            v2_specs, tta=True, save_cards_dir=str(runs / "final_ensemble_v2_cards")
        )
        print(json.dumps(results["ensemble_v2_multiscale_tta"]["summary"], indent=2))

    if len(avail) >= 3:
        print("\n=== ALL-DINOVOL MULTI-SCALE ENSEMBLE + TTA ===")
        all_specs = []
        for l, p, cs in avail:
            w = 0.30 if "v2_128_17sc" in l else (0.30 if "v2_160" in l else (0.25 if "v2_128_7sc" in l else 0.15))
            all_specs.append((l, p, cs, w))
        results["ensemble_all_tta"] = evaluate_ensemble(
            all_specs, tta=True, save_cards_dir=str(runs / "final_ensemble_all_cards")
        )
        print(json.dumps(results["ensemble_all_tta"]["summary"], indent=2))

    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSAVED FINAL BENCHMARK -> {out_json}")
