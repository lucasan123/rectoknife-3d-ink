"""
Held-out zero-shot evaluation & side-by-side comparison harness across our 3 unseen scrolls:
- PHerc0841_w00 (6 blocks of 256^3, with 2.403um GOLD answer key + reader-v4 + reader-v3 + ink9um)
- PHerc0306B_w074 (3 blocks of 256^3, First Letters winner scroll)
- PHerc0343_w047_w048 (3 blocks of 256^3, First Letters winner scroll)

Computes:
1. Quantitative metrics vs 2.4um Gold (on PHerc0841) and vs reader-v4/v3 (on 0306B, 0343):
   - PR-AUC (Average Precision) against binary gold ink (>0.35)
   - Best Dice (F1) and Best F0.5 across thresholds
   - Pearson correlation r with continuous gold map
2. Single-Sheet Localization / Anti-Bleed-Through Metric:
   - `recto_mean` on |d_normal| <= 1 vx vs `off_recto_mean` at |d_normal| = 3.5..4.5 vx
   - `bleed_suppression_ratio = recto_ink_mean / max(off_recto_ink_mean, 1e-4)`
     (evaluated over high-ink pixels of the recto sheet!)
3. Side-by-side visual PNG comparison cards (with 1 mm scale bar) saved for inspection.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from infer_3d import predict_3d_subvolume, sample_3d_prob_on_sheet


def compute_binary_metrics(pred: np.ndarray, target_cont: np.ndarray, thr_gt: float = 0.35) -> Dict[str, float]:
    y_true = (target_cont >= thr_gt).astype(np.int32)
    n_pos = int(y_true.sum())
    if n_pos < 20 or n_pos == y_true.size:
        return {"pr_auc": float("nan"), "best_f1": float("nan"), "best_f05": float("nan"), "pearson": float("nan"), "n_pos": n_pos}
    pr_auc = float(average_precision_score(y_true, pred))
    pearson = float(np.corrcoef(pred, target_cont)[0, 1]) if pred.std() > 1e-6 else 0.0
    # Sweep 25 thresholds for best F1 and F0.5
    best_f1, best_f05, best_thr = 0.0, 0.0, 0.5
    p_lo, p_hi = float(np.percentile(pred, 50)), float(np.percentile(pred, 99.5))
    if p_hi <= p_lo + 1e-6:
        p_lo, p_hi = 0.05, 0.95
    for thr in np.linspace(p_lo, p_hi, 25):
        yp = pred >= thr
        tp = float(np.logical_and(yp, y_true == 1).sum())
        fp = float(np.logical_and(yp, y_true == 0).sum())
        fn = float(np.logical_and(~yp, y_true == 1).sum())
        f1 = (2 * tp) / max(2 * tp + fp + fn, 1.0)
        f05 = (1.25 * tp) / max(1.25 * tp + 0.25 * fn + fp, 1.0)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
        if f05 > best_f05:
            best_f05 = f05
    return {
        "pr_auc": round(pr_auc, 4),
        "best_f1": round(best_f1, 4),
        "best_f05": round(best_f05, 4),
        "best_thr": round(best_thr, 4),
        "pearson": round(pearson, 4),
        "n_pos": n_pos,
    }


def evaluate_model_on_val_pack(
    model: torch.nn.Module,
    val_dir: str | Path = "~/vesuvius-work/data/blocks_val",
    crop_size: int = 128,
    stride: int = 64,
    device: str = "cuda",
    tta_xy_flips: bool = False,
    save_cards_dir: Optional[str | Path] = None,
    scrolls_filter: Optional[List[str]] = None,
    max_blocks: Optional[int] = None,
) -> Dict[str, dict]:
    val_root = Path(val_dir).expanduser()
    val_index = json.loads((val_root / "val_index.json").read_text())
    if scrolls_filter is not None:
        val_index = [v for v in val_index if v["scroll"] in scrolls_filter]
    if max_blocks is not None:
        val_index = val_index[:max_blocks]

    if save_cards_dir is not None:
        cards_dir = Path(save_cards_dir).expanduser()
        cards_dir.mkdir(parents=True, exist_ok=True)
    else:
        cards_dir = None

    # Accumulate pixels per scroll for global unbiased metrics (including BOTH ink-rich & low-ink blocks!)
    agg: Dict[str, dict] = {}
    per_block_results = []

    for meta in val_index:
        sc = meta["scroll"]
        bdir = val_root / meta["block_id"]
        ct = np.load(bdir / "ct.npy")
        sh = np.load(bdir / "val_sheet.npz")
        zyx = sh["sheet_zyx"]
        nrm = sh["sheet_normals"]
        valid = sh["sheet_valid"]
        origin = (int(meta["z0"]), int(meta["y0"]), int(meta["x0"]))

        prob_3d = predict_3d_subvolume(
            model,
            ct,
            crop_size=crop_size,
            stride=stride,
            device=device,
            amp=True,
            tta_xy_flips=tta_xy_flips,
            origin_zyx=origin,
        )

        # Sample ON recto (thin slab: -1, 0, +1 vx) AND OFF recto (+-4 vx bleed check!)
        pred_recto, inb = sample_3d_prob_on_sheet(
            prob_3d, origin, zyx, nrm, valid, slab_offsets=(-1.0, 0.0, 1.0), reduce="max"
        )
        pred_off_p, inb_p = sample_3d_prob_on_sheet(
            prob_3d, origin, zyx, nrm, valid, slab_offsets=(3.5, 4.5), reduce="mean"
        )
        pred_off_m, inb_m = sample_3d_prob_on_sheet(
            prob_3d, origin, zyx, nrm, valid, slab_offsets=(-4.5, -3.5), reduce="mean"
        )
        pred_off = 0.5 * (pred_off_p + pred_off_m)
        inb_all = inb & inb_p & inb_m

        gt_key = "gold_2um" if "gold_2um" in sh else ("reader_v4" if "reader_v4" in sh else "reader_v3")
        gt = sh[gt_key]

        # Bleed-through ratio on confirmed ink pixels
        ink_pix = inb_all & (gt >= 0.40)
        if ink_pix.sum() >= 50:
            on_mean = float(pred_recto[ink_pix].mean())
            off_mean = float(pred_off[ink_pix].mean())
            bleed_ratio = on_mean / max(off_mean, 1e-4)
        else:
            on_mean, off_mean, bleed_ratio = float("nan"), float("nan"), float("nan")

        # Subsample every 2nd pixel for fast exact PR-AUC accumulation
        m_sub = inb_all
        st = agg.setdefault(
            sc,
            {"gt_key": gt_key, "pred": [], "gt": [], "off": [], "baselines": {}},
        )
        st["pred"].append(pred_recto[m_sub][::2])
        st["gt"].append(gt[m_sub][::2])
        st["off"].append(pred_off[m_sub][::2])
        for bk in ("reader_v4", "reader_v3", "ink9um"):
            if bk in sh and bk != gt_key:
                st["baselines"].setdefault(bk, []).append(sh[bk][m_sub][::2])

        bm = compute_binary_metrics(pred_recto[m_sub], gt[m_sub])
        bm["block_id"] = meta["block_id"]
        bm["on_recto_ink"] = round(on_mean, 4) if np.isfinite(on_mean) else None
        bm["off_recto_4vx"] = round(off_mean, 4) if np.isfinite(off_mean) else None
        bm["sheet_sharpness_ratio"] = round(bleed_ratio, 2) if np.isfinite(bleed_ratio) else None
        per_block_results.append(bm)

        # Optional side-by-side visual card
        if cards_dir is not None and meta["kind"] == "ink_rich":
            # Crop tightly to in-bounds sheet bbox
            ys, xs = np.nonzero(inb_all)
            if ys.size > 100:
                y0c, y1c = int(ys.min()), int(ys.max()) + 1
                x0c, x1c = int(xs.min()), int(xs.max()) + 1
                panels = [(f"{gt_key} (Ref)", gt[y0c:y1c, x0c:x1c])]
                if "reader_v4" in sh and gt_key != "reader_v4":
                    panels.append(("2D Reader-V4 (Needs Mesh)", sh["reader_v4"][y0c:y1c, x0c:x1c]))
                if "reader_v3" in sh and gt_key != "reader_v3":
                    panels.append(("2D Reader-V3 (Needs Mesh)", sh["reader_v3"][y0c:y1c, x0c:x1c]))
                panels.append(("OUR 3D MODEL (NO MESH!)", pred_recto[y0c:y1c, x0c:x1c]))
                panels.append(("Off-Recto ±4vx Bleed Check", pred_off[y0c:y1c, x0c:x1c]))

                fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 4.5), dpi=130)
                vmax_our = max(float(np.percentile(pred_recto[y0c:y1c, x0c:x1c], 99.2)), 0.15)
                for ax, (title, img) in zip(axes, panels):
                    # Use the EXACT SAME vmax for Off-Recto Bleed Check as OUR 3D MODEL so visual comparison is honest!
                    if "Bleed Check" in title:
                        vmax = vmax_our
                    else:
                        vmax = max(float(np.percentile(img, 99.2)), 0.15)
                    ax.imshow(img, cmap="gray", vmin=0.0, vmax=vmax)
                    ax.set_title(title, fontsize=9)
                    ax.axis("off")
                    # Draw 1 mm scale bar (~107 px at 9.36 um, ~116 px at 8.64 um)
                    bar_px = 107 if sc == "PHerc0841" else 116
                    if img.shape[1] > bar_px + 20:
                        ax.plot([12, 12 + bar_px], [img.shape[0] - 14, img.shape[0] - 14], color="lime", lw=2.5)
                        ax.text(12, img.shape[0] - 20, "1 mm", color="lime", fontsize=7)
                fig.suptitle(
                    f"{meta['block_id']} | PR-AUC={bm['pr_auc']} F1={bm['best_f1']} SheetRatio={bm['sheet_sharpness_ratio']}x",
                    fontsize=10,
                )
                fig.tight_layout()
                fig.savefig(cards_dir / f"{meta['block_id']}.png")
                plt.close(fig)

    summary = {}
    for sc, st in agg.items():
        p_all = np.concatenate(st["pred"])
        g_all = np.concatenate(st["gt"])
        o_all = np.concatenate(st["off"])
        m_our = compute_binary_metrics(p_all, g_all)
        hi = g_all >= 0.40
        if hi.sum() >= 50:
            on_m = float(p_all[hi].mean())
            off_m = float(o_all[hi].mean())
            m_our["recto_ink_mean"] = round(on_m, 4)
            m_our["off_recto_4vx_mean"] = round(off_m, 4)
            m_our["sheet_sharpness_ratio"] = round(on_m / max(off_m, 1e-4), 2)
        base_res = {}
        for bk, chunks in st["baselines"].items():
            base_res[bk] = compute_binary_metrics(np.concatenate(chunks), g_all)
        summary[sc] = {
            "gt_key": st["gt_key"],
            "our_3d_nomesh": m_our,
            "baselines_2d_with_mesh": base_res,
        }

    return {"summary": summary, "blocks": per_block_results}
