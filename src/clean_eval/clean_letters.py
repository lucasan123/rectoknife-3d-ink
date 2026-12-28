#!/usr/bin/env python3
"""TEST-C of clean evaluation v1: 40 random human-picked complete letters on PHerc0841 (GreenTomato5/herculaneum-strips, MIT).

Mean per-letter ROC-AUC (ink vs background inside each letter box) + bootstrap over letters. Weights are read from
clean_eval_v1.json (chosen on `w00`), never refitted here. The result is added to that file as TEST-C.
"""
import json
import os
from pathlib import Path
import numpy as np
from clean_eval import MODELS, README, W, ap, auc, scores

J = W / "submission_package/benchmarks/clean_eval_v1.json"


def main():
    res = json.loads(J.read_text()); d = np.load(W / "data/bench_clean_eval_v1/letters40.npz"); y, box = d["ink"].astype(bool), d["box"]
    P = {"stad": {}, "raw": {}}
    for m in MODELS:
        z = np.load(W / "runs/phase5_clean_eval/bands_letters" / f"{m}.npz"); assert z["done"] == z["shard"] and (z["den"] > 0).all(), m
        P["raw"][m], P["stad"][m] = ((z["num"][i] / z["den"]).astype(np.float32) for i in (0, 1))
    sel = res["selection"]
    C = {"Selected on w00 (band_max)": sel["weights_band_max"], "Selected on w00 (mean3)": sel["weights_mean3"], "Equal weights, 5 models": {m: .2 for m in MODELS}, **README, **{m: {m: 1.0} for m in MODELS}}
    ids = [b for b in np.unique(box) if 20 <= y[box == b].sum() <= (box == b).sum() - 20]
    draws = np.random.default_rng(0).integers(0, len(ids), (2000, len(ids))); out, per = {}, {}
    for mode in ("stad", "raw"):
        for n, w in C.items():
            if mode == "raw" and n not in MODELS: continue
            s = scores(sum(v * P[mode][m] for m, v in w.items())); r = {}
            for k, v in s.items():
                a = np.array([auc(y[box == b], v[box == b]) for b in ids]); per[n, mode, k] = a
                r[f"roc_{k}_per_letter"] = round(float(a.mean()), 4); r[f"roc_{k}_ci95"] = [round(float(q), 4) for q in np.percentile(a[draws].mean(1), [2.5, 97.5])]
                r[f"roc_{k}_pooled"] = round(auc(y, v), 4); r[f"pr_{k}_pooled"] = round(ap(y, v), 4)
            out[n + (" raw" if mode == "raw" else "")] = r
    def diff(a, b):
        x = (a - b)[draws].mean(1); return {"mean": round(float((a - b).mean()), 4), "ci95": [round(float(q), 4) for q in np.percentile(x, [2.5, 97.5])]}
    S = "Selected on w00 (band_max)"
    dd = {f"selected - {o}": diff(per[S, "stad", "band_max"], per[o, "stad", "band_max"]) for o in ("All-Star 3 (README)", "Equal weights, 5 models", sel["best_single_band_max"])}
    dd.update({f"LN-STAD - raw, {m}": diff(per[m, "stad", "band_max"], per[m, "raw", "band_max"]) for m in MODELS})
    res["TEST-C_letters"] = {"source": "GreenTomato5/herculaneum-strips rev b0321ee0 (MIT), complete letters; labels = thresholded 2.4 um predictions inside human-picked boxes",
                             "letters_drawn": 40, "letters_scored": len(ids), "points": int(len(y)), "models": out, "paired_differences_roc_band_max": dd}
    J.write_text(json.dumps(res, indent=1)); print("letters", len(ids), "points", len(y))
    for n, r in out.items(): print(f"{n:32s} bmax {r['roc_band_max_per_letter']} {r['roc_band_max_ci95']} m3 {r['roc_mean3_per_letter']} pooled {r['roc_band_max_pooled']}")
    for k, v in dd.items(): print("   ", k, v)


if __name__ == "__main__":
    main()
