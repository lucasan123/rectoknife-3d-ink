#!/usr/bin/env python3
"""Clean evaluation v1 on PHerc0841: ensemble weights chosen ONLY on PR #2877 `w00`, scored on `s2`+`s3`.

Reads per-model band predictions (11 normal offsets) already sampled at the points; no GPU needed.
See PROTOCOL.md: the split, the candidates and the selection rule were fixed before scoring TEST-A.
"""
import argparse, itertools, json, os
from pathlib import Path
import numpy as np

W = Path(os.environ.get("RECTOKNIFE_WORK",os.path.expanduser("~/vesuvius-work")))
OLD, NEW = W / "data/bench_pr2877_pherc0841", W / "data/bench_clean_eval_v1"
SEG = {"w00": "20260220213127-w00", "s2": "20260220214732-auto_grown_20260220144552896",
       "s3": "20260221022814-auto_grown_20260220174252405"}
MODELS = ["v2_128", "v2_160", "v3_wsm3", "v4_dino9um_160", "v4_wsm3_160"]
BAND, C = slice(1, 10), 5          # offsets -4..+4 and the centre inside the 11 stored offsets
README = {"All-Star 3 (README)": {"v4_wsm3_160": .4, "v4_dino9um_160": .3, "v2_160": .3},
          "9.6um Specialist (README)": {"v2_160": .6, "v4_dino9um_160": .4}}


def scores(b):
    return {"band_max": b[BAND].max(0), "mean3": b[C - 1:C + 2].mean(0), "at_point": b[C]}


def auc(y, s):
    """Mann-Whitney ROC-AUC with ties = 1/2."""
    p, n = np.sort(s[y]), np.sort(s[~y])
    return float((np.searchsorted(n, p, "left") + np.searchsorted(n, p, "right")).sum() / (2.0 * len(p) * len(n)))


def ap(y, s):
    o = np.argsort(-s, kind="mergesort"); ys = y[o]
    return float((np.cumsum(ys) / np.arange(1, len(y) + 1) * ys).sum() / ys.sum())


def ustat(y, s, cl):
    """U[i, j] = wins of the inks of cluster i over the blanks of cluster j: exact AUC for any cluster resample."""
    k = cl.max() + 1; U = np.zeros((k, k))
    pos = [s[y & (cl == i)] for i in range(k)]; neg = [np.sort(s[~y & (cl == i)]) for i in range(k)]
    P = np.concatenate(pos); own = np.repeat(np.arange(k), [len(p) for p in pos])
    for j in range(k):
        if len(neg[j]) and len(P):
            w = (np.searchsorted(neg[j], P, "left") + np.searchsorted(neg[j], P, "right")) / 2.0
            U[:, j] = np.bincount(own, w, minlength=k)
    return U, np.array([len(p) for p in pos], float), np.array([len(n) for n in neg], float)


def clusters(g, size=52):
    return np.unique((g[:, 0] // size) * 100000 + g[:, 1] // size, return_inverse=True)[1]


def load(kind):
    """kind = 'tiles' (PR #2877 default tiles) or 'off' (official labels outside them)."""
    root = OLD if kind == "tiles" else NEW
    pts = {k: np.load(root / f"points_{v}.npz") for k, v in SEG.items()}
    D = {k: {"y": p["ink"].astype(bool), "cl": clusters(p["grid_yx"]), "raw": {}, "stad": {}} for k, p in pts.items()}
    for m in MODELS:
        if kind == "tiles":
            z = np.load(OLD / "band_preds" / f"{m}.npz")
            for k, v in SEG.items():
                D[k]["raw"][m], D[k]["stad"][m] = z[f"raw_{v}"], z[f"stad_{v}"]
        else:
            z = np.load(W / "runs/phase5_clean_eval/bands_offtile" / f"{m}.npz")
            assert z["done"] == z["shard"] and (z["den"] > 0).all(), m
            full = z["num"] / z["den"]; cut = np.cumsum(z["sizes"])[:-1]
            order = sorted(SEG, key=lambda k: SEG[k])           # files were passed in sorted order
            for k, a in zip(order, np.split(full, cut, axis=2)):
                assert a.shape[2] == len(D[k]["y"])
                D[k]["raw"][m], D[k]["stad"][m] = a[0].astype(np.float32), a[1].astype(np.float32)
    return D


def context(kind, D, segs, rng, B=2000):
    """Published predictions of others on the same points (2D readers need the mesh). Single-valued maps: same score in every column."""
    z = np.load(W / "runs/phase5_clean_eval/context_preds.npz"); out = {}
    for n in sorted({k.split("|")[2] for k in z.files}):
        r, bs = {}, []
        for k in segs:
            v = z[f"{kind}|{SEG[k]}|{n}"]; y = D[k]["y"]
            sc = {"at_point": v} if v.ndim == 1 else {"band_max": v.max(0), "mean3": v[3:6].mean(0), "at_point": v[4]}
            r[k] = {f"{a}_{m}": round(f(y, q), 4) for m, q in sc.items() for a, f in (("roc", auc), ("pr", ap))}
            K = D[k]["cl"].max() + 1; R = rng.multinomial(K, np.full(K, 1 / K), size=B).astype(float)
            U, p, q = ustat(y, sc.get("band_max", sc["at_point"]), D[k]["cl"]); bs.append(np.einsum("bi,ij,bj->b", R, U, R) / np.maximum((R @ p) * (R @ q), 1))
        out[n] = {"needs_mesh": n.startswith("2D"), "segments": r, "macro": {x: round(float(np.mean([r[k][x] for k in segs])), 4) for x in r[segs[0]]}}
        out[n]["macro"]["roc_ci95"] = [round(float(x), 4) for x in np.percentile(np.mean(bs, 0), [2.5, 97.5])]
    return out


def blend(d, w, mode="stad"):
    t = sum(w.values())
    return sum((v / t) * d[mode][m] for m, v in w.items())


def select(d, metric="band_max", models=MODELS, step=10):
    best = None
    for w in itertools.product(range(step + 1), repeat=len(models)):
        if sum(w) != step: continue
        ww = {m: x / step for m, x in zip(models, w) if x}
        v = auc(d["y"], scores(blend(d, ww))[metric])
        key = (round(v, 6), -len(ww))
        if best is None or key > best[0]: best = (key, ww)
    return best[1], best[0][0]


def report(D, segs, W_, rng, mode_of=lambda n: "stad", B=2000):
    draws = {k: rng.multinomial(D[k]["cl"].max() + 1, np.full(D[k]["cl"].max() + 1, 1 / (D[k]["cl"].max() + 1)), size=B) for k in segs}
    out, boot = {}, {}
    for n, w in W_.items():
        r = {"weights": w, "segments": {}}; bs = {}
        for k in segs:
            d = D[k]; s = scores(blend(d, w, mode_of(n)))
            r["segments"][k] = {f"{a}_{m}": round(f(d["y"], v), 4) for m, v in s.items() for a, f in (("roc", auc), ("pr", ap))}
            for m in ("band_max", "mean3"):
                U, p, q = ustat(d["y"], s[m], d["cl"]); R = draws[k].astype(float)
                bs.setdefault(m, []).append(np.einsum("bi,ij,bj->b", R, U, R) / np.maximum((R @ p) * (R @ q), 1))
        r["macro"] = {x: round(float(np.mean([r["segments"][k][x] for k in segs])), 4) for x in r["segments"][segs[0]]}
        for m, v in bs.items():
            v = np.mean(v, 0); boot[n, m] = v; r["macro"][f"roc_{m}_ci95"] = [round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])]
        out[n] = r
    return out, boot


def main():
    a = argparse.ArgumentParser(); a.add_argument("--out", default=str(W / "submission_package/benchmarks/clean_eval_v1.json")); a = a.parse_args()
    T, O = load("tiles"), load("off")
    w_bm, v_bm = select(T["w00"]); w_m3, v_m3 = select(T["w00"], "mean3")
    singles = {m: {m: 1.0} for m in MODELS}
    best1 = max(MODELS, key=lambda m: auc(T["w00"]["y"], scores(T["w00"]["stad"][m])["band_max"]))
    cand = {"Selected on w00 (band_max)": w_bm, "Selected on w00 (mean3)": w_m3, "Equal weights, 5 models": {m: .2 for m in MODELS}, **README, **singles}
    print("selected band_max", w_bm, round(v_bm, 4), "| mean3", w_m3, round(v_m3, 4), "| best single on w00:", best1)
    res = {"protocol": "runs/phase5_clean_eval/PROTOCOL.md (fixed before scoring TEST-A)", "scroll": "PHerc0841",
           "selection": {"set": "PR #2877 default tiles, w00", "points": len(T["w00"]["y"]), "weights_band_max": w_bm, "roc_band_max": v_bm,
                         "weights_mean3": w_m3, "roc_mean3": v_m3, "best_single_band_max": best1}}
    for name, D, segs in (("TEST-A_offtile_s2_s3", O, ["s2", "s3"]), ("TEST-B_pr2877_tiles_s2_s3", T, ["s2", "s3"])):
        r, boot = report(D, segs, cand, np.random.default_rng(0))
        raw, braw = report(D, segs, {f"{m} raw": {m: 1.0} for m in MODELS}, np.random.default_rng(0), lambda n: "raw")
        def diff(x, y, m):
            d = x - y; return {"mean": round(float(d.mean()), 4), "ci95": [round(float(v), 4) for v in np.percentile(d, [2.5, 97.5])], "p_le_0": round(float((d <= 0).mean()), 4)}
        dd = {"selected - best single on w00": diff(boot["Selected on w00 (band_max)", "band_max"], boot[best1, "band_max"], "band_max"),
              "selected - All-Star 3": diff(boot["Selected on w00 (band_max)", "band_max"], boot["All-Star 3 (README)", "band_max"], "band_max"),
              "selected - equal weights": diff(boot["Selected on w00 (band_max)", "band_max"], boot["Equal weights, 5 models", "band_max"], "band_max")}
        dd.update({f"LN-STAD - raw, {m} ({k})": diff(boot[m, k], braw[f"{m} raw", k], k) for m in MODELS for k in ("band_max", "mean3")})
        res[name] = {"points": {k: len(D[k]["y"]) for k in segs}, "ink_fraction": {k: round(float(D[k]["y"].mean()), 4) for k in segs},
                     "clusters": {k: int(D[k]["cl"].max() + 1) for k in segs}, "models": r, "raw_no_lnstad": raw, "context_published_by_others": (ctx := context("off" if D is O else "tiles", D, segs, np.random.default_rng(0))), "paired_differences_roc": dd}
        print("\n##", name, res[name]["points"])
        for n, v in {**r, **raw}.items():
            m = v["macro"]; print(f"{n:32s} bmax {m['roc_band_max']:.4f} {m['roc_band_max_ci95']} m3 {m['roc_mean3']:.4f} {m['roc_mean3_ci95']} PR {m['pr_band_max']:.4f}/{m['pr_mean3']:.4f} |", {k: v["segments"][k]["roc_band_max"] for k in segs})
        for n, v in ctx.items(): print(f"[context] {n:22s}", v["macro"])
        for k, v in dd.items(): print("   ", k, v)
    # contaminated segment, for transparency only
    r, _ = report(O, ["w00"], cand, np.random.default_rng(0), B=200)
    res["NOT_A_TEST_w00_offtile"] = {n: v["segments"]["w00"] for n, v in r.items()}
    Path(a.out).write_text(json.dumps(res, indent=1)); print("\nsaved", a.out)


if __name__ == "__main__":
    main()
