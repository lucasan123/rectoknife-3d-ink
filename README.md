# RectoKnife-3D: Pure End-to-End 3D Ink Detection on `WSM v3` & `DINOVOL` (MIT)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Vesuvius Challenge 2027](https://img.shields.io/badge/Vesuvius%20Challenge-2027%203D%20Ink-blue)](https://scrollprize.org/prizes)

**RectoKnife-3D** is an MIT-licensed research release and volumetric inference toolkit for **pure end-to-end 3D ink detection** in Herculaneum scroll CT, built for the Vesuvius Challenge 2027.

The model predicts 3D ink probability, recto-surface probability and 3D unit surface normals **directly from a single raw CT crop (`<= 1.80 mm`)** in one forward pass — no mesh, no in-crop sheet peeling, no 2D reader at inference.

> **TL;DR (honest summary)**
> - **Clean result: `0.767` band-max ROC-AUC (95% CI `0.716–0.811`) with one model, `v4.1_dino9um_160`**, on 56,639 official label points of `PHerc0841`, a scroll outside our training data ([protocol](#clean-protocol-results-use-these-numbers)). The five original checkpoints reach `0.746` (`0.690–0.798`), with ensemble weights chosen on a different segment.
> - On a second check, 40 random letters of the same scroll, all our models are weaker (`0.65–0.68`) and the ranking between ensembles changes.
> - The older headline, `0.777` on the `ScrollPrize/villa PR #2877` tiles, had weights tuned on the same points. It is kept below for comparison with other work (`0.545` official `stos`, `0.582` `stos-9um v8b` on those tiles).
> - On the clean points `v4.1` is **ahead of the 2D reader `ink_9um` run on the mesh** (`0.693`) when we search ±4 voxels around the surface, and level with it exactly at the surface (`0.684`). It scores below `reader-v4` (`0.802`) and `argus-v3` (`0.811`), and **clearly below** the 3D hybrid `vesuvius-3d-ink` (`0.822`).
> - The 3D output localizes the correct recto sheet and ink-rich regions well, but **does not yet render crisp, readable letters on its own**.
> - Main reusable pieces: 6 MIT checkpoints (first pure-3D ink models on `WSM v3`), a leakage-audited 26-scroll training manifest, a standalone OME-Zarr inference CLI, a zero-weight post-processor (`LN-STAD`, a variant of archie's `STAD-3D`), and two tools to build a 3D ink volume and read it on any segment ([details](#3d-ink-volumes-and-tools)).

---

## Evaluation Protocol — Read This First

| Scroll | Resolution | Ground truth used | Independent? |
|---|---|---|---|
| `PHerc0841` (`PR #2877`, 60,213 pts) | 9.366 µm | Official 2.4 µm-derived Gold labels | **Yes — human/2.4 µm-derived** |
| `PHerc0841` (4 ink-rich + 2 low-ink blocks) | 9.366 µm | 2.4 µm Gold projected onto the sheet | **Yes** |
| `PHerc0343`, `PHerc0306B` (blocks + panoramas) | 8.64 µm | **`reader-v4` predictions on the published mesh (pseudo-labels)** | **No — model-vs-model agreement** |

Important caveats:

1. **`PHerc0343` / `PHerc0306B` numbers measure agreement with `reader-v4`, not ink recovery against human labels.** Comparisons against `ink_9um` on those scrolls are therefore "which model agrees more with `reader-v4`", not "which model reads more ink".
2. **No scroll used for evaluation was used for training**, but **these same scrolls were used for model selection**: ensemble weights, the `1.142×` zoom, the LN-STAD step count, and also **which training checkpoint was kept** (best PR-AUC on six `PHerc0841` blocks for the `v2` models; half of the criterion for `v3`/`v4`). All six blocks lie on the `w00` sheet and contain 3,380 of the `PR #2877` `w00` points. Tables 1 and 2 are therefore optimistically biased, single-model rows included. Table 0 is not.
3. `PR #2877` covers 3 wraps of one scroll. Per-segment differences (e.g. `s2`) are single-segment results, not general claims.

---

## Clean Protocol Results (use these numbers)

The split, the candidates and the selection rule were written down before scoring ([`benchmarks/clean_eval_v1_protocol.md`](benchmarks/clean_eval_v1_protocol.md)):

- **Selection:** ensemble weights are chosen only on the `PR #2877` tiles of `w00`, by a grid search over the 5 original checkpoints.
- **Test:** the official 2.4 µm-derived labels of the other two segments, `s2` and `s3`, *outside* the `PR #2877` tiles. That is 56,639 points we had never scored.
- `PHerc0841` is not in our training data. It is not in the training data of the `ink_9um` teacher, and `reader-v3`, whose corpus trained `reader-v4`, lists it as never seen.

### Table 0: clean test on `PHerc0841` (`s2` + `s3`, mean of the two segments)

| Prediction | Mesh needed | ROC `band_max` (95% CI) | ROC `mean3` | ROC at surface | PR `band_max` |
|---|---|---|---|---|---|
| **`v4.1_dino9um_160` alone** ([fine-tuned later](#v41-a-short-fine-tune-with-hard-negatives)) | no | **`0.767`** (`0.716–0.811`) | `0.698` | `0.684` | `0.567` |
| Weights chosen on `w00` (`0.8 × v4_dino9um_160 + 0.2 × v2_dino9um_128`) | no | `0.746` (`0.690–0.798`) | `0.694` | `0.680` | `0.562` |
| `v4_dino9um_160` alone (best single model on `w00`) | no | `0.744` (`0.690–0.795`) | `0.683` | `0.668` | `0.558` |
| `9.6 µm Specialist` (previous headline) | no | `0.737` (`0.679–0.789`) | `0.699` | `0.688` | `0.546` |
| `v2_dino9um_128` | no | `0.728` (`0.667–0.785`) | `0.696` | `0.687` | `0.533` |
| Equal weights, 5 models | no | `0.718` (`0.661–0.774`) | `0.669` | `0.657` | `0.515` |
| `v2_dino9um_160` | no | `0.717` (`0.656–0.774`) | `0.689` | `0.681` | `0.517` |
| `All-Star 3` (previous default) | no | `0.713` (`0.657–0.766`) | `0.659` | `0.646` | `0.512` |
| `v3_wsm3_192` | no | `0.640` (`0.583–0.697`) | `0.577` | `0.565` | `0.403` |
| `v4_wsm3_160` | no | `0.634` (`0.580–0.691`) | `0.575` | `0.563` | `0.404` |
| *`vesuvius-3d-ink` (yupengtang, `argus-v3` inside each crop, CC-BY-NC)* | no | *`0.822` (`0.755–0.882`)* | *`0.818`* | *`0.818`* | *`0.661`* |
| *`argus-v3` (2D, published map)* | yes | — | — | *`0.811` (`0.746–0.869`)* | — |
| *`reader-v3` (2D, published map)* | yes | — | — | *`0.810` (`0.740–0.878`)* | — |
| *`reader-v4` (2D, published map)* | yes | — | — | *`0.802` (`0.746–0.854`)* | — |
| *`ink_9um` (2D, published map)* | yes | — | — | *`0.693` (`0.628–0.748`)* | — |

*All our rows use LN-STAD. Intervals: cluster bootstrap over patches of about 2.5 mm (23 on `s2`, 31 on `s3`). Rows in italics are predictions published by others, read at the same points; `vesuvius-3d-ink` chose its settings on labels of this scroll. Full numbers: [`benchmarks/clean_eval_v1.json`](benchmarks/clean_eval_v1.json), and [`benchmarks/v5_a3_hardneg.json`](benchmarks/v5_a3_hardneg.json) for `v4.1`.*

What this changes:

1. **Ensembling barely helps.** The selected ensemble beats `v4_dino9um_160` alone by `+0.002` (CI `−0.005…+0.009`). On ~9.4 µm scans, use a single model: it needs a third of the compute of `All-Star 3`.
2. **`All-Star 3` was a poor default for ~9.4 µm scans.** It loses `0.034` (CI `0.017…0.050`) to the selected ensemble, because the `WSM v3` models are weak on these points. The letters check below does not confirm this ranking.
3. **LN-STAD holds up.** It improves all 5 models on the clean test, by `+0.002…+0.003` (`band_max`) and `+0.003…+0.007` (`mean3`); every interval excludes zero. The gain is real but small.
4. **These points are harder for everyone.** `vesuvius-3d-ink` drops from `0.878` on the `PR #2877` tiles to `0.822` here. Compare methods within one table, not across tables.
5. **We gain more than others from searching ±4 voxels.** Our ensemble falls from `0.746` to `0.680` when read exactly at the mesh surface, and `v4.1` from `0.767` to `0.684`, which suggests that the predicted ink often sits a few voxels off the published mesh.

### Second check: 40 random letters of `PHerc0841`

Drawn at random (seed 0) from the 159 eligible complete letters in [`GreenTomato5/herculaneum-strips`](https://huggingface.co/datasets/GreenTomato5/herculaneum-strips) (MIT), 116,338 points. The labels are 2.4 µm model predictions, thresholded inside boxes picked by a person, so this is weaker evidence than Table 0.

| Prediction (with LN-STAD) | ROC `band_max`, mean over letters (95% CI) |
|---|---|
| Equal weights, 5 models | `0.678` (`0.656–0.700`) |
| `All-Star 3` | `0.676` (`0.654–0.697`) |
| Weights chosen on `w00` | `0.669` (`0.647–0.689`) |
| `v4.1_dino9um_160` alone | `0.669` (`0.647–0.690`) |
| `9.6 µm Specialist` | `0.666` (`0.645–0.687`) |
| `v4_dino9um_160` alone | `0.665` (`0.644–0.685`) |
| Other single models | `0.654–0.659` |

- **The ensemble ranking is not stable.** Here equal weights beat the weights chosen on `w00` by `0.009` (CI `0.001…0.018`), the opposite of Table 0. `All-Star 3` is level with the selected weights (difference `0.007`, CI `−0.001…0.015`). Our default for ~9.4 µm scans is one single model because it is the cheapest option, not because it is proven best.
- **LN-STAD helps again**, on all 5 models, by `+0.001…+0.002`; every interval excludes zero.

### `v4.1`: a short fine-tune with hard negatives

`v4` predicts ink (probability of at least 0.25) on 8% of the blank recto voxels of its own training blocks. We fine-tuned `v4_dino9um_160` with 40% of the crops centred on those voxels and an extra loss that pushes blank recto to zero. The run lasts 400 steps and the released checkpoint is step 200. The data is the same 26-scroll set. A control run does the same fine-tune without the hard negatives. The rules were written first ([`benchmarks/v5_a3_hardneg_protocol.md`](benchmarks/v5_a3_hardneg_protocol.md)).

| Run (step chosen on `w00`) | Clean test ROC `band_max` | Difference from `v4` (95% CI) |
|---|---|---|
| **Hard negatives, seed 1201 (released as `v4.1`)** | **`0.767`** | `+0.022` (`0.008…0.036`) |
| Hard negatives, seed 1202 | `0.765` | `+0.020` (`0.008…0.033`) |
| Control, seed 1201 | `0.747` | `+0.003` (`−0.004…0.009`) |
| Control, seed 1202 | `0.763` | `+0.018` (`0.007…0.029`) |

- **`v4.1` is better than `v4` on the clean test**, and the second seed repeats the gain.
- **We do not claim that the hard negatives are the reason.** They beat the control by `0.019` (CI `0.009…0.030`) with the first seed, but only by `0.002` (CI `−0.008…0.013`) with the second. That formally meets the rule we had written, but the rule was too weak: a further short fine-tune may explain much of the gain.
- **On the 40 letters there is no measurable gain:** `+0.004` (CI `−0.002…0.009`).
- **The same recipe did not help `v4_wsm3_160`** (`−0.012`, 97.5% CI `−0.036…0.009`), so that model is not released.
- `v4.1` was accepted because of its score on these test points, so its `0.767` may be slightly optimistic.

Scripts: [`src/hard_negatives/`](src/hard_negatives/README.md).

Remaining limits: one scroll, two segments plus 40 letters, and the models themselves were still picked with `w00` data. The scripts are in [`src/clean_eval/`](src/clean_eval/README.md).

---

## 3D Ink Volumes and Tools

`tools/make_ink_volume.py` writes a `uint8` OME-Zarr in the voxel frame of the CT. It can be resumed, can be split over several GPUs, and refuses to read the reserved upper third of the 13 Grand Prize scrolls unless told otherwise.

```bash
python tools/make_ink_volume.py \
  --volume https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/volumes/20250821151531-9.366um-1.2m-113keV-masked.zarr \
  --out PHerc0841_rectoknife3d.zarr --checkpoints checkpoints/rectoknife_v4_dino9um_160_26sc_ema.pt \
  --roi 12800 2432 2688 15616 4608 4480 --device cuda:0 --dinovol-repo ./villa/dinovol
python tools/make_ink_volume.py --out PHerc0841_rectoknife3d.zarr --finish    # resolution levels and metadata
```

`tools/ink_on_surface.py` reads such a volume on any `tifxyz` segment traced on the same scan. It needs no GPU and no model:

```bash
python tools/ink_on_surface.py SEGMENT.tifxyz PHerc0841_rectoknife3d.zarr ink.tif --depths -4 4 --reduce max --step 2
```

We built two volumes this way:

| Scroll | Region | Models | Time on 2 × RTX 5070 Ti |
|---|---|---|---|
| `PHerc0841` | 26.4 × 20.4 × 16.8 mm | `v4_dino9um_160` | about 1 h 15 min |
| `PHerc0343` | 13.3 × 17.7 × 18.8 mm | `All-Star 3` | about 2 h 15 min |

![PHerc0841 volume read on two segments](visuals/volume_PHerc0841_s2_s3.png)
![PHerc0343 volume read on w047-w048](visuals/volume_PHerc0343_w047_w048.png)

*Windows with the most labelled ink (`PHerc0841`) or the most `reader-v4` ink (`PHerc0343`); each prediction is stretched to its own 2nd–99.5th percentile. Our volume marks the inked areas but not readable strokes.*

At the 86,574 label points of `PHerc0841` outside the `PR #2877` tiles, the finished volume gives the same ROC-AUC as direct inference (largest difference `0.0002`).

Both volumes were built before `v4.1` and have not been rebuilt with it.

[`vesuvius-3d-ink`](https://huggingface.co/datasets/yupengtang/vesuvius-3d-ink) by yupengtang (CC-BY-NC 4.0) already offers 3D ink volumes for all of `PHerc0841` and parts of other scrolls, and it scores higher (Table 0). Ours are a second opinion from a model with no 2D reader inside the crop.

---

## Visual Results on Unseen Panoramas (~8.3–9.0 mm, no mesh at inference)

*Rendered by sampling the predicted 3D volume on the published surface, only for visualization/scoring.*

### 1. `PHerc0841` (9.366 µm, 9.0 × 9.0 mm, vs 2.4 µm Gold)
![PHerc0841 Unseen 9.0mm Panoramic](visuals/panoramic_v4_9umSpec_PHerc0841_w00.png)
*`9.6 µm Specialist + LN-STAD`: `ROC = 0.712`, `PR-AUC = 0.595`, `Sharp(±5.5vx) = 1.99×`. The ink-rich corner regions and the blank central band broadly match the Gold key, but individual strokes are much less legible than with 2D readers on the mesh (`reader-v4 0.861`, `reader-v3 0.873`).*

### 2. `PHerc0343` (8.64 µm, 8.3 × 8.3 mm, pseudo-labels from `reader-v4`)
![PHerc0343 Unseen 8.3mm Panoramic](visuals/panoramic_v4_WSM3Spec_PHerc0343_w047_w048.png)
*`v4_WSM3Spec + LN-STAD` vs `reader-v4` pseudo-labels: `PR-AUC = 0.790`, `ROC = 0.826`, `Sharp(±5.5vx) = 7.47×` (off-recto panel is mostly dark → little cross-sheet bleed).*

### 3. `PHerc0306B` (8.64 µm, 8.3 × 8.3 mm, pseudo-labels from `reader-v4`) — weakest case
![PHerc0306B Unseen 8.3mm Panoramic](visuals/panoramic_v4_AllStar3_PHerc0306B_w074.png)
*`AllStar3 + LN-STAD`: `PR-AUC = 0.426`, `ROC = 0.618`, `Sharp(±5.5vx) = 5.05×`. Sheet localization is good, but the model also fires on blank recto papyrus of the correct sheet (see Limitations).*

### 3D cross-sections (sheet localization)

![PHerc0343 cross-section](visuals/xsec_PHerc0343_00_v4wsm3.png)
![PHerc0841 cross-section](visuals/xsec_PHerc0841_01_9umSpec.png)
![PHerc0306B cross-section](visuals/xsec_PHerc0306B_00_v4wsm3.png)

*CT slices with the 3D ink overlay and the mean predicted probability along the sheet normal (−8…+8 voxels). Recto-peak / ±5.5-voxel ratio: `11.8×` (`PHerc0343`), `5.6×` (`PHerc0841`), `13.4×` (`PHerc0306B`). On `PHerc0306B` the blank-papyrus curve on the same sheet is close to the ink curve (`0.26` vs `0.32`): strong sheet selectivity, weak ink-vs-blank separation.*

---

## Contributions & Controlled Findings

*Numbers in this section come from the original development runs (Tables 1 and 2). Where they differ from Table 0, Table 0 is the reliable one.*

1. **Pure end-to-end 3D result on `PR #2877` (`PHerc0841`, 60,213 Gold pts):**
   - `9.6 µm Specialist` (`0.60×v2_160 + 0.40×v4_dino9um_160`, `+LN-STAD`): **`0.7773` band-max ROC-AUC**, `0.6198` PR-AUC (ensemble weights selected on this data — see protocol).
   - Single model `v2_dino9um_160 + LN-STAD`: `0.7766` `mean3` ROC-AUC (`s2 = 0.873`).
   - vs official `stos` `0.5453` and `stos-9um v8b` `0.5821` on the same points.
2. **First pure-3D ink models on `scrollprize/winding_surface_model_v3` (`WSM v3`)** with a controlled `WSM v3` vs `dinovol_8um_ps192` comparison on the same 26-scroll / 434-block dataset. `WSM v3` gives the sharpest depth localization (up to `12.7×` Sharp5.5 on `PHerc0306B`) and `0.00%` FP@0.5 on unseen `PHerc0841` blank blocks.
3. **Full-stem unfreezing helps:** unfreezing the `WSM v3` `down_projection` CNN stem + all ViT blocks (`v4_wsm3_160`) improves over the frozen-stem `v3_wsm3_192` by `+0.045` PR-AUC on `PHerc0841` blocks (`0.728 → 0.773`) and `+0.030` PR-AUC on `PR #2877`.
4. **Pretraining voxel size matters (observational):** at matched settings, the `9.6 µm`-pretrained `dinovol_ps8_9.6um` is better on 9.37 µm `PHerc0841` (`0.763` vs `0.658` on `PR #2877`), while `8.0 µm` `WSM v3` is better on 8.64 µm scrolls. Resampling 9.37 µm crops to ~8.2 µm (`zoom 1.142×`, no retraining) recovers only `~+0.007` macro (`+0.026` on `s2`), so most of the gap is **not** explained by voxel size alone.
5. **`LN-STAD` (zero-weight post-processing):** a variant of archie's [`STAD-3D`](https://github.com/archie-fox/stad3d) (MIT) that replaces the CT structure-tensor normals with the model's **own predicted 3D normals**, diffusing ink probability only in the local sheet tangent plane, strictly inside each crop. Small but consistent gains: `+0.002…+0.006` ROC/PR-AUC on all 7/7 models on `PR #2877`, and improvement on 18/18 model-scroll pairs on the 12-block set.
6. **Other ablations** (JSON in `benchmarks/`):
   - Scroll diversity 7 → 17 → 26 scrolls: `+0.09…+0.12` PR-AUC on `PHerc0841` blocks.
   - RoPE coordinate normalization makes `dinovol_ps8_9.6um` sensitive to crop size at inference (`128³`-trained evaluated at `192³`: PR `0.726 → 0.604`); the CLI uses each checkpoint's native `crop_size` and `ct_norm`.
   - Single-orientation inference beat 4-way XY-flip TTA (`+0.006…+0.021` PR-AUC), consistent with Rajat's report that rot90 TTA hurts.
   - Replicate padding + calibrated `pos_weight` + blank-recto anchors reduce blank background mean from `0.129` to `0.055–0.067`.

---

## Benchmark Tables

### Table 1 — `ScrollPrize/villa PR #2877` `PHerc0841` (`9.366 µm`, 60,213 Gold points, 3 wraps; used for model selection)

*`DEFAULT_TILES` (`30,905 + 18,750 + 10,558` pts), Mann-Whitney ROC-AUC & PR-AUC, zero mesh at inference.*

| Model (pure 3D, no mesh / no 2D reader) | Crop | ROC `at_pt` | ROC `mean3` | ROC `band_max` | `w00` / `s2` / `s3` (`bmax`) | PR `at_pt` / `bmax` | `FPR@80` | `Sharp4` / `Sharp5.5` | `bg_mean` |
|---|---|---|---|---|---|---|---|---|---|
| `stos` official (2.4 µm zero-shot) | `256³` | — | — | `0.5453` | `0.554 / 0.458 / 0.624` | — | — | — | — |
| `stos-9um v8b` (`dr_faust3704`) | `256³` | — | — | `0.5821` | `0.590 / 0.599 / 0.558` | — | — | — | — |
| `v3_dino192` + `LN-STAD` (frozen stem) | `192³` | `0.6170` | `0.6230` | `0.6324` | `0.586 / 0.653 / 0.659` | `0.3968 / 0.3872` | `66.0%` | `1.74× / 2.14×` | `0.073` |
| `v3_wsm3_192` + `LN-STAD` (frozen stem) | `192³` | `0.6134` | `0.6216` | `0.6528` | `0.620 / 0.734 / 0.604` | `0.4095 / 0.4236` | `63.0%` | `1.97× / 2.50×` | `0.056` |
| `v4_wsm3_160` + `LN-STAD` (full stem) | `160³` | `0.6322` | `0.6386` | `0.6577` | `0.614 / 0.751 / 0.608` | `0.4391 / 0.4532` | `63.2%` | `1.97× / 2.51×` | `0.073` |
| `v4_wsm3_160` (`zoom 1.142×`) + `LN-STAD` | `140³→160³` | `0.6350` | `0.6428` | `0.6651` | `0.638 / 0.777 / 0.580` | `0.4481 / 0.4653` | `60.7%` | `1.94× / 2.45×` | `0.079` |
| `v2_dino9um_128` + `LN-STAD` (17 sc) | `128³` | `0.7327` | `0.7383` | `0.7533` | `0.736 / 0.845 / 0.679` | `0.5576 / 0.5642` | `44.7%` | `1.52× / 1.85×` | `0.101` |
| `v4_dino9um_160` + `LN-STAD` (26 sc) | `160³` | `0.7339` | `0.7431` | `0.7632` | `0.768 / 0.836 / 0.686` | `0.5858 / 0.6099` | `46.1%` | `1.96× / 2.68×` | `0.056` |
| `v2_dino9um_160` + `LN-STAD` (17 sc) | `160³` | `0.7719` | `0.7766` | `0.7723` | `0.717 / 0.873 / 0.726` | `0.6111 / 0.5864` | `41.6%` | `1.62× / 1.99×` | `0.086` |
| `9.6 µm Specialist` (ensemble, weights tuned here) | `160³` | `0.7703` | `0.7755` | **`0.7773`** | `0.755 / 0.868 / 0.709` | `0.6198 / 0.6154` | `41.6%` | `1.75× / 2.23×` | `0.071` |

*Context — in-crop 2D-peel hybrids (local surface extraction inside each crop + 2D reader), as self-reported by their authors: `0.812` (`vesuvius-3d-recto-stos`), `~0.86` (`incrop-3d-ink`, on a 219-cube strip), `0.876` (`vesuvius-3d-ink`, argus-v3, CC-BY-NC), `0.878` mean3 (`TriGeoInk3D v3`). These remain clearly stronger overall; our `s2 = 0.873` is a single-segment result.*

### Table 2 — 12-block unseen benchmark (`PHerc0841`, `PHerc0306B`, `PHerc0343`)

*12 × `256³` blocks (ink-rich + low-ink). **Ground truth: 2.4 µm Gold for `PHerc0841`; `reader-v4` pseudo-labels for `PHerc0306B` and `PHerc0343`.** Ensemble weights were chosen on these blocks. Raw vs `+LN-STAD` in `benchmarks/all_v4_12block_benchmark.json`.*

| Model (+LN-STAD) | Comp PR | `PHerc0841` (Gold) PR / ROC / F0.5 / Sharp5.5 / Blank FP@0.5 | `PHerc0306B` (vs reader-v4) PR / ROC / Sharp5.5 | `PHerc0343` (vs reader-v4) PR / ROC / Sharp5.5 |
|---|---|---|---|---|
| *Reference, needs mesh: `scrollprize/ink_9um`* | — | *`0.7798` / — / `0.7126` / —* | *`0.8401`* | *`0.6852`* |
| `v2_dino9um_128` | `0.7641` | `0.7653 / 0.7979 / 0.7223 / 2.51× / 0.41%` | `0.7393 / 0.8124 / 3.89×` | `0.7866 / 0.8777 / 2.17×` |
| `v2_dino9um_160` | `0.7569` | `0.7456 / 0.7712 / 0.7031 / 2.87× / 0.36%` | `0.7051 / 0.8053 / 3.55×` | `0.8313 / 0.8905 / 2.81×` |
| `v3_dino192` | `0.7125` | `0.6505 / 0.6714 / 0.6090 / 2.70× / 0.09%` | `0.6855 / 0.7643 / 5.31×` | `0.8635 / 0.8925 / 4.71×` |
| `v3_wsm3_192` | `0.7589` | `0.7344 / 0.7423 / 0.6890 / 3.36× / 0.00%` | `0.6946 / 0.7577 / 12.70×` | `0.8723 / 0.9015 / 6.67×` |
| `v4_dino9um_160` | `0.7307` | `0.7483 / 0.7761 / 0.7084 / 3.03× / 0.07%` | `0.6370 / 0.7445 / 7.10×` | `0.7891 / 0.8412 / 2.91×` |
| `v4_wsm3_160` | `0.7835` | `0.7788 / 0.7843 / 0.7373 / 2.97× / 0.08%` | `0.7433 / 0.8225 / 11.63×` | `0.8331 / 0.8860 / 6.44×` |
| `8.0 µm WSM3 Spec` (`0.55/0.45`) | `0.7873` | `0.7724 / 0.7759 / 0.7298 / 3.12× / 0.00%` | `0.7409 / 0.8132 / 12.03×` | `0.8634 / 0.8976 / 6.54×` |
| `Dual-Scale v4` (`0.50/0.50`) | `0.7884` | `0.7928 / 0.8036 / 0.7474 / 3.00× / 0.00%` | `0.7280 / 0.8070 / 9.33×` | `0.8402 / 0.8906 / 4.29×` |
| `All-Star 3-Model` (`0.40/0.30/0.30`) | `0.8029` | `0.7961 / 0.8097 / 0.7527 / 2.95× / 0.01%` | `0.7546 / 0.8332 / 6.16×` | `0.8646 / 0.9041 / 3.76×` |

---

## Limitations & Failure Modes

- **No readable letters from pure 3D yet.** The model finds the right sheet and ink-rich regions; stroke-level detail is clearly worse than 2D readers on a mesh or 2D-peel hybrids. Not, by itself, a solution to the 3D Ink Prize goal.
- **Gap to 2D-peel hybrids:** `0.767` vs `0.822` on the clean test; `0.777` vs `0.86–0.88` on `PR #2877`.
- **Ink vs blank on the correct sheet (`PHerc0306B`):** strong cross-sheet selectivity, but the model also responds to blank recto papyrus (partly a "recto detector"). A first fine-tune with hard negatives (`v4.1`) helped on `PHerc0841`; we have not tested it on `PHerc0306B`.
- **Pseudo-label evaluation** on `PHerc0343` / `PHerc0306B` and **model selection on the evaluation scrolls** (see protocol) → treat ensemble numbers as upper bounds.
- **Thin depth response vs mesh drift:** the sharpest models (`WSM3`) put ink in a ~1–2 voxel slab; if a published mesh is 2–3 voxels off the true recto, projected 2D scores drop (`PHerc0306B_w074`: `0.354` vs `0.426` for `AllStar3`). Use `±2` voxels on loose legacy meshes.
- **Training supervision** is 2D MIT teachers (`reader-v4`, `ink_9um`) lifted to 3D along meshes, not human 3D labels — the model inherits teacher errors.

---

## Compliance, Licensing & Leakage Audit

- **Inference:** a single crop of `128³` (1.20 mm), `160³` (1.50 mm) or `192³` (1.80 mm); no mesh/segmentation input. Optional umbilicus JSON and Gaussian blending of overlapping crops.
- **Upstream components (all MIT or explicitly allowed by organizers in Discord):**
  - `scrollprize/dinovol_ps8_9.6um_101626`, `scrollprize/dinovol_8um_ps192_102126` (allowed, Paul, Dec 7, 2026).
  - `scrollprize/winding_surface_model_v3` (allowed, Sean Dec 19 / Paul Dec 25, 2026).
  - `Qualzz20/ATLAS-15k` (MIT, rev `fabd0c5`, filtered `3DINK_PRIZE_ALLOWED == True`, `safety_margin >= 64`).
  - `scrollprize/ink_9um` (MIT) and `domenicor046/reader-v4` (MIT) as teachers, strictly outside the 13 reserved top thirds.
  - No CC-BY-NC weights or labels are used in this release.
- **Leakage audit (`python verify_zero_leakage.py`):** `manifests/training_manifest_26scrolls.jsonl` — 434 blocks, 26 scrolls, minimum headroom **448 voxels (~4.2 mm)** below `[floor(2*Z/3), Z)` on all 13 Grand Prize scrolls.

---

## Quick Start

No SSL/WSM teacher weights are needed at inference.

```bash
pip install -r requirements.txt            # install PyTorch for your CUDA first
git clone --depth 1 https://github.com/ScrollPrize/villa.git   # for the dinovol_2 module
python download_weights.py --repo-id lucasan123/rectoknife-3d-ink --preset single9um
python verify_zero_leakage.py

# PHerc0358 is a 9.362 um scan: use the single model that is best on ~9.4 um data (Table 0).
# This z range is the part of the scroll reserved for evaluation in the 3D Ink Detection Prize:
# running inference there is allowed, training on it is not.

python src/predict_volume_3d.py \
  --volume https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0358/volumes/20250821151737-9.362um-1.2m-113keV-masked.zarr \
  --out ./pred_PHerc0358_ink3d.zarr \
  --checkpoints checkpoints/rectoknife_v4.1_dino9um_160_26sc_ema.pt \
  --z-start 9829 --z-end 14744 \
  --overlap 0.5 \
  --device cuda:0 \
  --dinovol-repo ./villa/dinovol
```

To build a volume for reading segments, use `tools/make_ink_volume.py` ([3D Ink Volumes and Tools](#3d-ink-volumes-and-tools)).

On 8.64 µm scans, `--preset allstar3` (weights `0.40 0.30 0.30` for `v4_wsm3_160`, `v4_dino9um_160`, `v2_dino9um_160`) scored best in Table 2, but only against `reader-v4` pseudo-labels. We have no independent labels at that voxel size.

### SHA-256 Checksums

- `checkpoints/rectoknife_v4.1_dino9um_160_26sc_ema.pt`: `19e908e691aa1c3a501f48da23fc16cc7fc6acf4b4655a64f1cbee242eab2d31` (125.2 MB)
- `checkpoints/rectoknife_v4_wsm3_160_26sc_ema.pt`: `5672a64acc5218b9af1f5f8cfc8c69300ecf3afa0df1b50592eca5da2f3d46dd` (283.5 MB)
- `checkpoints/rectoknife_v4_dino9um_160_26sc_ema.pt`: `fde97e9d13f84dd3b0992cb0a6968581873bff556bea0dfe2523640e458c86e9` (125.2 MB)
- `checkpoints/rectoknife_v2_dino9um_160_17sc_ema.pt`: `771773376908998f08539daf1296c3c9c9ac8a6ea86aecf15f5c2484cc4bc662` (125.7 MB)
- `checkpoints/rectoknife_v3_wsm3_192_26sc_ema.pt`: `d82bf81bf4fe6fca3b305935fb8bd7e61a697eb870b8780998e3ce929ddbd61d` (283.5 MB)
- `checkpoints/rectoknife_v2_dino9um_128_17sc_ema.pt`: `ebc1b4a50178534af7d30e6b78881c5afd7a70973fc005834bea31f5ffb4129c` (125.7 MB)
- `manifests/training_manifest_26scrolls.jsonl`: `07340be8a40d9e30ef72122b30cd61c6863b2fa507f0ae9ac432c4ef3d4e09b6`
- `manifests/training_manifest_17scrolls.jsonl`: `30afd18ce3f46a4e01be02063396290d2876e430c3b6f1468df8a64e204c67f7`

---

## Acknowledgements

Built on the work of the Vesuvius Challenge community: `ScrollPrize/villa` (`PR #2877` benchmark, `dinovol`, `WSM v3`, `ink_9um`), archie (`STAD-3D`), dr_faust3704 (`stos-9um`), err (`stos`), Qualzz20 (`ATLAS-15k`), Domenico Russo (`reader-v4`), and everyone sharing results and baselines on Discord.
