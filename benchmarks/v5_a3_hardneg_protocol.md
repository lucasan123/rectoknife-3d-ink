# A3 protocol: fine-tune v4 -> v4.1 with hard negatives (written BEFORE any v4.1 result)

Question: does a short fine-tune that insists on blank recto papyrus where v4 fires improve the clean test of A1?

## Training data
Same 434 blocks / 26 scrolls as v4 (no new block, no new scroll; `verify_zero_leakage.py` must pass). PHerc0841 is not in it.

## Hard negatives (mined, one set per backbone)
- Blank recto voxel: on a supervised sheet (`ink_mask` > 0), teacher ink < 0.08, and no teacher ink >= 0.33 within 8 voxels
  (so letter borders are not called blank).
- Hard: a blank voxel where the released v4 checkpoint predicts >= 0.25. Up to 4,096 per block, drawn with probability
  proportional to the prediction.
- Known limit: the teacher can miss ink, so some "hard negatives" may be real ink.

## Fine-tune (one configuration, no search)
Start from the released v4 EMA weights. 400 steps x 4 crops of 160^3. Crop centres: 40% ink, 40% hard negative, 20% any recto.
Decoder lr 1e-4, backbone 5e-6, EMA 0.99. v4 loss unchanged (pos_weight 2.5) + 1.0 x focal BCE to zero on the blank voxels
(weights p^2, normalised). Checkpoints kept: step 200 and step 400.

## Selection and test
- Step (200 or 400) chosen by ROC-AUC `band_max` with LN-STAD on `w00` (PR #2877 tiles) only.
- The chosen step of each backbone is scored ONCE on TEST-A (56,639 points, same clusters, same code as clean_eval_v1).
- ACCEPT a v4.1 only if the paired cluster-bootstrap difference v4.1 - v4 on TEST-A ROC `band_max` is above 0 with a 97.5%
  interval (two backbones tested). Then it must also not be significantly worse on TEST-C (40 letters).
- If accepted: a control fine-tune (same steps, no hard-negative sampling and no extra loss) is needed before saying that
  the hard negatives caused the gain.
- TEST-A was already used once to report A1. It has not guided any choice made here. Results are reported whatever they are.

## Addendum 1 (2026-12-28 06:05, after TEST-A of seed 1201, before TEST-C and before any control run)
TEST-A: dino9um v4.1 (step 200) passes, +0.022 [0.006, 0.038] at 97.5%. wsm3 does not pass and is dropped.
- TEST-C: v4.1 is rejected if the paired bootstrap over letters of v4.1 - v4 (ROC `band_max` per letter) is entirely below 0 (95%).
- Control: same script with `--control` (v4 sampling 50/30/20, no extra loss), seed 1201. Replicates of both with seed 1202.
  Step chosen on `w00` with the same rule for every run. Each chosen step is scored on TEST-A.
- The replicates are never candidates for release: v4.1 stays the seed-1201 run whatever they show.
- "The hard negatives caused the gain" is written only if hard - control on TEST-A is above 0 with a 95% interval for seed 1201
  AND positive for seed 1202. Otherwise the gain is attributed to "a further short fine-tune".
