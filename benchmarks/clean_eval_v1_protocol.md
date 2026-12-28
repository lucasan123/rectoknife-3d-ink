# Clean evaluation protocol v1 (written BEFORE scoring any of the new points)

Scroll: PHerc0841 (9.366 um, volume 20250821151531). Not in any training manifest; not in the
training data of the 2D teachers (`ink_9um`: 0139/1667/Paris4/0814; `reader-v3/v4`: 0841 listed as never seen).

## Known contamination in the previous numbers
- `best_ema.pt` was chosen by PR-AUC on 6 PHerc0841 blocks (v2 models: 100% of the criterion; v3/v4: 50%).
  All these blocks lie on the `w00` sheet; 3,380 PR #2877 `w00` points fall inside them.
- Ensemble weights were chosen while looking at all three PR #2877 segments.
=> `w00` can only be used for selection. It is never reported as test.

## Splits
- SELECTION: PR #2877 default tiles of `w00` (30,905 pts).
- TEST-A (primary): official 2.4 um-derived labels of `s2` and `s3` OUTSIDE the PR #2877 default tiles
  (18,593 + 38,046 = 56,639 pts expected). Never scored by us before.
- TEST-B (secondary): PR #2877 default tiles of `s2` and `s3` (29,308 pts). Clean for the weights chosen here,
  but NOT blind: per-model scores on these points were already known during development.
- TEST-C (secondary, human-picked letters): complete letters of `GreenTomato5/herculaneum-strips` on PHerc0841
  (MIT, rev b0321ee0), excluding boxes close to SELECTION points or to the 6 PHerc0841 blocks.

## Candidates and selection rule (mechanical)
- 5 released checkpoints, in-crop LN-STAD (4 steps) on, no zoom, overlap 0.5.
- Weights: every point of the simplex with step 0.1 over the 5 models (1,001 combinations).
- Criterion: ROC-AUC `band_max` (offsets -4..+4, the PR #2877 metric) on SELECTION only. Ties: fewer models.
- Also reported, without selection: each single model, equal-weight mean of 5, and the two ensembles already in the README
  (`All-Star 3`, `9.6 um Specialist`).

## Metrics
ROC-AUC and PR-AUC for `band_max`, `mean3`, `at_point`; macro over segments. 95% CI and paired differences by
cluster bootstrap (clusters = 52x52 mesh nodes, about 2.5 mm; 2,000 resamples). Results are reported whatever they are.

## Addendum 1 (2026-12-27, before any TEST-A or TEST-C score was seen)
- TEST-C on all 159 eligible letters needs ~9 GPU hours. Use 40 letters drawn at random with
  `np.random.default_rng(0).choice(ids, 40, replace=False)` on the sorted eligible box ids; nodes thinned 1 of 4.
- Clusters for TEST-C are the letters. Its labels are 2.4 um model predictions thresholded inside boxes picked by a human:
  weaker evidence than TEST-A.
