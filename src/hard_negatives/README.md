# Hard-negative fine-tune (`v4` to `v4.1`)

These scripts produced `checkpoints/rectoknife_v4.1_dino9um_160_26sc_ema.pt` and `benchmarks/v5_a3_hardneg.json`. The rules are in [`benchmarks/v5_a3_hardneg_protocol.md`](../../benchmarks/v5_a3_hardneg_protocol.md).

Data is read from the folder in `RECTOKNIFE_WORK` (default `~/vesuvius-work`), with this package inside it as `submission_package/` and the training blocks of `manifests/training_manifest_26scrolls.jsonl` in `data/blocks_train_25scrolls/` (the folder name is historical: it holds 26 scrolls).

| Step | Script | What it does |
|---|---|---|
| 1 | `mine_hardneg.py` | Finds blank recto voxels where the `v4` checkpoint predicts ink, on the training blocks (13 min) |
| 2 | `train_v41_hardneg.py` | Fine-tunes for 400 steps; `--control` turns the hard negatives off (28 min) |
| 3 | `../clean_eval/ce_infer.py` | Predicts at the label points |
| 4 | `select_and_score.py` | Chooses step 200 or 400 on `w00`, then scores the clean test |
| 5 | `final_comparison.py` | Compares both seeds, the controls and the 40 letters |

Times are for one RTX 5070 Ti.
