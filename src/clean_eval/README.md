# Clean evaluation scripts

These scripts produce `benchmarks/clean_eval_v1.json`. The rules are in [`benchmarks/clean_eval_v1_protocol.md`](../../benchmarks/clean_eval_v1_protocol.md).

Data is read from the folder in `RECTOKNIFE_WORK` (default `~/vesuvius-work`), with this package inside it as `submission_package/`. First run `src/prepare_pr2877_pherc0841.py` and `src/eval_pr2877_and_postproc.py`, which download the `PR #2877` data and write the predictions on its tiles.

| Step | Script | What it does |
|---|---|---|
| 1 | `ce_points.py` | Takes the official label points outside the `PR #2877` tiles |
| 2 | `ce_infer.py` | Runs one checkpoint around the points, streaming the CT (GPU, once per checkpoint) |
| 3 | `clean_eval.py` | Chooses the weights on `w00`, scores `s2` and `s3`, computes confidence intervals |
| 4 | `ce_context.py`, `posthoc_context.py` | Read other published predictions at the same points |
| 5 | `ce_letters.py`, `ce_letters_sel.py`, `clean_letters.py` | Second check on 40 random letters (needs `GreenTomato5/herculaneum-strips`, MIT) |

Steps 4 and 5 add their results to the JSON written by step 3. Step 3 takes a few seconds on CPU.
