# Does training on dirty-image targets help FULL?

Compare two versions of `xgb_mlp` on v220. Both start from the same 188 FULL input columns, including measured dirty-image features. The experiment changes which targets the model learns. Evaluate both versions on the seven targets they share.

| Version | Outputs learned at every stage | Training loss |
|---|---|---|
| Current FULL | Seven shared outputs plus total dirty-image error (`eD`) and dirty-image change from amplitude, phase and noise (`p_amp`, `p_phase`, `p_noise`) | Current 11-output J |
| FULL with seven outputs | Total CLEAN-model error (`eC`), signed CLEAN damage from each of the three corruption types, and presence of each type | Seven-output J |

Seven-output J is the sum of the existing scaled eC squared error, scaled damage squared error and presence cross-entropy. Keep their current weights, training-set scales and handling of missing damage labels. The two dirty-image loss terms appear only in the 11-output fit. [Loss definition](../ml/multitask.py)

## Run

1. Build FULL from the [reduced feature config](../config/feature_selection_reduced.json). Use `runs/dataset-v2-220-train/manifest.json` for training (13,090 rows) and `runs/dataset-v2-220-val/manifest.json` for evaluation (2,805 rows, 33 sources). Use seeds 45–47 and the same source folds and tuning protocol for both fits.
2. Reuse the saved 11-output FULL confirmation fit if its input matrix, data, fitting code and seeds match. Otherwise refit it. Give the seven-output fit its own directory and record its output names and `with_dirty=False`.
3. For the seven-output fit, select this target set **before fitting either XGBoost expert**. Use it for tuning, every out-of-fold fit, the final experts, MLP training and early stopping. Verify that the two experts each return seven predictions, the MLP receives 188 + 14 inputs, and its saved predictions have seven columns. The current feature loader and fit metadata default to dirty targets. [Feature loader](../ml/feature_catalogue.py) · [Fitting pipeline](../ml/image_feature_experiment.py)

## Validation report

Write `ml/runs/full-dirty-target-ablation-v220/report.html` with one comparison table. Align predictions by validation row and seed. **Use seven-output J as the primary metric for both models.** For current FULL, recompute it from the first seven raw predictions and first four training scales. This puts both scores on the same scale.

Also report eC RMSE (overall, true eC < 0.1 and true eC > 1), signed-damage RMSE for amplitude, phase and noise, and presence macro F1 for each type, their mean and any corruption. Use the existing damage weights and 0.5 presence threshold. Use a scorer that reads only the seven shared outputs for both models. The existing feature-selection scorer also indexes the four dirty outputs. [Scoring code](../ml/feature_selection_common.py)

Show each model’s score and the relative change from removing the dirty targets, with positive meaning better. Compute each score per seed, then average. For uncertainty, resample the 33 validation sources with replacement 10,000 times, keeping each source’s cases together and using identical draws for both models and all seeds. Use a paired 95% interval for the primary metric and Bonferroni-adjusted intervals across the secondary rows for joint 95% coverage.

Lead with whether seven-output J improved, worsened or showed no clear difference. Name any secondary metric whose adjusted interval excludes zero. Show the existing 1% practical margin separately so the reader can judge the size of each change.

## Implementation

[`ml/full_dirty_target_ablation.py`](../ml/full_dirty_target_ablation.py), tests in `tests/test_full_dirty_target_ablation.py`. Run on CHPC with `bin/submit ml-cpu python -m ml.full_dirty_target_ablation --jobs 8`; `--report-only` rebuilds the report from the saved fits.

- Current FULL (`fits/configs/FULL11`) is linked read-only to an existing complete fit whose key matches (FULL definition, data/table/fitting-code provenance, seeds 45–47, input-matrix hash). It looks first in the feature-selection confirmation, then in the column-Optuna and global-FFT runs. A match is linked only if it is marked complete and every seed's `results.json` and predictions are on disk; an incomplete match is skipped (and an existing link that has lost files is dropped), and if none is complete FULL11 is refitted with the unchanged `image_feature_experiment.fit_set`. `multitask.py` and `fit_set` are not edited, because their source is part of every fit key.
- The seven-output fit (`fits/configs/FULL7`) uses the same `multitask` calls with `with_dirty=False` set on the FULL matrices before the XGBoost grid search. Its key also records the output names, so it can never be reused as an 11-output fit. The script checks for 4 scales, 7 predictions per expert, 188 + 14 MLP inputs and 7 saved columns, and records `with_dirty=False` and the output names in each `results.json`.
- The script stops if the data are not 13,090 / 2,805 rows, 33 sources and 188 inputs.
- Every seed of both fits is validated before scoring: `xgb_mlp`, its own seed, `with_dirty`, scale length (4 or 8), saved output names where recorded, and prediction width (7 or 11). FULL7 also needs exactly 14 expert columns and 188 + 14 MLP inputs in every seed. Its saved 11-output J is recomputed as an integrity check, so editing a FULL11 dirty prediction blocks the report even though no compared score uses it.
- `summary.json` keeps per-seed scores under `seeds` and the seed list under `seed_ids`. The tests run both commands (fit, then `--report-only`) through `main()`.

## Suggested CHPC sequence

Run from the repository root on CHPC after `git pull`.

1. **Test:** `bin/run ml python -m unittest tests.test_full_dirty_target_ablation`. This takes seconds, uses synthetic data and runs both commands through `main()`.
2. **See whether FULL11 will be reused, without fitting:**
   ```bash
   bin/run ml python -m ml.full_dirty_target_ablation --report-only
   ```
   - It first checks the data (13,090 / 2,805 rows, 33 sources, 188 inputs).
   - If a saved FULL11 matches, it prints `FULL11: reusing <path>` and links it, then stops with "FULL7 is not fitted". This stop is expected; the link is kept for the real run.
   - `FULL11: skipping incomplete match` means a matching saved fit has lost seed files.
   - If it stops with "FULL11 is not fitted", the job below fits both models, which takes about twice as long.
3. **Fit and report:**
   ```bash
   bin/submit ml-cpu python -m ml.full_dirty_target_ablation --jobs 8
   ```
   - `--jobs` should match the `ML_CPU_CPUS` in `config/chpc.env` (8 by default).
   - Memory is not a concern: the 10,000 source-bootstrap draws peaked at about 0.45 GB, against the 64 GB default.
   - Follow progress in `slurm/logs/radioastro-ml-cpu-<jobid>.out`: one `selected` line per XGBoost expert, then one line per seed with its seven-output J.
   - If the job is killed, resubmit the same command. A complete FULL7 is reused, and an incomplete one is refitted from the start (its `config.json` still says `complete: false`).
4. **Rebuild the report only** (for example after a reporting fix), with no fitting:
   ```bash
   bin/run ml python -m ml.full_dirty_target_ablation --report-only
   ```
   - If it stops with "not the 7-output fit" or "Fit checks failed", a saved fit does not match its model. Do not edit that fit; use a fresh `--output`.
   - "do not reproduce the saved J" means a saved prediction file was changed after fitting.
5. **Sync:** `bin/sync-reports ml/runs/full-dirty-target-ablation-v220`. Open `report.html` from the synced mirror, `reports/ml-runs/full-dirty-target-ablation-v220/`.
