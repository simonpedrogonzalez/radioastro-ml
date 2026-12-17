# Paper final evaluation with template-grouped folds

Requested 2026-12-17. Decision [USER]: the out-of-fold expert folds are always grouped by template (source ID), as in the feature-selection runs. Twins of the same field may fall in different folds. Make this the only setup used for the paper.

Run `docs/pick4_rms_experiment.md` first. If it adopts the RMS version of PICK4, this rerun uses that feature set and the gate value below changes to its validation result.

## Why

`ml.paper_final` reports the MLP stack with PICK4 at validation $e_C$ RMSE 0.1129 (`ml/runs/paper-final-v220/validation/table2.csv`), while the feature-selection confirmation of the same set reports 0.1042 (`reconciliation.json`, run `v1_confirm`). Both use the same validation matrix (`7e3fa699…`), the same `ml/multitask.py` (`afe8a4fd…`), the same 99 features and seeds 45 to 47. The one recorded difference is the fold grouping: `ml.paper_final` grouped the 6 repeated training fields (12 templates, all in train, `dataset/groups.json`) into one group each, the selection runs grouped by template. The epochs differ accordingly (20, 16, 14 against 20, 15, 19).

## Code change

- `ml.paper_final` already has `--grouping source` (`load_groups` in `ml/paper_final/__main__.py`), which gives every row its own source as fold group and reproduces the historical folds (docstring of `ml.paper_final.model.stage`). Make `source` the default, so `validate`, `fit` (development folds of `fit_final`) and the folds frozen in `spec.json` all use template grouping without a flag. Keep the field grouping only as an explicit, non-default option.
- `spec.json` and the fit keys (`groups_hash`) already record the grouping, so fits with different grouping are never reused for each other. Check this.
- Keep the identity audit (`scripts/paper_final_identity.py`, `dataset` stage, `groups.json`) and its report section. It still checks that no field is shared across train, validation and test (currently 0 links), and the report should still list the 6 repeated training fields.
- The source bootstrap intervals are unaffected (validation and test have no repeated fields). Do not change their seed or grouping.
- Do not change features, data, splits, seeds, the grid or the model code.

## What to rerun

In a new output folder, `ml/runs/paper-final-v220-templatefolds` (keep `ml/runs/paper-final-v220` untouched). Reuse the existing `dataset/` outputs (copy or point to them, they do not depend on the folds).

| Stage | Why | Paper items that change |
|---|---|---|
| `validate` | the stacks' training folds change | Table 1 (model families), Appendix C numbers on the 99 features (MLP stack vs MLP difference and interval, tree-model range), `spec.json` |
| `fit` | the final model is refit on train + validation with the new development folds | the bundle used by test and self-calibration |
| `test` | new bundle | Section 5: test table, figures of predicted against true $e_C$ and precision-recall, all test numbers in the text, abstract (test $e_C$ RMSE 0.0856 and interval, constant 0.3622, recalls 0.68, 0.75, 0.996), conclusions |
| `pipeline` | new bundle predicts the self-calibrated cases | Section 6: after-self-calibration table and figure, RMSE before and after (0.086 to 0.171 in the abstract). The measured change of $e_C$ (0.023) does not depend on the model and must stay the same, use it as a check |
| `report` | | `report.html` |

Gate after `validate`, before `fit`: the MLP stack must reproduce the selection run exactly, $e_C$ RMSE 0.1042 (per seed 0.1120, 0.1063, 0.0942), epochs 20, 15, 19, and its validation predictions must match the saved `v1_confirm` predictions (max difference about 0). If not, stop and report what still differs.

Not affected, do not rerun: the dataset and identity audit, the feature extraction, the feature selection and Section 4 tables (already template-grouped), the Section 1 and 2 paper figures (`docs/paper_figures_sections_1_2.md`), and the parametrization and negative-damage runs.

Dependent spec: `docs/image_model_comparison_v220.md` compares the image models with the saved `xgb_mlp` validation predictions and copies Table 2. It must use the new run's predictions and table (`ml/runs/paper-final-v220-templatefolds/validation/`). If it already ran against the old run, recompute only its paired differences and copied rows, not the image-model fits.

## Output

- The usual `paper_final` outputs in the new folder.
- A comparison table, old run against new run, for every number the paper quotes: Table 1 (all families and columns $J$, $e_C$ RMSE, $e_D$ RMSE, mean per-type macro F1, any-error macro F1), the test table, the self-calibration results, and the abstract numbers listed above.

## Done when

- The gate passed, all stages finished, and the comparison table is in the report.
