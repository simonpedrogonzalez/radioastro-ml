# Rerun the feature-selection tables in the environment of the final evaluation

Requested 2026-12-28. Goal: every validation number in the paper comes from one environment and one configuration, the one of `ml/runs/paper-final-v220-templatefolds` (the run the paper now uses, [USER] 2026-12-28).

## Why

The paper now mixes two sets of validation fits of the same model:
- `tab:families` (Section 3.2) and Section 4 come from `paper-final-v220-templatefolds`. There the selected set (PICK4, 99 inputs, MLP stack `xgb_mlp`) has validation $e_C$ RMSE **0.1014** (seeds 0.1079, 0.1065, 0.0899, epochs 20, 15, 14).
- `tab:sets` (Section 3.3), `tab:other` and the checks of Appendix D come from the selection runs (`ml/runs/feature-selection-v220-reduced/optuna/confirm`, fitted 2026-12-07, and the follow-ups built on them). There the same set has **0.1042** (seeds 0.1120, 0.1063, 0.0942, epochs 20, 15, 19).

The difference is **not** in the data or the training samples. `paper-final-v220-templatefolds/validation/reconciliation.json` shows, for `v1_confirm`, `column_optuna` and `column_optuna_pick4`: the same input matrix (`7e3fa699…`), the same row ids (`eb99dc4d…`), the same XGBoost settings, and the same template-grouped folds. `column_optuna` and `column_optuna_pick4` even have the same fit key (`d86c62fc…`), yet the first reproduces 0.1042 (max prediction difference 0) and the second gives 0.1014 (max prediction difference 2.9, seed 47 stops at epoch 14 instead of 19). `docs/pick4_rms_experiment.md`'s report adds that the expert stage is identical bit for bit, so the difference is in the second-stage MLP fit, and it calls it an environment change. That cause is not shown yet.

So the same configuration gives different results at different times. Before the paper can compare sets, all of them must be fitted the same way.

## Step 1. Find the cause and make the fit reproducible

- Find what changed between the 2026-12-07 fits and today's: package versions (torch, numpy, xgboost, scikit-learn), CPU or GPU for the MLP, thread counts, torch deterministic settings, the batch shuffle and initialization seeding, float precision, and any code change in `ml/multitask.py`, `ml/paper_final/` or `ml/feature_selection_common.py` since then (`git log`). Report what differs and which change explains it, if you can show it (e.g. by refitting PICK4 with the old setting).
- Make the second-stage fit deterministic in the current environment: fitting the same key twice must give identical predictions (max difference 0). Check it on PICK4, seeds 45 to 47.
- From now on, record the environment with every fit (git commit, package versions, device, thread count) in the fit metadata and in `spec.json`, so a difference like this is visible at once.
- Do not change the model, the features, the data, the splits, the seeds or the grid.

If the deterministic setup changes PICK4 away from 0.1014, stop and tell me before Step 2, since the paper's Section 4 numbers come from the 0.1014 fit.

## Step 2. Rerun the selection tables in that configuration

Reference configuration: the `validate` stage of `ml/runs/paper-final-v220-templatefolds` (MLP stack `xgb_mlp`, train 154 templates to validation 33 templates, seeds 45, 46, 47, every metric per seed then averaged, template-grouped expert folds, the same scores and the same paired source bootstrap as the selection reports). Each set keeps its own XGBoost settings chosen by the selection protocol, as in the confirm runs.

Gate: PICK4 must reproduce `paper-final-v220-templatefolds/validation` exactly ($e_C$ RMSE 0.1014, epochs 20, 15, 14, max prediction difference 0 against its saved validation predictions). If not, stop and report.

Sets to refit (names as in `optuna/confirm` and `optuna-v2/confirm`), and where they appear in the paper:

| Paper table or text | Paper label | Set |
|---|---|---|
| `tab:sets` | Base | B (all22), 22 |
| `tab:sets` | All candidates | FULL, 188 |
| `tab:sets` | Selected set | PICK4, 99 (reuse the gated fit) |
| `tab:other` | Base + radial (A, P) | AP, 58 |
| `tab:other` | Base + amplitude + radial (A) + Fourier (C0, R0) | S, 79 |
| `tab:other` | Base + amplitude + radial (A) + Fourier (Cpeak, Cpatch, Rscore, H) | INC, 87 |
| `tab:other` | Base + radial (A, P) + amplitude + Fourier (Cpeak, Cpatch, Rscore, H) | AP+E0+F, 97 |
| `tab:other` | Grouped search, lowest $J$ trial | PICK2, 90 |
| `tab:other` | Grouped search, lowest $e_C$ trial | PICK1, 99 |
| `tab:other` | Grouped search, balanced trial | PICK3, 100 |
| `tab:other` | Grouped search, other front trials | PICK5, 102 and PICK6, 88 |
| `tab:other` | Column search within the selected set | the best set of `column-optuna-pick4-v220`, 58 |
| Appendix D text | second grouped search (radial model block forced) | `optuna-v2` PICK1, 141 |

And the numbers of the Appendix D checks, with the same contrasts as before:
- the stricter $J$ rule: the paired $J$ interval of PICK4 against B (now "up to 9.8% worsening");
- removing the six residual amplitude shares (Ramp) from PICK4: $\overline{F}_1$ and the RMSE of the cases with $e_C<0.1$ (now 0.0403 to 0.0506);
- the Fourier families with and without the residual even and odd strengths (now "+2.2% $\overline{F}_1$");
- ordinary RMS instead of the MAD on B (now 0.2006 to 0.1963, $J$ 1.192 to 1.130) and on PICK4 (`ml/runs/pick4-rms-v220`, now 0.1042 to 0.1141, $J$ 0.936 to 1.028), each against a reference fitted in the same run;
- removing the four dirty-image targets when training on FULL (`docs/full_dirty_target_ablation.md`, now $J$ +5.45%, 95% interval 0.87% to 11.79%).

Not needed: the Optuna searches themselves (keep their chosen sets), the feature extraction, and `tab:families-ablation`, which is on the original split (100 training and 21 validation templates) by design. If it is cheap, refit that table in the same environment too and list it separately.

## Output

- New folder `ml/runs/feature-selection-v220-rerun-<date>/` with the fits, scores (`feature_selection_common.Scores`, with seed ranges), the paired intervals and `report.html`. Read-only on the old runs.
- One table per paper table (`tab:sets`, `tab:other`, Appendix D checks) in the paper's columns: inputs, $J$, $e_C$ RMSE, $e_D$ RMSE, mean per-type macro F1, any-error macro F1.
- A comparison of old against new for every number above.
- One sentence: does the ranking of the sets or any guard decision change? If PICK4 is no longer the best set on validation $e_C$ RMSE, or a guard decision flips, tell me before anything else.

## Done when

- Step 1 explains the 0.1042 against 0.1014 difference (or says clearly what was ruled out), and a repeated fit is identical.
- The gate passed, all sets above are refitted, and the report has the tables and the old-against-new comparison.
