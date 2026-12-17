# PICK4 with ordinary RMS instead of the scaled MAD

Requested 2026-12-17. Question: does PICK4 get better if its noise scale is the ordinary RMS $\sqrt{\operatorname{mean}(x^2)}$ instead of the robust scaled MAD $1.4826\operatorname{median}\lvert x-\operatorname{median}x\rvert$?

Background: the Week 14 follow-up (`ml/week14_followups.py rms`, report `ml/runs/week14-followups-v220/report.html`, vault note Week 15 "Regular RMS vs Robust RMS") swapped the 13 scaled-MAD columns of the old 22 features (set B) for ordinary-RMS twins. Validation $e_C$ RMSE went from 0.2006 to 0.1963 and $J$ from 1.192 to 1.130, mean F1 unchanged. It was never tested on PICK4 (`docs/paper_final_evaluation.md`: a PICK4 claim needs exactly this contrast). Run this before `docs/paper_final_template_folds.md`, because the result decides which features the final rerun uses.

## Columns to swap

8 of the 99 PICK4 columns depend on the scaled MAD. Swap each for its twin from `scripts/features/extract_old22_rms.py` (`RMS_OF`), same images, pixels and formulas, only the scale changed:

| PICK4 column (scaled MAD) | twin (ordinary RMS) |
|---|---|
| `metrics.dynamic_range_scaled_mad` | `metrics.dynamic_range_rms` |
| `log1p_even_energy_over_mad2` | `log1p_even_energy_over_rms2` |
| `log1p_odd_energy_over_mad2` | `log1p_odd_energy_over_rms2` |
| `sigma_sNA_units` (scale / $\sigma_{\rm NA}$) | its RMS twin |
| `dirty.dynamic_range_scaled_mad` | RMS twin |
| `dirty.peak_over_scaled_mad` | RMS twin |
| `dirty.p99_5_over_scaled_mad` | RMS twin |
| `dirty.log1p_odd_energy_over_mad2` | RMS twin |

Take the exact twin names from `RMS_OF`. Check that no other PICK4 column uses the MAD (the strength, radial and Fourier blocks should not) and list the check in the report. The other 91 columns stay identical.

## Tables

- The Week 14 RMS tables must cover every part of v220 (v2, ext62, small28) for train and validation. Check which exist under `runs/week14-followups-v220/tables/`. Extract the missing ones with `scripts/features/extract_old22_rms.py` (one call per part and split). Its gate recomputes the scaled-MAD columns from the same images and must reproduce the stored ones (rtol $10^{-5}$).
- Do not touch the test tables. Validation only.

## Protocol

Identical to the selection runs and the Week 14 comparison:
- `ml.feature_catalogue` builders and the PICK4 definition recovered as in `ml.paper_final` (`pick4.json`), with only the 8 columns replaced (a new definition with a variant tag and the RMS table hash, so it never reuses the MAD fit).
- MLP stack (`xgb_mlp`), seeds 45, 46, 47, every metric per seed then averaged, template-grouped expert folds (`--grouping source`, as decided in `docs/paper_final_template_folds.md`).
- Reference: the saved PICK4 confirmation fit (`ml/runs/feature-selection-v220-reduced/optuna/confirm/configs/PICK4`, validation $e_C$ RMSE 0.1042), adopted read-only after the usual key check. Do not refit it.
- Scores (`feature_selection_common.Scores`): $e_C$ RMSE, $J$, $e_D$ RMSE, mean per-type macro F1, any-error macro F1, each with the seed range, and the paired difference PICK4-RMS minus PICK4 for $e_C$ RMSE and $J$ with the 1000-resample paired source-bootstrap interval.
- Decision with the existing guard (`fft_ablation_report.recommend`, 1% margin), as for every feature change in the selection.

Optional, cheap and useful: also run the single swaps of the residual group (the 4 residual columns) and of the dirty group (the 4 dirty columns), to see where any gain comes from.

## Output

- New folder `ml/runs/pick4-rms-v220/` with the fits, `rms.json`-style scores and `report.html`.
- A table: PICK4 (scaled MAD), PICK4 (RMS), and the optional group swaps, with the columns above.
- The Spearman correlation between each MAD column and its RMS twin on train and validation (as in Week 14).
- One sentence: does the RMS version pass the guard, and by how much does it change $e_C$ RMSE and $J$ compared with the seed range?

## What follows

- If RMS passes the guard: tell me before anything else. The final rerun (`docs/paper_final_template_folds.md`) would then use PICK4-RMS (its gate value becomes this run's validation result), the RMS twins must also be extracted for the test split and the self-calibrated cases, and Sections 4.1 and 4.6 of the paper change.
- If it does not pass: nothing changes. The paper keeps the scaled MAD, and Section 4.1 can say the RMS gain on the 22 features did not carry over to PICK4.
