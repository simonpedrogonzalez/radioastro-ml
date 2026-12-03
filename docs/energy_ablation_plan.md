# Energy features: a small ablation plan

Status: plan 2026-12-02; implemented 2026-12-02 (§6), locally smoke-tested only. No production extraction or training has been run.

**Decision:** which energy measurements are useful, whether their representation can improve, and whether any improvement survives alongside radial and FFT features. Keep separate winners for **eC RMSE** and **global loss J**.

## 1. Fixed setup

- Fit on `runs/dataset-v2-matched-train`; evaluate, early-stop and select on `runs/dataset-v2-matched-val`. Test remains untouched.
- Keep `all22 + xgb_mlp`, all 11 outputs (`with_dirty=True`), seeds **42, 43, 44**, tuning budget, source-group OOF experts, target scales and loss weights unchanged. Fit preprocessing on training rows only.
- Reuse the training, metrics and source-bootstrap code of the [FFT](fft_ablation_plan.md) and [radii](radii_ablation_plan.md) campaigns. Run a **separate energy campaign**, with its own tables, registry, predictions and report.
- Freeze recipes before inspecting their validation scores. These experiments select on validation; their intervals are exploratory, not independent test evidence.

The existing [energy block](../scripts/features/energy.py), called **E0**, has 16 columns: `log10(s)`; five statistics each for C/s and R/s (RMS, mean absolute value, positive/negative mean-square energy, maximum absolute value); and five raw-model flux sums divided by s. Here C is the beam-convolved CLEAN model, R is the residual, and `s=max(max_Omega |restored image|, nominal RMS)`.

Keep the same pixels and masks. `RMS² = pos_ms + neg_ms`; the original 22 also contain the unnormalized model fluxes. Removing an energy column does **not** remove related information already present in all22.

## 2. Individual tests

Every row starts with the original 22. Each edit below changes **E0 alone**, not another edited version. Keep `log10(s)` in every energy variant.

| ID | Added features / change | Compare with | Question |
|---|---|---|---|
| B | None | — | Original 22 baseline. |
| G | Only `log10(s)` | B | Does the intensity scale alone help? |
| E0 | Current 16 energy columns | B, G | Reference energy benefit. |
| E-noC | E0 without its five C statistics | E0 | Do C statistics add value beyond the other inputs? |
| E-noR | E0 without its five R statistics | E0 | Do R statistics add value? |
| E-noM | E0 without its five normalized model-flux sums | E0 | Does the extra flux normalization help? |
| E-min | Only `log10(s)`, C RMS and R RMS | E0, G | Are two amplitude measurements sufficient? |
| E-noise | Replace only the five R/s statistics by statistics of R/nominal_RMS | E0 | Is the peak-dependent denominator obscuring residual amplitude? |
| E-asinh | Compress the 15 non-log energy values with `asinh(x/a)` | E0 | Is the dynamic range harder to learn than necessary? |
| E-tail | E0 + residual top-1%-pixel energy fraction and its availability flag | E0 | Does energy concentration add beyond amplitude and peaks? |
| E-mean | E0 + signed `mean(R/s)` | E0 | Does a positive pedestal or negative bowl add information? |

**Definitions that must stay exact:**

- **E-noise:** use the known nominal RMS already available to the original pipeline, never injected corruption strength, truth or a clean counterpart. Convert cached R statistics by `s/nominal_RMS` for RMS/mean-absolute/max, and its square for positive/negative mean squares. Keep C and model-flux columns unchanged. Require a finite positive nominal RMS; report invalid inputs rather than inventing a denominator.
- **E-asinh:** per affected column, `a=median(abs(x))` over finite fitting rows; use `a=1` if that median is zero or unavailable. Preserve signs and zeros; keep `log10(s)` unchanged. Refit these scales inside each expert OOF fold, then use full-training scales for final experts and the MLP's direct feature inputs. Save the scales. This is a representation change, not additional physical information.
- **E-tail:** among the N valid residual pixels, take exactly `k=max(1,ceil(0.01*N))` largest absolute values. Feature = their squared-energy sum / the whole field's squared-energy sum. Before squaring, divide all values by the same maximum absolute value to avoid underflow/overflow. All-zero residual: missing fraction, flag 0; otherwise flag 1. It is a bounded concentration statistic, not a significance estimate. Keep residual amplitude inputs; use one fixed 1% cutoff, with no percentile sweep.
- **E-mean:** the signed mean over the same valid pixels, divided by the original s. Do not subtract it from the images used by any other feature.

The existing tables supply E0, removals, the minimal recipe and the normalization conversion. Read archived images only for the two new residual summaries, in one pass. No CASA imaging or FFT recomputation is needed.

## 3. Combine, then confirm in the full model

**One combination:** select the lowest-eC edit, then the lowest-J remaining compatible edit; break ties by fewer actual inputs, then ID. Inconclusive confidence intervals do not exclude numerical winners. If no edit improves either mean score over E0, use the predeclared pair **E-noise + E-tail** instead. Fit their combination once and compare it with E0 and both single edits. “Best combination” means best within this small tested pool.

Compose edits explicitly: remove columns first, change retained R normalization next, compress retained original energy columns next, then append tail/mean columns with their fixed definitions. E-min conflicts with the three removal edits; E-noR conflicts with E-noise and E-tail (the latter retains R amplitude alongside concentration). Other disjoint removals are compatible. Skip combinations containing a no-op or identical final recipe; do not silently restore removed columns or change the base 22. Record exclusions in the report.

**Full-model confirmation:** freeze `K = AP + F`, where AP is the existing all22 + log10(s) + C/R radial + PSF radial recipe, and F is exactly `Cpeak + Cpatch + Rscore+H` from `config/radial_fourier_ablations.json:fft_incumbent`. This makes `K + E0` the existing **AP + E + F** recipe. Freeze the resolved column list; do not reselect FFT or radial features in this campaign.

Fit K, K + E0, and K plus each distinct lowest-eC / lowest-J energy finalist from the individual and combination results (**at most two finalists**). Keep all non-energy inputs fixed and deduplicate the shared log10(s). B/G finalists map to the no-extra-energy K reference. Compare each finalist with K + E0 and K; standalone gains alone are insufficient to recommend it for the full model.

**Budget:** 11 individual configurations + at most 1 combination + at most 4 full-model configurations = **16 configurations / 48 MLP seed fits**, plus the usual shared XGB tuning and OOF work. Reuse only verified identical completed fits; never infer paired improvements from different reports' rounded scores.

## 4. A separate report, in the same style

Output: **`ml/runs/energy-ablations-v1/report.html`**, with CSV/JSON results and figures. Reuse the existing report components; do not append this experiment to the FFT or polar report.

- **Answer first:** numerical eC winner, numerical J winner, and whether evidence supports replacing E0 in the full model. Explicitly say “keep E0” or “inconclusive” when appropriate.
- **Plain-language comparison table:** the question, candidate, matched reference, eC/J percentage changes and paired 95% intervals, and the practical decision. Clearly distinguish removing information, changing representation and adding a new statistic.
- **Separate individual, combination and full-model leaderboards:** actual input count, eC RMSE and J first, mean per-seed scores and seed range, ranks and percentage improvement against the appropriate reference. Include B-relative improvement where applicable. Lower is better; use one declared sign convention throughout.
- **Simple figures:** paired eC/J improvement plots with zero lines; a small eC-versus-J scatter; and one training control/amplitude-corrupted pair showing C/R, the peak versus nominal-noise scales, selected top-1% residual pixels, and the signed residual mean. Include raw-versus-asinh feature distributions. Label illustrations separately from validation evidence.
- **All targets for every configuration:** eC and eD RMSE/MAE/R²; damage `d_amp/d_phase/d_noise` and dirty `p_amp/p_phase/p_noise` metrics overall/active/absent; presence BCE/AUROC/AP/Brier/precision/recall/F1; J and its five component losses. Reuse the existing definitions, including masks/weights. J is an aggregate loss, not a predicted target.
- Use the same **1,000 paired source-bootstrap resamples** for eC, J and eC<0.1 / eC>1 slices. Distinguish numerical rank from the existing 1% joint improvement/non-inferiority guard. Show slice regressions and finalist ranking after omitting each validation source, without retraining. Include E0/K+E0 and the appropriate simpler references in the recommendation guard.

## 5. Implementation and checks

- Add a small `config/energy_ablations.json`, `ml/energy_ablation.py` and `ml/energy_ablation_report.py`. Reuse `image_feature_experiment.fit_set`, the ablation Runner and `fft_ablation_report` metrics/plots. Use a small fit wrapper for fold-local asinh preprocessing; preserve expert predictions in target coordinates and the MLP's single full-training feature representation.
- Put new extraction code in a separate energy-variant module/entry point, with tables under `runs/energy-ablations-v1/`. Preserve the legacy extractor and existing table hashes. Join by case/row IDs; record input, recipe, code and preprocessing provenance for safe resume. Deduplication must include the fitted-transform recipe/code: identical raw matrices do not make E0 and E-asinh equivalent fits. Treat the NPZ metadata as authoritative and check matching sidecars.
- Essential checks: E0 and K+E0 equality with the existing recipes; correct first-/second-moment rescaling; signed/zero asinh and fold isolation; uniform, concentrated and all-zero residual tail fixtures; zero-mean and offset residuals; correct column removal/composition; cached-fit invalidation; and a separate report smoke test with missing optional diagnostics. Do not add a large testing or optimization framework.
- Implement and validate locally first; keep extraction/training commands and the resolved recipe list in the new plan/report. Full production performance requires the train/validation run above; local smoke checks establish execution only.

## 6. Implementation (2026-12-02)

| File | Role |
|---|---|
| `scripts/features/energy_variants.py`, `scripts/features/extract_energy_variants.py` (new) | Separate table under `runs/energy-ablations-v1/`. One pass over each case's residual and restored images (no CASA, no FFT, no convolution). Columns: nominal RMS, log10(s), `R.tail1_frac` + `tail1_ok`, signed `R.mean_over_s`, and check columns (R/nominal-RMS statistics computed directly from the pixels). `--preview` draws the training control/amplitude-corrupted figure. |
| `ml/energy_asinh.py` (new) | Fit wrapper for E-asinh, the same pattern as `ml/profile_pca.py`. `multitask.expert_stage` is swapped for a fold-local version while `image_feature_experiment.fit_set` runs. Scales are saved to `asinh.json`. |
| `ml/energy_ablation.py`, `ml/energy_ablation_report.py`, `config/energy_ablations.json` (new) | Recipes, Builder, the three stages, and the separate report. |
| `ml/radial_ablation.py` | `Builder.energy()` is now an overridable method; it returns the same legacy block as before. |
| `ml/fft_ablation.py` | The Runner dispatches `asinh_columns` matrices to `energy_asinh.fit_set`, and `matrix_hash` includes the asinh columns. Hashes of existing configurations are unchanged. |

Decisions:
- **Recipe composition.** A recipe is `{drop ⊆ {C, R, M}, min, r_norm ∈ {s, noise}, asinh, tail, mean}`, defaulting to E0.
  - Edits are applied in the plan's order: remove columns, change the retained R normalization, mark retained original columns for asinh, then append tail/mean.
  - G is `drop = {C, R, M}`, so log10(s) only. B has no energy recipe.
  - Conflicts come from the config. Removals are a union; any other setting may be set by only one edit.
- **E-noise.** R columns are renamed `energy.R_nrms.*`, with values converted from the cached E0 R/s statistics.
  - When the Builder starts, it checks every row of both splits against the directly extracted statistics, with a relative tolerance of 1e-9. It also checks that log10(s) equals E0's.
  - A missing or non-positive nominal RMS gives missing values, and the report counts them.
- **E-asinh.** The full-train scales drive the grid search, the validation experts and the MLP inputs. Each OOF fold refits its scales on that fold's training rows.
  - Identical raw matrices are never aliased: the matrix hash includes the asinh columns, and the definition includes the code hash of `energy_asinh`.
  - Definitions using the variant table also carry its code hash.
- **Combination.**
  - Edits that conflict with the first choice and are ranked ahead of the chosen second edit are recorded as excluded.
  - The combination is skipped and recorded when there is no compatible second edit, or when the composed recipe is identical to one of the singles.
- **Full model.** K = `radii_ablations.json:AP` + `fa.union(fft_incumbent.blocks)` = Cpeak + Cpatch + Rscore+H.
  - Finalists are the lowest eC and the lowest J over individual + combination. B and G map to K; E0 maps to K + E0.
  - Each run checks two equalities bit for bit: E0 against the legacy block, and K + E0 against `ra.Builder` AP + E + F.
  - log10(s) is shared once by the Builder's identical-name merge.
- **Report.** The full-model verdict is "replace E0 by X" only when K + X gets "Yes" against K + E0. It is "keep E0" when every finalist is worse or no different, and "inconclusive" otherwise.
  - The guard (`fft_ablation_report.recommend`) runs twice: on individual + combination with references B, G and incumbent E0, and on the full model with reference K and incumbent K + E0.

Checks (`tests/test_energy_ablation.py`, 16 tests):
- first-/second-moment rescaling and the refused invalid denominator;
- tail fixtures: uniform (k/N), ceil rounding, concentrated (1), all-zero (missing, flag 0), and underflow;
- zero-mean and offset residual means, and s;
- asinh: signs, zeros, missing values, median scale, the a = 1 fallback, fold scales from fold-training rows only, and the no-column path equal to `expert_stage`;
- the E0 legacy equality, every individual recipe, composition order and conflicts;
- the matrix-hash/definition split for identical raw matrices, and a stale fit refused;
- the table gate refusing mismatched s or conversions;
- the selection rule (lowest eC/J, exclusions, fallback, ties, no-op skip);
- a partial report without optional diagnostics.

On CHPC:
```
bin/submit ml-cpu python -m scripts.features.extract_energy_variants --run runs/dataset-v2-matched-train --output runs/energy-ablations-v1/train.npz --jobs 8
bin/submit ml-cpu python -m scripts.features.extract_energy_variants --run runs/dataset-v2-matched-val --output runs/energy-ablations-v1/val.npz --jobs 8
bin/submit ml-cpu python -m scripts.features.extract_energy_variants --run runs/dataset-v2-matched-train --preview runs/energy-ablations-v1/preview.png
bin/submit ml-cpu python -m ml.energy_ablation --output ml/runs/energy-ablations-v1 --dry-run
bin/submit ml-cpu python -m ml.energy_ablation --output ml/runs/energy-ablations-v1 --jobs 8
```
The run needs the existing `runs/image-features-v2`, `runs/polar-ablations-v1/{train,val}.npz` and `runs/fft-ablations-v1/{train,val}.npz` tables. Without the polar/FFT tables, the full-model stage is skipped and the report says so.

### 6.1 Post-review fixes (2026-12-02)

- **Verdict follows the guard.** The full-model headline comes from the joint guard (reference K, incumbent K + E0) on **both** eC and J, so it can no longer contradict it:
  - "remove E0" when the guard chooses K (a simpler K is a candidate, so dropping E0 is no longer overlooked);
  - "keep E0" when it chooses K + E0;
  - "replace E0 by X" when it chooses K + X;
  - "inconclusive" when eC and J choose differently.
  - A "Yes" against K + E0 alone no longer replaces E0.
- **Pending until complete.** Until K, K + E0 and every mapped finalist are complete, the verdict is "pending" and names the missing configurations, and no full-model guard is computed. A skipped stage is also "pending".
- **FFT gate.** The full model refuses train/validation FFT tables extracted with different feature code (as `ml.fft_ablation` does; names and feature version were already checked).
- **Smaller fixes:**
  - The preview marks exactly the k top-|R| pixels that `tail` sums, even with ties (`extract_energy_variants.top_pixels`).
  - The asinh scale is the median over finite values only.
  - The energy CSVs have their own columns: the leaderboard gives the matched reference (E0 or K + E0) with relative deltas, intervals and status, plus deltas versus B, and no Fourier labels; the comparisons include their kind.
- **Re-extract before running.** `extract_energy_variants.py` and `energy_asinh.py` are hashed into tables and definitions, so energy tables extracted before this change are refused at the gate. Nothing had been extracted on CHPC yet, so the §6 commands are unchanged.
