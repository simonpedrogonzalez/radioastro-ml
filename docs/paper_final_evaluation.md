# Final experiments for the image-based calibration QA paper

The primary question is how accurately imaging products predict CLEAN recovery error on new observing templates. Two further questions are which injected errors the model detects and how accurately it predicts recovery after target self-calibration. Implement four outputs from the existing v220 runs. Table and figure numbers below are working identifiers shared with the [paper draft](<../../Obsidian Vault/Notes/RadioAstroML Report.md>).

| Output | Data | Work |
| --- | --- | --- |
| Table 1 and Figure 1. What is in the dataset? | All three manifests, separately | Summarize saved labels and source records |
| Table 2. Does the architecture matter with the final features? | Train → validation | Compare five model families with the same 99 columns |
| Table 3 and Figures 2–3. How well does the fixed model predict each target? | Train + validation → original test | Fit and save the final model, then score 2,805 cases |
| Table 4 and Figure 4. Does it predict the error left after self-calibration? | Same frozen models → existing test pipeline images | Extract missing features from retained products and score final recovery error |

Use **v1 PICK4 (grouped Optuna trial 282), 99 inputs, 11 outputs, and the two XGBoost experts with an MLP combiner** as the paper candidate. Selection prioritized validation RMSE of total CLEAN recovery error, $e_C$. The historical joint rule retained FULL because it could not bound worsening of $J$ against every reference to 1%. Describe both decisions. The architecture comparison is a validation result. Keep the designated test model fixed whatever that comparison shows. The project has already inspected pipeline recovery outcomes on the test sources. Describe the test sources as held out from ML fitting and feature selection.

## 1. Assemble the sample and the label distribution

1. Open `runs/dataset-v2-220-{train,val,test}/manifest.json` with the existing manifest loader. Validate the constituent parts (`v2`, `ext62`, `small28`). Join on the part-qualified row/case IDs. Expect 154/33/33 template IDs and 13,090/2,805/2,805 cases. Each template has one control and 12 recipes × seven nonempty masks. Check against the archived rows, including the shared control and the matching removal by source, slot and recipe. [Manifest loader](../scripts/dataset_v21.py) · [Matched cases](../scripts/dataset_v2_matched.py)
2. Start the source key table from the existing CHPC census, `runs/v220-source-census/sources.json`. It supplies the template ID, split, collection and path to the extracted MS. Match its keys to the manifest rows. Add the observed field name and position from the MS and the parent execution ID from extraction metadata. The census matches catalogue entries by template name and checks counts per split. Those checks alone cannot establish independence. Check for shared physical fields and parent observations across splits and within stacking folds. The audit text says seven repeated training objects, but its itemized table explicitly identifies only six retained pairs. Report the measured count. If a cross-split overlap is found, list it and resolve the independence claim before issuing held-out scores. Keep the published split, historical fit and source labels traceable. Use verified field/parent groups to keep repeated observations together in new out-of-fold fits. Record any resulting difference from historical source-ID grouping. [Field audit](CALIBRATOR_FIELD_MISMATCHES.md) · [Identity check](../scripts/source_identity.py)
3. **Table 1** gives template and case counts by split and collection, with control and per-combination counts. Add a supplement with row and source counts, medians, quartiles and 5th–95th percentiles of $e_C$, $e_D$ and each signed $\Delta C_k$, by split and mask. Count negative damages among active cases, with their denominator, separately identifying tiny negatives between $-10^{-6}$ and zero. Keep genuine negative values. Count missing/nonfinite values and verify absent-type damage and dirty change are zero. **Figure 1** shows $e_C$, $e_D$ and active signed damages by mask, separated by split, with a zero line for damage. Keep the original 143-template statistics labelled as such.
4. Reuse the band, inferred array configuration and on-source-time plots and per-template values already produced by the [census script](../scripts/v220_source_census.py). The script writes `sources.csv` in the run directory, and the synced HTML includes the figures. Compute the case counts and matched-label distributions from the manifest data. Use the flux audit for flux by rule and the training parity report for the phase-strength illustration. Include their existing figures or link them with captions stating the sample. Use the flux audit's split by original CLEAN flux versus pipeline flux. Its dedicated provenance check takes precedence over the census's generic flux caption. Inspect the small28 admission log only if a candidate flow diagram is wanted. The split records establish the 20 retained IDs and name the two high-frequency exclusions. The collection nickname alone does not give the disposition of each candidate.

Existing CHPC reports for this step are `runs/v220-source-census/report.html`, `runs/dataset-v2-220-flux-check-20261201/report.html`, `runs/dataset-v2-negative-damage-audit-20261116/report.html` (original collection), and `runs/parity-vs-phase-v220-train/report.html`. The original grouped v1 confirmation, the 188-column search (269 completed trials), and the search restricted to subsets of PICK4 (155 trials) are in `ml/runs/feature-selection-v220-reduced/optuna/confirm/`, `ml/runs/column-optuna-v220/` and `ml/runs/column-optuna-pick4-v220/`.

Generate the descriptive **test** panels after the model choices and plotting bins have been locked. All distribution panels use archived labels. No simulation or CLEAN run is needed.

## 2. Compare models on validation and freeze the recipe

1. Recover PICK4 from `ml/runs/feature-selection-v220-reduced/optuna/confirm`, using `ml.fft_global_ablation.saved_refs`. Save the exact ordered names and the fit's input and data signatures. Confirm 16 original image measurements + 16 strength + 35 radial + 32 Fourier = 99. The six residual amplitude shares belong in the model. M2, M4 and the new C phase summaries do not. Use the existing feature builders, including training-control normalization. Derive only tables that this definition needs. [Saved references](../ml/fft_global_ablation.py) · [Catalogue](../ml/feature_catalogue.py) · [Reduced configuration](../config/feature_selection_reduced.json)
2. Export the original confirmation's `configs/PICK4/seed{45,46,47}/results.json` after following any registry alias. These records contain the shared tree settings, the independent settings **per output**, the scale vector, feature names and each MLP's best epoch. The fit directory includes validation predictions and expert arrays. The [column-search runner](../ml/column_optuna.py) reads v1's feature definition and confirms references in each search's own `configs/` directory. Both modes reconstruct the same ordered 99-column PICK4 reference and confirm it with seeds 45–47. The `--space pick4` switch restricts trial subsets, and FULL remains a separate 188-column confirmation reference. The full-column search reports PICK4 RMSE 0.1042 and the restricted search reports 0.1014. To reconcile them, compare the stored `configs/PICK4/config.json` matrix hashes, row IDs, seed results, epochs and predictions across the three runs. An overall fit key also includes how the set was specified, so a key difference alone does not establish different input values. Use v1's 0.1042 as the historical reference and report any unresolved discrepancy. Both searches are complete. [Fit records](../ml/image_feature_experiment.py) · [Search definitions](feature_selection_plan.md)
3. On the 154 training and 33 validation templates, compare **MLP alone, independent XGBoost, shared XGBoost, XGBoost stack with tree combiner, and XGBoost stack with MLP combiner**. Add a cheap constant predictor from training means and class prevalences. Reuse the existing grid, joint loss, feature transforms, three grouped out-of-fold splits, and stopping rules. Both stacks use the same decoded expert predictions from independent then shared trees. Each tree is evaluated once if deterministic. Use seeds 45, 46 and 47 for neural fits. Reuse a saved calculation only when its rows, groups, columns, transforms, code, settings and seeds agree. [Model fitting](../ml/multitask.py) · [Feature-selection scoring](../ml/feature_selection_common.py)
4. **Table 2** reports $e_C$ RMSE and $R^2$, eleven-output $J$, mean per-type presence macro F1 and any-error macro F1 for each family, with seed ranges where applicable. Show the paired difference in $e_C$ RMSE versus the paper candidate and its source interval. Provide per-output validation scores and fitted settings in the supplement. Preserve the separate published B / FULL / PICK4 feature comparison as evidence for feature choice. The five-family comparison changes the model only.

Write a machine-readable frozen specification before scoring test. Include the input and output order, model and feature definitions, hyperparameters, one fixed epoch count per neural seed, fold assignments, thresholds, severity bins, training sources, software version and hashes. Use the settings and per-seed epochs from the matched PICK4 validation fit in step 3. If its folds and fit identity reproduce the historical confirmation, those records can be reused. The fixed primary endpoint is original-test $e_C$ RMSE. The remaining endpoints describe accuracy on other tasks and after processing.

## 3. Fit on train + validation, then evaluate original test

- Combine the 187 development templates (15,895 cases). Refit the two experts with their fixed settings and build group-held-out expert predictions for the combiner. Fit the combiner for each seed's fixed epoch count. Fit control normalizations, imputation, input scaling and output RMS scales on fitting data only. In held-out stacking folds use fitting-fold statistics wherever the learned transformation is needed. All test and later pipeline inputs use the final development transforms. The 99-column stack takes 121 inputs after appending 22 expert predictions. Preserve the existing eleven-output $J$ and decoded output order. [Expert stage and fixed epochs](../ml/multitask.py)
- Save reloadable experts, three combiner states, transforms and the frozen specification. The selection runner saves validation predictions and fit summaries and does not by itself create this inference bundle. Implement a final-evaluation entry point that loads the required feature tables for each test part, maps names/rows exactly and calls the frozen predictor. Preserve the existing train/validation restrictions of the search runners. The true sky, removal partner, injected parameters, mask and measured $e_C$ are for labels, joins, integrity checks and plotting only. A feature's dependence on the observed source position, PSF or nominal sensitivity is legitimate. [Feature extraction and truth check](../scripts/features/planes.py) · [Current fit writer](../ml/image_feature_experiment.py)
- Store truth, raw and decoded predictions and source/row IDs for every test case and seed. Compute each metric per seed, then take the mean, as in the validation reports. Tree experts shared by the three fits contribute once to each stack. Give seed ranges separately. If a plot needs one prediction per row, use the mean decoded prediction across seeds and label that display choice. Scoring by averaging predictions first would evaluate a different model.

**Table 3 and the underlying CSV**

| Target | Measures |
| --- | --- |
| Total CLEAN error $e_C$ | RMSE (primary), MAE and $R^2$ |
| Signed CLEAN damage $\Delta C_k$, code `d` | RMSE per type on all cases and on active cases. Show absent-case RMSE for false attribution |
| Total dirty error $e_D$ and dirty changes $\Delta D_k$, code `p` | RMSE on $e_D$ and per type on dirty changes, with active counts |
| Presence | Precision, recall, F1 and average precision per type. Label positive-class measures explicitly. Include historical yes/no macro F1 per type, their mean and any-error macro F1 |
| Overall | Eleven-output $J$ from raw outputs and the frozen development scales. Keep the fitting population with any $J$ value |

Include case/source counts and 95% source-bootstrap intervals. Draw the held-out sources with replacement 10,000 times with a recorded seed, retaining every eligible case from each draw. Recompute the pooled metric separately per fit and average the seed results in each draw. Use the same draws for paired models, before/after comparisons and differences. Report undefined metrics and their eligible draws as unavailable (e.g. $R^2$ on constant truth, PR with a missing class). These are intervals over source sampling conditional on fitted models. Treat secondary intervals as descriptive unless a multiple-comparison rule was fixed in advance.

Include a frozen training-mean / prevalence baseline on the same test rows to give absolute performance a reference. The feature and architecture comparisons above support validation claims. A claim that PICK4 beats FULL or the original 22 on test would require predeclaring and freezing those comparators before test scoring.

**Figure 2** shows predicted versus true $e_C$ and the three signed damages, with a diagonal and common error-combination colours. Include both sides of zero and an active-only view for damage. Add $e_C$ RMSE versus true severity with counts and source intervals. Fix bin edges from development data (e.g. training deciles plus labelled $e_C<0.1$ and $e_C>1$ summaries). Include the extremes in the display.

**Figure 3** shows precision–recall curves for amplitude, phase and excess noise with prevalence baselines. Add recall at threshold 0.5 versus injected strength for positives, using fixed development bins for attenuation/amplification, $|\phi|$, and $a/\mathrm{SNR}_0$. At 0.5, publish the per-type confusion counts and control false alarms. Specificity or precision in a strength bin needs a defined negative population. Recall in positives plus a separately labelled false-alarm rate avoids assigning an arbitrary strength to absent errors. Any-error detection is positive if any of the three probabilities is at least 0.5.

## 4. Apply the same frozen model after self-calibration

Use run `runs/vla-pipeline-qa-v2-220-test-256-center-on-20261207`, recipe `B:phase_amp:flagging_on`. This is the target self-calibration baseline. Gain application could flag data. The optional target RFI pass was off. Its separate paired autoflag report already answers whether that pass improved image recovery. [Pipeline runner](../scripts/vla_pipeline_qa.py) · [Post-pipeline model evaluator](../ml/pipeline_qa_models.py) · [Autoflag comparison](vla_target_autoflag_v220_test.md)

1. Build one row per **planned** case and recipe from the CHPC results, matching the original test row by collection, source and case ID. Read the recorded re-imaging status, after $e_C$, recovery outcome, whether a solution was applied, and reason when unavailable. Expect 2,805 planned cases and 2,746 with measured final $e_C$ in the historical baseline. Scorable 99-feature coverage must be measured separately.
2. The report records at most 22 base feature names for a measured output. On CHPC check the result's after-image record and actual products under `cases/<case>/<recipe label>/`. Use the measured after dirty, residual, raw CLEAN model, restored image, PSF, beam/header, CLEAN record and source geometry to construct PICK4 with the same extractors and fixed transforms. Handle product paths relative to their owning run and reference masks relative to the source run. Preserve the measured post-processing sampling/PSF when flags or weights changed. The code deletes scratch MSs by default, which does not establish whether the archived image planes are present. [Pipeline evaluation](../scripts/vla_pipeline_qa.py) · [Image planes](../scripts/features/planes.py)
3. Reuse the original 99 inputs only where the pipeline explicitly recorded an unchanged input and reused its evaluation. On a changed case, require actual after products or a verified after-feature table. Record the reason if neither exists. Never substitute its before image or pad 22 inputs to 99. Publish coverage by source, mask, pipeline outcome, changed/reused status and exclusion reason. If changed products are missing, deliver the coverage report and name exactly what must be recovered from CHPC. A result dominated by unchanged inputs cannot support a claim about changed images.
4. **Table 4** gives after-$e_C$ RMSE, MAE and $R^2$ overall, on changed cases alone, and on verified unchanged cases. Include measured, predicted and missing counts. For before/after comparisons score each prediction against its own measured truth on exactly the same case pairs. Report the paired change in prediction RMSE with a source interval. Separately report the observed change in $e_C$ to distinguish sky recovery from prediction accuracy. Show outcomes applied/blocked and solved/improved/similar/degraded, with denominators. **Figure 4** shows predicted versus measured $e_C$ before and after on common pairs, with identical axes and identity lines, and distinguishes changed from reused cases. Reuse the historical pipeline figure for *measured* before versus after $e_C$.
5. The pre-calibration mask describes the injection. Use it to stratify post-calibration $e_C$ accuracy only. A high final $e_C$ can be noise-limited. Ground truth for remaining individual gain errors or damage would require new counterfactuals. The intended after-image endpoint is total $e_C$.
6. Export existing QA accounting with the correct v5.1 recovery precedence. For “improvement expected”, reaching reference + 0.05 or below counts as solved even if the drop is small. Keep the “no template” event, flags added by gain application, optional RFI flags, unavailable native QA score, and historical warning text as distinct fields. In the flagging-on path the local template-command list shadows the mode variable. Interpret the record using stage counts and the actual applied recipe. The baseline/optional comparison already has 2,741 pairs and a mean on-minus-off change of +0.0131. Excluding field 2009+724 leaves 2,714 and +0.01311. This sensitivity check only needs saved records.

## Deliver and verify

Provide one documented CHPC entry point with separate validation, final-fit, original-test, post-pipeline, and report-only stages. Include copyable commands and a small smoke invocation in the implemented README or this document. Stages should be resumable and report-only should read saved scores/predictions. Use a new run directory, e.g. `ml/runs/paper-final-v220/`. Link every paper table (CSV), figure (PDF and PNG), caption, split/coverage table, and small provenance manifest from its `report.html`. Keep large prediction arrays and fitted models in the run. Link the small assets directly so `bin/sync-reports ml/runs/paper-final-v220` collects them. Report-only must reproduce the submitted table values and plots.

Verify the following with small fixtures, then smoke the real feature path on development cases before final inference.

- Part-qualified joins survive shuffled rows and detect missing or duplicate rows. All eight masks and the shared control give the expected removal links. Known repeat fields and parent observations stay together in new folds.
- The candidate builds the reference's ordered 99 columns and their values on common development rows, including the six amplitude shares. A permuted or missing column cannot pass as the original. A deliberately changed test distribution cannot affect training transformations, epoch or tree settings. Empty CLEAN models follow the existing extractor and imputation conventions.
- Reloading the saved model reproduces raw and decoded predictions to numerical precision. The regression scales, $J$, probability threshold (including exactly 0.5), macro F1, any-error F1 and positive-class average precision agree with the reference implementation on a hand-checked example.
- Source resampling preserves all rows of a drawn source and all three seeds. Paired identical predictions give zero difference. Zero variance, one-class slices and empty bins yield an explicit unavailable value.
- One verified unchanged case reproduces the original prediction. One changed case uses its actual after products and reproduces the archived after $e_C$ as a scoring cross-check. A missing changed image appears in coverage. Each before/after comparison uses the same identities and each caption states its denominator.

The report is complete when the four outputs have their artifacts and coverage, with validation selection distinguished from test results. The present review specified these runs and verified historical evidence. The numeric results of the final fits belong to the implementation run.

## Questions with narrower evidence

These questions use different data or support different claims. They need not delay the four core outputs.

- **Do visibility diagnostics catch the same gain errors as the images?** The existing optional flagger experiment measures recovery after removing samples. The current visibility anomaly module primarily uses amplitudes. For a paper claim about overlap, carry out a separate matched comparison. Use pre-correction target diagnostics from retained data or solve records; use a phase-sensitive statistic for a phase claim. On validation, fix each detector's threshold at the same achievable control false-alarm rate and record that rate. Apply the thresholds to the same original test cases and report both / image-only / visibility-only / neither detections, sensitivity by gain type, and actual control false alarms with counts and source intervals. Report top-ranked antenna accuracy only for the visibility diagnostic on cases with an injected antenna. A missing solve is an abstention. If the necessary records are absent, retain the question as future work. [Visibility analysis](../scripts/visibility_anomaly_qa.py) · [H5 proposal](<../../Obsidian Vault/Notes/ICPhD H5.md>)
- **What causes the largest negative damages?** Their sign follows from the matched definition. The audits demonstrate some mechanisms on particular mixtures. For an explanatory figure, select examples by a fixed rule on training (e.g. largest negative active phase and noise damage per type plus a typical negative). Show the case, matched removal, truth, CLEAN model errors, flux and iteration counts with common image scales. This uses saved images and supports case-specific interpretations. An experimental claim that stopping or gain/noise order causes all such cases would need controlled interventions.
- **Other scope limits.** The old22 RMS ablation and FULL dirty-target ablation support statements about those feature sets. A claim about changing either in PICK4 would need that exact validation contrast. The paper candidate keeps its measured definitions. Real observations, resolved sources, time/frequency-dependent gains, and the cost of operating either detector on a survey remain follow-up work.

## Implementation

The entry point is `python -m ml.paper_final <stage>`. The code is in `ml/paper_final/`:

- `dataset.py` covers §1.
- `model.py` covers §2–3.
- `pipeline.py` covers §4.
- `scores.py` holds the metrics and the source bootstrap.
- `report.py` writes the CSV tables, the PDF/PNG figures, the captions and `report.html`.

The CASA identity reader is `scripts/paper_final_identity.py`. The fixture tests are in `tests/test_paper_final.py`. Everything is written under `ml/runs/paper-final-v220/`.

| Stage | Reads | Writes |
| --- | --- | --- |
| `scripts/paper_final_identity.py` (CASA) | census `sources.json`, each MS (FIELD, OBSERVATION), `extraction_metadata.json` | `identity/identity.json` |
| `dataset` | three manifests, census, identity file | `dataset/`: `table1.csv`, `supplement.csv`, `checks.json`, `figure1.{png,pdf}`, `source_keys.csv`, `identity_audit.json`, `groups.json` |
| `validate` | train/val tables, v1 confirmation, both column searches | `validation/`: `pick4.json`, `reconciliation.json`, `table2.csv`, `supplement.csv`, `settings.json`, predictions; then `spec.json` |
| `fit` | `spec.json`, train + val tables | `bundle/`: two experts, three combiners, `development.npz`, `bundle.json`, `spec.json`; plus `fit_columns.json` |
| `test` | bundle, test tables | `test/`: `predictions.npz`, `table3.csv`, `confusion.json`, `severity.json`, `strength.json`, Figures 2–3 |
| `pipeline` | bundle, test predictions, the QA run | `pipeline/`: `coverage.{json,csv}`, `missing_products.txt`, `table4.csv`, `v51_accounting.csv`, `precedence.json`, `pairs.npz`, Figure 4, `shadow/` |
| `report` | saved files only | every figure and `report.html` |

Decisions taken where the plan left a choice:

- **Groups.**
  - Templates are joined when they share any of these:
    - a field name (case and a leading "J" ignored);
    - a phase centre within 10″ (`--radius`);
    - a parent execution ID from extraction metadata (the first key present in `EXECUTION_KEYS`);
    - an overlapping OBSERVATION time range of the same project.
  - New out-of-fold fits pass these groups to `GroupKFold`. When every group is a single template, the folds are the historical source-ID folds.
  - `--grouping source` uses source IDs explicitly, and `spec.json` records the choice. `identity_audit.json` gives the measured number of repeated training objects and the cross-split links. It also says whether the historical folds split a verified group.
- **Independence gate.** `test` refuses to run while the audit lists cross-split links. Once they are resolved, `--overlap-resolution "TEXT"` records the resolution next to the links.
- **Feature transforms.**
  - Columns come from `ml.feature_catalogue` (the family Builders). The Catalogue's "train" slot holds the fitting rows: the training split for validation, and train + validation for the final model.
  - `fit` checks that the training rows of the development matrix equal the train → validation build. Only control-statistic columns (`.z`, `.excess_z.`) may differ, because they now use all development controls.
  - `test` and `pipeline` rebuild the development matrix and require its hash to equal the bundle's, so test rows cannot reach a transform.
  - Out-of-fold folds use fold-local output scales, imputation and input scaling, as in `ml.multitask`. The control statistics in those folds come from all development controls, as in the historical fits.
- **PICK4 checks.**
  - The rebuilt train → validation matrix must reproduce the saved PICK4 `matrix_hash`, and the column names must equal the saved order.
  - `pick4.json` reports the 16/16/35/32 block counts (from the owning units) and the six amplitude shares. A mismatch is printed and recorded, not silently accepted.
- **Validation families.**
  - Trees are fitted once (deterministic); the MLPs use seeds 45–47; the stacks are built from the same grouped out-of-fold experts.
  - A saved family is reused only under the same key: input matrices, groups, fit code, seeds and grid. The tree experts themselves are refitted on every run because the stacks need them.
  - `spec.json` is written once and never overwritten silently. `--refreeze` is refused after test predictions exist.
- **Metrics.**
  - Every metric is computed per seed, then averaged; trees shared by the three fits count once.
  - Intervals come from 10,000 source draws with seed 20261214 (`--boot-seed`). Paired differences use identical draws.
  - Presence is positive at p ≥ 0.5. F1, precision and recall are positive-class measures. Macro F1 is the historical yes/no mean. Average precision follows scikit-learn's definition.
  - An undefined value is stored as `null` with its number of eligible draws, and the report shows it as "unavailable".
- **Post-pipeline features.**
  - For changed cases, `pipeline` writes `pipeline/shadow/` (`plan.json`, `after.npz`, `cases/<case>/case.json` with absolute paths to the measured after products) and runs the unchanged extractors on it.
  - The extractors recompute eC from the after CLEAN planes and stop if it differs from the recorded after eC. This is the scoring cross-check.
  - Verified unchanged (reused) cases take their original test predictions.
  - Rows without products are excluded and keep a reason. `missing_products.txt` names the exact files to recover.
- **v5.1 export.**
  - `v51_accounting.csv` keeps these as separate fields: the template stage (including "no template file"), gain-application flags, optional RFI flags, the native QA score (`unavailable (not recorded)`) and warning text.
  - The flagging path is read from the stage records, not from the shadowed `flagging` variable.
  - `precedence.json` lists any "improvement expected" case that reaches reference + 0.05 without being Solved.
  - `--autoflag-run` adds the paired on − off sensitivity, with and without field 2009+724.
- **Test-panel timing.** Figure 1 includes test panels only once `spec.json` exists.

Not done here:

- The optional visibility-overlap and negative-damage questions.
- Running on real data, which needs CHPC.
- A local check of `ml.feature_catalogue.load_tables`. It was refactored into `needed_tables` / `check_tables` / `LOADERS` so the final evaluation can gate tables of any split. Its behaviour should be unchanged, and `tests.test_feature_selection` passes.

## Suggested CHPC sequence

Run from the repository root on CHPC after `git pull`. `--jobs` should match `ML_CPU_CPUS` in `config/chpc.env` (8). Every stage can be resubmitted; finished work is reused.

1. **Test:** `bin/run ml python -m unittest tests.test_paper_final` (seconds, synthetic data).
2. **Identity (CASA), then the dataset stage:**
   ```bash
   bin/submit casa scripts/paper_final_identity.py --census runs/v220-source-census \
       --output ml/runs/paper-final-v220/identity/identity.json
   bin/submit ml-cpu python -m ml.paper_final dataset
   ```
   - Check `dataset/checks.json` (154/33/33 templates, 13,090/2,805/2,805 cases, removal links, nonfinite counts).
   - Check `dataset/identity_audit.json`: the cross-split links, `repeated_training_objects` (the audit text says 7 but lists 6) and `folds`.
   - If the execution ID is empty for every template, look at the `metadata` keys in `identity.json` and add the right key to `EXECUTION_KEYS`.
3. **Validation and freeze:** `bin/submit ml-cpu python -m ml.paper_final validate --jobs 8`.
   - It stops if the rebuilt PICK4 matrix hash differs from the v1 confirmation.
   - Read `validation/reconciliation.json` (0.1042 vs 0.1014) and Table 2 in `report.html` before going on.
4. **Smoke the test feature path, then extract the test tables:**
   ```bash
   bin/run ml python -m ml.paper_final commands      # one extraction command per table, part and state
   ```
   - First run one printed Fourier command with `--limit 20` and a scratch `--output` (for example `$RADIOASTRO_SCRATCH/fft_smoke.npz`; never the real table path) to check the extractors on test products.
   - Then submit every command marked `missing`.
5. **Final fit:** `bin/submit ml-cpu python -m ml.paper_final fit --jobs 8`. It checks the development columns and the reload.
6. **Original test:** `bin/submit ml-cpu python -m ml.paper_final test --jobs 8`. If the audit listed cross-split links, resolve them first, then add `--overlap-resolution "…"`.
7. **After self-calibration:**
   ```bash
   bin/submit ml-cpu python -m ml.paper_final pipeline --jobs 8 \
       --autoflag-run runs/vla-pipeline-qa-v2-220-test-256-center-autoflag-on-<date>
   ```
   - Leave out `--autoflag-run` to skip the sensitivity check.
   - If `pipeline/missing_products.txt` is not empty, recover those files from CHPC storage and rerun. Shadow tables are extracted again only after deleting `pipeline/shadow/`.
8. **Report only (no fitting):** `bin/run ml python -m ml.paper_final report`.
9. **Sync:** `bin/sync-reports ml/runs/paper-final-v220`.

Smoke invocation (no fitting, minutes): the dataset stage on a scratch output, then the list of extraction commands.

```bash
bin/run ml python -m ml.paper_final dataset --output ml/runs/paper-final-v220-smoke --boots 200
bin/run ml python -m ml.paper_final commands
```
