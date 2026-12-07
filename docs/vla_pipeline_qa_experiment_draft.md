# VLA pipeline QA experiment

Source: vault `Notes/Week 10 RadioastroML Update 2026-11-04.md`, Jeff Feedback, Idea 2.
Status: DRAFT specifications, updated 2026-11-09. Recipe comparisons and evaluation conventions below supersede conflicting wording in the earlier draft. Unresolved choices are listed at the end. No implementation or run is authorized by this document alone.

**Current specification (updated 2026-11-18):** the v5 section, including the 2026-11-18 Solved precedence and recovery-progress plots amendment, supersedes v3/v4 grouping, headline labels, tolerances and report layouts. Earlier implementation notes describe historical behavior, not the new requested behavior. This update is documentation only. The initial groups use the confirmed noise-only / joint-gain cancellation rules below. Audit negative damage before interpreting group counts.

## Scientific question and scope

Assess how well specified gain-calibration and automated target-self-calibration recipes repair the residual corruptions in matched Dataset v2: constant antenna amplitude errors, constant antenna phase errors, additional Gaussian thermal noise, and their mixtures.

RFI is out of scope. Do not add RFI injection or automatic RFI detection to this experiment. Additional Gaussian noise is not an RFI simulation.

The available cases are single-field simulated observations based on already-calibrated observational templates, with corruption injected afterwards. They lack the separate flux, bandpass and phase-calibrator scans needed for the full standard VLA calibration recipe. Conclusions must name the tested recipe and conditions. A surviving error is not evidence that every VLA processing route cannot correct it.

## A. Known-model gain-recovery benchmark

Run `gaincal` and `applycal` against the exact injected point-source sky model, then evaluate with matched-v2 imaging. This tests whether a predefined gain-solving procedure can recover the source with the correct sky supplied. It is a favorable diagnostic benchmark, not a full pipeline or calibrator-to-target transfer experiment.

Use fixed phase-only and phase-then-amplitude variants as appropriate to the recipe table. Freeze solution intervals, `minsnr`, `minblperant`, gain type, amplitude normalization, interpolation and reference-antenna policy after the pilot. Do not tune each case using its true injection or measured recovery score. Select the reference antenna using a fixed rule based on available metadata/data quality, not the injected bad-antenna identity. A corrupted reference antenna is not automatically unusable because phase solutions are relative.

Record whether amplitude normalization preserves an external flux scale or permits adjustment to the known model. Supplying exact flux in A gives it information unavailable to ordinary target self-calibration. A versus B differences include this model advantage and the different recipe settings, not solely pipeline heuristics.

## B. Automated target self-calibration

Use the NRAO imaging pipeline's self-calibration machinery through `scripts/vla_pipe.py`, with the simulated field registered as a target and a pinned CASA/pipeline version. This asks whether the automated procedure repairs the source using its own image-derived model and acceptance rules.

The pipeline must create its own internal images, masks and model as required for self-calibration. Do not give B the simulation truth or force the external evaluation mask into its internal model-building. Truth is reserved for evaluation, while A explicitly uses it as a benchmark.

### Recipe comparisons

[USER] 2026-11-09 SUPERSEDES the table below: only `phase_amp` is run, in A and B, each with `flagging_off`
and `flagging_on`. Phase-only is not worth accounting for (amplitude correction is the sensible standard
choice). B `default` is dropped as well, since in pipeline 2025.1.0.36 it equals phase-only
(`amplitude_selfcal=False`). The table is kept for the record.

[USER] Include multiple named recipes, with phase-only/default comparisons and flagging-enabled/disabled variants. Amplitude correction must be tested before interpreting amplitude survivors as a correction limitation.

| Gain recipe | Definition | Allowed interpretation |
| :-- | :-- | :-- |
| `default` | Unmodified self-calibration settings for the pinned installed pipeline version. Record the actual resolved settings. | Performance of that default recipe. |
| `phase_only` | Explicitly disable amplitude self-calibration. | Phase-only repair, not amplitude-correction capability. |
| `phase_amp` | Enable the supported amplitude-self-calibration attempt after phase calibration. Keep the recipe's acceptance checks. | Automated phase-plus-amplitude policy. Enabling an attempt does not prove amplitude solutions were accepted or applied. |

For each distinct gain recipe, compare `flagging_off` and `flagging_on`, starting from identical independent input copies. If the installed default equals phase-only, run it once and display both labels rather than duplicating it. Settings other than the intended flagging intervention should be the same within each pair, with all resolved differences recorded.

- `flagging_off`: preserve the input visibility flags throughout the evaluated recipe. Do not reset pre-existing flags. Calibration tables may mark solutions invalid, but these must not become new visibility flags. Record samples left uncorrected because no valid solution exists. Verify the final MS flags, including split/working copies, rather than assuming one `applycal` parameter controls every stage.
- `flagging_on`: allow the specified calibration-solution/application flags and the recipe's documented automatic internal flags. Record their origin and extent. Do not supply a hand-written flag template informed by injected truth.
- If the pipeline cannot run its full internal procedure without changing flags, label a controlled no-flag variant as a modified recipe. Do not claim it is an untouched default. Resolve this in the smoke test.

`hifv_flagtargetsdata` applies a target flag template in the documented imaging recipe. Its presence is not an automatic RFI test. Here, the flagging comparison concerns the selected calibration/self-calibration procedures and their treatment of invalid solutions.

A uses the same explicit flagging distinction where applicable. Decide its exact solver settings before main runs. B's default settings must not be inferred from wrapper overrides, especially the current explicit `amplitude_selfcal=False`.

## Regeneration and input provenance

Dataset v2 deletes `observed.ms` after imaging. Regenerate cases from the immutable plan using the same generation path as `create_dataset_v2_matched.execute_unit`: noiseless signal, nominal noise seed, gain injection and paired noise.

Verify stored `v_sha256` and `nominal_noise_sha256`, the case parameters, gain application, noise scale, and code/configuration provenance. Those two hashes alone do not prove the final corrupted MS is correct. On the smoke panel, also reproduce selected committed before images/metrics to check the complete reconstruction and imaging path. Reuse committed before measurements only after that agreement is established.

Make the visibility-column contract explicit. The current wrapper prefers `CORRECTED_DATA` when it exists, whereas matched-v2 evaluation uses `DATA`. Verify which column contains the regenerated corruption, deliberately copy/select it for recipe input, and verify the final applied output column. Do not infer correctness from a column's existence or a task returning successfully. Avoid carrying an exact simulation model into B's model-building path through `MODEL_DATA` or virtual-model metadata.

Keep source runs and observational data read-only. Each experiment/recipe writes to its own new output directory. Record CASA/pipeline versions, code revision, parameters, input/output flags and weights, applied calibration tables and selected columns.

## Internal imaging versus evaluation imaging

[USER] The pipeline may use its own imaging internally to build and evaluate self-calibration models. All reported matched-v2 eC/eD and frozen-model features come from the separate, common evaluation imaging.

For external evaluation, keep the per-source sky, grid, pixel scale, field of view, reference restoring beam, CLEAN search mask, metric regions, weighting algorithm and CLEAN settings fixed across recipe comparisons. Use each recipe's actual output flags and weights as its data inputs. Do not reset them solely to pass old invariants. A common weighting algorithm does not imply identical effective imaging weights after flagging/reweighting.

Keep pipeline-native images and native QA as secondary diagnostics. Do not mix their scores/features with matched-v2 metrics or frozen-model predictions.

Changing flags changes the dirty PSF but does not automatically require changing the chosen restoring beam. Keep the reference beam for the initial comparison. The policy for cases with substantial data loss or materially degraded resolution is deliberately unresolved pending discussion. Do not silently broaden the beam, replace truth, exclude cases or call them successful.

## Flags, weights and dirty references

[USER] Compute dirty error even in flagging-enabled recipes. Compute the after dirty image and its noiseless reference using the final flagging state of that particular recipe.

Let I_r be the dirty-imaging operator with recipe r's output sampling, flags and effective weights. Let V0 be the original noiseless sky visibilities, and Vout,r the recipe's corrected output. Then:

    D_after,r = I_r(Vout,r)
    D_truth,r = I_r(V0)
    eD_after,r = ||D_after,r - D_truth,r||_Omega / ||D_truth,r||_Omega

Generate the reference with the same selected rows/channels, imaging settings, flags and weights as the after image. Do not apply the estimated gains to V0: that would move the truth toward the fitted answer. Match row identities explicitly if a pipeline split/reorders data. If the pipeline averages samples, apply the same sampling/averaging operation to the truth or declare that output unsupported until the mapping is implemented.

If weights change, rebuild the dirty reference even without new flags. Log whether the change came from calibration weight scaling, statistical reweighting or another stage. Weight policy must be specified per recipe, not inferred from defaults. Keep it fixed within a flagging comparison wherever the pipeline permits this.

Replace the old all-columns-identical invariant with explicit allowed changes. Sky truth and input noise seed remain fixed. Flag and weight changes are allowed only as declared by the recipe. Geometry and sample mapping must remain traceable. The dirty reference is an observation-dependent representation of the same sky, so rebuilding it does not change that sky truth.

Retain the original committed before comparison as the main end-to-end result. An additional diagnostic may image the uncorrected case with final flags/weights and compare it to the corrected output on those same retained data. Label that as conditional on the output selection. It must not replace the original before result or hide discarded data.

## Controls, noise semantics and measurements

Process a nominal-noise, uncorrupted control independently through every recipe for each source/noise seed. This measures recipe-induced bias, noise fitting and flagging in otherwise clean data. Compare the corrupted output with its own before measurement and the processed control. Do not apply gains fitted on the corrupted case to the main control.

The current simulation applies gains to the signal, then adds noise. For baseline gain G, it produces Vobs = G V0 + n. Even exact inversion gives V0 + n/G, not V0 + n. Amplitude attenuation can therefore leave amplified noise after correct gain removal. Keep this simulation convention explicit. A known-inverse diagnostic on a few gain cases can check the implementation and illustrate the changed noise, but is not a guaranteed minimum-error estimator. No operation may subtract the known noise realization as part of a tested recipe.

Continue computing eC, eD and before/after features. eC uses the convolved recovered model against the fixed true model at the common restoring beam. eD includes noise because its reference is noiseless. Record source-flux error, residual RMS and newly flagged fractions alongside these scores, to expose cases with a good model estimate but poor sensitivity or extensive data loss.

The earlier joint rule `eC <= 0.05 and eD <= 0.05` remains provisional, not an established scientific success criterion. Recommendation pending approval: use continuous eC as the primary reconstruction outcome, eD as a diagnostic, and choose any absolute acceptance threshold after checking processed controls on pilot sources. Freeze it before the main evaluation. Do not publish success rates under an undeclared or post-hoc threshold.

Frozen matched-v2 model predictions remain secondary exploratory outputs. Record the exact saved model and feature view. Calibration, flags and weights can shift the feature distribution. Existing per-corruption damage labels do not automatically remain valid after processing. Do not score after-processing damage predictions against old labels: obtaining those labels requires processing the corresponding removal/control cases under a clearly specified comparison.

## Outcomes and reporting

### Cases with substantial data loss

[USER] Keep the strong-corruption samples in the experiment and run every selected recipe on them. Do not exclude a case because substantial flagging, failed solutions or unusable output is expected. Observing how the recipe handles such cases is an intended result.

Record the actual disposition and the pipeline's stated reason: correction applied, correction rejected, no valid calibration solutions, or no usable output after flagging. Report newly flagged fractions and remaining usable data. Use “this recipe did not recover a usable result” rather than “the data are irrecoverable,” unless quoting an explicit pipeline message (which is still that recipe's assessment, not proof that no other method could recover the data).

If an image can be formed, compute the agreed metrics using its actual flags and weights. If no valid image/reference can be formed, record the metrics as unavailable with a reason, never as zero and never as a silently omitted case. Keep these cases in the overall disposition counts. Present metric summaries for measurable cases with the measurable/attempted counts alongside them. Runtime failures and unsupported input remain separate from a valid scientific rejection.

No blanket flagging-fraction cutoff is selected here. How to evaluate resolution when a heavily flagged case still produces an image remains open. Retaining the sample does not require declaring its image acceptable.

Separate execution status, correction applied, and scientific outcome:

- Correction accepted/applied, including phase and amplitude separately.
- Valid decision to skip or reject a correction, with reason.
- Completed but reconstruction remains poor under the chosen evaluation criterion.
- Unsupported input or metadata/adapter incompatibility.
- Runtime/software failure.

Unsupported inputs and crashes are not scientific proof of uncorrectable corruption. Conversely, a valid no-op decision on a damaged image is relevant to the automatic recipe's usefulness. Keep both visible, with explicit denominators in summary rates.

The wrapper's current `did_selfcal=True` only means the call returned. Verify accepted tables and actual application, including whether the selected returned MS is the one the task corrected. A recipe enabling amplitude correction may still reject it.

Report a compact table per recipe: attempted cases, valid completions, corrections applied, skips, incompatibilities, failures, eC before/after, eD before/after, flux error, residual RMS and additional flagging. Show outcomes by corruption type, strength and template S/N, rather than interpreting all extra-noise cases as calibration failures. Retain provenance for paired comparisons.

## Run sequence

1. Keep the existing 0449+113 smoke source and its 85 cases for technical validation of regeneration, columns, recipe execution and metric references. Use a few representative B cases first. One source is not an effectiveness assessment.
2. Before scaling, select a common multi-template panel for all recipe variants covering S/N, observing geometry, pure amplitude/phase/noise cases and a few mixtures. Choose it independently of A outcomes. Proposed size: 6–10 templates and three paired noise seeds, subject to runtime approval.
3. A-survivor-only B runs may be additional diagnostics but must not supply B's general success rate. Cases sharing a template, noise seed or matched recipe are correlated. Summarize across templates and use template-level resampling if uncertainty intervals are reported.
4. Full train/validation CHPC evaluation remains a later step after the scientific choices and smoke/panel checks are settled. Nothing is launched yet.

## Open decisions

- Substantial-loss cases remain included and their disposition is reported [USER]. Still open: image acceptability and common-resolution policy when heavily flagged data produce a measurable image.
- Exact A solver settings and pinned B pipeline version, plus identification of default versus phase-only equivalence.
- How to enforce flagging-off throughout B's internal steps. Record any required recipe modification.
- Exact weight policy per recipe. Calibration scaling and statistical reweighting are distinct operations.
- Final reconstruction acceptance rule and treatment of eD in it. The old 0.05 conjunction is provisional.
- Final multi-template panel, noise seeds, saved ML model and output layout.

## Documentation checked

- NRAO VLA imaging pipeline and self-calibration options: https://science.nrao.edu/facilities/vla/data-processing/pipeline/vipl_666
- CASA gaincal, reference antennas and amplitude normalization: https://casadocs.readthedocs.io/en/stable/api/tt/casatasks.calibration.gaincal.html
- CASA applycal, output columns, weight calibration and application flag modes: https://casadocs.readthedocs.io/en/stable/api/tt/casatasks.calibration.applycal.html
- Local implementation: scripts/vla_pipe.py, scripts/create_dataset_v2_matched.py, scripts/create_dataset_v2.py, scripts/recovery_products.py and scripts/dataset_v2_matched_extract.py.

## Implementation status (2026-11-09)

Code: `scripts/vla_pipeline_qa.py` (stages `--plan`, `--execute`, `--report`), plus an opt-in
`require_same_samples=False` mode in `scripts/recovery_products.py` (flags/weights may differ from V and are
recorded instead of rejected). Defaults above are unchanged for every existing caller.

- Regeneration verifies case parameters, `v_sha256`, `nominal_noise_sha256`, the gain and the paired-noise hash.
  (Superseded 2026-11-10: opt-in with `--verify-regeneration`, reproduction default `none`.)
  Optional reproduction re-images the regenerated case and compares eC/eD with the committed values.
- A (provisional, not frozen): `gaincal` p (solint int) then ap (solint inf, per scan), minsnr 3, minblperant 4,
  solnorm False, MODEL_DATA = noiseless V0, refant = most unflagged visibilities (ties lowest id),
  applycal calwt False, `calonly` (flagging_off) or `calflag` (flagging_on).
- B: pipeline 2025.1.0.36 / CASA 6.6.6.18 locally. hifv_importdata -> [hifv_flagtargetsdata if flagging_on]
  -> hif_checkproductsize -> hif_makeimlist -> hif_selfcal(apply=True). (No hif_makeimages, see decision below.)
  flagging_off = `apply_cal_mode_default="calonly"` and no flag template, labelled a modified recipe.
  Default `amplitude_selfcal` is False in this version, so `default` is run once as `phase_only`.
  The corrected MS is found by checking every MS for CORRECTED_DATA != DATA (superseded 2026-11-10: pipeline
  application records and flag summaries, see Implementation notes). Pipeline log decision lines are kept.
- Evaluation: matched-v2 imaging on the recipe output (its flags/weights). The dirty reference I_r(V0) is
  rebuilt only if FLAG/FLAG_ROW/WEIGHT/WEIGHT_SPECTRUM changed. `split` rewrites SIGMA*, which imaging does
  not use, recorded as `changed_columns`.
- Dispositions: applied, not_applied, no_valid_solutions, no_usable_output, unsupported, runtime_failure.
- Frozen-model predictions: `--model <ml.multitask output> --model-names xgb_xgb`. NOT tested locally (no
  saved all22 model on this machine).

Local technical checks (smoke source 0449+113):
- A, 3 cases x 4 recipes (`runs/vla-pipeline-qa-A-test-20261109`): reproduction exact (eC/eD equal to all
  digits). Amp case fixed only by phase_amp, phase case by both, control unchanged.
- B, 1 phase case x phase_only on/off (`runs/vla-pipeline-qa-B-test-20261109`): hif_selfcal completed,
  `sc_success=False` because auto-multithresh found no mask regions (pipeline image 7200x7200 at 0.095",
  rms 5.4 mJy/beam, peak S/N 129). Recorded as not_applied. About 18 min per B recipe on the Mac.

[USER] 2026-11-09: B keeps the pipeline's own image sizes (no `maximsize` reduction). Its decisions (PSF
sidelobe level, rms, per-solint S/N, mask) are computed from those images, so shrinking them could change the
outcome being measured. Compute cost is accepted (CHPC).

[USER] 2026-11-09: B never runs the regcal `hif_makeimages` before `hif_selfcal` (always, not an option).
Those images are the pipeline's deliverable and are used neither by `hif_selfcal` nor by this experiment.
Every B result is therefore labelled a modified recipe ("no regcal hif_makeimages").

## Required fixes: use pipeline bookkeeping for application and flagging

[USER] 2026-11-10. These are implementation requirements for experiment B, verified against the installed pipeline 2025.1.0.36 source. They supersede the output-discovery rule in the implementation snapshot above. Implemented 2026-11-10 (see Implementation notes below). Do not infer calibration application or flag changes by comparing MS columns.

### 1. Identify applied calibration and its output from the task result

Change `recipe_b()` in `scripts/vla_pipeline_qa.py` (the `changed = {}` loop after `hif_selfcal`, currently around lines 628–657). Remove the scan of working-directory MS files, the first-20,000-row `CORRECTED_DATA != DATA` test and the alphabetical selection of the first changed file.

Read the actual `SelfcalResults` returned by `hif_selfcal` (unwrap a task result container if needed). For this continuum/continuum-line experiment, inspect `result.applycal_result_contline`. For each contained applycal result `r`, iterate `r.applied`. Each calibration application `calapp` has:

- `calapp.calto.vis`: the MS to which calibration was applied.
- `calapp.calto.field`, `calapp.calto.spw` and `calapp.calto.intent`: the application selection.

Match these records to the registered input target and its spectral windows. Multiple calibration tables can refer to the same MS, so deduplicate by MS and selection rather than expecting one application record. Resolve field selections through the context, since they can be names, IDs or empty selections. Do not select an arbitrary intermediate MS.

Cross-check the context metadata with `context.observing_run.get_ms(vis)`. The pipeline registers the relevant selection as `DataType.SELFCAL_CONTLINE_SCIENCE` mapped to `CORRECTED_DATA` (or `SELFCAL_CONT_SCIENCE` for a continuum-only input). Query `ms.get_data_column(dtype, source=field_name, spw=spw_selection)` for that selection. Evaluate the identified MS and registered column. This is a metadata lookup, not a column-content comparison.

Exact upstream locations (relative to the installed `pipeline/` package):

- `hif/tasks/selfcal/selfcal.py`: `SelfcalResults.__init__`, `merge_with_context` and `_register_datatype` (lines 33–118). `_register_datatype` itself follows `r.applied -> calapp.calto` and registers the corrected column.
- The same file, `Selfcal._apply_scal` (around line 874): collects final gain tables only for successful targets and applies them to the registered science MSes.
- `domain/measurementset.py`: `get_data_column` (around line 1486), with source/SPW selection support.

Keep target `sc_success` and rejection reasons as diagnostics, but do not use solver success alone as proof that final solutions were applied. Empty application records mean no recorded application only when the task completed normally. Exceptions or inconsistent records are unavailable/implementation failures. If no calibration was applied, retain the explicitly registered target MS and its DATA column as the candidate output (flagging may still have changed it).

### 2. Detect flag additions from task summaries

Capture the return value of `hifv_flagtargetsdata()` in `recipe_b()` (currently discarded around line 615). Its `FlagtargetsdataResults` contains `mses` and `summaries`. Each entry in `summaries` corresponds to an MS and contains summary dictionaries named `before` and `template`. Read their `flagged` and `total` counts, matching summaries by name rather than assuming fixed list positions.

Also inspect `r.summaries` on each final applycal result from `result.applycal_result_contline`. With `flagsum=True` (the installed default), these dictionaries are named `before` and `applycal`. This captures flags added while applying calibration, including failed-solution flagging. Checking only the earlier target-flagging task would miss these additions.

Exact upstream locations:

- `hifv/tasks/flagging/flagtargetsdata.py`: `FlagtargetsdataResults` stores `mses`, `summaries` and executed commands. `Flagtargetsdata.prepare` builds the per-MS summaries (around lines 266–295). `_get_flag_commands` requests the `before` and `template` summaries (around lines 310–328).
- `h/tasks/applycal/applycal.py`: `ApplycalInputs.flagsum` defaults to True (line 65). `SerialApplycal.prepare` schedules summaries named `before` and `applycal`, then stores them in `result.summaries` (around lines 293–330).

For each relevant stage, use `after['flagged'] - before['flagged']`. Under a verified add-only recipe, unchanged counts with identical sample scope and total mean no flags changed. Record the counts and stage names in `recipe.json`, replacing the flag-array hash comparison as the source of the flag-change decision. Verify executed template commands do not unflag or restore flags. Equal counts are not sufficient if flags can be removed or restored. Missing summaries, mismatched scopes or unexpected count decreases mean unknown, not unchanged.

Reuse the verified original metrics only when there is no recorded calibration application, all relevant flagging stages are unchanged (or explicitly skipped), and the recipe guarantees unchanged weights and sampling. The installed self-calibration application uses `calwt=False`. If flags were added, evaluate DATA even without applied calibration and rebuild the dirty reference with the output flags. Keep the recipe-specific dirty reference when calibration changes flags too. Flagging summaries do not establish that weights or sampling stayed unchanged.

Validation before use: exercise one accepted correction, one no-application/no-new-flags case, and one flagging-only case. Confirm the first uses the recorded corrected column, the second reuses before metrics, and the third is re-imaged. Missing or ambiguous bookkeeping must never silently become “unchanged”.

## Regeneration validation is opt-in

[USER] 2026-11-10. Disable regeneration hashes and reproduction checks by default. This supersedes the mandatory regeneration verification and default representative reproduction checks described above. Implemented 2026-11-10.

- Add `--verify-regeneration` (default False) to enable the regeneration audit in `casa_regen`: noiseless DATA hash, nominal-noise difference hash, paired-noise hash and comparisons with the archived case, together with the associated provenance, case-parameter and gain-consistency checks. When disabled, skip computing these audit hashes as well as comparing them. Propagate the option to noise-generation helpers so they do not compute unused audit hashes internally.
- Change the existing `--reproduce` default from `representative` to `none`. Explicit `--reproduce representative` (or a case selection) enables before-calibration re-imaging and comparison with archived eC/eD. This is independent of `--verify-regeneration`.
- To enable both checks for a pilot, supply `--verify-regeneration --reproduce representative` when creating its plan. Persist both settings in `plan.json` and pass them to the execution stages.

Keep the original saved seeds, source parameters and paired-noise generation unchanged. Disabling verification changes validation cost, not the generated experiment. Record checks as disabled or not performed, never as passed or verified. This also supersedes “verified original metrics” in the reuse rule above when validation is disabled (reuse the archived baseline under the recorded reproducibility assumption).

These switches concern regeneration/reproduction validation. Continue using pipeline calibration-application records and flagging summaries to select and evaluate the output. Keep ordinary input validation and runtime error handling. If `--verify-regeneration` is enabled and a hash check fails, invalidate every before/after comparison that depends on that regenerated case. Likewise, if an enabled reproduction check records `DISAGREE`, invalidate the affected comparisons instead of continuing to compare corrected results against the archived baseline. Record the failure reason and exclude those comparisons from recovery statistics and dataset-filtering decisions until the disagreement is resolved. Independent cases may continue. A hash mismatch and reproduction `DISAGREE` are separate failure paths, and both must enforce this rule.

## Recovery criterion and reporting

[USER] 2026-11-10. Define acceptable reconstruction as final recovery error $e_C < 0.05$ (less than 5% relative L2 reconstruction error against the known sky). This supersedes the provisional joint eC/eD threshold and the pending threshold decision above. eD remains a diagnostic, not an additional pass requirement.

- Fixed: $e_C^{before} \ge 0.05$ and $e_C^{after} < 0.05$.
- Already acceptable: both errors are below 0.05.
- Still unacceptable: both errors are at least 0.05.
- Degraded: $e_C^{before} < 0.05$ and $e_C^{after} \ge 0.05$.

Keep reporting simple. For each recipe, show the outcome counts and median eC before and after on the same valid cases. Retain per-case before/after eC values in the results. List invalid or unavailable comparisons separately. No additional percentile, spread or auxiliary-metric summaries are required.

Add a second table alongside the general per-recipe table, grouping each recipe's results by injected corruption combination: amplitude, phase, noise, amplitude+phase, amplitude+noise, phase+noise, and amplitude+phase+noise. For each group, show the number fixed out of initially unacceptable valid cases (and the corresponding percentage), plus median eC before and after on the same valid cases. If no cases were initially unacceptable, show the fixed percentage as not applicable. Keep uncorrupted controls separate.

## Dirty-only reference and metric timing

[USER] 2026-11-10. Implementation requirement (implemented 2026-11-10): in `scripts/vla_pipeline_qa.py`, `casa_image()` currently calls `image_cell(cell / "dirty_reference", ...)` (around line 780). That helper performs full recovery imaging, including CLEAN, although `scripts/dataset_v2_matched_extract.py::extract()` reads only `reference_record["products"]["dirty"]` from this reference. Replace this reference call with dirty-only imaging (zero CLEAN iterations), returning the dirty product needed by extraction. Match the evaluation dirty image's field, channels, grid, cell size, weighting, normalization and other relevant imaging settings. Use the original noiseless visibilities with the recipe output's final flags and weights. Do not CLEAN this reference. Keep CLEAN imaging of the actual recipe output to compute recovery error.

The main comparison is the original input versus the recipe's final output. No additional intermediate before/after-flagging imaging is required.

| Measurement | Data being imaged | Recovery error eC | Dirty error eD |
| :-- | :-- | :-- | :-- |
| Before either recipe | Original corrupted input, before any recipe calibration or additional flagging | Original CLEAN reconstruction against the fixed known sky at the common restoring beam | Original dirty image against its noiseless reference with the original flags and weights |
| After flagging-off recipe | Final recipe output after calibration, with no added recipe flags | Final CLEAN reconstruction against the same known sky at the same common restoring beam | Final dirty image against a noiseless reference with the final weights and unchanged flags |
| After flagging-on recipe | Final recipe output after all calibration and flagging performed by that recipe | Final CLEAN reconstruction using the final flags and weights, against the same known sky at the same common restoring beam | Final dirty image against a noiseless reference with those same final flags and weights |

For eC, retain the existing fixed evaluation grid, region, restoring beam and known-sky normalization across before/after comparisons. For eD, use the existing relative L2 definition against the corresponding noiseless dirty reference (including that reference's norm in the denominator). Reuse the original dirty reference when flags and weights are unchanged. Rebuild it with dirty-only imaging when they change.

Use final $e_C < 0.05$ to decide acceptable recovery. eD is diagnostic because its reference changes when samples are flagged. A lower eD alone does not establish better recovery or account fully for discarded information. The flagging-on and flagging-off recipes compare the effect of allowing flagging throughout the recipe (including its effect on calibration solutions).

If no calibration is applied but flags change, still image the final data and compute both metrics. If no calibration is applied and flags, weights and sampling are unchanged, reuse the original metrics under the recorded regeneration-validation policy. Missing output or invalid comparisons remain unavailable, not successful recovery.

## Skip re-imaging unchanged recipe outputs

[USER] 2026-11-10. Implementation requirement (implemented 2026-11-10): in `scripts/vla_pipeline_qa.py::unit()`, before launching `--casa-image` for a recipe, inspect the recorded pipeline application results and flagging summaries described above. If no calibration was applied and all relevant flagging stages added no flags (or were explicitly skipped), reuse the archived before metrics instead of re-imaging. This shortcut requires the recipe to preserve weights, sampling and relevant imaging metadata. Establish that from the recipe contract and pipeline bookkeeping, without comparing MS column contents.

Set the after metrics equal to the before metrics and record `evaluation_reused=True` with reason `no calibration applied and no flags changed`. Do not run evaluation CLEAN or dirty imaging, and do not rebuild the dirty reference. Reuse follows the opt-in regeneration-validation policy above (disabled validation is not a passed check).

A `not_applied` disposition alone is insufficient. If flagging changed the data, compute both final metrics. If calibration was applied, evaluate its output even if the correction might be numerically small. Missing or inconsistent pipeline bookkeeping cannot qualify an output for reuse. Explicitly failed validation still invalidates the comparison.

## Native image diagnostics are opt-in

[USER] 2026-11-10. Implementation requirement (implemented 2026-11-10): add `--native-diagnostics` (default False). Persist it in `plan.json` and pass it to `recipe_b()` in `scripts/vla_pipeline_qa.py`.

When disabled, skip `save_native()` entirely (currently called around lines 639–646). Do not collect central crops, scan internal image products or compute their whole-image minimum, maximum, sum and RMS. Record native diagnostics as disabled, not failed or missing.

When `--native-diagnostics` is enabled, retain the existing crop/statistics collection for pilot runs or selected cases. The missing recipe identifier is a concrete bug and must be fixed: `casa_recipe()` has a record containing `recipe`, but `recipe_b()` creates a separate local record without that key. Its `record['recipe']` lookup raises `KeyError`, which is caught as `native_crops_error`, preventing diagnostic capture. Pass the recipe identifier explicitly from `casa_recipe()` to `recipe_b()` and use it to construct the diagnostic output path. Verify that enabling native diagnostics saves the crops without this error.

This option controls only extra diagnostic extraction. Keep the pipeline's internal imaging needed for self-calibration, the main eC/eD evaluation, calibration application records, flagging summaries and failure reasons unchanged.

## Configurable self-calibration image size

[USER] 2026-11-10. Implementation requirement (implemented 2026-11-10): add `--selfcal-imsize N` to try different internal self-calibration image dimensions (a square N × N image). When omitted, retain the pipeline's automatic sizing. Persist the setting in `plan.json` and pass an explicit size to `hif_selfcal(hm_imsize=...)` in `recipe_b()` using the pinned task's expected format. Validate the requested size against its supported dimensions. Do not rely only on `hif_checkproductsize(maximsize=...)` to control self-calibration imaging.

For example, run separate plans with `--selfcal-imsize 512` and `--selfcal-imsize 1024`. Keep the cell-size rule unchanged across this comparison and record the actual internal image dimensions and cell size. Confirm that the requested size reaches the self-calibration images. Label each run with its chosen size, since changing the field of view can change the model, noise estimates and accepted calibration solutions. This supersedes the earlier prohibition on reducing B's internal image size when an explicit size is requested.

This argument affects only the internal images used to obtain and assess self-calibration solutions. Keep the Dataset v2 evaluation grid, field of view, dimensions, cell size, restoring beam and evaluation region unchanged. Compute final eC/eD by re-imaging the recipe output on that original evaluation grid. The noiseless dirty reference uses the same evaluation grid and the recipe's final flags and weights.

## Configurable self-calibration masking

[USER] 2026-11-10. Implementation requirement (implemented 2026-11-10): add `--selfcal-masking {auto,center}` (default `auto`). Persist the selection in `plan.json` and label the recipe results with it.

- `auto`: leave `hif_selfcal`'s user mask unset and retain its automatic masking.
- `center`: reuse `scripts.imaging.config.central_circle_mask(imsize, beam_major_arcsec, diameter_beams)`. Use the existing `DEFAULT_MASK_NBEAMS` rule (currently diameter 6 beam widths, radius 3). Generate the region for the actual internal self-calibration grid, using a fixed pre-selfcal reference beam for each source so the region is consistent across its cases and iterations. Supply it through `hif_selfcal(usermask={field_name: mask})`, using a CASA-compatible region file if required by the imaging calls. Preserve its angular size when internal image dimensions change. Do not reuse pixel coordinates from a different grid or supply the known source flux.

Version support: the installed pipeline 2025.1.0.36 already has the required code path, so center masking should work with that version. The same path was checked in VLA pipeline 2026.2.1.55. In `hif/tasks/selfcal/selfcal.py`, the field-keyed `usermask` becomes `sc_usermask`. In `hif/heuristics/auto_selfcal/auto_selfcal.py`, it is passed into initial CLEAN, the iterative self-calibration calls and final imaging. The imaging wrapper selects `usemask='user'` when a mask is supplied. The comment saying the mask is only used for dirty imaging is stale. The task documentation's “not implemented” label also does not reflect this code path. This establishes support in the checked versions, not the earliest release that introduced it.

Before production, verify on a small run that the supplied central region is used in initial, iterative and final self-calibration imaging. Check actual mask coverage and recorded imaging arguments. A requested center mask must not silently fall back to automasking. No pipeline upgrade or internal patch is expected to be necessary, subject to this runtime check.

This option changes only internal self-calibration masking. Keep the existing common evaluation imaging and eC/eD definitions unchanged. Center masking supplies approximate source-location information, so report it as a distinct recipe from automasking.

Source check: [pipeline 2026.2.1.55 self-calibration implementation](https://open-bitbucket.nrao.edu/projects/PIPE/repos/pipeline/browse/pipeline/hif/heuristics/auto_selfcal/auto_selfcal.py?at=refs/tags/2026.2.1.55). Installed 2025.1.0.36 code was inspected locally.

## Implementation notes (2026-11-10)

Code: `scripts/vla_pipeline_qa.py`, `scripts/recovery_products.py` (`image_cell.dirty_only`), `scripts/injection_bounds_pilot.py` (`add_paired_noise(audit=...)`, default unchanged for every other caller) and `scripts/vla_selfcal_mask_report.py`. Plans are now `schema: 2` and record `verify_regeneration`, `reproduce`, `options` (`native_diagnostics`, `selfcal_imsize`, `selfcal_masking`) and a `variant` label (e.g. `imsize=512, masking=center`) that is copied into every result.

- Output selection (B): `recipe_b()` unwraps the `SelfcalResults`, collects `r.applied -> calapp.calto` from `applycal_result_contline` (deduplicated by MS, field, SPW and intent), resolves the field through `ms.get_fields(task_arg=..., intent=...)` and reads the registered column with `ms.get_data_column(SELFCAL_CONTLINE_SCIENCE or SELFCAL_CONT_SCIENCE, ...)`. The list is stored as `applications` in `recipe.json`. Unresolvable fields, a field other than the target, a missing `CORRECTED_DATA` registration or applications to more than one MS give `runtime_failure` ("inconsistent calibration application records"). The MS scan and the `CORRECTED_DATA != DATA` test are removed.
- Flag bookkeeping (B): `flag_stages` holds one entry per stage (`hifv_flagtargetsdata` before/template per MS, `hif_selfcal applycal` before/applycal per applycal result, or `skipped`). Status is `unchanged`, `added` (with the count) or `unknown` (missing summary, different totals, a decrease, or template commands containing `unflag`/`restore`). `flagging_off_violated` and `no_usable_output` now come from these summaries. `contfile_present` records whether a `cont.dat` could trigger hif_selfcal's temporary line flagging (restored by the task itself).
- Evaluation decision (B), stored as `evaluation_decision`. Reuse (no imaging, after = before, `evaluation_reused=True`) only when there is no application, no `added` or `unknown` stage and no applied table with `calwt=True`. Otherwise the output is split from the recorded MS and column (DATA when nothing was applied) and imaged. The dirty reference is the source's own when calibration was applied with unchanged flags, and is rebuilt otherwise. No MS columns are hashed for B, and the old post-recipe `flag_stats`/`table_hash`/`same_rows` pass runs for A only (A is our own `applycal` and keeps column-based detection).
- Dirty-only reference: `image_cell.dirty_only()` runs one `tclean` with `niter=0`, built from the same `_direct_base_parameters`, fixed grid, restoring beam and `pblimit` as the dirty step of the evaluation imaging, and exports only `dirty.fits.gz`. `casa_image` takes a fourth argument (`auto` for A and reproduction, `reuse`/`rebuild` from B bookkeeping). The row check before rebuilding is kept.
- Validation: with `--verify-regeneration` off, `casa_regen` computes no hashes and makes no archived comparisons, and records `verification.status = "disabled"`. When on, a mismatch is recorded as `FAILED` instead of raising. A failed audit or a reproduction that is not `agree` makes `unit()` write every recipe of that case as `status: invalid` without running the recipes (saves the pipeline time), and the case is excluded from all counts.
- Center mask: the region is written as a CRTF file in world coordinates at the field phase centre, `circle[[RA, Dec], r]` with $r = 0.5 \times$ `DEFAULT_MASK_NBEAMS` $\times$ the major axis of the source's matched-v2 restoring beam (`recovery/reference.json`). This uses the `central_circle_mask` rule but not its pixel string, because with automatic sizing the internal grid is only known inside hif_selfcal, and world coordinates keep the region independent of `hm_imsize`. Runtime check: `mask_usage` counts `usemask=` values in the CASA log, and `center_mask_fallback=True` is recorded if no user mask was seen or any automasked tclean ran.
- Image size: `--selfcal-imsize N` is validated (even, factors 2, 3, 5, 7 only) at plan time and passed as `hm_imsize=[N, N]`. The internal imsize/cell from the hif_selfcal targets are kept in `selfcal_result.targets` (list values are now retained).
- Report: outcome classes use eC < 0.05 (`fixed`, `already_ok`, `still_bad`, `degraded`). The per-recipe table shows dispositions, reuse count, outcome counts and median eC before/after. The second table groups by injected corruption with fixed / initially unacceptable (%), controls separate. Invalid and unavailable comparisons are listed separately and excluded.
- `hifv_flagtargetsdata` without a template file runs only the `before` summary. Its executed command list then contains no flag command, so the stage is recorded as `unchanged` ("no flag commands executed (no template file)"), established from the commands rather than from a missing summary. Pipeline task results come back as a `ResultsList` (iterable, not a Python list), which `unwrap()` handles.

Local checks (2026-11-10, source 0449+113, pipeline 2025.1.0.36, `--selfcal-imsize 512`):

- `runs/vla-pipeline-qa-B-fixes-test-20261110` (control + phase case, center mask, audit and reproduction on, native diagnostics on): audit `passed` for both, reproduction `agree`, all 4 recipes `applied`, `mask_usage` only `user` (no fallback), crops saved without error, application records resolved to `pipe_in.ms:CORRECTED_DATA` with no problems. Phase case flagging_on: hif_selfcal applycal added 24,244 flags, the dirty reference was rebuilt dirty-only, eC 0.034 → 0.006 (fixed).
- `runs/vla-pipeline-qa-B-fixes-test2-20261110` (control, automasking): audit `disabled`, reproduction `not performed`, the template-less flagtargetsdata stage `unchanged`. At 512 px the automask found a region and the control was self-calibrated in both recipes (it was not at the pipeline's own 7200 px). So the reuse path was not exercised in a real run yet.
- Runtime: 2–4 min per B recipe at 512 px, against about 18 min per recipe at the pipeline's own size on the Mac. About 7–9 min per case in total, including regeneration and evaluation imaging.
- Flagging-off amplitude results require investigation before scientific use. The source/log review below supersedes the earlier speculative explanation involving flagged solutions or polarization normalization.


## Review of local results and amplitude-scale failure (2026-11-10)

The new plumbing runs, but these tests do not establish that the flagging-off recipe is scientifically valid. Both affected cases start below the chosen 0.05 threshold, so they are degraded controls/baselines, not failed recoveries of initially unacceptable examples. The flagging-on phase result is improved, not exactly zero. The original center-mask control does not show the amplitude anomaly because only a phase table was finally applied.

| Run and case | Flagging | Before eC | After eC | Interpretation |
| :-- | :-- | :-- | :-- | :-- |
| Test 1, center mask, control | off | 0.000189 | 0.000193 | Already acceptable, phase-only final application |
| Test 1, center mask, control | on | 0.000189 | 0.000615 | Already acceptable |
| Test 1, center mask, phase | off | 0.034413 | 0.412835 | Degraded, amplitude table applied |
| Test 1, center mask, phase | on | 0.034413 | 0.005966 | Improved and already acceptable, 24,244 flags added at final application |
| Test 2, automask, control | off | 0.000189 | 0.412824 | Degraded, amplitude table applied |
| Test 2, automask, control | on | 0.000189 | 0.000615 | Already acceptable |

Sources: `runs/vla-pipeline-qa-B-fixes-test-20261110/results/` and `runs/vla-pipeline-qa-B-fixes-test2-20261110/results/`. These are six recipe outputs from one source, not a general success-rate estimate. Test 1's target-flagging stage was recorded as unknown by the earlier wrapper-handling code. Test 2 confirms the repaired bookkeeping for the no-template case. Successful audit, reproduction and saved native diagnostics in test 1 support those individual changes. The real no-application reuse branch still needs a case the pipeline skips.

### Leading diagnosis: calonly skips writing the CLEAN model

Confirmed by inspecting the installed pipeline source and saved logs:

- In `pipeline/hif/heuristics/auto_selfcal/auto_selfcal.py::run_selfcal`, the model-prediction call is guarded by `if applymode == "calflag"` (around lines 1725–1736). It writes the current CLEAN model with `savemodel='modelcolumn'` before gain solving.
- The loop uses `np.unique([requested_applymode, 'calonly'])`. Explicitly requesting `calonly` therefore never enters that model-writing branch. Ordinary imaging calls use `savemodel='none'`.
- All saved flagging-off logs have zero model-prediction calls. Flagging-on logs contain them (seven in test 1's phase case and two in the controls). The experiment intentionally starts with no MODEL_DATA or CORRECTED_DATA column.
- The calonly amplitude solve uses `solnorm=False`. In the affected logs, the source peak rises from about 707.68 mJy/beam to about 1000 mJy/beam immediately after the first amplitude round, inside the pipeline. The final application and our evaluation therefore inherit an already shifted scale.

CASA assumes a 1 Jy point-source model when no model is defined ([NRAO self-calibration explanation](https://science.nrao.edu/science/meetings/2021/vla-data-reduction/presentations/Selfcal_NRAO_DRW_2021.pdf)). The missing model-write path is consequently the leading explanation: amplitude calibration fits the data to the default model instead of its reconstructed source. For the control's true flux 0.707660377 Jy, scaling to 1 Jy predicts fractional excess $1/0.707660377-1 \approx 0.413107$. The measured reconstructed fluxes are 0.999800–0.999807 Jy, consistent with the measured eC near 0.41283. The proximity to $\sqrt{2}-1$ is not evidence of a polarization-normalization bug.

This diagnosis is strongly supported by source and logs, but the temporary MSes and calibration tables were deleted. The actual model seen by gaincal has not been inspected and a corrected rerun has not yet been performed. Do not label the exact runtime cause experimentally confirmed. The log message about calwt=True is a generic message in `unflag_failed_antennas`, not evidence that weights were changed here. The application records specify calwt=False.

### Consequence and next verification

Treat the affected flagging-off amplitude outputs as diagnostic failures of the current recipe implementation, not evidence that Dataset v2 corruptions cannot be corrected or that flagging is necessary. Preserve the recorded values but do not use those outputs to filter the dataset or compare scientific recovery rates until this is resolved. Other tested engineering changes remain useful, and the flagging-on outputs remain pilot measurements rather than proof of general validity.

The targeted correction to test is ensuring that every attempted gain solve has the current reconstructed CLEAN model predicted into the MS, even when the requested apply mode is calonly. Use the reconstructed model, not the true injected sky. Do not compensate by dividing the output flux by sqrt(2), injecting a known flux model or disabling amplitude calibration. Merely enabling gain normalization could hide a missing-model error.

Run one isolated control with work products retained and inspect the model immediately before the amplitude solve, the resulting gains and the final recovered flux. Compare the unmodified and corrected model-write paths with identical input and masking, then repeat the phase case. No pipeline installation or recipe code was changed by this review. Also note that the internal calonly heuristic changes solver settings and can issue internal applycal calls with calflag while restoring temporary flags. The current flagging-off promise concerns the final output flags, not the absence of every internal flagging operation.

### Implemented correction: calonly model-write fix (2026-11-10)

Code (`scripts/vla_pipeline_qa.py`): `patch_calonly_model_write()` runs inside the CASA pipeline process of a B flagging_off recipe, before `hif_selfcal`. It rebuilds `SelfcalHeuristics.run_selfcal` from the installed source with the single guard `if applymode == "calflag":` (the model-write branch) replaced by `if applymode == "calflag" or applycal_mode[band][target][iteration] == "calonly":`. The installation is not modified. The rebuilt method keeps the module globals and the installed file's line numbers. A requested calflag is unchanged (its calonly fallback reuses the model written earlier in the same iteration). If the guard is not found exactly once, the recipe fails rather than running unpatched. The model written is the pipeline's own reconstructed CLEAN model, not the injected sky, and gain normalization is unchanged.

- Default on for flagging_off. `--no-calonly-model-fix` reproduces the unmodified pipeline for comparison (labelled in the variant). Each record has `calonly_model_fix` and the recipe modification label includes "calonly model-write fix".
- With `--native-diagnostics`, every gaincal call made by hif_selfcal is logged in `solve_models`: calmode, solnorm, solint, the median |MODEL_DATA| over unflagged parallel-hand samples just before the solve, and the median/min/max solved gain amplitude. The pipeline's gaincal JobRequest factory is wrapped, so the calls stay in `casa_commands.log`.
- `--keep-work` keeps the work MSs and calibration tables for inspection.

Verification (`--selfcal-imsize 512`, automasking, flagging_off, work kept, identical input and masking):

| Case | Model-write fix | Model before solves | Amplitude gain (median) | Final tables | eC before → after | Flux error after |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| control | off | no MODEL_DATA column | 0.8412 | inf_EB_0_p, inf_1_p, inf_ap_6_ap | 0.0002 → 0.4128 | +0.4128 |
| control | on | model written | no amplitude solve | inf_EB_0_p | 0.0002 → 0.0006 | 0.0000 |
| phase | off | no MODEL_DATA column | 0.8412 | inf_EB_0_p, inf_1_p, inf_ap_6_ap | 0.034 → 0.4128 | +0.4128 |
| phase | on | model written | 1.0000 | inf_EB_0_p, 15.00s_3_p, inf_ap_6_ap | 0.034 → 0.0060 | +0.0002 |

Runs: `runs/vla-pipeline-qa-B-calonly-nofix-20261110` and `runs/vla-pipeline-qa-B-calonly-fix-20261110`. The unmodified amplitude gains equal $\sqrt{0.7077} = 0.8412$, which is exactly the solution of the data against a 1 Jy default model. Applying them scales the source by $1/0.7077 = 1.413$. This confirms the diagnosis above experimentally. The kept self-calibration MS of the fixed control holds a Stokes I model in RR and LL (median 0.696 Jy against the true 0.708 Jy, cross-hands zero). The first fixed run logged 0.0 for the model because its median included the zero cross-hands. That diagnostic now uses the parallel hands only. With the fix, the flagging_off phase result (eC 0.0060) matches flagging_on (0.0060). The earlier flagging_off results in `runs/vla-pipeline-qa-B-fixes-test*-20261110` are superseded and must not be used.

Rerun with the corrected diagnostic (`runs/vla-pipeline-qa-B-calonly-fix-model-20261110`, phase case, fix on): the model before each solve grows with the CLEAN depth of each solint, 0.655 Jy (inf_EB) → 0.697 (inf) → 0.706 (48 s) → 0.7077 (15 s, int). It is 0.7077 Jy immediately before both amplitude solves (true flux 0.70766 Jy), with median amplitude gains 0.99999 and 1.00004. The result is identical to the first fixed run (eC 0.034 → 0.0060, flux error +0.0002).

## Validation checks (2026-11-11)

Two test layers. `tests/test_vla_pipeline_qa.py` (unittest, no CASA, 18 tests) covers the pure logic: flag stages (unchanged, added, unknown for missing/decreasing/different-scope/malformed summaries, named not positional), the B decision (now the pure function `decide_b()` called by `recipe_b()`), `ResultsList` unwrapping, image-size validation, eC outcome classes, mask-usage counting, variant labels and the calonly fix text. Run with `ml/.venv/bin/python -m unittest tests.test_vla_pipeline_qa`.

`scripts/vla_pipeline_qa_checks.py` runs small pipeline cases concurrently and asserts on them (exit code 1 on any FAIL, results in `ROOT/checks.json`). Run `runs/vla-pipeline-qa-checks-20261110` (`--compare-unfixed`): all three checks PASS.

- `model_fix` (flagging_off, fix on, control + phase, 512 px): the fix is active in the pipeline process, a nonzero model is present before every gain solve, the model before both amplitude solves is 0.7077 Jy (known flux 0.70766 Jy), amplitude gains 0.99999 and 1.00004, flux error after $5 \times 10^{-5}$ (control) and $2.3 \times 10^{-4}$ (phase), eC after 0.0006 and 0.0060. The unmodified pipeline on the same input reproduces the +0.413 offset in both cases.
- `calonly_preserve` (same run, work kept, then deleted): the pipeline records `hifv_flagtargetsdata` skipped and no flags added at the final applycal, no `flagging_off_violated`, calwt False on every applied table. A direct comparison of FLAG, FLAG_ROW, WEIGHT and WEIGHT_SPECTRUM between the input observed.ms and the recipe output finds identical rows and no differing column. So the internal calonly heuristics (temporary flag restores, internal calflag applycal calls) leave the final flags and weights unchanged. The flux scale matches the flagging_on reference within $4 \times 10^{-4}$.
- `reuse` (control at the pipeline's own image size, both recipes): hif_selfcal recorded no application (empty automask), the flag stages are skipped (flagging_off) or unchanged with no template (flagging_on), the decision is reuse, after equals before with `evaluation_reused=True`, and no evaluation imaging or output split happened. About 6.4 min per recipe.

Scope: one source (0449+113), two cases, 512 px internal images except the reuse runs. The checks establish that these code paths behave as intended, not general recovery rates. In the reuse runs no final applycal ran, so only the target-flagging stage contributes bookkeeping, which is correct for that path.


## Running the experiment grid (2026-11-11)

One `scripts/vla_pipeline_qa.py` run holds one experiment and one set of self-calibration options. Both flagging recipes (`flagging_off`, `flagging_on`) are always included. Image size and masking are stored once per plan, so each B combination is its own run. The full grid is 9 runs:

| Run | Experiment | `--selfcal-imsize` | `--selfcal-masking` |
|---|---|---|---|
| A | A: gaincal with the true model | – | – |
| B-256-auto | B: hif_selfcal | 256 | auto |
| B-256-center | B | 256 | center |
| B-512-auto | B | 512 | auto |
| B-512-center | B | 512 | center |
| B-1024-auto | B | 1024 | auto |
| B-1024-center | B | 1024 | center |
| B-orig-auto | B | not set (pipeline's own size, 7200 px for 0449+113) | auto |
| B-orig-center | B | not set | center |

Use the same `--source-run`, `--cases` and `--parallel` in every run, so the cases are paired across variants and the runtimes comparable. Each run gets its own output folder. The calonly model-write fix is on by default for flagging_off; do not pass `--no-calonly-model-fix` in these runs. The expensive optional checks stay off by default (`--verify-regeneration`, `--reproduce`, `--native-diagnostics`, `--keep-work`, `--model`).

`--cases representative` picks, for every source in the source plan, its control plus one case per corruption type (amp, phase, noise and their mixtures) of the first recipe. `representative:N` limits this to N sources evenly spread in nominal source S/N; N counts sources, not cases. The grid uses `representative:3`: 3 sources × 8 cases (control, amp, phase, noise, amp+phase, amp+noise, phase+noise, amp+phase+noise) = 24 cases per run on a source run with at least 3 sources. The smoke run has a single source (0449+113), so there it gives 8 cases (checked with `--plan`). For a fixed small set, pass comma-separated case ids instead.

The block uses Bash syntax (functions and arrays). The default macOS shell is zsh, so start Bash first.

```bash
bash
cd /Users/u1528314/Documents/radioastro-ml   # repository root
set -euo pipefail

qa() { bin/run ml scripts/vla_pipeline_qa.py "$@"; }

SRC=runs/dataset-v2-matched-smoke-20261105   # source run (read only)
CASES=representative:3                         # 3 sources spread in S/N, 8 cases each (see note above)
PAR=2                                          # cases run concurrently; keep fixed across runs
OUT=runs/vla-pipeline-qa-grid-$(date +%Y%m%d)

# Plan: A, then B for 4 image sizes x 2 maskings
qa --output "$OUT-A" --plan --source-run "$SRC" --experiment A --cases "$CASES"
for size in 256 512 1024 orig; do
  for mask in auto center; do
    opts=(--selfcal-masking "$mask")
    if [[ "$size" != orig ]]; then
      opts+=(--selfcal-imsize "$size")
    fi
    qa --output "$OUT-B-$size-$mask" --plan --source-run "$SRC" --experiment B --cases "$CASES" "${opts[@]}"
  done
done

# Execute and report in this order: cheapest first, the pipeline's own image size last
runs=(
  "$OUT-A"
  "$OUT-B-256-auto" "$OUT-B-256-center"
  "$OUT-B-512-auto" "$OUT-B-512-center"
  "$OUT-B-1024-auto" "$OUT-B-1024-center"
  "$OUT-B-orig-auto" "$OUT-B-orig-center"
)
for run in "${runs[@]}"; do
  qa --output "$run" --execute --parallel "$PAR" || echo "WARNING: crashed cases in $run, see $run/logs" >&2
  qa --output "$run" --report
done

# One combined report over all runs
bin/run ml scripts/vla_pipeline_qa_compare.py --output "$OUT-compare" "${runs[@]}"
```

Pipeline weblog (2026-11-11): B now calls `h_init(weblog=False)`, so the pipeline no longer renders its HTML weblog (plotms/matplotlib summary plots) after every task. Nothing in this experiment reads it. Local check on one 256 px center-mask case: recipe 156 → 121 s, case 252 → 201 s, eC/eD identical. `--pipeline-weblog` (B only, stored in `plan.json` options and `recipe_record.pipeline_weblog`) restores it. Plans made before this change also run without it.

Thread cap (2026-11-11): uncapped CASA sizes its OpenMP/BLAS thread pools to every CPU of the node, not the job's share. On CHPC, 8 parallel cases then ran ~1400 threads on 32 CPU threads and self-cal was ~20x slower (iowait ~0; local disk vs NFS made no difference). Now `bin/run` defaults `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `NUMEXPR_NUM_THREADS` to the job's CPUs inside Slurm, and `--execute` gives each case CPUs // `--parallel` (Slurm cpuset, or `SLURM_CPUS_PER_TASK` if the cpuset is unrestricted). Values you set yourself are kept. The value is printed by `--execute` and stored in `execute.json`. Tested on CHPC: 8 cases × 4 threads on 32 CPU threads finished in 6 min at 256 px.

Runtime and resuming:

- There is no time limit on the CASA subprocesses. Disabling the optional checks does not bound self-calibration time. The `orig` variants are the expensive ones (the pipeline's own image size took about 18 min per recipe locally), which is why they run last. A stuck case blocks its worker until it is killed by hand or by the job's wall time.
- Recipe failures are recorded in the case results and do not stop `--execute`. A case process that crashes (no `units/<case>.json` written) makes `--execute` exit non-zero after the other cases finish. The loop prints a warning and continues with the report and the next runs instead of stopping the grid under `set -e`.
- `--execute` skips every case that already has `units/<case>.json`. That includes completed cases whose recipes recorded a failure. Re-running `--execute` therefore resumes cases that never finished (for example after a killed job), but does not retry failed recipes. To retry a case, delete its `units/<case>.json` and `results/<case>__*.json` first, then run `--execute` and `--report` again.

On CHPC, submit each `--execute` as a job with `bin/submit ml-cpu scripts/vla_pipeline_qa.py --output <run> --execute --parallel <N>` and match `<N>` to the job's CPUs. This submission path is UNCONFIRMED for this experiment (it starts CASA pipeline subprocesses inside the ML job). The job's wall time is then the only runtime limit.

`scripts/vla_pipeline_qa_compare.py` only reads the run folders. It writes `comparison.html` and `comparison.json`: one row per run variant × recipe with dispositions, eC outcomes (fixed, already ok, still bad, degraded), median eC before → after, the same medians on the cases measured in every row (paired), fixed counts by corruption type and median recipe/case runtime. B flagging_off rows without the calonly fix are greyed out as superseded.

## Requested report redesign and My Criteria (2026-11-11)

**Historical v3 specification:** the 2026-11-12 v4 update below supersedes the combined outcome labels for the new expectation-group summaries. Retain the existing overall summary and legacy My Criteria for continuity; do not confuse them with the new independent Pipeline, Recovery and Image outcomes.

[USER] Specification for the report implementation. This section supersedes the old headline `fixed / already ok / still bad / degraded` classification and wide disposition tables. The first report implementation exists, but the corrected category definitions below supersede its original precedence and still require a corresponding code/test update. This edit changes documentation only. Preserve historical results and record a new criteria version when reports are rebuilt.

### Evidence from the synced CHPC reports

Reviewed `reports/runs/vla-pipeline-qa-grid-20261111-1219-compare/comparison.html` and `...-B-512-center/report.html` in the read-only local CHPC mirror. These runs use `dataset-v2-matched-smoke-chpc`, with the supplied control record identifying J0713+4349, not the local 0449+113 source.

The 512-center report has eight cases per flagging recipe, seven applications and one no-application control. Its current threshold counts are four “already ok” and four “still bad”. They obscure the intended question: phase eC improves about 0.035 to 0.006, phase+noise about 0.116 to 0.088, and the control is unchanged. The current rule treats all noise-bearing cases as unsuccessful because their total eC exceeds 0.05. These displayed rounded numbers are illustrative, not sufficient to calculate new labels.

The comparison also includes partial runs, and A flagging_on has eight result records but only four measured outputs. All planned cases must remain visible in coverage accounting. Missing metrics must not silently disappear from counts or be called refusals. The reported 512-center median recipe times are about 63.6 and 59.1 minutes (off/on), much longer than local pilot estimates. Report measured CHPC runtime rather than substituting local timing.

### Simple labels, with the explanation in Description

Use a short **Pipeline action** label per case: **Applied**, **Left unchanged**, **Could not start**, or **Error**. Applied means final correction tables were actually applied. Left unchanged means a completed decision retained no correction. Could not start means an explicit prerequisite prevented solving (e.g. empty model or insufficient estimated S/N). Error means a runtime or unsupported-input problem. If the evidence cannot distinguish these, show **Unknown**. Flag changes must still be stated in Description even if no calibration was applied.

[USER] Put the explanation in **Description**, separate from **My Criteria**. Interpret “description folder” as a per-case Description field with expandable details and a linked `descriptions/` directory of retained JSON/text evidence. Keep the short explanation directly visible, not accessible only on CHPC. It should say what was tried, what was skipped, and why, using plain language. Example: “Tried phase correction. The first interval slightly reduced S/N and was retained provisionally. The next interval failed the S/N checks, so the first correction was also discarded. Amplitude correction was not reached. No correction applied.”

Preserve native `sc_lib` fields before cleanup: `Stop_Reason`, `SC_success`, `final_solint`, `inf_EB_SNR_decrease`, per-MS/per-interval `Pass`, `Fail_Reason`, relevant before/after S/N, near-field S/N, RMS and beam metrics, and final tables. Include sub-field decisions where present. Save planned versus attempted versus retained intervals separately. The current scalar-only `summarize_selfcal()` drops this nested evidence. Log excerpts must retain final decisions and explicit reasons instead of only the first 12 lines. Preserve ordered events, since a provisional pass can later be revoked. Prefer structured fields and label log-derived interpretations as such. Never infer that an interval ran merely because it appears in `sc_solints`.

For the installed local pipeline, the explicit rollback rule revokes an `inf_EB` solution that reduced S/N if no later interval succeeds. Verify the CHPC version before assigning that specific explanation there. “No accepted improvement” is a pipeline decision. “Correctly preserved” is our evaluation, not a claim that the pipeline knew the injected truth. Empty model does not necessarily mean automasking caused it, particularly with a user mask. Attribute the cause only when supported.

### My Criteria: evaluate removable gain damage, not total noise

[USER] Confirmed v3 categories (2026-11-12): **preserved**, **solved**, **improved**, **degraded**, **blocked**, **rejected**, **unchanged**. Blocked means a prerequisite prevented correction trials. Rejected means trials ran but no correction was retained on a case needing improvement. These replace the ambiguous refused label. Thermal noise is not a gain corruption to be solved. A control or pure-noise case left unchanged can be preserved even when its eC is above 0.05. The requested 0.05 tolerance is an absolute eC difference, not a 5% relative reduction and not a dirty-error threshold.

Implementation interpretation of the requested damage-based comparison:

- Let `before` and `after` be the original and post-recipe eC, measured by the common evaluation procedure.
- Let `reference` be eC of the matched source case with **both amplitude and phase injections removed**, retaining the same source, noise seed, noise multiplier, and evaluation settings. For gain-only cases this is the nominal-noise control. For gain+noise cases this is the matched noise-only case. Use the archived unprocessed counterpart, not a different realization or the recipe-processed noise case.
- Joint gain damage is `before - reference`. Remaining excess is `after - reference`. Reduction is `before - after`. Define the acceptable boundary as `boundary = reference + 0.05`. Solved requires starting outside this boundary and ending inside it with measurable improvement, not merely ending inside it after applying calibration.
- Match through source-plan recipe/slot/mask identities and verify the counterpart parameters. The matched-v2 masks retain noise with `mask & 4`. Do not approximate joint damage by `d_amp + d_phase`: each stored damage removes just one corruption in the original context, so interactions make that sum invalid. Do not use ML-predicted damage when measured counterparts exist. Retain signed damage and flag zero/negative joint damage rather than silently replacing it with a positive value.
- This reference operationalizes the user's criterion. It is not a proven physically attainable lower bound: gains act on signal before noise injection, so amplitude inversion can change the output noise. Record that limitation in the report help text. Meeting the criterion means meeting this benchmark, not proving the true antenna gains were recovered.

**Corrected classification precedence (user-confirmed, supersedes the earlier definitions):**

Use `change = before - after` and `boundary = reference + 0.05`. The tolerance **0.05 defines acceptable remaining gain damage**. A separate **epsilon defines meaningful change**, using unrounded metrics. The current code's `epsilon = 0.005` remains provisional, not user-approved or established as numerical repeatability. Record its value and justify it before using counts for science. Do not use 0.05 as the improvement/degradation tolerance.

1. **Accounting first:** incomplete execution, runtime errors, invalid/nonfinite measurements, or missing matched references are **pending**, **error**, or **unavailable**, not scientific categories. A missing or ambiguous pipeline decision must not be invented as a rejection.
2. **Blocked:** an explicit prerequisite prevented correction trials (e.g. empty initial model or insufficient initial S/N), regardless of whether the input was already acceptable. Check this before all metric outcome labels. A runtime failure remains error, not blocked. A later empty model after evaluated trials is not evidence that processing could not start.
3. **Degraded:** `change < -epsilon`. This takes precedence even if the result remains inside the acceptable boundary.
4. **Preserved:** `before <= boundary` and `abs(change) <= epsilon`. The case was already acceptable and did not meaningfully change. This applies whether the pipeline did nothing or applied a correction with negligible effect, and whether the case is a control, pure noise, or a gain-corrupted case already within tolerance. Do not require `evaluation_reused=True`. Requires evidence of an applied correction or evaluated correction trials. An empty-model block is blocked, never preserved. Missing decision evidence is unavailable, not proof of a valid no-op.
5. **Solved:** amplitude/phase corruption is present, `before > boundary`, `after <= boundary`, `change > epsilon`, and a correction was actually applied. This is a demonstrated transition from unacceptable to acceptable remaining gain damage. A case already inside the boundary is **never solved**, even if calibration ran. A tiny crossing of the boundary with `abs(change) <= epsilon` is not evidence of a solution.
6. **Improved:** `change > epsilon` and the solved condition is not met. This includes measurable improvement to an already-acceptable case. For noise-only cases, describe this as improved image error, not removal of thermal noise. A measured improvement from flagging alone may be improved, but must not be described as successful gain correction.
7. **Rejected:** `before > boundary`, no meaningful improvement or degradation, and the pipeline evaluated correction trials but rejected them without applying one. Description records the actual trial rejection. Initial insufficient S/N and empty model instead belong to blocked. An already-acceptable case left unchanged is preserved, not rejected.
8. **Unchanged:** `before > boundary`, correction was applied, and `abs(change) <= epsilon`. Processing ran but did not meaningfully improve the case. This category is now confirmed, not proposed. No-effect processing of an already-acceptable control or pure-noise case belongs to preserved only after a valid processing decision.

For a remaining case with an unknown action and no measurable change, show unavailable with “cannot distinguish rejected from unchanged”, not a guessed category. The above scientific categories describe the metric outcome. Pipeline action and Description separately state whether correction ran, was rejected, or could not start.

Examples (all values illustrative, `reference = 0.10`, hence `boundary = 0.15`, and provisional `epsilon = 0.005`):

| Before → after | Pipeline action | My Criteria | Why |
| :-- | :-- | :-- | :-- |
| 0.12 → 0.121 | Applied or evaluated trials rejected | preserved | Already acceptable, negligible change |
| 0.12 → 0.12 | Empty initial model | blocked | No correction trial was possible |
| 0.12 → 0.10 | Applied | improved | Already acceptable, but measurably better |
| 0.20 → 0.14 | Applied | solved | Crossed into acceptable range with meaningful improvement |
| 0.20 → 0.17 | Applied | improved | Better, but still outside the boundary |
| 0.12 → 0.14 | Applied | degraded | Meaningfully worse despite remaining acceptable |
| 0.20 → 0.20 | Trials evaluated and rejected | rejected | Needed improvement, no correction applied |
| 0.20 → 0.201 | Applied | unchanged | Needed improvement, processing had negligible benefit |
| 0.151 → 0.149 | Applied | unchanged | Crossing was smaller than epsilon |

“Preserved” means the already-acceptable metric was preserved within epsilon, not that every visibility, flag, or weight is identical. Describe actual input preservation only when application/flags/weights evidence supports it. Cases with no usable final data remain unavailable. Keep data loss visible even when scalar criteria pass. Known source truth is used only for evaluation, never to select the tested recipe's next action.

**Required behavior in code and reports (criteria v3):** remove the rule that any applied gain correction with `after <= reference + 0.05` is solved. Replace the no-gain/reused-only preservation check with the already-acceptable/no-meaningful-change rule above. Update category tests, report help text, counts, and criteria version together. Remove “unchanged (proposed)” from badges and legends. Recompute historical labels from existing measurements without rerunning calibration. Calibration application by itself earns no scientific success label.

### One compact aggregate table, followed by the case table

[USER] The combined report starts with **one table with one row per run configuration and flagging mode**. Example configuration label: `B | 512 px | center | flags off`. Include A, both flagging variants, and all requested B configurations. Do not pool flags off/on or omit configurations with no finished results.

Suggested columns:

| Configuration | Coverage | My Criteria | Runtime |
| :-- | :-- | :-- | :-- |
| B · 512 · center · flags off | 8/8 finished, 8 classified | compact category count chart | median recipe minutes, range, summed recipe hours |

The **My Criteria cell contains a small categorical bar chart**, with categories in the same fixed order, direct counts, and a shared count scale across rows. This is a bar chart of category counts, not a continuous histogram. Do not create a separate table column for every category. Show one shared legend and accessible text/tooltips with full names and counts. Zero categories remain represented. Use the same colors in every chart, badge, filter, and detailed row:

- preserved: teal `#009E73`
- solved: blue `#0072B2`
- improved: light blue `#56B4E9`
- degraded: vermilion `#D55E00`
- blocked: amber `#E69F00`
- rejected: purple `#CC79A7`
- unchanged: gray `#777777`

Always include text as well as color. Coverage reports pending/error/unavailable counts separately in one compact cell so categories plus accounting states reconcile with the planned case count. Partial configurations are visibly marked partial. Counts from unequal case subsets must not be presented as a completed comparison. Offer a common-case view when useful, without concealing missing cases.

Runtime means measured wall time: show median and range per recipe and cumulative recipe-process hours. Do not label summed worker time as elapsed run duration. Show actual elapsed run time separately when timestamps support it. Record concurrency and available resource metadata. Whole-case time includes regeneration, both flagging recipes and evaluation, so do not duplicate it as the cost of each flagging variant.

Below the aggregate table, show the **full per-case table** with configuration, source/case, corruption, Pipeline action, **My Criteria**, eC before/after, matched reference, gain-damage reduction/remaining excess, runtime, and **Description**. Group numeric diagnostics or make them expandable if needed to keep the table readable. Description links to the retained evidence. Include all attempted/planned cases, not only successful measurements. Configuration/category filters should connect the aggregate counts to their exact case rows.

### Implementation and backfill boundaries

This section requests recording/reporting changes, not changes to calibration heuristics or new expensive checks. Extract existing in-memory pipeline decisions and write compact evidence before cleanup. Do not add visibility scans, re-imaging, or regeneration audits simply to populate descriptions. Existing CHPC reports are read-only mirrors. Rebuild at the run source and sync normally. For old runs, recover structured decisions from retained JSON/context or logs where possible. When cleanup removed the evidence, label the reason unknown. Do not rerun science experiments just to fabricate a complete-looking history. The new damage criterion requires the matched case metadata/metrics at the report source, which the HTML-only mirror need not contain.


### Implemented v3 reporting changes (2026-11-12)

Blocked takes precedence over preserved even for a control or noise-only case. Error/unavailable accounting takes precedence over scientific labels. Native sc_lib stop reasons and interval decisions are read before falling back to logs. A “Starting with solint” message alone proves neither a gain solve nor a valid decision. Preserve the distinction between initial prerequisite failure and a later failed attempt after evaluated trials. Unknown decision evidence must remain unknown. Keep QA scoring/rendering exceptions visible as warnings with impact unestablished, rather than automatically dismissing them.

Each aggregate configuration row retains its category-count bars and runtime, and now also has a short Description (counts of blocked, applied, and rejected-trial actions). Show the number initially above the gain-damage boundary and the number with known baseline/reference. This smoke panel has no initially above-boundary cases, so it cannot demonstrate solved outcomes. The synced 20261111-2034 evidence confirms 1024-auto has five initial empty-model blocks and three applications per flagging mode, not seven blocks. Original-size auto has eight blocks. These must not appear as preservation successes.

The category palette retains teal for preserved, blue for solved, light blue for improved, vermilion for degraded, purple for rejected, and gray for unchanged. Amber identifies blocked. Descriptions and category names are present as text, not color alone. Preserve criteria version and provisional epsilon in exports. Calibration logic and numerical tolerances are unchanged by v3. Old report labels can be recomputed from retained evidence without CASA reruns.


## Requested v4 update: expectation groups and independent outcomes (2026-11-12)

[USER] **Specification; implemented 2026-11-12 in the report path (see Implementation notes at the end of this section).** Keep the existing overall configuration summary, then add a second summary table split into the two expectation groups below. Separate what the pipeline did from recovery accuracy and image quality. This supersedes using v3 My Criteria as the sole scientific verdict. Retain its labels in the existing summary/optional case detail for continuity, explicitly marked legacy v3. Version the new scheme independently as v4 and show its thresholds. No calibration, simulation, regeneration, gain solving, or imaging reruns are permitted to implement/backfill this report.

### Expectation groups: fixed before processing

Use the existing validated matched reference: same source, noise realization and noise multiplier, with **both amplitude and phase injections removed**. Define signed joint gain damage `D = eC_before - eC_reference`. Do not sum individual amplitude/phase damages. Group membership uses only the original case and reference, never the recipe outcome, so a case stays in the same group across configurations.

1. **No improvement expected:** uncorrupted controls (nothing injected), noise-only cases, and gain-containing cases with `D < 0`. Negative D means the archived counterpart without gains has worse recovery error; it does not mean a negative eC. Include exact `D == 0` here as an explicit implementation convention: no benchmark gain benefit. Preserve sub-reasons `control`, `noise_only`, `negative_joint_gain_damage`, `zero_joint_gain_damage` in the detail/filter/export.
2. **Improvement expected:** all gain-containing cases with `D > 0`, including amp-only, phase-only, amp+phase, and their noise mixtures. This does **not** require D > 0.05 or D > recovery epsilon: small positive benefit still belongs here, although a measured change may be Similar. Keep before/after acceptance against `reference + 0.05` as a separate diagnostic.

Cases with missing/nonfinite or invalidly matched references must show **Expectation unavailable**, with a separate accounting row; never silently place them in either scientific group. Determine injection presence from verified case parameters/metadata, not the source name. Preserve unrounded signed D and flag values close to zero for interpretation rather than changing their sign through display rounding.

“No improvement expected” means no expected benefit in this matched-reference recovery benchmark, not that RMS or SNR cannot improve. “Improvement expected” is not proof of recoverability by this recipe. The reference is not a physical lower bound: gains act on signal before noise is added, and inverse amplitude correction changes noise. Replace report help-text claims that `eC_solvable` is precisely what perfect correction removes with **joint gain damage / excess over matched reference**.

### Independent Pipeline, Recovery and Image columns

**Pipeline** has four measured outcomes:

- **Applied:** final gain correction retained/applied, even if a later interval was rejected.
- **Blocked:** an explicit prerequisite prevented correction trials (empty initial model, insufficient initial SNR, etc.).
- **Rejected:** trials were evaluated but no correction was retained, regardless of starting eC or expectation group. A provisional pass later rolled back still belongs here.
- **Error:** execution failed. Keep QA/rendering warnings separate unless they actually invalidate execution or measurement.

Use existing structured decision evidence before logs. A “Starting with solint” line alone proves neither a trial nor application. Preserve pending/unknown as accounting states rather than inventing one of the four outcomes. Record flag-only changes separately in Description; do not pretend they are applied gain corrections. An unsupported disposition is an error with its reason.

**Recovery** uses the common-evaluation eC, independently of Pipeline and expectation:

- `delta_C = eC_before - eC_after`.
- **Improved:** delta_C > epsilon_C.
- **Similar:** abs(delta_C) <= epsilon_C.
- **Degraded:** delta_C < -epsilon_C.

Keep the existing absolute `epsilon_C = 0.005` **provisional**, not scientifically validated or user-approved. The 0.05 acceptance boundary is not this change threshold. A blocked case with verified unchanged evaluation can be Recovery Similar; an applied case can also be Similar. Do not let Pipeline precedence overwrite measurable Recovery. Missing/invalid final measurements are unavailable, not Similar; do not use intermediate products from a failed run as its final result.

**Image** uses paired off-source RMS and peak SNR from the common evaluation images, not arbitrary native self-calibration iterations:

- RMS: background standard deviation `sqrt(mean((I - mean(I))**2))`, in Jy/beam, on a fixed off-source region of the restored CLEAN image. Record the mean as well. Exclude source emission, invalid pixels and image edges consistently. Do not compute whole-image RMS including the source.
- SNR: `(source_peak - background_mean) / RMS`, using the maximum within a fixed source aperture. Call this peak image SNR / dynamic range, not integrated-flux significance. Peak and background must come from the same restored image.
- Use the same predeclared source aperture and off-source region before/after; derive them from existing reference masks/geometry, never independently from the resulting automask. Record region provenance, pixel counts and approximate independent beam counts. Require a usable region and positive finite RMS/SNR; otherwise mark Image unavailable with the reason.
- Require comparable units, WCS, restoring beam, weighting and evaluation settings. Check existing metadata. If comparison cannot be supported by retained products, mark unavailable; do not reimage to fix it. Never measure these from the convolved CLEAN **model** alone or from rendered PNGs. Native pipeline SNR/RMS are useful supporting evidence, not substitutes for the paired evaluation metric.

Define benefit-oriented fractional changes:

`r_RMS = (RMS_before - RMS_after) / RMS_before` (positive = better)

`r_SNR = (SNR_after - SNR_before) / SNR_before` (positive = better)

For each, classify improved when r > its epsilon, worse when r < -epsilon, otherwise similar (equality included). **Proposed implementation defaults only:** epsilon_RMS = epsilon_SNR = 0.01 (1% relative). These are unvalidated display tolerances, not significance tests or approved scientific cutoffs. Make them configurable, export them, and label summaries provisional until justified using existing uncertainty/region statistics. Do not launch repeated pipeline runs to choose them. Keep epsilon_C separate because its units and purpose differ.

| RMS direction | SNR direction | Image |
| :-- | :-- | :-- |
| Lower | Higher | Cleaner |
| Lower | Similar | Cleaner |
| Similar | Higher | Cleaner |
| Similar | Similar | Similar |
| Higher | Lower | Worse |
| Higher | Similar | Worse |
| Similar | Lower | Worse |
| Lower | Lower | Mixed |
| Higher | Higher | Mixed |

Directions in this table mean changes exceeding the corresponding tolerance. This explicitly resolves the one-metric-stable case: one improves and neither worsens => Cleaner; one worsens and neither improves => Worse. RMS and SNR have **opposite desirable numeric directions**. Image Cleaner is not proof of correct flux or morphology. Retain before/after flux error against known truth alongside eC. Near-source artefact diagnostics may be shown separately but are not part of this two-metric Image rule.

### Summary layout and exact drill-down

After the existing overall summary, render one additional summary table with two clearly labelled sections, **No improvement expected** first and **Improvement expected** second. Within each section, show one row per configuration/flagging mode; never pool configurations. Include a visible expectation-unavailable accounting row when needed.

| Expectation group | Configuration | Coverage | Pipeline | Recovery | Image | Runtime |
| :-- | :-- | :-- | :-- | :-- | :-- | :-- |
| No improvement expected | B · 256 · center · flags on | planned/finished/available | category count bars | category count bars | category count bars | median/range, recipe-hours |
| Improvement expected | B · 256 · center · flags on | planned/finished/available | category count bars | category count bars | category count bars | median/range, recipe-hours |

Each outcome cell is a compact categorical count chart, **not one table column per category**. Show counts, zeros, text labels/tooltips and consistent category order/colors in every summary, detailed badge and filter. Use dimension-specific legends: Applied blue, Blocked amber, Rejected purple, Error vermilion; Recovery Improved blue, Similar gray, Degraded vermilion; Image Cleaner blue, Similar gray, Worse vermilion, Mixed purple. Use shared count scales across comparable rows within a dimension. Display denominators and missing/pending counts per dimension so missing image products do not silently remove cases from the Pipeline totals. Runtime retains measured median/range and cumulative recipe-hours; elapsed wall time is separate and must cover the whole run, not just its last resume call.

Every bar must filter the full case table by the exact intersection **configuration AND expectation group AND selected dimension/category**. For example, clicking Cleaner in the Improvement expected section selects only `(config=B256-center-on, expectation=improvement_expected, image=cleaner)`, regardless of those rows' Recovery or Pipeline category. Do not map that click to legacy My Criteria improved. Clicking a group or configuration label selects that whole subset. Existing overall-summary/legacy-bar filtering must keep working.

Represent filter state explicitly with `configuration`, `expectation`, `pipeline`, `recovery`, `image` and optional `legacy_criteria`. A summary-bar click replaces previous outcome filters (including legacy) with the clicked subset, so hidden stale filters cannot make the count disagree; provide explicit controls to intersect further. Show active filters, visible/total count and a reset button; scroll to the detail table and support keyboard activation. Clicking any bar must yield exactly its displayed count. Use stable row identities `(run, case_id, recipe)` so cases from different runs are not collapsed.

Detailed rows show expectation + reason/D, Pipeline, Recovery, Image, eC before/after, RMS before/after (Jy/beam), SNR before/after, fractional changes, flux error, runtime, image links and Description/evidence. Keep original inputs, matched reference, legacy acceptance status and decision reasons accessible. Export the same fields and metric provenance so a displayed category is reproducible.

### Implementation plan: existing outputs only

1. Add pure expectation/outcome classifiers to `scripts/vla_pipeline_qa.py`; keep Pipeline, Recovery and Image independent. Extend `scripts/vla_pipeline_qa_compare.py` and the shared single-run report path with the new table, detail fields, legends and filter state. Preserve historical raw results; write new derived/versioned evidence rather than overwriting archived measurements.
2. Inventory existing result JSON, feature vectors, matched-case records and retained FITS/array products at the CHPC run source. The HTML mirror is read-only and may lack these inputs. Existing `residual_rms_jy` is currently derived from `metrics.residual.scaled_mad_jy_per_beam`: it is a **robust residual noise estimate**, not the restored-image RMS defined here. Do not silently relabel it or mix it with restored-image SNR. Existing features may be reused only if estimator, masks, beam and provenance match the v4 definition.
3. Backfill missing RMS, peak and SNR by reading existing restored CLEAN FITS (including `.fits.gz`) or retained equivalent numerical outputs; verify product identity/units before use. The report currently locates `cases/<case>/imaging/clean.fits.gz`; inspect its metadata and record to confirm restored-image semantics. Read masks/metadata already retained. If only compatible residual products exist, expose their metrics separately, not as an undocumented replacement. Cache calculations by product identity, region definition and metric version, processing one pair at a time. Do not load all images at once or add visibility scans.
4. Reuse before metrics as after **only when existing execution/evaluation evidence establishes the final input was unchanged**, including relevant flags/weights. Blocked or Rejected labels alone do not prove that. If files were deleted and no equivalent measurements remain, record unavailable + missing product/reason. Fetching/copying retained outputs from CHPC is allowed; regenerating them is not.
5. Save raw paired measurements, units, source paths/identities, estimator, region definitions, validation status, thresholds, reference identity and classification version in derived JSON/CSV and Description evidence. Build HTML from those records. Use ordinary report/backfill operations only: **no `--execute`, no `--reproduce`, no regeneration audit, no tclean, no CASA self-calibration, no new simulation or experiment run**. No automatic fallback may invoke them. Rebuild at the source and sync the reports normally.
6. Validate with small pure-function/synthetic-array tests and existing saved outputs: negative/zero/positive joint damage, control/noise cases, missing reference, all nine Image combinations, epsilon boundaries, invalid denominators, missing products, blocked-but-changed flags, Applied+Recovery Similar+Image Cleaner, and Recovery Degraded+Image Cleaner. Check summary totals and exact clicked row IDs for each bar/group/config, including missing states and legacy filters. Assert report/backfill paths cannot call execution or imaging. No science reruns for validation.

### Implementation notes (2026-11-12)

[CODE] Report-only; no execution, imaging or regeneration path is called.

- Classifiers: `expectation`, `pipeline_outcome`, `recovery_outcome`, `image_outcome`, `restored_metrics`, `image_pair` in `scripts/vla_pipeline_qa.py` (`V4_VERSION`). Pipeline maps the existing decision evidence: Applied → applied, Could not start → blocked, Left unchanged → rejected, Error → error; anything else stays the accounting state `unknown`.
- Expectation uses the archived before eC of the source case and the validated matched reference; an unavailable reference keeps its reason. `near_zero` flags |D| < 5e-4 (would display as 0.000); the sign is kept.
- Image regions: the source's existing `reference_masks.npz` (written with the reference geometry, never from an automask): off-source = `annulus` (3 beams to border minus 1 beam, valid pixels), source aperture = `source` (true-source ellipse, rho ≤ 1). Before = archived case `cases/<id>/imaging/clean.fits.gz`; after = QA evaluation `cases/<id>/<recipe>/imaging/clean.fits.gz`, or the before image when the QA evaluation was reused (no calibration applied, no flags added). Comparability: both images must carry BUNIT = Jy/beam and finite shape, positive restoring beam, cell and reference pixel/value (missing on both is not a match), and these must agree within relative 1e-6; otherwise unavailable. Before and after SNR must be positive and finite, otherwise unavailable. Weighting/evaluation settings are identical by construction (common evaluation imaging). Measurements cached in `<report>/image_metrics/` by product identity, metric version and tolerances. Exported per case: RMS/mean/peak/SNR before/after, r_RMS, r_SNR, pixel and approximate independent-beam counts, units, metric version.
- epsilon_C = 0.005, epsilon_RMS = epsilon_SNR = 0.01: all PROVISIONAL, exported with the summary and per case. epsilon_RMS/SNR are configurable: `--report --epsilon-rms X --epsilon-snr Y` (also on `vla_pipeline_qa_compare.py` and `ml/pipeline_qa_models.py`).
- Recovery uses the measured evaluation eC directly (`measured_recovery`), so a missing reference makes only Expectation and legacy v3 unavailable.
- Filters carry run identity: every bar selects run AND configuration AND group AND outcome, so identical configuration labels of different runs stay separate; group headings select the group across all configurations. Per-case evidence JSON is written after the image measurements and includes them.
- Elapsed: `--execute` now records each call at its start; the report ends a call that never recorded its finish at its last completed case. Runs executed earlier recorded only finished calls, so their elapsed time can miss killed (preempted/time-limit) calls.
- `ml/pipeline_qa_models.py` (frozen multitask models on QA cases) tabulates expectation group × each v4 dimension against the presence classifier; the v3 table is kept collapsed.


## Requested v5 evaluation setup and implementation (2026-11-16)

[USER] Documentation specification, implementation pending. Separate pipeline evaluation from frozen-model evaluation. Keep all cases, including noise, cancellation and weak corruption. Do not retrain, change dataset membership, rerun calibration, regenerate simulations or reimage to implement this change. Compute new report labels from retained results and image outputs. The supplied reference report is the read-only synced `reports/runs/runs/vla-pipeline-qa-v2-val-256-center-on-20261112-0054/report.html`.

### Definitions and configuration

- Configuration: **B, phase+amplitude self-calibration, 256-pixel internal imaging, center mask, flagging on**, matched-v2 validation cases. Run: `vla-pipeline-qa-v2-val-256-center-on-20261112-0054`. This is target self-calibration on simulated residual corruptions, not the full calibrator-transfer VLA pipeline.
- `before`, `after`: measured eC before and after the recipe. eC is relative L2 error of the recovered CLEAN model convolved to the evaluation beam against known truth.
- `reference`: archived eC with both amplitude and phase injections removed, preserving source, noise realization, noise multiplier and evaluation settings. Validate the match.
- `D = before - reference`: signed joint gain damage. Do not add individual corruption damages to obtain D.
- `change = after - before`: positive means worse recovery. `remaining = after - reference`.
- Use unrounded numbers. Recovery change tolerance = **0.05 absolute eC**. Reference tolerance = **0.05 absolute eC**. Image RMS/SNR tolerances = **5% relative**. These replace 0.005 and 1%. They are chosen practical tolerances, not statistical significance claims.
- Boundary convention: exactly 0.05 change is Similar, exactly 5% image change is Similar, exactly 0.05 above reference is within tolerance. Use strict inequalities for meaningful change. This resolves the informal “0.05+” wording without overlapping classes.

### Initial groups, exclusive and fixed across recipes

Assign each case once using original injection metadata, before and reference, never after or a model prediction. Confirmed precedence (supersedes earlier proposals):

1. **Uncorrupted:** no injected corruption, using the dataset control convention.
2. **Noise only:** only noise injected, at any amount. No eC cutoff.
3. **Cancelling Corruptions:** noise and at least one gain corruption are injected, and **joint gain damage D < 0**. Removing all injected amplitude/phase errors together while keeping noise makes recovery worse. This includes amp+noise, phase+noise and amp+phase+noise. Negative individual damage alone is insufficient. Any negative D qualifies, even if its magnitude is below 0.05.
4. **Small:** remaining gain-containing cases with **0 <= D <= 0.05**.
5. **Improvement expected:** remaining gain-containing cases with **D > 0.05**.

Groups 1–4 have parent No improvement expected. Save both parent and subgroup with their evidence. Gain-only cases with D < 0 are **unexpected negative joint gain damage**, a visible exception accounting bucket pending investigation, not noise cancellation or Small. Missing/invalid required measurements are unavailable. No cases may disappear. Recognize Uncorrupted/Noise only from verified injection metadata even if their metrics are missing, with metric availability recorded separately. Unknown metadata cannot establish a group.

### Required dataset sanity script: negative damage audit

[USER] Write a read-only script, e.g. `scripts/dataset_v2_negative_damage_audit.py`, to check the number and mixture membership of negative ground-truth damage cases before relying on the grouping assumptions. This is an implementation instruction, not a request to run new science experiments.

- Inputs: explicit matched-v2 dataset run paths (train/validation/test as available), archived cases, source plans, damage records and counterpart eC values. Report each split separately and combined without changing split membership or tuning on test outcomes. Deduplicate by dataset identity + case ID, not by report row or per-kind label. Do not silently restrict to representative cases.
- Distinguish **individual damage** `d_k = eC(case) - eC(case with only k removed)` from **joint gain damage** `D = eC(case) - eC(case with all gains removed, same noise)`. Recompute differences from existing matched metrics where available and check stored labels against them. Verify source, seed, noise level and other retained parameters for each counterpart. Do not add individual damages to estimate D.
- Table rows: control, amp, phase, noise, amp+phase, amp+noise, phase+noise, amp+phase+noise, including zero-count rows. Columns: total unique cases, evaluable counts for each damage, unique cases with any negative active-kind damage, negative d_amp count, negative d_phase count, negative d_noise count, negative D count, and cases qualifying for the new Cancelling group. Per-kind columns can overlap, but the unique-case total must not double count a case with several negative labels. Ignore absent-kind labels as damage events, while checking that they follow the dataset's conventions.
- Explicitly list **amp-only, phase-only and noise-only cases with negative own-kind damage**, as requested. Also list gain-only amp+phase cases with negative joint D, and noise-only/control cases with nonzero D (their no-gain counterpart should be themselves). Report individual negative amp/phase damages with nonnegative D separately: these are not Cancelling under the new rule.
- A negative noise damage in a gain+noise mixture means removing noise worsens recovery. It does not by itself mean that removing gains worsens recovery. Count it, but do not use it as the Cancelling criterion.
- Export exact IDs, split, source, injection mixture/parameters, negative label types, original and counterpart eC, counterpart IDs, signed differences and matching/validation status. Give magnitude summaries (minimum and median negatives) and a few largest examples per unexpected category, plus full CSV/JSON so cases can be inspected.
- Count all strict negatives using unrounded values. Show tiny negatives separately using an explicit exported diagnostic tolerance (proposed default 1e-6 eC, not a validated numerical-error bound). Never silently erase or relabel them, and do not use the 0.05 scientific tolerance to hide negative cases. Missing/nonfinite counterparts or sparse unavailable labels count as unavailable, not zero damage.
- End with a short verdict: counts of expected noise+gain joint negatives, unexpected single-kind negatives, unexpected gain-only joint negatives, and missing/invalid measurements. Reconcile all dataset cases with the five groups plus exception/unavailable buckets. If unexpected cases exist, identify them and say the grouping assumption needs investigation. Do not automatically exclude them or alter labels.
- This establishes **where negative cases occur and whether the grouping covers the data**, not their physical cause. A mixture count alone cannot prove noise cancellation, an imaging artefact or a numerical bug. Inspect existing images/metadata for unexpected examples before explaining causes, and distinguish measured findings from hypotheses.
- No CASA, pipeline execution, regeneration, reimaging, MS scans or model training. Tests use small saved-metric fixtures covering overlapping negative labels, negative individual but positive joint damage, negative joint gain-only cases, tiny negatives, sparse labels, invalid counterparts, deduplication and count reconciliation.

### Run / application dimension

- **Applied:** any final gain correction is retained/applied. A later failed trial does not override this. Example: `Final solint: inf_EB` retained after `inf` failed is Applied.
- **Blocked — Low Initial SNR:** initial SNR checks prevented correction trials.
- **Blocked — Solution Lowers SNR:** trials failed SNR checks and no correction remains. Includes first-trial rejection and a provisional first correction revoked after later failure.
- Preserve **Blocked — Empty Model/Mask**, **Blocked — Other** and **Blocked — Reason unknown** when those are the actual evidence. Do not mislabel an empty mask as low SNR or every rejection as SNR decrease. These are necessary accounting for cases outside the two requested named reasons.
- Keep execution Error, Pending and Unknown separate from Blocked. QA scoring/rendering warnings alone do not mean execution failed. Flag-only changes must remain visible in Description.
- Read structured application/interval/rollback evidence before logs. Never infer success or a trial solely from “Starting with solint.” Store all stop reasons, but give each case exactly one primary blocked reason for disjoint summary counts.

### Recovery dimension

Evaluate independently of the application decision. **2026-11-18 amendment, implementation pending:** for **Improvement expected**, check final acceptability before Similar. The old requirement of a reduction greater than 0.05 wrongly marks some successful crossings as Failure.

Use this ordered rule on valid measured before/after values:

1. **Solved (new priority rule):** initial group is Improvement expected AND `remaining <= 0.05`, regardless of whether the reduction exceeds 0.05. These cases already started with `D > 0.05`, so reaching the tolerance is the required repair.
2. **Degraded:** `change > 0.05`.
3. **Similar:** `abs(change) <= 0.05`.
4. **Improved:** `change < -0.05` AND `remaining > 0.05`.
5. **Solved (existing rule for other groups):** `change < -0.05` AND `remaining <= 0.05`.

The labels remain disjoint through this precedence. The new priority applies only to Improvement expected. Do not turn unchanged controls, noise-only or Small cases into Solved just because they already meet the reference tolerance. No improvement expected and exception cases retain their existing Recovery rules. Application evidence is not an additional success gate. Preserve the roundoff-safe boundary comparisons, including equality at remaining = 0.05.

“Within reference tolerance” means at most reference + 0.05, not absolute distance to reference. Values below the reference are acceptable too. Missing/invalid measurements remain accounting states. If reference/group information is unavailable, do not infer a successful crossing. Similar/Degraded can still be measured directly, but a reduction greater than 0.05 with unknown reference remains Improved-versus-Solved unavailable.

Regression example: initial excess D = 0.0666266442, final excess = 0.0171296447, reduction = 0.0494969994. This is **Solved → Success**, not Similar → Failure. Conversely, D = 0.242335299 and remaining = 0.192734096 after a 0.049601203 reduction is still Similar → Failure. The latter remains outside tolerance.

On the synced validation report checked 2026-11-18, this change alone should move **64 cases** from Similar/Failure to Solved/Success within Improvement expected: Success **278 → 342**, Partial success **123 unchanged**, Failure **602 → 538**, execution error **1 unchanged**. This is a regression expectation for that fixed snapshot, not a hardcoded count or a new experiment result. Other groups must remain unchanged. The model report must use the revised shared labels when regrouping existing after-eC predictions.

### Image dimension

Keep the verified common-evaluation restored-image measurements and fixed source/background masks. RMS is background standard deviation in Jy/beam, SNR is `(source_peak - background_mean) / RMS`. Use the same regions and comparable units, beams and image geometry before/after. Do not use a model-only image or PNG. Retain flux-error diagnostics separately.

- RMS better: reduction > 5%. RMS worse: increase > 5%. Otherwise RMS similar.
- SNR better: increase > 5%. SNR worse: reduction > 5%. Otherwise SNR similar.
- **Similar:** both similar.
- **Worse:** both worse, or one worse and the other similar.
- **Mixed:** one better and one worse.
- **Cleaner:** both better, or one better and the other similar.

Require finite positive before/after RMS and SNR. Missing or incomparable products mean Image unavailable. Validate configurable tolerances as finite and nonnegative. Cache raw metrics separately from labels or include thresholds/version in cache identity. Changing from 1% to 5% must not reuse old categories.

### Pipeline Result dimension

This is an evaluation label, not the pipeline's own internal QA score:

| Initial parent group | Recovery | Pipeline Result |
| :-- | :-- | :-- |
| Improvement expected | Solved | Success |
| Improvement expected | Improved | Partial success |
| Improvement expected | Similar or Degraded | Failure |
| No improvement expected | Solved, Improved or Similar | Success |
| No improvement expected | Degraded | Failure |

Partial success is not applicable to No improvement expected. Applied alone earns no success. Blocked alone earns no failure. Missing required group/recovery information means Pipeline Result unavailable. Unfinished/failed evaluations remain visible accounting states, never fabricated scientific outcomes.

### Pipeline report (no model predictions)

Use the existing compact count bars, accessible labels, direct counts and consistent colors. No separate column per category.

- **Table 0:** short glossary, one phrase per dimension/category, plus numeric thresholds and reference definition.
- **Table 1:** one ungrouped row for the selected run/configuration. Columns: **Config** (configuration, planned/finished/available coverage and runtime), **Pipeline Result**, **Recovery**, **Recovery progress (%)**, **Image**, **Run** (Applied and disjoint Blocked reasons, plus accounting states).
- **Table 2:** same columns, two rows for Improvement expected and No improvement expected.
- **Table 3:** same columns, four rows for the No improvement expected subgroups, in Uncorrupted / Noise only / Cancelling Corruptions / Small order. Show zero rows rather than omitting a subgroup. Missing-group accounting must reconcile with the ungrouped total.
- If comparing multiple configurations, repeat these blocks per configuration. Never pool runs merely because their display names match.
- Runtime: median/range recipe minutes, cumulative recipe-hours, actual known elapsed time separately. Do not duplicate whole-case runtime or represent a resumed fragment as total elapsed time.
- Cases below: filtering controls and detailed rows with group/subgroup, all four dimensions, eC before/after/reference/D/change/remaining, RMS/SNR before/after and relative changes, runtime, source/case, image links, Description and evidence.
- Suggested stable palette: Success/Solved teal, Partial success/Improved blue, Failure/Degraded/Worse vermilion, Similar gray, Cleaner blue, Mixed purple. Applied blue, Blocked amber. Always include labels, not color alone.

**Filtering contract:** every category bar in Pipeline Result, Recovery, Image and Run (columns 2, 3, 5 and 6 after inserting Recovery progress) of all three summary tables selects exactly its own rows. Use explicit `(run identity, recipe/configuration, parent group?, subgroup?, outcome dimension, outcome category, blocked reason?)`. Table 1 has no group restriction, Table 2 selects the parent, Table 3 selects the subgroup. A reason bar selects only that blocked reason. Summary-bar clicks replace stale filters, while explicit controls allow further intersections. Keep reset, visible/total count, active-filter text and keyboard activation. Use stable `(absolute run identity, case ID, recipe)` row IDs. Do not conflate Pipeline Result with Run or Recovery. Match bar count to visible row IDs, including zero and missing states.

### Recovery progress plots (2026-11-18, implementation pending)

[USER] Add **Recovery progress (%)** immediately to the right of Recovery in each of pipeline summary Tables 1, 2 and 3. Each row's cell contains three plots side by side: a neutral **boxplot**, a **swarmplot colored by Pipeline Result**, and a **second swarmplot colored by Recovery**, all of the same values. The glossary is explanatory, not a case-summary table. Explain the plots there, and add the numeric percentage to the detailed case table/evidence for auditing.

- For each case with finite before/after/reference and **positive D**, calculate `progress_pct = 100 * (before - after) / (before - reference)`, equivalently `100 * (1 - remaining / D)`.
- **0%** means no recovery change, **100%** means zero remaining excess (`after = reference`), **negative** means worse recovery, and **over 100%** means the result is better than the matched reference. Keep negative and over-100% values. Do not clamp them or redefine 100% as merely reaching the +0.05 acceptance tolerance.
- This is progress toward the matched-reference benchmark, not proof of recovered physical antenna gains or an attainable noise floor. The Solved cutoff for an Improvement expected case is `100 * (1 - 0.05 / D)` percent, which varies with initial D. It is not a universal 95% or 100% line. Show D, remaining and that case's required progress in swarm-point details so Success below 100% can be understood.
- **D = 0 or D < 0:** percentage of positive recoverable gain damage is not defined. Do not divide by zero, take abs(D), or assign 0%/100%. Noise-only, controls, Cancelling and negative-gain exceptions therefore have no such percentage. Keep them in all outcome counts, and show “Not applicable: no positive initial joint gain damage” in the plot cell when none qualify. Distinguish this from missing metrics. Small cases with D > 0 are eligible, even though gain correction was not required by the 0.05 criterion.
- Plot the exact eligible subset of that summary row's run/configuration/group/subgroup. All three plots must use identical case IDs and values. Show `plotted / total`, not-applicable count and missing/invalid count. Tiny positive D can produce extreme percentages. Retain and expose them rather than silently dropping outliers. Identify D close to zero in point details.
- Boxplot: median, first/third quartiles, whiskers to the most extreme observations within 1.5 IQR and outliers beyond. Use the same documented quantile convention everywhere. A singleton remains visible, empty subsets have a reason instead of an empty chart that looks like zero improvement.
- First swarmplot: **one point per eligible case**, no sampling or aggregation. Color by **final Pipeline Result**: Success teal, Partial success blue, Failure vermilion, consistent with the bars. Accounting/unavailable labels, if a metric is still valid, use neutral gray and an explicit legend. Use deterministic collision-avoiding placement so duplicate percentages remain individually represented. Tooltips (or an accessible equivalent) give case/source ID, Pipeline Result, Recovery, before/after/reference, D, remaining and progress. Selecting a point must reveal that exact case in the case table, with the run/recipe identity preserved.
- Second swarmplot: repeat the exact same cases, percentages and deterministic point positions, but color by **Recovery**: Solved teal, Improved blue, Similar gray, Degraded vermilion, matching the Recovery bars. Keep a separate explicit legend/title so the two color meanings cannot be confused. Missing/accounting states use a distinct neutral marker and text. Both swarms support the same tooltips and exact case selection.
- Orient all three plots with progress on the same numeric axis and mark **0% and 100%**. Use one common linear scale across comparable summary rows by default, with enough width/height to read all three plots. Extreme negatives must not be silently clipped. If a user-selectable zoom is provided for readability, identify off-screen counts and offer a full-range reset. Include all values in exports regardless of zoom.
- Existing category-bar filters, row selections, keyboard access and reset remain functional after inserting the column. Plot contents represent the same fixed row population as its bars, not an accidentally inherited stale case filter. Point selection replaces previous filters with the exact case selection. Do not change the requested model-report table columns to add these plots.
- Build this from existing eC measurements. No FITS remeasurement, calibration, simulation or imaging is needed. Update the shared classifier, report help, evidence/export fields and criteria version (e.g. v5.1 dated 2026-11-18) together. Regroup model metrics from retained prediction/target pairs using those same labels. Do not change the numeric prediction values or retrain.
- Tests: below-0.05 reduction that crosses into tolerance is Solved only for Improvement expected, exact acceptance boundary, reduction below 0.05 that stays outside remains Similar, other groups unchanged. Percentages for unchanged/fully recovered/degraded/below-reference cases, D=0, D<0, tiny positive D and missing metrics. Check 0/100/negative/over-100 values against the formula. Verify identical membership and denominator counts across the boxplot and both swarms, identical point positions between swarms, correct revised Pipeline Result colors in the first swarm and Recovery colors in the second, and exact case selection from either swarm. Recheck every category bar and reset after the new column is added.

### Model result report (final eC regression only)

Use frozen models and features of the **after-pipeline** evaluation. The target is measured total `after` eC, and the prediction is the model's total-eC output. Do not substitute a sum of per-kind damage outputs, the original before eC, original injected class, or remaining gain damage. “There is something solvable” remains a research objective, but no new classification score is requested here. Exact initial error type is secondary context, not post-pipeline ground truth.

Create a separate report with these sections for each model (and separately for each run/configuration):

- **Section 1, by Pipeline Result:** Table 1 rows = Success, Partial success, Failure, without groups. Table 2 = parent group in column 1, Pipeline Result within that group in column 2. Table 3 = No improvement expected subgroup in column 1, Pipeline Result within that subgroup in column 2. Show Partial success as not applicable or omit it within No improvement expected, not a measured failure.
- **Section 2, by Recovery:** repeat Tables 1–3, replacing the nested outcome with Solved, Improved, Similar, Degraded.
- Score columns in every table: **after eC R²**, **after eC RMSE**. Also show total cases and valid prediction/target pairs as coverage, not another performance score. No presence-classification or original-error accuracy columns in this revision.
- RMSE = sqrt(mean((prediction - after)^2)). R² = 1 - sum((prediction - after)^2) / sum((after - mean(after))^2), calculated within each displayed subset. Preserve negative R². R² is unavailable for fewer than two valid pairs or zero target variance. RMSE requires at least one pair. Do not average subgroup R²/RMSE values to obtain pooled metrics, compute from pooled pairs.
- Require finite matched prediction/target pairs. Missing after features/predictions/measurements have explicit coverage/reasons. Reused after features require verified unchanged-data evidence. Scores must never silently include before features as after data.
- Keep existing train/validation/test identities and model provenance. No fitting, threshold selection using test outcomes, or dataset exclusions are part of this reporting change.

### Caveats and decisions

- **Problem 1, noise and cancellation:** keep them. Assess whether the pipeline avoids materially worsening recovery and whether the model predicts the remaining total recovery error. Amp/phase interactions are intended gain-correction targets, but negative joint damage and noise/gain interactions prevent a guarantee that removing gains improves eC. Physical corruption presence and actionable recovery damage are different targets.
- **Problem 2, small cases:** retain them and analyze separately. Desired behavior is preservation or a small improvement. Similar is not a failure in No improvement expected. Still expose significant degradation and whether the model recognizes poor final recovery. Do not remove weak cases from training/validation/test by this change.
- **Problem 3, changed error types:** the pipeline may remove, leave or introduce errors. Keep final eC regression primary, and residual solvability as a separate future target requiring defensible labels. Original injected error is only secondary context after processing. Do not score it as post-pipeline truth. Pipeline accepted/rejected is not an independent scientific success label.
- The matched reference is a benchmark, not a guaranteed attainable minimum. A model can predict poor final recovery even when no gain correction can remove its cause. Cleaner RMS/SNR does not guarantee lower eC or correct flux.

### Code changes and verification required

- `scripts/vla_pipeline_qa.py`: versioned pure group/subgroup, application/reason, recovery, image and Pipeline Result classifiers. Centralize constants and boundary conventions. Keep measured facts independent of labels.
- `scripts/vla_pipeline_qa_compare.py`: replace legacy headline tables with Tables 0–3, retain old labels only as historical metadata. Shared single-run report uses the same logic. Compute metrics before writing per-case evidence. Export all raw metrics, thresholds, group reasons, outcome reasons and version.
- `ml/pipeline_qa_models.py`: consume the same classifications, rebuild the six requested regression tables using after predictions only. Inference on existing retained features is allowed. Do not retrain or call CASA.
- Reuse existing FITS/retained numerical outputs and caches to backfill metrics. Missing data stays unavailable. Keep the CHPC mirror read-only and rebuild/sync from the source. No `--execute`, simulation, regeneration or imaging fallback.
- Tests: exclusive/exhaustive known groups with confirmed precedence and exact threshold edges, plus unexpected gain-only negative-D accounting. Negative/zero/positive D, large noise with D=0, small and large cancellation. All Recovery boundaries and all nine Image combinations. Applied with a later rejected interval, complete rejection, provisional rollback, initial low SNR, empty mask, unknown/error states. All Pipeline Result mappings. Invalid tolerance rejection and stale-cache prevention.
- Report tests: every bar's displayed count equals its exact selected case IDs across all tables, dimensions, blocked reasons and repeated config names. Group/subgroup totals reconcile. Test keyboard/reset and filter replacement in the browser. Model tests: known R²/RMSE, negative R², empty/singleton/constant targets, nonfinite predictions, pooled metrics, after-feature identity and no reliance on injected labels. Guard report/inference tests against invoking calibration or imaging.

### v5 implementation notes (2026-11-16)

**Historical implementation as of 2026-11-16.** The 2026-11-18 Solved-priority rule and Recovery progress plots above are new requirements and are not covered by these implementation notes. No run, rerun or retraining was started by this documentation update. Code:

- `scripts/vla_pipeline_qa.py`: `V5_VERSION`, `TOL_CHANGE = TOL_REFERENCE = 0.05`, `TOL_IMAGE = 0.05` (`EPSILON_RMS/SNR`), `check_tolerance`; pure `initial_group` (precedence Uncorrupted → Noise only → Cancelling → Small → Improvement expected; gain-only D < 0 → `exception`; unknown metadata or missing eC → `unavailable`), `run_outcome` (Applied / Blocked with one primary reason: low_initial_snr, solution_lowers_snr, empty_model, other, reason_unknown; error/unknown separate; all stop reasons stored), `recovery_outcome`, `pipeline_result`, `v5_labels` (all but Image), `image_measure` (raw, cacheable) + `image_label`. v4 classifiers removed; legacy v3 `my_criteria` kept only for exported history. The Small/Improvement split uses `TOL_REFERENCE` (same 0.05).
- `scripts/vla_pipeline_qa_compare.py` (also `--report`): Table 0 glossary, then per run and recipe Tables 1–3 (Config/Group/Subgroup | Pipeline Result | Recovery | Image | Run), Cases table with filters run/config/group/subgroup/result/recovery/image/run outcome/blocked reason. Bars: scientific categories always shown (zero included), Partial success omitted outside Improvement expected, the two named blocked reasons always and the other reasons/accounting states only when present. `summarize` raises if group/subgroup totals or any dimension's bars do not reconcile with the case count. Image cache: raw metrics keyed by product identity and metric version only (`raw-v1`); labels recomputed at the requested tolerances, so the first rebuild recomputes the image metrics once from the retained FITS (old 1%-labelled cache entries are not used). Evidence JSON: `v5` block (all raw metrics, reasons), `thresholds`, `v5_version`, `legacy_v3`.
- `ml/pipeline_qa_models.py`: rewritten for final-eC regression only (Sections 1–2, Tables 1–3, per run configuration and model; columns cases, pairs (reused), R², RMSE from pooled pairs; accounting rows with missing-pair reasons). Reused after features = archived features only when the evaluation is `evaluation_reused` and its stored after eC equals before eC. Presence/before/legacy tables removed. Image metrics are not needed and not computed.
- `scripts/dataset_v2_negative_damage_audit.py`: read-only audit (report.html, audit.json, cases.csv). Recomputes d_k from case eC and checks stored labels (|Δ| ≤ 1e-9), validates every counterpart (source, slot, noise seed, reference, removed/kept parameters, antenna), joint D via the same `matched_reference`, groups via `initial_group`.
- Review fixes (2026-11-16): tolerance comparisons use `exceeds(x, tol) = x > tol + ROUNDOFF` (ROUNDOFF = 1e-9 eC or relative) so values at a tolerance up to float roundoff (0.20 − 0.15 = 0.05000000000000002) count as AT it; sign tests (D < 0) stay exact. Missing feature names/after features/model columns are explicit missing-pair reasons that stay in the totals. Run identity is the absolute run path (filters, row ids, model-report subsets); file names in images/ and descriptions/ get a path hash only when two loaded runs share a folder name.
- Tests: 47 (`tests/test_vla_pipeline_qa.py`, `tests/test_dataset_v2_negative_damage_audit.py`, `ml/tests/test_pipeline_qa_models.py`), plus a jsdom check of a synthetic 3-run report (697 bars by click/Enter, 0 mismatches, stale filters replaced, intersection and reset).
- Local preview from the synced v4 evidence of the val run (approximate, not a report): groups Improvement expected 1003, Small 400, Noise only 252, Cancelling 107, Uncorrupted 21, Exception 1; Run Applied 1237, Blocked low initial SNR 415, solution lowers SNR 127, other 4 (RMS increase only), error 1, unknown 1.

Rebuild on CHPC (report/inference only, no CASA):

```
bin/run ml scripts/dataset_v2_negative_damage_audit.py --output runs/dataset-v2-negative-damage-audit-20261116 \
    runs/dataset-v2-matched-train runs/dataset-v2-matched-val [runs/<test dataset run>]
bin/run ml scripts/vla_pipeline_qa.py --report --output runs/vla-pipeline-qa-v2-val-256-center-on-20261112-0054
bin/run ml ml/pipeline_qa_models.py --model ml/runs/matched-v2-full-all22-dirty \
    --output ml/runs/pipeline-qa-models-val-256-center runs/vla-pipeline-qa-v2-val-256-center-on-20261112-0054
```

### v5.1 implementation notes (2026-11-18)

Implements the 2026-11-18 Solved precedence and Recovery progress plots above. No run, rerun, remeasurement or retraining.

- `scripts/vla_pipeline_qa.py`: `V5_VERSION` = v5.1 (2026-11-18). `recovery_outcome(..., group)` checks Improvement expected AND remaining ≤ 0.05 first (roundoff-safe), then the unchanged v5 order; other groups and unknown references are unchanged. `recovery_progress` gives `progress_pct = 100 (before − after) / D` (D = measured before − reference) only for D > 0 (`progress_status` applicable / not_applicable for D ≤ 0 / missing), never clamped, with `progress_required_pct = 100 (1 − 0.05 / D)` and `progress_small_D` (D < 0.01). Both are in `v5_labels`, the evidence `v5` block and the summary JSON.
- `scripts/vla_pipeline_qa_compare.py`: Recovery progress (%) column right of Recovery in Tables 1–3 and in the case table. Each summary cell: coverage line (plotted / total, not applicable, missing/invalid) and one SVG with a shared vertical progress axis (dashed 0% and 100%), a Tukey boxplot (numpy linear quantiles, whiskers within 1.5 IQR, hollow outliers), and two dot-swarms with identical cases and positions, colored by Pipeline Result and by Recovery (hollow = accounting state); legends in the column header and the glossary. Rows with no eligible case show the not-applicable/missing reason. Default axis: one common full range over all summary rows; optional zoom −100…200% with off-axis counts per cell and a reset button. Swarm placement is deterministic (ascending progress, then case id; first free column 0, +1, −1, ...); dense ties are compressed to the panel width (factor shown) and no point is dropped. Hover: case, labels, eC before/after/reference, D (small-D flag), remaining, progress and that case's Solved cutoff. Click: shows exactly that case in the case table (replaces filters; reset clears it).
- Model report: no code change; it regroups the existing after-eC pairs with the revised shared labels.
- Checked on the synced validation evidence (2026-11-17 v5 rebuild): Improvement expected Success 278 → 342, Partial success 123, Failure 602 → 538, error 1; 64 cases moved Similar/Failure → Solved/Success; no other group changed. Progress: 1403 applicable, 381 not applicable, 1 missing; range −1346% … 101699% (99 cases with D < 0.01), so the full-range default is dominated by a few small-D cases; the zoom keeps all but 26 below / 49 above on screen. Dense swarms in the 1403-point rows are compressed ~×0.06 in the zoom view.
- Tests: 50 (Solved priority incl. the two doc examples, roundoff edge and unchanged other groups; progress 0/100/negative/over-100, D = 0, D < 0, tiny D, missing; identical membership/denominators across box and swarms, identical swarm positions, result/recovery colors, point → case mapping, boxplot/swarm helpers). jsdom on a 3-run synthetic report: 696 bars by click/Enter and all 546 points, 0 mismatches; tooltip, zoom toggle and reset work.

**Progress plots replaced (2026-11-18, later) [USER: "just do em with seaborn … and put the image"].** The SVG swarms, tooltips, point→case click and zoom toggle are removed. Each summary row now embeds one matplotlib PNG (`images/progress__<row>__<hash>.png`, seaborn is not installed in `ml/.venv`): left panel by Pipeline Result, right by Recovery, each with an All column, per column a Tukey box (1.5 IQR, no separate fliers) plus every case as one deterministically jittered point (hollow = accounting state). Y axis shared by all rows, symlog (linear within ±100 %, log beyond) instead of the specified common linear axis, so the −1346 % … 101 699 % small-D tail stays on the plot without flattening 0…100 %. Dashed 0 % / 100 %. Per-case progress remains in the case table and evidence JSON. Only the report changes; labels and counts are identical.

**eC before vs after plots (2026-11-18) [USER].** New summary column right of Recovery progress: one PNG per row (`images/ec__<row>__<hash>.png`), eC before (archived, x) vs eC after the recipe (y) for every case with both finite (any group, unlike progress), two panels colored by Pipeline Result and by Recovery. Log–log, one common square range over all rows (val eC spans ~3e-5 … 5), y = x and the absolute ±0.05 Similar band dashed; larger categories drawn first so small ones stay visible. On val, 181 cases have eC after < 0.01; reference eC median 0.04, ≥10% at ~1e-4.

**eC before vs after by Run and by corruption (2026-11-30, Week 12 TODO 1) [USER: Tanmoy].** Another summary column to the right of "eC before vs after", one more PNG per row in Tables 1–3 (`images/ec_run__<row>__<hash>.png`). It has the same points, axes, y = x line and ±0.05 band. Left panel: Run outcome, with Applied and each Blocked reason as its own color (Low Initial SNR, Solution Lowers SNR, Empty Model/Mask, Other, Reason unknown) and accounting states hollow. Right panel: injected corruption kind (none/control, amp, phase, noise, and the four mixtures; "noise" is the extra Gaussian thermal noise). Only the report changes: labels, counts, the existing plots and the case table are untouched. The point category is `run_outcome = blocked:<reason> | application`.

Check on the synced val evidence (1784/1785 cases plotted). Blocked cases lie exactly on y = x because the input is unchanged and the archived eC is reused. Along y = x they fall mostly in the upper part: median eC before is 0.39 for Low Initial SNR (n = 415) versus 0.12 for Applied (n = 1237), and 70% of the top-quartile eC-before cases (eC > 0.31) are blocked versus 10–15% in the lower quartiles. The exception is Solution Lowers SNR (n = 127, median 0.08), which sits low. Phase-only cases are never blocked (0/252). Every kind containing amp or noise is blocked at 37–45%, except amp+phase (10%).

Rebuild on CHPC (report only, no CASA or reruns; existing image thumbnails and image-metric cache are reused). Then sync with `bin/sync-reports`:

```
git pull
bin/run ml scripts/vla_pipeline_qa.py --report --output runs/vla-pipeline-qa-v2-val-256-center-on-20261112-0054
# any other run or multi-run comparison the same way, e.g.
bin/run ml scripts/vla_pipeline_qa_compare.py --output runs/<compare-output> runs/<run1> runs/<run2> ...
```

## Dataset manifests as source (2026-12-07)

`--source-run` also accepts a dataset manifest (`scripts/dataset_v21.py`, e.g. `runs/dataset-v2-220-test/manifest.json`
= parts v2 (22 sources), ext62 (8), small28 (3)). Planning loads the manifest (part hashes and row filter checked) and
takes, per part, the committed cases of its manifest rows; `all` = every such case, `representative:N` / `controls:N`
pick N sources *per part*, comma ids may come from any part. A case id in two parts is refused. `plan.json` keeps
`source_run` = the manifest, `source_plan_sha256` = manifest hash, adds `parts` (run, plan hash) and records each unit's
`source_run`; single-run plans are unchanged. Report, comparison, mask report and `ml.pipeline_qa_models` read each
case from its own part.

Regeneration now follows the source run's own configuration (`thermal_dir`, flux policy, `simulation_flags`) exactly
as `create_dataset_v2_matched.execute_unit`; before, it always used the legacy v1 thermal directory and legacy flux,
which is wrong for ext62/small28. Checked identical for legacy v2 runs. Extension parts have not been regenerated
through this path yet: run the first cases with `--verify-regeneration` (v_sha256, noise and gain hashes vs the
committed case).

Same settings as the full val run (`vla-pipeline-qa-v2-val-256-center-on-20261112-0054`: B, flagging_on, 256 px,
center masking). Test sources: looking at these results is a test-set use.

```bash
OUT=runs/vla-pipeline-qa-v2-220-test-256-center-on-$(date +%Y%m%d)
bin/run ml scripts/vla_pipeline_qa.py --output "$OUT" --plan --source-run runs/dataset-v2-220-test/manifest.json \
    --experiment B --recipes B:phase_amp:flagging_on --cases all --selfcal-imsize 256 --selfcal-masking center \
    --verify-regeneration
bin/submit ml-cpu scripts/vla_pipeline_qa.py --output "$OUT" --execute --parallel 8
bin/run ml scripts/vla_pipeline_qa.py --output "$OUT" --report
```
