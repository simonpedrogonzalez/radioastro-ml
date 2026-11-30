# Small local experiments for the Tanmoy questions

Date: 2026-11-23. Status: implementation plan; no new experiments run.

## Purpose and limits

Answer four specific questions with small controlled comparisons and readable HTML reports:

1. Does the gain/noise application order explain amplification rescuing a noisy source?
2. Does noise worsen CLEAN recovery partly by raising its stopping threshold?
3. Does finer image sampling materially reduce noiseless reconstruction error?
4. What do the existing self-calibration acceptance and rejection checks actually tell us?

Run locally, serially, on scratch copies. Do not regenerate datasets, train ML models, change production defaults, edit Obsidian notes, or launch CHPC work. Existing datasets, measurement sets, reports, and synced artifacts are read-only inputs. Conclusions apply to these illustrative cases, not a population of sources.

Initial budget: **27 imaging cases maximum**, plus a read-only audit. A case may require both dirty and CLEAN calls. Count that overhead and source preparation in timing. Reuse identical controls. Optional follow-ups below are excluded from the initial run.

| Experiment | Initial budget | Main decision |
| --- | ---: | --- |
| Gain/noise order | 12 images | Does the rescue depend on the noise/gain coupling? |
| CLEAN stopping | 12 images | How much does adaptive stopping contribute? |
| Image sampling | 3 images | Is the numerical floor relevant to the target? |
| Self-calibration audit | 0 new images | What prevented or accepted a correction? |

Do not promise a runtime before the first case is timed. Use one CASA worker; record elapsed time and peak scratch size. Never start the existing full noise/uv sweep as a shortcut.

## Shared implementation

Add a small dedicated runner, `scripts/tanmoy_local_experiments.py`, and report builder, `scripts/tanmoy_local_report.py`. Reuse existing simulation, imaging, and metric helpers; do not introduce a general experiment framework. Use explicit per-case imaging configuration overrides rather than changing `DefaultImagingConfig`.

Relevant existing code:

- `scripts/create_dataset_v2_matched.py::execute_unit`: reconstructs the sky and paired noise, applies gains, images cases, and retains provenance.
- `scripts/injection_bounds_pilot.py::prepare_v` and `add_paired_noise`: noiseless data and cached additive noise.
- `scripts/create_dataset_v2.py::_gain_inject` and `original_flux_spec`: existing gain convention and flux provenance. Check helper assumptions before reuse with a different order.
- `scripts/negative_damage_examples.py`: source 0449+113 and existing rescue comparisons.
- `scripts/imaging/{config,imaging,qa}.py`: explicit grids, CLEAN controls, and normalized iteration/stop diagnostics.
- `scripts/recovery_products.py` and `scripts/clean_recovery_noise_sweep.py`: retained imaging products and direct model convolution. Inspect their cache keys and fixed-grid assumptions before using them with overrides.
- `scripts/vla_pipeline_qa.py::summarize_selfcal`: retained native self-calibration decisions.

### Inputs and preflight

Resolve the local matched-v2 configuration and source metadata explicitly. Prefer the historical source setup used by the existing examples; record source flux, spectrum, coordinates, flags policy, antenna IDs, nominal noise, seed, and exact effective imaging settings. Do not silently replace historical flux/flags policy with a newer dataset policy. If historical inputs are unavailable, identify the new setup as a new controlled example, not an exact reproduction.

Required sources: 0449+113 for experiment 1; 2241+098 for experiments 2 and 3. Confirm the needed local MS inputs exist before planning runs. Missing inputs should yield a clear missing-input report, not trigger downloads or broad filesystem searches. The experiment-4 reports may be available in `runs/` or the read-only mirror `/Users/u1528314/Documents/chpc-radioastroml-sync/reports/`; HTML mirrors may lack native records.

Freeze a `plan.json` before imaging. Include explicit case IDs, input paths, versions, seeds, and resolved settings. Include those settings in cache identity; reject reuse if they differ. Resume completed matching cases only. Always use a fresh CASA image prefix for a changed case so CLEAN does not continue an old model.

### Common measurements

Save one CSV row and JSON record per case:

- Source, experiment, actual controls, seed, status, and runtime.
- CLEAN iterations, major cycles, stop code/description, requested thresholds, and available effective threshold diagnostics. A minor-cycle threshold is not necessarily the final global stopping threshold; label it accurately. Missing diagnostics remain missing.
- Recovered model flux divided by true flux, signed flux error, and absolute model flux outside a fixed source aperture.
- Residual standard deviation, scaled MAD, and absolute peak in specified angular regions; normalize by true source flux for display.
- `eC = ||C-T||2 / ||T||2`, where `C` is the raw CLEAN model convolved with a peak-one evaluation beam and `T` is the known sky convolved identically. Do not substitute the restored image or use `image-residual` subtraction.

Use a common angular evaluation region and beam within each comparison. Record masks and units. Keep both source-aperture flux and total model flux so a brighter model is not confused with accurate recovery.

Retain model, residual, dirty image, metadata, and diagnostics needed to regenerate all report plots. Keep only one case's scratch MS at a time. Delete scratch only after successful extraction; preserve failed-case logs. Generate reports from retained outputs without CASA reruns.

## Experiment 1: gain/noise order

### Question

The present convention boosts the source without boosting the additive noise. Does the rescue disappear or weaken when the gain also multiplies the noise?

For each baseline, let `G = g_i conjugate(g_j)`, `V` be the same noiseless visibility, and `n` the same scaled complex noise realization:

- Current: `Y = G V + n`.
- Alternative: `Y = G (V + n)`.

Both are explicit simulation assumptions. This experiment tests their consequences; it does not decide where a real instrument's error occurs.

### Small run

Use 0449+113, antenna 3 (verify the historical ID), amplitude A=3, zero injected phase, and noise strength r=0.158. Here `r = a/SNR0`, with `a` the total nominal-noise standard-deviation multiplier and `SNR0` the frozen source normalization. Record the actual resulting noise scale; do not call r the measured image S/N.

Use the archived example seed plus two deterministic new seeds, all recorded in the plan. For each seed image:

1. Noise only: `V+n`.
2. Current order: `G V+n`.
3. Alternative order: `G(V+n)`.

Add three shared controls: noiseless `V`, zero-noise `G V`, and zero-noise `G(V+0)`. The last two explicitly check order equivalence without noise. Total: 12 images. If those controls are verified identical before imaging, their image may be reused and the actual count reduced.

Hold visibility weights, flags, uv samples, sky, mask, grid, and evaluation beam fixed. In particular, do not rescale weights for the alternative order in this first test. The changed effective noise under fixed weights is part of the intervention. A physically consistent alternative weighting policy would be a separate experiment.

### Verification and interpretation

Before imaging, verify the constructed DATA against both equations with a tolerance based on storage precision. Confirm unchanged baselines have identical data between orders and the difference on affected baselines is `(G-1)n`. Check A=1 equivalence algebraically without another image. Record noise standard deviation separately on affected and unaffected baselines.

Compute `d_amp = eC(mixture) - eC(noise only)` for each order and paired seed. Negative means adding the gain improved this particular recovery metric.

- Rescue weakens consistently: evidence that the coupling assumption contributes to it.
- Rescue remains: order alone does not explain the recovery interaction.
- Seeds disagree: report the variability; do not declare a general mechanism from the most dramatic image.

### Report

- Lead with a plain sentence describing the observed result, followed by “three noise realizations, one source.”
- Paired dot plot: noise-only and both orders on x, eC on y; connect each seed. Add the paired difference in d_amp, with a visible zero line.
- Flux-ratio plot with a horizontal true-flux line at 1.
- For the archived seed, show truth and the three recovered models, then their model-minus-truth images. Use the same beam, crop, and color scale within each image family. Put all seeds in a small appendix so the lead example is not cherry-picked.
- Caption: “Here the gain either changes only the source signal or changes both signal and noise. We kept the weights fixed.”

Optional follow-up: one other amplitude or noise level if the chosen example does not reproduce rescue. Keep the initial result visible. Do not automatically sweep broad ranges or change the dataset generator.

## Experiment 1b: validate gain/noise order on at least two more rescue cases

Added 2026-11-23 after the initial three-seed result. **Plan only; candidate search and new imaging have not been run.** Find at least two additional archived amplitude-plus-noise rescue examples and repeat the paired order experiment. Prefer two different sources, both different from 0449+113, so the follow-up tests source diversity as well as noise realizations.

### Find and freeze the examples first

Search existing matched-v2/v2.1 training records and negative-damage audits read-only. Use `scripts/dataset_v2_negative_damage_audit.py` as a starting point for locating matched counterparts; do not rely only on report captions or rounded labels. Consult the read-only CHPC report mirror when needed. If training records are insufficient, use existing validation records and clearly label this as exploratory validation use. Do not inspect held-out test data or download new data automatically.

Candidate requirements:

- Exactly amplitude amplification plus noise: A>1, zero injected phase, the same single-antenna convention as the original example. Exclude attenuation and three-corruption mixtures.
- An available matched noise-only counterpart with identical source, seed, noise amplitude, geometry, and weights. Compute `d_amp = eC(amp+noise) - eC(noise only)` from the two unrounded eC values. A negative noise-damage label is a different phenomenon and does not qualify.
- Prefer `d_amp <= -0.05`, an illustrative effect-size cutoff, not statistical significance. Confirm the source is under-recovered in the noise-only case and amplification brings source-aperture flux closer to the true value. If the aperture measurement is unavailable in archived summaries, flag it as unverified until reproduction rather than infer it from total model flux.
- Prefer A within the current production range (A<=8.5468) and locally reconstructible source inputs. Log unavailable inputs, out-of-range examples, duplicates, and other exclusions. Count repeated copies of one source/antenna/recipe/seed only once.

Write `candidates.csv` with run, split, source, case and counterpart IDs, antenna, exact A/a/r, seed, both eC values, d_amp, available aperture flux ratios, input availability, and selection/exclusion reason. Sort eligible examples by most negative d_amp, then stable source/case IDs; select the strongest eligible case on each of the first two distinct new sources. Freeze the selection **before seeing alternative-order outcomes**.

If fewer than two new sources qualify, report that limitation. Distinct additional recipes on an available source can provide two additional cases, but must be labeled as within-source checks. If the preferred -0.05 cutoff leaves too few cases, list weaker negative candidates separately and use a disclosed weaker-case selection rather than calling numerical-scale negatives strong rescues. Do not fabricate IDs, silently change the symptom definition, or launch a broad simulation search. If two reconstructible rescue cases cannot be found, preserve the candidate audit and state what is missing.

### Repeat the controlled comparison

Use a separate output directory, e.g. `runs/tanmoy-order-validation-20261123`, and extend the runner to accept explicit selected case specifications instead of hard-coding source 0449+113. Preserve each case's archived flux/spectrum, flags policy, antenna, exact gain/noise parameters, grid, CLEAN settings, and beam. Never round parameters for reproduction.

For each selected case:

1. Reconstruct the archived noise realization; image `V+n` and `G V+n`. Verify archived DATA/noise hashes where retained and reproduce both archived eC values. Require equality at stored precision, or document and resolve the discrepancy before treating this as validation of that archived example.
2. Image `G(V+n)` with exactly the same V and n. Keep visibility weights fixed as in experiment 1; do not introduce a weighting change.
3. Repeat all three conditions with **two additional deterministic noise seeds**, fixed in the plan before imaging. Do not select these seeds for negative damage: a failure to reproduce rescue on a new seed is a result.
4. Add noiseless V and zero-noise G V controls. Verify G(V+0) is bit-identical to G V before reusing its image; no separate third control image is required.

Budget: **11 images per new case, at most 22 for two cases**, including the archived reproduction pair. Reuse completed matching cases only after checking full settings and product hashes. The original 0449+113 results are read-only comparison data and need no rerun. After this follow-up the study contains three case configurations with three seeds each, ideally on three distinct sources.

Apply the same visibility-equation, unchanged-baseline, geometry, and metric checks as experiment 1. Record actual masks and restoring beams; comparisons are paired within a source, not across different source beams. Run serially, retain failure logs, and do not replace a selected case merely because the alternative order gives an inconvenient outcome. A reproduction failure stays explicit and any replacement follows the frozen candidate ranking.

### Report: does the initial result repeat?

Create a short report with a candidate-selection table, measurements CSV, and the original case alongside the two new cases:

- One paired eC plot per case: noise only → current order → alternative order, with all three seeds visible and the archived seed clearly distinguished.
- A paired damage plot showing d_amp for both orders and `Δorder = eC(alternative) - eC(current)`. Positive Δorder means the alternative order weakens the rescue or worsens recovery; negative means it improves recovery relative to the current convention. Keep the zero lines visible.
- Source-aperture flux and absolute model flux outside the aperture alongside eC. Total signed model flux alone cannot distinguish source recovery from cancellation of false components.
- For each new archived seed, aligned model-minus-truth images for noise only and both orders, with a shared scale within that case. Include the two new seeds in a compact appendix rather than selecting only the most striking result.

Use a brief per-case conclusion: “rescue persists,” “rescue weakens,” or “seed-dependent,” supported by the actual paired values. Summarize the two new seeds separately from the archived seeds, because the archived cases were selected specifically for negative current-order damage. Do not interpret the selected examples as an estimate of rescue prevalence or count the nine seeds as nine independent sources.

The decision remains whether the gain/noise coupling is a repeatable contributor to this interaction. Even if all new cases weaken under the alternative order, choosing the production equation still requires specifying which physical error the simulator represents. Do not change the generator automatically.

## Experiment 2: CLEAN stopping

### Question and controls

Test whether raising the noise changes recovery partly through the adaptive stopping rule. The current default combines `nsigma=3` with a dirty-peak-based absolute threshold; record both, rather than assuming it always stops exactly at 3 sigma.

Use 2241+098, no gain errors, one frozen noise seed, and r values 0.02, 0.08, 0.16. Use full uv-coverage and one 50% angular cut following the existing conjugate-paired cut convention. Generate noise before selecting surviving samples. Record actual sample loss; do not equate angular fraction with visibility fraction.

Freeze the full-coverage angular grid and mask for both coverage conditions. Keep weights on surviving data unchanged and use a common evaluation beam. The coverage comparison intentionally changes both sampling and sensitivity.

### Small run

For each coverage condition:

1. Image all three noise levels with the normal adaptive controls.
2. Define one fixed absolute threshold from `3 × residual scaled MAD` in the low-noise adaptive run's fixed off-source region. Record the numerical value; do not tune it against eC. If the estimate is invalid or zero, report the problem rather than inventing a threshold.
3. Image all three levels with that same absolute threshold, `nsigma=0`, and `dirty_peak_fraction=None`. Leave mask, loop gain, and other settings unchanged.

Total: 2 coverages × 3 levels × 2 stopping policies = 12 images. Thresholds may differ between coverage conditions; this tests adaptive versus fixed stopping within each coverage, not a single threshold across all data.

Use a common diagnostic ceiling of 10,000 minor iterations for both policies. This is a deliberate local runtime bound. If any case hits it, mark it “iteration limit reached”; do not interpret it as threshold convergence. Do not automatically increase the ceiling.

### Report and interpretation

- Small multiples by coverage: noise strength versus recovered flux ratio, eC, and iteration count. Two clearly labeled lines: “normal noise-based stopping” and “fixed stopping level.”
- A compact table of actual stopping reasons and thresholds. Plot residual peak and threshold only if their definitions are comparable.
- At full coverage, show recovered-model and residual images for all three noise levels under both policies. Keep each image family's scale fixed; label residual images as material left unfitted.
- Explain whether fixed stopping reduces the missing-flux trend and whether it improves or worsens eC. More components or lower residuals alone are not evidence of better recovery.

If fixed stopping improves flux recovery but adds false structure, say both. If the trends persist under fixed stopping, noise has effects beyond the adaptive threshold. A change across uv-coverage cannot be assigned solely to CLEAN stopping.

Optional follow-up: repeat only the most informative paired comparison with two more noise seeds. The initial single-seed result is illustrative, not a significance test.

## Experiment 3: noiseless image sampling

### Question and small run

Does smaller image pixel size lower a numerical reconstruction floor enough to matter for eC? This tests image sampling, not all aspects of visibility gridding or the accuracy of its convolution kernel.

Reuse the noiseless 2241+098 MS. Start from a 256×256 grid using the reference cell size c, then image `(512, c/2)` and `(1024, c/4)`. If a historical 256-pixel grid is not available, construct and label this as the experiment's reference grid. Keep the same angular field, center, source position, angular mask, visibility weighting, and evaluation beam. Ensure automatic grid sizing/clamping does not undo the requested scales.

Use `nsigma=0`, a fixed threshold of `1e-7 × true flux` Jy, no dirty-peak fraction, and 10,000 minor iterations for all three. The threshold is a defined numerical probe, not a recommended production setting. Record cases that reach the iteration ceiling.

Evaluate eC on each native grid over the same angular region and beam with correctly represented truth. Check pixel-area conventions: model pixels are Jy/pixel, while convolved images are Jy/beam. Use direct convolution with adequate padding. Common-grid interpolation may be used for display, but not as an unverified replacement for the metric.

### Report and decision

- Plot residual MAD/flux, residual peak/flux, and eC against actual pixels per beam; retain exact values in a table. Use log y only for positive values and show zeros explicitly.
- Show residual and model-minus-truth cutouts on common angular axes, with a beam marker and common scales. Add one central residual slice if the images are too faint to interpret.
- Show elapsed time alongside the numerical improvement.
- State whether there is a consistent decrease, a plateau, or an iteration-limited result. Compare the absolute eC floor with the project's practical 0.05 tolerance; that tolerance is not a significance threshold.

If the starting eC is already negligible relative to the effects studied, retain the cheaper production sampling. A centered point source is a favorable special case; a null result does not prove arbitrary source structures are well sampled.

Optional follow-up: a half-coarse-pixel source offset, held fixed in sky coordinates across grids, only if investigating pixel placement becomes necessary. No automatic expansion into gridder/kernel sweeps.

## Experiment 3b: finer Fourier-space (uv) gridding

Added 2026-11-23 after reviewing the completed image-sampling experiment. **Plan only; not yet implemented or run.** This is a separate follow-up with three new imaging cases; the original 27-case run remains unchanged.

### Question and what “resolution” means

Does using finer cells in the Fourier grid reduce the noiseless residual or improve CLEAN recovery, while keeping the image pixel size fixed?

For an FFT image with N pixels and angular pixel size c in radians, the corresponding Fourier-grid spacing is `Δu = 1/(N c)` wavelengths (and similarly for v). The original experiment increased N while decreasing c, keeping N c constant: it did **not** refine this Fourier spacing. Here increase N with c unchanged. This enlarges the computational field of view and makes the uv grid finer; it does not add measured baselines or improve the instrument's angular resolution.

CASA's ordinary tclean interface couples the Fourier grid to the image geometry. Do not invent a separate uv-resolution parameter, change kernel oversampling, or use `npixels` as a substitute: `npixels` affects density weighting. See [NRAO imaging workshop: gridding and Fourier image geometry](https://www.aoc.nrao.edu/events/synthesis/2024/Marvil_Imaging2024.pdf) and [CASA synthesis imaging: weighting and gridding](https://casadocs.readthedocs.io/en/stable/notebooks/synthesis_imaging.html).

### Three-case local experiment

Reuse the same noiseless 2241+098 visibility construction and reference cell size c ≈ 0.29664 arcsec. Read the exact value from the retained reference, rather than rounding it in the runner.

| Case | Image size | Image pixel size | Computational field | Fourier-cell spacing |
| --- | ---: | --- | --- | --- |
| uvgrid-256 | 256 × 256 | c | 256c ≈ 75.94 arcsec | Δu₀ ≈ 2716 wavelengths |
| uvgrid-512 | 512 × 512 | c | 512c ≈ 151.88 arcsec | Δu₀/2 |
| uvgrid-1024 | 1024 × 1024 | c | 1024c ≈ 303.76 arcsec | Δu₀/4 |

Use **natural weighting for all three cases** to isolate the gridding change. With Briggs weighting, enlarging the field can also change the uv-density calculation and hence the effective visibility weights, even if the MS WEIGHT column and robust parameter stay fixed. The new natural-weighted baseline must be run; do not substitute the old Briggs-weighted 256-pixel result.

Hold the following fixed:

- Identical noiseless DATA, uv samples, flags, nominal visibility weights, source flux/spectrum/position, and phase center. Verify DATA and invariant hashes across the three cases.
- `gridder='standard'`, the existing deconvolver and loop gain, no taper, and the same explicit natural-weighting configuration. Only image size changes between these three cases.
- Image pixel size and a fixed angular CLEAN mask, identical to the old experiment's central mask. Keep the mask tied to the stored reference geometry, not a newly fitted beam or fraction of the enlarged image. Disable automasking; do not let CLEAN search the extra field.
- The stored reference restoring/evaluation beam. This is a common comparison beam, not a claim that the natural-weighted PSF equals the old Briggs PSF.
- `nsigma=0`, `dirty_peak_fraction=None`, absolute threshold `1e-7 × true flux` Jy, and 10,000 minor iterations. Record actual stopping reasons, including residual stagnation; no automatic threshold or iteration changes.

The primary measurements must use **the same central 256 × 256 angular region in every case**, with the same source aperture and off-source annulus. Convolve the full native model first, then crop C, T, and residuals to that region. Verify WCS alignment and identical pixel coordinates in the crop; do not interpolate. Enlarging the measurement region would confound the comparison by including more residual pixels.

### Implementation and verification

- Add an explicit `uvgrid` experiment to the existing runner, using a fresh output directory such as `runs/tanmoy-uvgrid-20261123`. Do not append cases to or overwrite the frozen original plan.
- Build explicit grids with unchanged `cell_arcsec` and updated `imsize`/`field_of_view_arcsec`; do not reuse `scaled_grid`, which deliberately shrinks the pixels.
- Extend `image_case` to accept an explicit weighting override and include it, the full effective imaging settings, fixed mask geometry, evaluation crop, and source hashes in the cache identity. Verify retained product hashes before reuse.
- Save dirty image, PSF, raw model, residual, common-region metrics, CLEAN diagnostics, runtime, and peak scratch use. Keep one CASA worker and one case MS at a time.
- Record requested N, actual output N, c, and nominal `1/(N c)` spacing. If CASA exposes a different internally padded FFT size in logs, record it separately and report the actual spacing when known; do not claim that requested size proves the internal grid dimensions.
- Before the complete sweep, verify the 256 case and a 512 case: equal pixel size, correctly aligned common crop, identical angular mask support, unchanged visibilities, and the intended Fourier-spacing ratio. Add a small grid/crop test; do not rerun the other experiments.

### Simple report and interpretation

Produce `report.html` and `measurements.csv` in the new output directory. Lead with: “We kept image pixels fixed and made the Fourier grid 2× and 4× finer.” Include the natural-weighting choice in the setup table.

1. Plot common-region residual MAD/flux, residual absolute peak/flux, and eC versus Fourier-cell spacing in wavelengths. Clearly label which end is finer; print exact values and stopping reasons in a compact table.
2. Show aligned residual and model-minus-truth cutouts for all three grids, with identical angular crops and shared signed color scales per row. Add a central residual slice if differences are too faint to see.
3. Show the common-region dirty-image and PSF differences relative to 256, or their maximum absolute differences in a table. This helps distinguish changed gridding from a CLEAN convergence floor. Record runtime alongside the result.

Interpret only differences above numerical precision, with the practical eC=0.05 tolerance as context:

- A consistent reduction means finer uv gridding/larger computational field helps this reconstruction under fixed natural weights. It does not identify a particular kernel defect or create new uv coverage.
- An unchanged floor with the same stagnation stop means no material benefit under these settings; do not claim a converged-threshold test or rule out all gridding effects.
- Better residuals with unchanged eC provide little benefit to the current prediction target.

Keep the present production settings unless the improvement is material. The original noiseless eC was already about 10⁻⁶. This remains one centered point source, so a null result does not establish behavior for off-center or extended sources.

Optional, separate production check: repeat the same three grids with Briggs robust=0.5 if the natural-weighted result shows a material effect. Reuse the original 256 case only after all effective settings and input/product hashes match. Label this explicitly as a combined gridding-and-density-weighting response, not an isolated gridding test. Do not run this extra comparison automatically.

## Experiment 4: existing self-calibration decisions

### Read-only audit

Use `vla-pipeline-qa-v2-val-256-center-on-20261112-0054` or its verified local copy. Do not rerun calibration, flagging, or imaging. Read the actual run/version/settings; do not substitute current documentation defaults for recorded values.

Summarize all available case dispositions cheaply. Select at most six examples deterministically: one low-initial-S/N block, one rejected correction, one retained correction with improved recovery, one retained correction with similar/worse recovery, one mask/model failure, and one other reason if present. Within each category choose the first case by stable ID; absent categories stay absent.

Extract per available case:

- Estimated per-antenna/per-solution-interval S/N, configured proceed threshold, and attempted intervals.
- Gain-solution flags, acceptance checks, retained interval, and exact failure/stop reason.
- Before/after eC, reference eC, image S/N/RMS, and flag fraction where retained.
- Separate attempt, retained application, and recovery outcome. A failed later trial does not erase an earlier retained correction.

Do not infer missing numerical S/N from a categorical reason. If only rendered HTML exists, audit what it exposes and list the missing native fields. No replacement runs to fill gaps.

### Report

- Count plot for actual recorded outcomes, with unavailable cases explicit.
- Before/after eC paired plot for selected examples; show matched reference as a separate marker and explain that it is a benchmark, not a guaranteed achievable minimum.
- A short case table: “What was attempted / Why it stopped / Was a correction kept? / Did source recovery improve?” Include the original technical reason in expandable details.
- Reuse existing before/after thumbnails only when available and comparable; do not compare independently stretched images as evidence of improvement.

Conclude in terms of algorithm decisions and recovery measurements. Do not label a blocked case fundamentally unsolvable, or a retained correction physically correct. Flagging and self-calibration are separate actions whose tradeoffs cannot be collapsed into one universal solvability test.

## Report format for all experiments

Write `runs/tanmoy-local-<date>/report.html` with links to four short experiment pages and a downloadable `measurements.csv`. Use local PNG assets and ordinary HTML; no external service, network asset dependency, or presentation export is needed.

Each page should answer, in this order:

1. What question did we test? One sentence.
2. What changed, and what stayed fixed? A short table.
3. What happened? Two or three readable plots/image panels, not a wall of diagnostics.
4. What does it mean for this project? A short observed-result statement and its limit.
5. Should we change anything? Recommend a specific change, no change, or a bounded follow-up based on the evidence.

Use “source recovered by CLEAN,” “error relative to the known source,” and “material left in the residual.” Define eC once: 0 is exact model recovery; 1 is the error of an empty model; values can exceed 1. Use signed diverging scales for difference images and a zero line for signed damage. Distinguish shared scales across cases from separate scales for different image products. Include field of view, units, and true-flux normalization in captions.

Show failed or missing cases; never silently drop them from plots or counts. Keep raw settings and logs in a collapsed technical-details area. Conclusions must come from measured outputs, not hard-coded expected explanations.

## Proposed command interface and execution sequence

These commands are an interface to implement, not existing runnable commands:

```bash
python -m scripts.tanmoy_local_experiments plan --output runs/tanmoy-local-20261123
python -m scripts.tanmoy_local_experiments run --output runs/tanmoy-local-20261123 --experiment order --smoke
python -m scripts.tanmoy_local_experiments run --output runs/tanmoy-local-20261123 --experiment order --resume
python -m scripts.tanmoy_local_experiments run --output runs/tanmoy-local-20261123 --experiment stopping --resume
python -m scripts.tanmoy_local_experiments run --output runs/tanmoy-local-20261123 --experiment sampling --resume
python -m scripts.tanmoy_local_experiments audit-selfcal --output runs/tanmoy-local-20261123
python -m scripts.tanmoy_local_report --input runs/tanmoy-local-20261123
```

Use the repository's existing CASA launcher/process pattern for imaging; use the existing plotting Python environment for reports. `plan` resolves inputs and writes the case manifest without imaging. `--smoke` runs the noiseless control and the paired current/alternative case for the archived seed, then renders a partial report. It must not launch the other experiments. Smoke cases are reused by the full order run.

Before proceeding beyond smoke, check the visibility equations, frozen flags/weights/geometry, finite metrics, actual threshold settings, and one rendered image panel. Estimate remaining runtime from measured costs; log the estimate. Execute the initial plan only, with no optional follow-up automatically added.

## Validation and completion

Add small meaningful tests for the two visibility equations, unchanged-baseline behavior, A=1/zero-noise equivalence, cache rejection when imaging settings change, and common-angular-field calculations. Reuse existing metric tests. One CASA smoke comparison should confirm that the runner reproduces the ordinary helper's output under identical settings.

Check that the planned case count is at most 27, records reconcile with completed/failed/missing counts, plot data agree with CSV values, and all local HTML assets resolve. Visually inspect each report page for legible labels and honest color scales. Do not broaden testing or simulation after these checks pass without a new concrete issue.

Deliver the report link, actual run count/runtime, and one evidence-based sentence per question. Keep changes to production simulation assumptions as a separate decision informed by these experiments.

## Context and technical references

- Obsidian: Week 13 RadioastroML Update 2026-11-25; linked Weeks 10–12; Negative Recovery Damage; CLEAN Recovery Metrics; Pipeline Evaluation Setup.
- Existing local report: `runs/negative-damage-dimming-20261109/report.html` where available; the vault also contains a copy under `Assets/HTML/`.
- [CASA tclean iteration controls](https://casadocs.readthedocs.io/en/latest/api/tt/casatasks.imaging.tclean.html): nsigma and absolute/major-cycle stopping controls. Record the installed version for actual experiments.
- [NRAO automated self-calibration](https://science.nrao.edu/srdp/self-calibration-preview): per-interval S/N eligibility and post-solution acceptance checks; these are not universal guarantees of physical recoverability.
