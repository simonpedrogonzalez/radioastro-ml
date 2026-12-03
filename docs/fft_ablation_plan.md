# Fourier-feature ablations: decisions first

Status: core implementation and the completed `fft-ablations-v1` campaign report are available. **Visual explanation report requested 2026-12-01: specified in §10, not implemented yet.** The §9 radial revision passes its fixed gate 22/22; its boundary-sensitivity limitation remains reported separately. Older synced HTML can predate the reviewed recommendation rules; regenerated reports must identify their reporting-code version.

## 1. Scope and changes from the first draft

Find the best **tested** Fourier features individually, then in combination. Keep separate winners for **eC RMSE** and **joint loss J**, and distinguish a numerical winner from convincing evidence to change features.

The earlier draft had avoidable confounds and cost. This revision:
- compares peaks with the same cutoffs and feature count as their cell-based control;
- compares radial correction with an identical summary of uncorrected values;
- tests window/peak and normalization/background interactions even if neither change wins alone;
- postpones broad parameter sweeps and thousands of CASA noise-image operations;
- reuses extraction, completed configurations, and the existing loss/metric code.

**Fixed protocol:** fit `runs/dataset-v2-matched-train`, evaluate/select on `runs/dataset-v2-matched-val`. Use `all22`, `xgb_mlp`, `with_dirty=True`, seeds **42/43/44**, unchanged targets, grids, weights, and early stopping. Preserve the train-only source-held-out OOF experts. Shared XGB/MLP selection uses val J; independent XGB uses each output's val loss, as now. Fit reference statistics/imputation/scaling on train only. No new outer cross-validation or test-set evaluation.

All configurations use the same rows, machine/software/thread settings and tuning budget. Training-derived target scales must match across final fits. Save hashes, recipe, feature names, raw/decoded predictions, and every seed's scores. Validation selection is intentional; bootstrap intervals do not remove selection optimism. Never overwrite the original datasets/reports.

## 2. Stage A: individual versions — 29 configurations

Every entry below means **all22 + the indicated Fourier block**, except B=all22 alone. C is the convolved CLEAN model; R is residual. `X` means run once for C and once for R. All original recipes use power, no image window, and independent non-DC cells. Reuse identical configurations; the counts below include their controls exactly once.

| IDs (count) | Change and exact comparator | Decision supported |
|---|---|---|
| B, C0, R0, C0+R0 (4) | No Fourier features; original C only; original R only; original pair | Which channel helps, and do they complement each other? |
| Xconc, Xgeom (4) | Six original concentration features alone; two original geometry features alone; compare with X0 | Does concentration, geometry, or their combination help? |
| Xwin (2) | Tukey alpha=0.25 instead of no window; otherwise X0 | Does mild edge tapering help? |
| Xk, Xpct (4) | Four fixed shares at 1/3/10/30 cells versus four shares at 0.1/0.3/1/3%; retain the same two geometry features | Fixed counts versus fractions, without changing feature count; compare both with original six-share X0 too |
| Xpeak, Xpatch (4) | Replace Xk's four cell shares with four distinct-peak-height shares or peak-neighborhood shares; retain Xk geometry | Separate structures versus individual cells; peak height versus integrated peak power |
| Rmask, Rhalf, Rq (3) | Same PSF mask at 0.001; rank raw power, partially divided power, fully divided power | Rmask vs R0 isolates masking. Rhalf/Rq vs Rmask isolates division. |
| Rscore, Rbg, Rscore+H, Rbg+H (4) | Same mask and six-value summary, applied to raw log power or radial excess; repeat both with background profile H | Does radial correction help, and does preserving the removed background help? |
| Xdir (2) | Add peak-only angular concentration and all-cell fourth harmonic to Xk | Does additional directional structure help? This tests the two-feature bundle. |
| M0 (1) | Raw CLEAN components instead of convolved C; otherwise C0 | Does restoring-beam smoothing hide useful information? |
| Rcontext (1) | Rmask plus five PSF/support descriptors | Is supplying coverage context better than dividing by PSF? |

**Do not reject a channel using control/corrupted AUROC or one selected image.** Every core configuration receives the same three-seed downstream evaluation. Cheap synthetic checks establish correctness, not predictive usefulness.

### Definitions needed for matched comparisons

- **Legacy features:** preserve `scripts/features/fourier.py` exactly for C0/R0. Keep `s`, FITS geometry and support loading. Existing share features use log-share/control z; that pooled affine transform is not a separate ablation. New non-share features are used directly, with ordinary model preprocessing.
- **Window:** `W*(x-sum(W*x)/sum(W))`, with a separable Tukey window. Window the PSF too for windowed normalization tests, without subtracting its mean. Use the same W in both arms of a comparison. This is image tapering, not CASA uv tapering.
- **PSF correction:** `D=P_PSF/max(P_PSF)` on independent non-DC cells; support `D>=0.001`. Ranking weights `P_R/D^alpha`, alpha=0/0.5/1. Normalize weights to sum one. Rq is PSF normalization, not demonstrated noise whitening.
- **Peaks:** find 3x3 local maxima on the full plane, collapse plateaus deterministically, merge conjugate partners, and suppress peaks within 3 Fourier pixels of a stronger peak (distance modulo conjugacy). Rank by peak height. For Xpatch integrate radius-1-pixel disks clipped to support, counting each pixel/conjugate pair once. Use the same top 1/3/10/30 cutoffs and whole-support power denominator as Xk. If fewer peaks exist, use all available peaks; zero-power input is missing. Keep peak counts as diagnostics, not additional inputs. Retain Xk's original two geometry features so only the concentration definition changes.
- **Direction bundle:** angular concentration `abs(sum(P*exp(2i*theta)))/sum(P)` over the top 10 distinct peaks; fourth harmonic with `4i*theta` over all eligible cells. Coordinates/weights match Xk. If this bundle wins, the conditional follow-up below separates its two contributions.
- **Radial reference:** use Rmask support and `a=log10(max(P/sum(P),1e-12))`. Use the local radial fit and detrended scatter specified in §9; the original four-band estimator with constant endpoints is superseded. Keep `z=(a-background)/max(scatter,0.05)` in dex and eight H descriptors. Report fit coverage, floor use and missing counts.
- **Matched radial summaries:** T(v) = mean of the largest 1/3/10/30 values, mean of the top 1%, and frequency of the largest value. Rscore=T(a); Rbg=T(z). Do not clip z to positive values or change T between arms. H is estimated from that case without labels. This adapts GRIDflag's local-background idea, not its unavailable within-cell visibility statistics.
- **Coverage descriptors:** retained-cell fraction, discarded residual-power fraction, PSF effective-cell fraction `1/(N*sum(p^2))`, PSF angular concentration, and PSF power-weighted mean radius. Compare with Rmask, not only with B.
- **Numerics:** invalid PSF maximum/zero total power gives missing features; never divide by zero or remove rows. Preserve undefined reference-z handling, record tiny control MADs and denominator quantiles, and distinguish missing from physical zero. Use identical training-control references when comparing backends; fit recipe-specific references only on train for ML.

## 3. Stage B: targeted interactions, then feature combinations

**First complete these three small factorial comparisons, regardless of individual rankings.** They test plausible interactions the original winner-only search could miss. Four arms per comparison separate each main effect from the combined effect.

| Comparison | Four arms | New configurations beyond Stage A |
|---|---|---:|
| Window × integrated peaks, separately C/R | Xk, Xk+window, Xpatch, Xpatch+window | 4 |
| PSF division × radial background, R | T(a), T(z), T(a_q), T(z_q), same support and summary | 2 |
| Window × PSF division, R | Rmask, Rq, windowed Rmask, windowed Rq | 2 |

For the second row, `a_q` is log normalized Rq power and `z_q` uses its fitted radial background; omit H from all four arms. For the third, use one fixed unwindowed PSF mask for all four arms to isolate division/window effects; recompute the denominator from the windowed PSF with floor 0.001 of its independent-cell maximum. Report floor activation. Each new arm also appears in the individual-version leaderboard. No further automatic Cartesian product of recipe switches.

**Then combine feature blocks:** from Stage A/B, retain the lowest-eC and lowest-J block for each channel (at most four distinct blocks). M0 belongs to C. Fit all22 + every nonempty subset: at most 15 subsets, of which the selected singles already exist, so **at most 11 new configurations**. This permits C+R and two complementary representations of the same channel. Keep B and original C0+R0 as references even if not shortlisted. Save explicit feature provenance; deduplicate by definition, not merely correlated values. Refit experts for changed inputs.

For each combined winner, compare with its already-tested leave-one-block-out subsets. This shows whether a block adds value in context; standalone rank alone cannot establish that. Do not claim exhaustive global optimization beyond these candidates.

**Finally check the existing image blocks:** for each distinct eC/J-winning Fourier set F (at most two), compare F added to each of `all22+energy`, `all22+radial`, `all22+energy+radial` against the matching no-FFT baseline. At most **9 new configurations**. Rank all tested final configurations, including the no-FFT alternatives; Fourier features are not required to win.

**Core ceiling: 29 + 8 + 11 + 9 = 57 configurations, 171 MLP fits**, usually fewer after reuse. Each configuration also has the existing XGB grid/OOF work; the three seeds vary the MLP only. Time the baseline fitting and one-source extraction, then publish estimated wall time before the full batch. Cache shared transforms/extraction and verified completed fits. Avoid a one-seed screening stage: apparent differences could just be initialization.

## 4. What evidence is enough to choose?

Report both numerical winners, then a recommendation for each objective. Use these predeclared planning defaults (freeze before fitting):

- **Practical improvement:** at least 1% relative reduction in eC RMSE or J against the matched comparator. Also give absolute deltas, so the threshold is transparent.
- **Supported improvement:** practical improvement plus a paired 95% source-bootstrap interval for that metric's relative change entirely below zero. For an unqualified recommendation, the other leading metric's interval must exclude deterioration above 1%. Otherwise label the eC/J tradeoff or unresolved risk explicitly.
- **Equivalent for this decision:** paired intervals for both eC and J lie entirely within +/-1%. Prefer the simpler/smaller feature set. Exact ties use feature count, then recipe ID.
- **Inconclusive:** intervals permit meaningful improvement and deterioration. Keep the simpler incumbent for use; retain the candidate's numerical rank without calling it a proven gain. More seeds on the same 21 validation sources do not settle source-generalization uncertainty.

Show eC<0.1 and eC>1 slices, all other targets, and per-source changes beside the recommendation; flag significant slice regressions. For finalists, recompute ranking with each validation source omitted (no refitting) and report how often it changes. A gain driven by one source is weaker evidence. These intervals and stability checks describe this validation set, not independent confirmation after searching many versions.

## 5. Reporting: eC and J lead every leaderboard

One HTML report and CSV/JSON, with individual versions, interactions, block combinations, and final image-block checks. Every row: recipe ID, plain-language change, comparator, channels, feature count, **eC RMSE, J**, both ranks, mean over seeds, seed range, and deltas. Never rank by ensemble predictions while displaying mean per-seed scores.

Add a prominent **“Start here: what the FFT tests mean”** link to the visual companion specified in §10. Link each recipe name to its explanation and illustrated matched comparison.

`ml.multitask.raw_losses` already saves:

`J = L_d_scaled + L_y_scaled + L_b + L_p_scaled + L_eD_scaled`

`L_y_scaled` is eC's scaled MSE; `L_b` is presence BCE. The d, p and presence terms each average three outputs. J is a loss over **11 predictions**, not another predicted target. Preserve all weights and training scales. The present image-feature report omits J and dirty targets despite saving them: fix reporting rather than defining a new objective.

| Outputs | Metrics for every configuration |
|---|---|
| eC | RMSE, MAE, R²; RMSE for eC<0.1 and eC>1 |
| J | Total and all five component losses |
| d_amp, d_phase, d_noise | RMSE, MAE, R² overall/active; absent-row RMSE |
| presence_amp, presence_phase, presence_noise | BCE, AUROC, average precision, Brier, precision/recall/F1 at 0.5 |
| dirty_amp, dirty_phase, dirty_noise (p) | RMSE, MAE, R² overall/active; absent-row RMSE |
| eD | RMSE, MAE, R² |

Reuse `task_metrics` and save complete per-seed metrics. Bootstrap only decision metrics eC RMSE/J and the eC slices, using 1,000 identical source resamples for compared models. Use cached per-row squared errors and raw-logit losses; verify their means reproduce `raw_losses` exactly, including o/pi weighting. Do not recompute scales per resample. This avoids unnecessary per-target bootstrap work. Undefined scores retain counts and display as missing. Matched controls, B, original C0+R0, and simpler finalist alternatives are explicit comparators.

## 6. Checks and implementation

**Keep the requested CASA–NumPy prerequisite small and finite.** Use `ia.fft()`, not MS-prediction `ft()`. Check six synthetic fixtures covering centred/displaced points, on/off-grid fringes, noise, and zero/masked input; distribute windowed and rotated/non-square geometry across these fixtures, not a Cartesian product. Add C/R/PSF for one control and one corrupted case from three training sources (18 real planes).

Feed identical preprocessed pixels/precision to both backends. Fix a documented adapter for axis order, normalization, shifts and reference-pixel phase using synthetic fixtures. Then compare complex transforms, normalized power, coordinates and final features, with identical downstream code/reference statistics. Ignore phase at negligible amplitudes; handle tied maxima and support-threshold ties explicitly. Choose precision-appropriate absolute/relative tolerances before inspecting real-plane differences. Save errors/versions/pass-fail; resolve material discrepancies before ML. If equivalent, keep NumPy and do not train separate backend models. Run on CHPC if CASA is unavailable locally.

Add only tests that protect a scientific decision: legacy equality; peak conjugacy/neighborhood counting; synthetic radial envelope with injected peaks; zero/near-zero denominators; fixed-mask comparisons; aligned rows; J/bootstrap equality; and manifest deduplication. One-source extraction smoke does not estimate model performance. Reuse existing energy/radial/FFT tests.

Implementation: add explicit recipe definitions in `config/fft_ablations.json`, extraction in `scripts/features/fourier_variants.py` / `extract_fourier_variants.py`, and a small `ml/fft_ablation.py` orchestrator reusing `image_feature_experiment.fit_set`. Preserve legacy `fourier.py`. Add `scripts/check_fourier_backends.py`. Store separate feature tables and outputs under `runs/fft-ablations-v1/` and `ml/runs/fft-ablations-v1/`; check dataset/recipe/code hashes on resume. Skip configurations whose complete train/val input matrices are exactly identical, recording the alias. High correlation alone is not enough to skip a fit. No generic optimization framework or interactive app is needed.

## 7. Conditional follow-ups — not part of the core batch

| Follow-up | When worth doing | Smallest useful comparison |
|---|---|---|
| PSF thresholds 0.0001 and 0.01 | Full/partial division shows a practical benefit or diagnostics show threshold sensitivity | Chosen exponent and raw R on identical masks at each threshold: four added configurations |
| Hann window | Tukey shows practical benefit and edge leakage remains in training diagnostics | Hann versus Tukey on the affected recipe/channel only |
| Direction-bundle breakdown | Xdir improves over Xk | Drop each of its two added descriptors separately, two fits per qualifying channel |
| Magnitude vs power / effective-cell count | Core results leave a concrete concentration problem: e.g. unstable strongest-cell domination | One predeclared alternative versus its matched recipe; no large cutoff sweep |
| True Briggs/noise normalization | PSF/context results or training controls show unresolved coverage-dependent noise structure, and actual weights/flags/gridding are available | First pilot at three observations: 8 noise realizations through the fixed linear operator, with a second independent batch to assess stability. Only then budget wider extraction and compare raw versus noise-normalized R on identical support. |

Do not automatically launch the former 32-realization-per-observation/window campaign. A PSF is not a noise-variance map; a linear dirty-noise map is not automatically the post-CLEAN residual noise distribution. The pilot must demonstrate a stable, relevant expected-noise shape, using nominal assumptions rather than injected corruption labels. No reimaging/CLEAN parameter sweep is needed for the image-feature core. Pairwise peak separations and further harmonics remain deferred until simpler geometry shows useful signal.

Sources: [existing plan](image_features_plan.md), [GRIDflag §2.1](https://arxiv.org/pdf/1711.00128#page=3), [CASA imaging weights](https://casadocs.readthedocs.io/en/stable/notebooks/synthesis_imaging.html). The paper motivates radius-dependent backgrounds; the image-FFT adaptation and its benefit are hypotheses tested here.

## 8. Implementation and run (2026-11-30)

| File | Role |
|---|---|
| `config/fft_ablations.json` | The 29 Stage A + 8 interaction configurations: exact columns, plain-language change, matched comparator(s) and the question each comparison answers; the four 2x2 interactions; margin, bootstrap, seeds. |
| `scripts/features/fourier_variants.py` | All variants per case (`<channel>.<variant>.<key>`, 439 columns): C/R/M `base`, C/R `win`, R `mask`/`half`/`q`/`maskwin`/`qwin`, coverage descriptors, diagnostics. `base` and `q` equal legacy `fourier.py` bit for bit (checked per case during extraction). |
| `scripts/features/extract_fourier_variants.py` | One table per split (+ `<table>.json` diagnostics), hash-tied to `<split>.npz`, `plan.json` and the feature code. |
| `scripts/check_fourier_backends.py` | CASA `ia.fft` vs NumPy (§6): transforms, coordinates, variant features **and the §9 radial features**. |
| `scripts/check_radial_reference.py` | The fixed §9 correctness gate (22 synthetic checks), a reported 20-seed boundary-sensitivity diagnostic, and the old-vs-new diagnostic plot. |
| `ml/fft_ablation.py` | Runs stages A, B-int, B-comb (automatic block selection), C; resumable; aliases byte-identical input matrices. |
| `ml/fft_ablation_report.py` | `report.html`, `summary.json`, `leaderboard.csv`, `comparisons.csv`, `all_metrics.csv`. |
| `tests/test_fft_ablation.py` | §6/§9 decision tests (17). |

Commands (CHPC; each writes a fresh path and refuses to overwrite):

```
bin/run casa scripts/check_fourier_backends.py --run runs/dataset-v2-matched-train --sources 3 --output runs/fft-ablations-v1/backend_check.json
bin/run ml python -m scripts.check_radial_reference --output runs/fft-ablations-v1/radial_check.json
bin/submit ml-cpu python -m scripts.features.extract_fourier_variants --run runs/dataset-v2-matched-train --output runs/fft-ablations-v1/train.npz --jobs 8
bin/submit ml-cpu python -m scripts.features.extract_fourier_variants --run runs/dataset-v2-matched-val --output runs/fft-ablations-v1/val.npz --jobs 8
bin/submit ml-cpu python -m ml.fft_ablation --output ml/runs/fft-ablations-v1 --jobs 8
# after an interruption: rerun the same command (completed configurations are reused); report only: add --report-only
```

**Gate (checked before any fitting; `--report-only` is not gated).** The runner refuses to start unless all of the following hold:
- `backend_check.json` exists, passed, and used ≥ 3 real training sources. `--allow-incomplete-backend-check` accepts fewer sources, for local smoke only.
- `radial_check.json` passed for exactly the `fourier_variants.py` the tables were extracted with.
- `runs/image-features-v2/{train,val}.npz` exist (needed for stage C).

Tables must carry feature version 2. Expected cost: extraction about 0.8 s/case/process (about 20 min for train+val at 8 jobs); about 1 min per configuration (the image-feature runs took 45–70 s), so at most about 1 h for 57 configurations. The runner prints the measured mean time and remaining estimate after every fit.

Implementation decisions and deviations:
- **Report:** opens with an answer box per objective (eC, J). Each box gives the best configuration over **every** complete configuration (all22 only, every Fourier set, and the final energy/radial sets), its improvement vs all22 (eC RMSE on all rows and on eC > 1, plus J), stability under single-source omission, the recommendation, and the best Fourier-only set.
  - **Recommendation rule (§4; updated after review):** a proposed change must improve the lead metric with support, while the other metric's upper uncertainty bound allows at most 1% worsening, against every simpler reference and the incumbent regardless of feature count. Apply the guard to fallback candidates too; keep the incumbent if no candidate passes. An equivalent smaller set can replace the status quo when both intervals lie within ±1%.
  - **The incumbent C0+R0 is always a comparator, whatever its input count.** Keep numerical eC/J winners visible even when they fail the recommendation guard. Explain trade-offs explicitly; a warning does not make a failing candidate an approved recommendation.
  - **Leaderboard columns:** eC RMSE (all), its improvement vs all22, eC RMSE (eC > 1), its improvement vs all22, J and its improvement vs all22. Improvement is positive when better and comes with a 95% interval and a verdict. The CSV keeps signed change (`*_rel_vs_B`, negative = better).
  - **All outputs** are reported for every configuration, in the report and in `all_metrics.csv`, following the §5 table: including the eC < 0.1 / eC > 1 RMSE slices, and active-row MAE for dirty_amp/phase/noise. Then one table of every controlled comparison with a plain answer (Yes / No difference / Worse / Trade-off / Inconclusive, §4 rules), the leaderboard with a forest plot against B, the 2x2 interaction grids, combinations with leave-one-block-out, the image-block check, finalist slices, all outputs, per-source changes and checks.
- **Peaks:** a cell is a peak if it is >= its 8 neighbours (periodic) on the support-clipped plane read from each cell's Hermitian representative (exactly symmetric). Plateaus are labelled with periodic 8-connectivity and represented by their smallest canonical index, so a plateau crossing the plane edge and its conjugate image count as one peak. Suppression stamps radius-3 disks around each accepted peak and its conjugate (periodic), which is equivalent to the distance rule.
- **Radial reference:** replaced by the §9 estimator (see "§9 implementation" below). The old four-band code survives only in the gate script, for the comparison plot.
- **Window × PSF division:** the windowed denominator is floored at 0.001 of its own independent-cell maximum, on the fixed unwindowed support; the number of floored cells is a diagnostic.
- **Shares:** `S.*`, `peak.k*` and `patch.k*` enter as the training-control z of the log share; everything else (geometry, T, H, coverage) enters directly. Windowed arms use windowed geometry, so the window is the only change within each 2x2.
- **Reuse:** a fit is reused only if its key matches all of: the definition, the seeds, the dataset npz, the feature code, `ml/multitask.py`, the source of `image_feature_experiment.fit_set`, and **the hash of the freshly built input matrices**. A corrected feature value therefore refuses the old folder instead of reusing it.
  - "Complete" means `config.json` is marked complete and every seed has its `results.json` and prediction file.
  - The registry is rebuilt on every run, in stage order. Aliases (byte-identical matrices) only point to fits completed in that run, so a partial `--report-only` never references missing predictions.
- **CASA backend:** `ia.fft` = `fftshift(fft2(ifftshift(x)))`, unnormalized, phase origin at pixel n//2. It works from single-precision pixels even for a double image, so both backends receive the same float32-rounded pixels. Local result: 12/12 pass (6 synthetic + 6 real planes of 0449+113), power agreement 1e-15, features 6e-13. Keys that depend on which cell ranks first are reported, not tested, when the top cells tie exactly; that happens only for synthetic flat spectra. A rotated WCS cannot be represented on CASA's UV axes, so its coordinates are reported only.
- **Local smoke** (1-source dataset split into 5 fake sources, placeholder CLEAN2 columns, in memory only): every stage, resume and the report ran. Its scores mean nothing. With one control, every share z is NaN, and the alias check correctly merged the resulting identical matrices.

### 8.1 Addendum (2026-12-01): original Fourier sets inside the final model

The first run tested the winning redesigned set F on top of energy/radial but never the original features there, so "does the redesign beat simply keeping C0+R0?" was unanswered (all22 + F vs all22 + C0+R0 was unclear: eC −4.8% [−9.8%, +1.7%]). Stage C now also fits each context (energy, radial, energy+radial) with `context_references` = C0+R0, C0, R0 (9 configurations). `context_additions` also fits energy+radial + [C0+R0 + F] (column union; one fit per distinct winner, here 1), asking whether anything from the redesign adds to the original features. Report §5 adds "Does the redesign beat the original Fourier features?" (F instead of, and added to, C0+R0 in the same context); the context + original sets are references in the recommendation guard. Rerunning the same command on the finished output fits only these 10 (all other fits are reused by key); the report is rewritten.

```
bin/submit ml-cpu python -m ml.fft_ablation --output ml/runs/fft-ablations-v1 --jobs 8
```

## 9. Fix the radial correction before evaluating it

**Question:** does removing a smooth radial background make localized excess more informative for eC/J? The old estimator cannot answer this cleanly: on a smooth 256² `P ∝ r^-2` spectrum it produced `max(z)=7.79`, which still outranked an outer peak amplified 100-fold.

**Connection to the paper:** [GRIDflag §2.1](https://arxiv.org/pdf/1711.00128#page=3) estimates a smoothed background and local scatter from binned residual visibilities, allowing for radial variation and excluding contaminated bins. Annulus widths balance radial resolution and sufficient samples. Our image-FFT log-power estimator is an adaptation; the four fixed log-radius bands and constant endpoint extrapolation were our choices, not prescriptions from the paper.

### Replacement definition

1. **Fit the radial slope locally.** Keep the existing PSF support, independent cells, log power `a` and log radius `t=log10(r)`. Use robust local-linear fits `a ≈ b0 + b1*(t-t0)` on 32 equally spaced anchors spanning the supported t range, including both endpoints. Start with the 64 nearest cells in t (include distance ties); expand as needed for at least 32 retained cells at three distinct radii. Use the same deterministic neighbourhood rule for raw and PSF-divided power. Freeze the robust-fit settings on the checks below before any ML selection.
2. **Measure scatter after detrending.** Reject large positive residuals relative to the local fit, refit, and estimate `1.4826*MAD` from the detrended residuals. Use two rejection/refit rounds with threshold `median(residual) + 3*max(1.4826*MAD, 0.05)` dex. Retain the 0.05-dex denominator floor. This keeps the smooth radial slope out of the noise estimate.
3. **Cover the boundaries with data.** At the first/last radius, use a one-sided local fit supported by nearby cells. Interpolate fitted background/scatter between adjacent supported anchors only; never bridge an invalid anchor or extend a distant anchor as a constant. If adequate local data cannot support an endpoint or interval, mark it unsupported and report its extent. Do not routinely discard short baselines to make the test pass.
4. **Keep the comparison matched.** Define one common valid-cell intersection from the raw and PSF-divided profiles for every radial arm: Rscore, Rbg, both +H versions, Rqscore and Rqbg. Calculate each T on those same cells, report their fraction of the original support, and retain all dataset rows. Sample the fitted background and detrended scatter at the four original log-band centres for H (eight fixed positions; missing where unsupported). Use the same H in each corresponding raw/corrected pair. A wholly unsupported profile gives missing features, not zero excess.

### Small correctness gate — no model training

| Fixture | Required evidence |
|---|---|
| Flat and smooth power-law spectra (`P ∝ r^0, r^-2, r^-4`) on the existing synthetic grid | `max(abs(z)) < 1e-3` across the supported range, including the lowest/highest radii; no manufactured endpoint peak. |
| Smooth curved envelope, with and without fixed-seed scatter | Plot background and radial residual medians. Require `abs(median(z)) < 1` in each populated diagnostic annulus; a systematic inner/outer excess fails the check. |
| Hermitian peak pairs added at low, middle and high radii | Test 10× and 100× local background, not only 1000×. Each injected pair must give the largest excess at its true radius and exceed its corresponding no-peak maximum. |
| Sparse/holed support and constant/zero input | Unsupported regions stay missing, denominators remain finite, and compared arms have identical scored-cell masks. Zero total power remains missing as before. |

Keep these fixtures and thresholds fixed while correcting the estimator. If it fails, revise the fit using synthetic/training diagnostics before the ML batch; do not weaken the checks based on validation performance. Save one compact diagnostic plot showing the old failure and the replacement on the same inputs.

**Implementation and cost:** update `fourier_variants.radial_reference`, the matched Ta/Tz/H summaries, recipe columns if renamed, and the radial tests. Cache each case's required raw/divided profiles. Version and re-extract the feature tables; verify the corrected input hashes before reusing any fit. Replace the old radial recipes in the existing batch—no extra model sweep and no change to the 57-configuration ceiling. The remaining implementation bugs from the audit must also be fixed before launching the batch.

### §9 implementation (2026-11-30)

- **Code:** `fourier_variants.radial_pair` computes the R.mask and R.q profiles jointly. Ta/Tz are calculated on the cells valid in both profiles (`rad.valid_frac` records that share of the support), and H holds background and scatter sampled at the four original band centres. Recipe column names are unchanged. Radial keys exist only for R.mask and R.q; the other variants no longer carry them. Feature version 2.
- **Frozen settings** (updated after the second audit):
  - 32 anchors spanning the supported t range, endpoints included.
  - 64 nearest cells in t (distance ties included), doubled up to 256 until at least 32 cells at 3 or more distinct radii remain after rejection.
  - 2 rejection/refit rounds. A fitted cell is rejected if its **leave-one-out residual** `e_i/(1−h_i)` (`h_i` = weighted hat value; exact for weighted least squares) exceeds `median + 3·max(1.4826·MAD, 0.05)` of the ordinary residuals. Scatter = 1.4826·MAD of the detrended residuals; 0.05-dex floor in z.
  - An anchor is unsupported if no cell lies within one anchor spacing (a hole) or its fit fails. Interpolation runs only between adjacent supported anchors.
- **One revision after the gate failed once (the fit changed, not the threshold):** the first version (unweighted local-linear) failed the noiseless curved envelope, with median z −1.02 in the innermost annulus. At low radius the 64 nearest cells span about 0.8 dex in t. The fit now uses tricube distance weights (standard LOESS). Gate: 16/16.
- **One restated check:** the holed-support check first required that no anchor inside the hole interval be supported. An anchor within one spacing of the hole edge is a legitimate one-sided boundary fit (step 3). The check now requires that no anchor farther than one spacing from data be supported, that no interpolation interval span the hole, and that cells away from the hole be supported.
- **Diagnostic plot:** `radial_check.png`. On smooth r⁻², the old estimator reaches max z 8.05; the new one reaches 9e-14.
- **Real planes** (0449+113, 85 cases): 1576 support cells; exactly 1 of 32 anchors unsupported. At low radius the support has discrete-radius gaps of up to 0.15 dex, more than twice the 0.059-dex anchor spacing. No cell is lost (`rad.valid_frac` = 1). `H.med0/H.sc0` are missing because band centre 0 falls in that gap.
- **Second audit, boundary fix:**
  - The previous "low-radius" fixture sat at 7.5× the minimum radius. A ×10 peak at the actual minimum radius scored 3.26 against a no-peak maximum of 5.31: the one-sided endpoint fit absorbed it (background +0.32 dex, scatter inflated).
  - Fixtures at the actual minimum and maximum radius (×10, ×100) are now part of the fixed gate. A knee envelope (log-log slope −1 → −3) was added as a second smooth-background fixture, so a refinement cannot be tuned to the quadratic one.
  - Leave-one-out rejection lifts the minimum-radius ×10 score to 8.04; all smooth checks are unchanged. **Gate: 22/22.**
- **Reported boundary limitation** (in the gate JSON and the report; not pass/fail). Over 20 further seeds, ×10 detection by the estimator vs an oracle with the true background:

  | Envelope | Minimum radius | Second | Median | Maximum radius |
  |---|---|---|---|---|
  | curved | 13 vs 20 | 15 vs 20 | 17 vs 19 | 11 vs 15 |
  | knee | 16 vs 20 | 18 vs 20 | 17 vs 19 | 11 vs 15 |

  The remaining gap is extrapolation bias and variance where cells are fewest. With the local-linear fit, the minimum-radius background is biased by about +0.12 dex on the quadratic envelope.
- **Alternatives tested and not adopted:**
  - local-quadratic fits (k = 64/128)
  - a smaller neighbourhood (k = 32)
  - a global quadratic or cubic trend plus local-linear on the residuals

  None improves the boundary on both envelopes. The global-trend variant helps the quadratic envelope only because it matches that shape, and is worse on the knee.

## 10. Visual explanation report: what each FFT test actually does

**Deliverable:** `ml/runs/fft-ablations-v1/explainer.html`, linked from the results report and from its recipe IDs. Use short explanations and annotated SVG/PNG figures that also work offline. The reader should understand the inputs, see what changes in the Fourier plane, and then interpret the validation comparison. This is a reporting addition: reuse completed fits and predictions; no new ML sweep.

### 10.1 Decode the names before showing rankings

Start with a small diagram: **model/residual image → mean removal and optional window → complex FFT → power → optional support/correction → selected cells or peaks → features → eC/J predictions**. Show the PSF joining at the support/correction step. Define a Fourier cell as one pixel of the frequency map. The central cell is the mean/DC term; opposite cells form a conjugate pair and are counted once. Image Fourier radius measures spatial frequency; it is different from distance from the source in the image-space radial features.

Generate the exact recipe index, feature counts and comparators from the **completed run's saved definitions**, checked against `config/fft_ablations.json`. Every recipe and combination in the leaderboard needs an entry. Expand abbreviations in titles; keep the ID in parentheses for cross-reference.

| Name | Explain it in ordinary language |
|---|---|
| `B`, `all22` | The 22 existing inputs, with no added FFT features. The current report has **B, not B0**; do not invent a B0 recipe. |
| `C`, `R`, `M`, PSF | C = CLEAN component model convolved with the restoring beam; R = residual image; M = unconvolved component model; PSF = response to a point source. C is not the restored image C+R. |
| `C0`, `R0`, `C0+R0`, `M0` | Original eight FFT features from the named image: six concentration shares plus two geometry values. `0` means the original recipe. C0+R0 adds both eight-feature blocks to all22. |
| `conc` | How much total Fourier power lies in the strongest cells: top 1/3/10/30 and top 0.1%/1%. These are ranked cells, which can be neighbours in one broad peak. |
| `geom` | Two numbers: frequency of the strongest cell in cycles per beam, and how strongly the power aligns along one axis. It is not a reconstruction of the antenna layout. |
| `k`, `pct` | Four concentration cutoffs: fixed cell counts 1/3/10/30, or fractions 0.1/0.3/1/3%. Both retain the original geometry values. |
| `peak`, `patch` | `peak` sums the heights of distinct local maxima. `patch` sums power in small neighbourhoods around those same maxima. Both retain the original geometry values. |
| `win`, `kwin`, `patchwin` | Apply a Tukey image-edge taper, then calculate the corresponding original/cell/patch features. Explain the trade-off: fewer edge discontinuities, but broader Fourier peaks. |
| `Rmask` | Keep cells with normalized PSF power D≥0.001; rank unchanged residual power on that support. Masking itself can change the selected maximum. |
| `Rhalf`, `Rq`, `Rqwin` | Rank residual power divided by √D or D; `Rqwin` also windows image/PSF and floors its windowed denominator on the fixed original support. Show what gets amplified near weak PSF support. These are power ratios, not complex FFT division or established noise whitening. |
| `Rscore`, `Rbg`, `Rqscore`, `Rqbg` | Summarize raw log power, or excess above its fitted radial background; `q` uses PSF-divided power first. All use the same six summaries T and common valid cells. T ranks **cells**, not distinct local maxima. |
| `+H` | Also supply the removed background's level and scatter at four radial locations: eight extra numbers. It adds context without changing the already selected cells or peaks. |
| `dir` | Add two directional summaries: alignment of the ten strongest distinct peaks and a fourth angular harmonic sensitive to fourfold structure. These are distinct from the new image-space radial-Fourier campaign. |
| `Rcontext` | Rmask plus five descriptions of PSF/support coverage. It supplies context without dividing the residual power. |
| `&`, `+`, `energy`, `radial` | Explain combinations by expanding their blocks and deduplicated columns. Energy means image amplitudes; radial means image annuli. Some combinations join two descriptions of the same image; they do not apply one correction after another. |

Explain two different normalizations separately: **control-standardized log-share** compares a feature with training controls; **radial excess z** compares a Fourier cell with neighbouring radii in the same case. Display readable shares such as “40% of power”, then the exact log-share/model-input value. In formulas, `a=log10(max(P/sum(P),1e-12))`, `z=(a−background)/max(scatter,0.05)`. Rq's code divides by unnormalized PSF power; the constant PSF-peak factor cancels in normalized shares, so the D notation gives the same ranked/share features.

### 10.2 One amplitude-corrupted antenna: show the known cause and the observed peaks

Use **one fixed training observation and a matched control**, chosen before looking at validation performance: same sky, UV samples, flags, imaging weights, grid and imaging settings. Prefer an existing amplitude-only case with recorded antenna ID/name and gain. Otherwise make one diagnostic copy with one antenna at **gain 1.5 (+50%)**, other gains unity and no phase error, using the current corruption framework. Reuse the [single-antenna example](single_amp_vs_phase_corruption_simulation_plan.md) where compatible. Record injection order and use the same noise realization; if gains multiply existing noise, state that and keep it out of the signal-only reference. No amplification search to obtain a favourable-looking example.

**Three overlays with different meanings are required:**

1. **Affected measurements:** UV tracks for baselines containing that antenna, using each channel's wavelength and actual flags. A bad antenna affects many baselines; tracks are not automatically a list of isolated peaks.
2. **Expected signal-only response:** with known simulated sky visibilities, compute `ΔV_pq=(g_p conjugate(g_q)−1)Vsky_pq`. Apply the same fixed imaging operator to ΔV, retaining the observation's gridding/Briggs weights and normalization. Fourier-transform that dirty-error image with the same preprocessing as the displayed arm. This supplies independently predicted structure after the image boundary/window, rather than assuming every affected UV sample becomes an FFT maximum. This construction follows the measurement and imaging operators described in [CASA calibration](https://casadocs.readthedocs.io/en/stable/notebooks/synthesis_calibration.html) and [CASA imaging](https://casadocs.readthedocs.io/en/stable/notebooks/synthesis_imaging.html).
3. **Measured feature selections:** mark the actual ranked cells or distinct peaks from C and R. Also show control versus corrupted images and their differences, computed in physical units before applying one common display scale. CLEAN redistributes the error between model and residual; the signal-only dirty response is not an exact oracle for their separate peaks. Label their agreement as a diagnostic, not antenna-detection accuracy.

Include a tiny single-fringe fixture first, where the two conjugate Fourier peaks have exactly known coordinates. Use it to teach the image/FFT relationship and verify axes, sign, conjugacy and peak overlays. Then show the actual antenna case. In the linear diagnostic, compare the predicted dirty error with the paired dirty-image difference; diagnose any mismatch before calling the reference “expected”. Retain a noiseless reference when the injection also scales noise.

For the antenna case, show full UV coverage in grey, affected tracks in orange, predicted response contours/stars in green, and measured selections as numbered circles. Display both conjugate partners, but use one filled and one hollow marker and count the pair once. The legend must distinguish tracks, predicted maxima and measured maxima. Never label peaks selected from the corrupted image itself as independent ground truth. If the paired MS, gain record or known sky is unavailable, mark the truth overlay pending; the synced HTML mirror alone cannot supply it.

### 10.3 Required figures, in reading order

Use the same case and crop throughout, with clear colour bars and no more than four main panels per figure; a table row below can use two short figures when needed. Use shared display limits for comparable quantities; label different units when comparing power, normalized weights and z. Provide a full-field view plus a zoom containing the peaks. Missing support is grey, not zero. Display top ten selections by default, with ranks and a compact top-1/3/10/30 summary.

| Figure | What it must show and explain |
|---|---|
| **1. From antenna error to image and FFT** | The single-fringe fixture, then the paired antenna-case C/R images, affected UV tracks, predicted dirty-error power and measured selections. A small caption identifies the antenna, gain, source and imaging weighting. Put M versus C in a linked inset to explain restoring-beam smoothing and M0. |
| **2. Cells, peaks and patches** | On the identical spectrum, mark the strongest cells, distinct peak centres, and patch pixels separately. Draw the 3-pixel suppression radius and the actual radius-1 patch: centre plus four neighbours. Show a broad peak whose neighbouring cells fill several top-k slots, versus distinct peaks. Plot the three cumulative power-share curves; include peak count and the rule when fewer than k peaks exist. |
| **3. Concentration versus geometry** | A ranked-power curve for concentration; a frequency-radius arrow and angular power plot for geometry. Small ideal examples with comparable total power distinguish diffuse/isotropic, one-axis and fourfold patterns. Explain cycles per beam, the 0–1 axial concentration, and why the fourth harmonic can detect structure missed by the second. Mark a Fourier-vector direction separately from its perpendicular image fringes. |
| **4. Windowing** | Plot the Tukey edge profile and the image before/after tapering; compare their spectra with selected peaks overlaid. Annotate reduced edge leakage and any broadened/weakened peak. Compare C0/Cwin and R0/Rwin, then the existing cell/patch × window four-arm examples. Apply the same window to the expected-response diagnostic. |
| **5. PSF support and division** | Show normalized PSF power with the 0.001 support contour, then raw/masked, half-divided and fully divided residual spectra on matched support. Mark peaks that disappear, move in rank, or are promoted near small denominators. Include retained-cell fraction, discarded raw power, minimum used denominator and the windowed-floor count. Explain Rcontext's five numbers alongside this figure. |
| **6. Radial correction and H** | Scatter log power against log Fourier radius; draw the fitted background, scatter band and the four H sampling locations. Under it, show raw log-power and z maps with the highest-ranked cells and their changed ranks. Mark unsupported gaps and H values explicitly. Compare Rscore/Rbg and Rqscore/Rqbg on the common mask. For +H show the extra eight inputs; the spectrum itself is unchanged. |
| **7. Boundary sensitivity** | Show the shortest, interior and longest supported radii on a spectrum and on its radial profile. Illustrate the old false endpoint excess on a smooth spectrum, then one noisy injected-peak success and one failure for the current fit, with known background/peak marked. Add paired bars or a dot chart of estimator versus known-background recovery counts from the existing 20-seed diagnostic, for both curved and knee backgrounds. |
| **8. Connect the pictures to the ML result** | For each change, show its actual matched comparator and small eC/J percentage-change plots with uncertainty and a zero line. Then expand the winning combination, including the existing energy/radial blocks, and show each saved leave-one-block-out comparison. A visually clearer peak is not sufficient evidence of better prediction. |
| **9. What power and logs retain or discard** | For the proposed §11 follow-ups, show the same spectrum on linear/log display scales with identical peak coordinates, and the actual linear-share/log-share feature distributions. Then show two shifted sinusoids with identical power but different real/imaginary coefficients, followed by signed Re/Im maps for the antenna case. Label these as explanations of untested representations until results exist. Changing a plot's colour scale alone is not a feature ablation. |

Every illustrated comparison gets four short captions: **“What changed”, “What stayed fixed”, “What happened to the selected peaks/features”, “What the validation result supports”.** Geometry-only, concentration-only, +H and context recipes select or add descriptors; do not manufacture a different corrected spectrum for them. For Rscore/Rbg, optional local-maximum overlays are explicitly diagnostic: the fitted features use top cells, not that peak finder. Reuse `distinct_peaks`, `patch_cells`, `radial_pair` and the actual window/support logic instead of drawing selections with a second implementation.

### 10.4 Explain “boundary sensitivity” without specialist shorthand

Use this wording as the starting point: **“Near the shortest and longest sampled Fourier radii, the background fit has neighbours mainly on one side. It can absorb part of a real peak, or misestimate the background, and change which peak ranks first.”** This is a boundary of supported Fourier radius, distinct from the image-edge leakage tested by windowing. More angular samples or a taper does not automatically resolve it.

Define the diagnostic literally: a synthetic cell and its conjugate are amplified **10× in power**, and success requires the injected cell to have the highest z and exceed the corresponding no-peak maximum. This is not a tenfold antenna-gain injection. The “oracle” knows the synthetic background and scatter; it is a reference diagnostic unavailable for real unknown corruption. Show counts out of 20, numeric radii and the fixed seed set; choose the displayed success/failure deterministically and identify its seed. If a category has no failure, say so.

Explain why **22/22 correctness checks passing and less-than-20/20 recovery can coexist**: the first is the fixed numerical gate, the second tests sensitivity across additional noisy realizations. Load the counts from the run's diagnostic JSON, not manually copied text. Do not present these small-sample counts as antenna-detection probabilities or a new pass/fail threshold. The radial-background idea is inspired by [GRIDflag §2.1](https://arxiv.org/pdf/1711.00128#page=3); this image-FFT adaptation neither removes short baselines nor performs GRIDflag visibility flagging. Likewise PSF division is not a demonstrated correction for Briggs noise variance.

### 10.5 Implementation and acceptance

- Add a small `scripts/report_fft_explainer.py` using the existing feature and diagnostic functions, and link its output from `ml/fft_ablation_report.py`. Cache the chosen case's maps, masks, selected coordinates, patches and profiles once. Use Matplotlib or equivalent scientific plotting; plots must be generated from the arrays, not schematic guesses about measured peaks.
- Save a compact `explainer.json` with case/control IDs, antenna/gain, input and code hashes, imaging settings, plotted arrays/coordinates or their artifact paths, and recipe-to-figure links. Keep noise-free truth and corruption metadata confined to diagnostics; never append them to ML features or select examples using validation labels.
- The saved run's recipe/code definitions govern the illustrations. If the currently checked-out code differs, identify the mismatch and use the matching version before labelling plots as that experiment. Report old versus regenerated recommendation versions explicitly while preserving original scores.
- Reuse the completed campaign's metrics and prediction files. No retraining, Briggs sweep, new backend campaign or extra noise-realization campaign. If required products are missing, generate only the one matched diagnostic pair and its linear truth response; do not silently substitute a different imaging setup. Generate on CHPC where the full products live, then sync HTML/assets; do not edit the read-only report mirror.
- Accept when every displayed ID/alias and combination has a plain-language explanation; the antenna example distinguishes known affected tracks from expected and measured peaks; overlaid selections reproduce the saved feature values; the boundary figure reproduces the existing diagnostic; and every performance claim names its matched comparator with eC/J uncertainty. A reader should be able to explain **C0 versus Cpeak versus Cpatch, Rmask versus Rq, Rscore versus Rbg versus +H, and the boundary limitation** without opening Python.

## 11. Proposed follow-up: linear/log features and complex FFT components

**Status: implemented 2026-12-01 (§11.4), not yet run on CHPC.** These concern the original **2-D image FFT**, not the image-space radial-Fourier features. They are separate from the report-only work in §10 and do not change what the old results establish.

### 11.1 Linear versus log: a useful missing representation test

The current code computes **raw power `P=|F|²`**, selects/ranks cells or peaks with that power, and passes **logarithms of their normalized power shares** to the models. The campaign did not isolate linear versus log versions of those same features. Rscore/Rbg changed the summary or background as well, so they do not answer this question.

For C and R separately, compare the current six `log10(S_k)` values with the same six **linear shares `S_k`**. Hold cells, cutoffs, support, mean removal, window setting, two geometry features and all22 fixed. Use the same train-control robust standardization and ordinary model preprocessing, fitted separately on training values in each representation; verify identical missingness. The log controls are C0/R0, reused only with exact fitting provenance. Recover linear shares from the saved log-share columns when possible; do not reread FITS just for this change.

This tests whether the model learns better from the original scale or a compressed dynamic range. It adds no physical information and **does not move any selected peaks**. Keep three different questions distinct:

- `log(sum(top-k power)/total)` versus the linear share is this experiment.
- `mean(top-k log power)` versus a power average changes the summary itself; it is not the same test.
- Unnormalized absolute power versus normalized shares changes amplitude information; leave that as a separate question. Log-versus-linear is not permission to remove normalization too.

### 11.2 Real and imaginary components: potentially useful additional information

**Worth testing, especially alongside power.** Real image pixels generally produce a complex FFT. `P=Re(F)²+Im(F)²` discards the phase: coefficients 1 and i both have power 1. Real/imaginary pairs retain that distinction without wrapped phase-angle discontinuities. The transform definitions and conjugate symmetry are described in the [NumPy FFT reference](https://numpy.org/doc/stable/reference/routines.fft.html#real-and-hermitian-transforms).

The risk is sensitivity to the image reference point and source position. Use one fixed, known catalogue/phase reference for the matched experiment. Check the current FITS-CRPIX phase convention; where that reference differs from the catalogue position, rephase using known coordinates, never a corrupted-image peak or truth-fitted centre. This unit-modulus rephasing must leave power unchanged. Check fractional-pixel references and Nyquist cases explicitly. Frame conventions must agree between train and val.

Use a small **top-ten distinct-peak representation**, separately for C and R, with no window/PSF correction in this first test:

1. Select the same ten peaks by the existing power-based finder in every arm. Preserve the canonical conjugate representative and rank order. Include the same signed `(u,v)` coordinates in cycles per beam, per-rank availability and whole-channel zero flag in every arm; never select or rank Re/Im independently.
2. Normalize the selected complex coefficients by one channel-wide energy: `U_j=F_j/sqrt(sum_support |F|²)`. Compute with maximum-magnitude rescaling first to avoid underflow/overflow. Do not divide by an individual peak magnitude. Zero total energy or unavailable ranks give missing coefficients and explicit availability, with both complex components missing together.
3. Compare the three arms below. All share all22, the original two geometry features and the same coordinate/availability controls. Retain signed Re/Im; do not sum them over both conjugate partners, where imaginary parts cancel.

| Arm, for each of C and R | Signal values at the identical selected peaks | Question |
|---|---|---|
| `X-P10` | Ten linear normalized powers `p_j=abs(U_j)²` | Matched power-only control for the detailed peak representation. |
| `X-RI10` | Ten Re(U_j) and ten Im(U_j) | Does the complex representation work better in place of per-peak power? |
| `X-P10+RI10` | Both sets | Does explicitly retaining power help the model use the complex information? |

P10 already provides individual peak powers and positions that C0/R0 do not. Therefore **RI versus P10** and **P10+RI versus P10** answer the phase question; beating C0 alone does not. Power is derivable from Re/Im, so the combined arm tests a useful model representation, not independent new measurements. Use ordinary train-only scaling for signed components; do not log them or take absolute values that discard their signs. Detailed even/odd structure may be informative beyond the existing all22 parity summaries, but this is a hypothesis, not an expected guaranteed gain.

### 11.3 Small budget, useful checks, then a matched combination

**First pass: eight new configurations / 24 MLP seed fits**: two linear-share arms plus the three peak representations for each of C and R. Reuse C0/R0 and the existing all22 baseline when provenance matches. Preserve the current XGB/OOF budget, seeds 42–44, train-fit/val-selection protocol, all targets, and the eC/J decision rules. Do not sweep peak counts, phase origins, windows or normalization choices simultaneously.

Before fitting, verify identical selected peaks/masks, `Re(U)²+Im(U)²=p`, finite normalization and missingness. Use equal-power shifted-sinusoid examples to show phase information; periodic-translation and sign-reversal checks must show the intended phase response while preserving power. On the antenna example plot Re/Im as well as power. An existing matched phase-corrupted example is useful here if available; keep its role diagnostic, not a new training campaign.

**Then at most four matched confirmation fits**, using the frozen full incumbent `all22 + energy + radial + F` and one explicitly listed C/R choice from the individual results:

- A: incumbent plus the selected P10 powers and their coordinate/availability controls.
- B: A with the selected channels' existing log-share features changed to linear shares.
- C: A plus the corresponding RI10 components.
- D: B plus those same RI10 components.

Compare A with the original incumbent, B with A, C with A, and D with B/C. This separates added peak detail, linear scaling, phase information and their interaction. Do not infer a phase benefit from C versus the original incumbent alone. B transforms only actual share columns (`S`, `peak`, `patch`), never the T or H summaries. If the selected channel has no such columns in F, mark that factor inapplicable and alias B=A/D=C; exponentiating a mean of logs would not produce the matched linear-share test. Skip unavailable factors/duplicate matrices and show both eC/J winners; do not force a new representation to win. One exact-provenance incumbent refit is allowed if necessary: **extension ceiling 13 new configurations / 39 MLP seed fits**, plus their existing XGB/OOF work. The completed 57-configuration core is not rerun.

### 11.4 Implementation (2026-12-01)

| File | Role |
|---|---|
| `scripts/features/fourier_peaks.py` | Per channel C/R: the ten distinct peaks of `fourier_variants.distinct_peaks` on the base power (same cells/order as `peak.k*`), rephased complex coefficient `U_j` (catalogue origin), `p_j=|U_j|²`, Re/Im, signed (u, v) in cycles per beam, per-rank availability, zero flag (`pk.<ch>.*`, 82 columns). |
| `scripts/features/extract_fourier_peaks.py` | Separate table per split, so the completed variant tables and every fit tied to their code hash stay valid. Per case: `|U|²` equals the unrephased power share at each peak; eC reproduced. |
| `config/fft_ablations.json` → `representation` | Stage D: `Clin`, `Rlin` (C0/R0 with `<share>@lin`), `X-P10`, `X-RI10`, `X-P10+RI10` with their comparisons. Kept out of `configs`, so the stage A–C selection cannot change. `confirmation.channels` (empty) and optional `fourier` drive stage E. |
| `ml/fft_ablation.py` | `Builder`: `@lin` = 10^(saved log share), then the same training-control z; `pk.*` used directly. `load_peaks` refuses tables whose peaks differ from the variant table's `peak.k1/k3/k10` (tolerance 1e-9) or whose missingness disagrees with availability. `representation()` runs stages D/E. Definitions using `pk.*` carry the peak-table code hash. |
| `ml/fft_ablation_report.py` | §5b table of every D/E comparison, plus leaderboard and recommendation rows. |

Decisions:
- **Phase convention:** `phase_centered_fft` puts the origin at FITS CRPIX. The coefficient is multiplied by `exp(2πi f·(c − crpix))`, where c is the catalogue position from `reference.json` via `polar_geometry.sky_centre` (fractional pixels allowed). This factor has unit modulus, so power is unchanged.
  - Nyquist cells keep NumPy's `f = −0.5` convention. They remain unit modulus, but their phase is convention-dependent.
  - The Hermitian representative is the existing canonical cell, so Im keeps one consistent sign convention.
- **Checks (unit tests):**
  - equal-power shifted sinusoids give identical `p` and (u, v) but different Re/Im;
  - a periodic translation with the centre moved along gives identical coefficients;
  - the same translation with the centre fixed changes only the phase;
  - sign reversal negates Re/Im;
  - a fractional origin keeps `p` and `Re²+Im²=p`;
  - a zero plane gives a zero flag and missing ranks;
  - the peaks are those behind `peak.k*`;
  - the linear share is the control z of 10^log, with identical missingness.
- **Smoke:** on the local smoke run (85 rows, 1 source), all 10 peaks were available in every case, and the peaks matched `peak.k*` to 4e-16. Linear arms alias their log controls there only because the single control row gives MAD 0, so every share z is missing in both arms; with real controls they differ.
- **Not covered:** the §10 antenna Re/Im figure, which is report-only work.

Commands (CHPC; the existing fits are reused):

```
bin/submit ml-cpu python -m scripts.features.extract_fourier_peaks --run runs/dataset-v2-matched-train --output runs/fft-ablations-v1/peaks_train.npz --jobs 8
bin/submit ml-cpu python -m scripts.features.extract_fourier_peaks --run runs/dataset-v2-matched-val --output runs/fft-ablations-v1/peaks_val.npz --jobs 8
bin/submit ml-cpu python -m ml.fft_ablation --output ml/runs/fft-ablations-v1 --jobs 8     # stage D (8) + §8.1 (10)
# after reviewing §5b: set representation.confirmation.channels (e.g. ["C"]) and rerun the same command -> stage E (<= 4)
```

## 12. Accumulated amplitude and phase: a small residual-only follow-up

**Status: implemented 2026-12-02 (§12.4), not yet run on CHPC.** Test whether the distribution of residual Fourier phases adds information beyond amplitude concentration, power and the existing parity features. Start with R only. These are moments of the **complex coefficient's phase**, not the cell's position angle or the image-space radial harmonics. No frequency bands, peak selection, phase thresholds or neighbour-distance sweep are needed.

### 12.1 Exact features and their meaning

Reuse §11's catalogue-centred FFT: subtract the Ω mean, zero outside Ω, no taper or PSF correction. Keep the original R0 support: independent non-DC cells, with the existing canonical representative and NumPy Nyquist convention. Record the reference point and convention; Nyquist phases remain convention-dependent. Let `F_j = A_j exp(i φ_j)`, with `A_j = |F_j|`.

- **Amplitude concentration (`Ramp`):** six shares `a_k = sum_top-k A / sum_support A`, using R0's existing cutoffs 1, 3, 10, 30, top 0.1% and top 1% of cells, including its rounding/clipping rules. Amplitude and power have the same rank order. Apply the existing log10-share/training-control transform, so the summed quantity is the change. These are ranked cells, not distinct peaks.
- **Phase moments (`M2`, `M4`):** over **all** supported cells, compute `M_m = sum(A_j cos(m φ_j)) / sum(A_j)` for `m=2,4`. Use signed values in [-1,1] with normal model preprocessing, without logging or taking their absolute values. Amplitude weighting reduces each weak cell's contribution; it is not a calibrated reliability weight.
- **Numerics:** rescale F by its maximum supported magnitude before sums. Zero coefficients have zero weight and need no phase; never divide by an individual coefficient, PSF value or phase resultant. A zero spectrum gives missing shares/moments and a recorded availability flag; nonfinite input is an extraction error. If availability is used as a model input, include the same flag in every matched arm.

For a centred point source of flux S, a constant antenna phase error δ leaves `ΔV = S(exp(±iδ)−1)` after subtracting the true sky. Small errors therefore produce almost imaginary residuals; large errors need not. The physical motivation is described in [ALMA Memo 620, §§1.2–1.3 and 3.3](https://library.nrao.edu/public/memos/alma/main/memo620.pdf). The two descriptors below are our proposed adaptation, not a published recipe from that memo.

| Ideal residual phases | M2 | M4 | Interpretation |
|---|---:|---:|---|
| 0° or 180° | +1 | +1 | Real coefficients, as for an amplitude-only error in this example |
| Near ±90° | ≈−1 | ≈+1 | Small phase-error limit |
| ±135° | 0 | −1 | A 90° antenna error after true-model subtraction |
| Uniform phase distribution | ≈0 | ≈0 | No preferred phase direction |

M2 describes preference for real versus imaginary directions; M4 distinguishes distributions with the same M2. **Neither is a monotonic corruption score or an antenna identifier.** Both discard coefficient locations and are invariant to an overall sign reversal. Source structure, centring, gridding and CLEAN can change the ideal signatures. For a Hermitian full spectrum with matching origin/support, power-weighted M2 reduces to an even/odd energy ratio; the existing parity block already measures related information. Amplitude weighting avoids that exact identity, and M4 can distinguish equal-power/equal-parity examples, but useful additional information still needs validation.

### 12.2 Matched tests, then confirmation with the other features

Keep the original train/val split, all22 (including parity), xgb_mlp, seeds 42–44, training-only preprocessing, targets and J definition. Fit on train and evaluate/select on val. Let `P = all22 + R0`; retain its power and geometry features in every row.

| Configuration | Comparison and decision |
|---|---|
| P | Reference |
| P + Ramp | Versus P: does accumulated amplitude help alongside power? |
| P + Ramp + M2 | Versus P + Ramp: does the second phase moment help? |
| P + Ramp + M4 | Versus P + Ramp: does the fourth phase moment help? |
| P + Ramp + M2 + M4 | Versus the amplitude control and each single moment: do they complement each other? |

Then freeze `I = all22 + energy + legacy C/R radial + C0 + R0`, the original-FFT full context, recording its expanded feature list. Fit/reuse I and I+Ramp. Add to I+Ramp the lowest-eC and lowest-J phase blocks from the three phase rows above (at most two distinct choices; ties use fewer features, then recipe ID). Run these confirmations even if the individual gains are inconclusive, since the other feature blocks can change their usefulness. Compare each phase addition with I+Ramp, and I+Ramp with I. Keep both numerical winners and apply §4's practical-improvement, uncertainty and tradeoff rules before recommending a change.

**Ceiling: five initial configurations plus four full-context configurations = nine configurations / 27 MLP seed fits**, plus the existing XGB/OOF work; exact-provenance reuse reduces this. This is an incremental budget, not a rerun of the earlier campaign. C moments, bands, neighbour coherence and additional orders are outside this first test.

### 12.3 Implementation checks and report

Extract the new summaries once into a separately versioned table, reusing the existing FFT/rephasing functions without changing old feature definitions or invalidating their tables. Extend the existing FFT runner/report with explicit recipes, table/source hashes and resumable fits. A common availability policy and exact feature lists must accompany every comparison.

Before fitting, check the ideal rows above; identical amplitude/power ranking; positive-scale and sign-reversal invariance; zero/tiny-input handling; fixed-centre phase sensitivity and the recorded fractional-centre/Nyquist convention. Include a Hermitian equal-power example with identical even/odd energies but different M4: phases ±135° versus an equal mixture of real and imaginary directions. These checks establish the definition, not predictive gains.

Use the same report style (§§5,10): **eC and J first, all 11 targets and J components**, feature counts, exact matched comparators, seed variation, source-bootstrap intervals and the existing slices. Add a short visual explanation with (1) a phase-circle diagram and the ideal table, (2) amplitude-weighted phase distributions with M2/M4 annotated, and (3) matched eC/J improvement plots. Histogram bins are for display only. Reuse the §10 training observation for a fixed phase-only antenna example, preferably an existing case; otherwise δ=30°, unit amplitude, with the matched control. Show the predicted dirty-error response separately from the actual CLEAN residual, using §10.2's reference construction. If the required data are unavailable, label that diagnostic pending. No training-case figure establishes a performance gain.

### 12.4 Implementation (2026-12-02)

| File | Role |
|---|---|
| `scripts/features/fourier_phase.py` | R only, §11's catalogue-centred FFT (`fourier_peaks.rephased_fft`), R0 support (independent non-DC cells). `ph.R.A.{k1,k3,k10,k30,p0.1,p1}` = log10 amplitude shares with R0's rounding; `ph.R.M2`, `ph.R.M4` = Σ A cos(mφ) / Σ A over all supported cells; `ph.R.zero` (diagnostic, never a model input); `ph.R.diag.P.*` = log10 **power** share of the same amplitude-ranked cells; `ph.R.diag.nyquist_amp_frac`. Max-magnitude rescaling before every sum; zero coefficients get zero weight; non-finite input raises. |
| `scripts/features/extract_fourier_phase.py` | Separate table per split (`phase_<split>.npz`, own `FEATURE_VERSION`), so the variant/peak tables and their fits stay valid. `--preview`: display-only figure (ideal phase sets, the analytic δ = 30° example, amplitude-weighted phase histograms of the lowest/highest M2/M4 training cases). |
| `config/fft_ablations.json` → `phase` | Stage PH: `R0+Ramp`, `R0+Ramp+M2`, `R0+Ramp+M4`, `R0+Ramp+M2+M4` with the §12.2 comparisons; P = the existing `R0` fit. `full`: context energy+radial, Fourier set C0+R0. |
| `ml/fft_ablation.py` | `Builder`: `ph.R.A.*` → training-control z (the share transform, now `control_z`; existing columns give identical values), moments used directly, anything else under `ph.` refused. `load_phase` / `phase_table_checks` run before any fit. `phase()`: stage PH, then stage PH-full: I = `energy+radial + [C0+R0]` (the existing stage C reference, reused; fitted with the identical definition if stage C has not run), `I + Ramp`, and `I + Ramp+<blocks>` for the lowest-eC and lowest-J phase rows (≤ 2 distinct; ties: fewer inputs, then id). Definitions that use `ph.*` carry the phase-table code hash. |
| `ml/fft_ablation_report.py` | §5c: definitions and caveats, ideal table (computed by the same code), preview, table checks, the PH and PH-full comparison tables and matched eC/J improvement plots. |

Checks:
- **Gate at load (fitting stops on failure):** `ph.R.diag.P.*` equals `R.base.S.*` of the variant table (atol 1e-9; so support, cutoffs and ranking are R0's). Missing values coincide with zero spectra, and with R0's missing shares. |M2|, |M4| ≤ 1. Train and val use the same code and version.
- **Unit tests (`tests/test_fourier_phase.py`, 13):**
  - the ideal rows of §12.1;
  - the analytic δ = 30° example (M2 = −0.866, M4 = +0.5);
  - the Hermitian equal-power example: ±135° sinusoids vs a 0°/90° mixture give identical Ramp, M2 = 0 for both, and M4 = −1 vs +1;
  - invariance to positive scale (including 1e-300), to sign reversal, and to a periodic translation whose centre follows;
  - with the centre fixed, the same translation changes M2/M4 but not Ramp;
  - a fractional centre leaves Ramp unchanged, and the Nyquist fraction is recorded;
  - a zero spectrum gives the zero flag and missing values; non-finite input raises;
  - amplitude ranking reproduces R0's power shares;
  - the Builder columns, the table gate, and the stage logic (R0 reused and not relabelled, a split eC/J choice, ceiling 9, a resume fits nothing).
- **Not done:** the fixed phase-only antenna training example and the dirty-error vs CLEAN-residual figure need §10.2's paired MS. They are labelled pending in the report; only the analytic δ = 30° row is shown.

Commands (CHPC; the existing fits are reused, so only the ≤ 8 new configurations fit):

```
bin/submit ml-cpu python -m scripts.features.extract_fourier_phase --run runs/dataset-v2-matched-train --output runs/fft-ablations-v1/phase_train.npz --jobs 8
bin/submit ml-cpu python -m scripts.features.extract_fourier_phase --run runs/dataset-v2-matched-val --output runs/fft-ablations-v1/phase_val.npz --jobs 8
bin/submit ml-cpu python -m scripts.features.extract_fourier_phase --run runs/dataset-v2-matched-train --preview runs/fft-ablations-v1/phase_preview.png
bin/submit ml-cpu python -m ml.fft_ablation --output ml/runs/fft-ablations-v1 --jobs 8     # stages PH (4) + PH-full (<= 4, I reused)
```
