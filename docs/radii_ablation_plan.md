# Radii and polar-grid ablations

Status: implementation plan, reviewed and corrected 2026-12-01. Implemented 2026-12-01 (§7); production extraction and training are pending. Companion: [radial Fourier plan](radial_fourier_plan.md).

**Decision:** which channels, radii, normalization and angular cells improve prediction? First measure each change separately; then test combinations. Keep the existing radial features unless a replacement earns its place.

## 1. Evidence and scope

The [previous ML report](file:///Users/u1528314/Documents/chpc-radioastroml-sync/reports/ml-runs/image-features-xgb_mlp/report.html) gives mean validation eC RMSE **0.1142 → 0.08401** for all22 → all22+radial, and **0.3829 → 0.2154** for eC>1. Its paired source-bootstrap interval for the overall change is −0.0410 to −0.0190. It tested C and R together; it does **not** identify their individual contributions.

The [previous radial diagnostic report](file:///Users/u1528314/Documents/chpc-radioastroml-sync/reports/runs/image-features-v2/case_report/report.html) found little model-error energy beyond radius 4, whereas residual energy covered the field. In [2,4), median residual contrast was 2.09 for gain-only versus 0.989 for noise-only training rows. This supports retaining separate compact-model and extended-residual grids.

**New evidence: [fft-ablations-v1](file:///Users/u1528314/Documents/chpc-radioastroml-sync/reports/ml-runs/fft-ablations-v1/report.html).** Within that run, radial alone scores eC=0.08400, J=0.6242; energy+radial scores 0.08400, 0.6090; energy+radial+`Cpeak & Cpatch & Rscore+H` scores **0.07860, 0.5684**. Adding the FFT winner to energy+radial improves J by 6.7% with a paired interval excluding zero; the eC improvement remains uncertain. PSF division and radial-background correction worsen J in matched comparisons, whereas PSF context helps the masked features. Preserve amplitude/background information and test PSF as context. The new plans must also compete with this frozen full-feature incumbent, not only all22. Its H is a **uv-background descriptor**, not the new image-space harmonics. Do not mix the slightly different historical-run baseline scores when calculating improvements.

**First, a check needing no training:** use the saved predictions for radial, energy+radial, radial+FT and energy+radial+FT to compute the paired interaction for eC and J: `(score_ERF/score_ER)/(score_RF/score_R) − 1`. Recompute this ratio inside each source-bootstrap resample using seed-mean scores. A negative interval excluding zero supports a larger FT benefit when energy is present. Separate pairwise intervals do not answer that question. Use original CHPC predictions, not rounded HTML scores, and mark this check pending if those files are unavailable. No broad rerun is needed.

Inputs to this plan: [Week 13](</Users/u1528314/Documents/Obsidian Vault/Inbox/Week 13 RadioastroML Update 2026-11-25.md>), [Features to try Summary](</Users/u1528314/Documents/Obsidian Vault/Inbox/Features to try Summary.md>), [original plan](image_features_plan.md), and the actual [radial extractor](../scripts/features/radial.py). The most promising untested questions are channel attribution, residual amplitude lost by normalization, and directionality lost by annular averaging. These are hypotheses, not established gains.

The linked [Odewahn et al. paper, §2.2](https://arxiv.org/pdf/astro-ph/0110275) motivates regular radial sampling and angular structure. Its optical-galaxy bin choices do not determine the appropriate resolution for these radio images. The Fourier companion discusses the paper's method and adaptations.

## 2. Fixed definitions

- **C:** CLEAN component model convolved with its restoring beam, as in eC. **R:** residual. Use [load_case](../scripts/features/planes.py); do not substitute the restored image for C.
- **Scale:** `s=max(max_Ω |I|, nominal_rms)`, shared by C and R. Write `x=C/s` or `R/s`. Keep `log10(s)` using the existing `energy.log10_s` column, so later energy combinations do not duplicate it. Never use true source flux as the denominator.
- **Centre:** the known pointing/catalogue position, available at inference. Keep it fixed across corruption cases. Recentring on a corrupted peak could erase the displacement we want to detect.
- **Geometry:** reproduce stored `rho` from reference beam/grid metadata and the catalogue position. Verify the current case's beam/grid agree with that reference before using it. No truth-image pixels or target-derived masks enter features. Geometry mismatches require an explicit resolution, not silent substitution.
- With offsets along the beam axes `X,Y`, and full FWHM axes `a,b`, use `rho=sqrt((X/a)^2+(Y/b)^2)` and `theta=atan2(Y/b,X/a)`. The circular alternative uses **both** `r=sqrt(X²+Y²)/sqrt(ab)` and `theta=atan2(Y,X)`, preserving enclosed area at each radius and the same angular origin. At radius 1 the distance from the centre is one **full FWHM**, not a half-width or Gaussian sigma.
- **PSF:** dirty PSF, centred on its own WCS reference pixel, expressed in the same offset/beam convention. Normalize once by its finite positive maximum absolute value. This bounds PSF pixels; it is not division of C or R by the PSF.

Existing features, reproduced exactly as the historical comparator:

| Channel | Radius edges; final interval ends at valid image support | Existing statistics |
|---|---|---|
| C | 0, 0.5, 1, 2, 4, end | Positive and negative mean-square energy, plus fraction of total C energy: 15 features |
| R | 0, 2, 4, 8, 16, end | Positive and negative mean-square energy divided by whole-field R mean-square energy: 10 features |

For a cell S, `E±(S)=sum_S x² 1[x≷0]/N_S`: **all valid cell pixels** enter the denominator. Use actual pixel counts in clipped annuli. Empty cells and undefined zero-energy contrasts remain missing, with their frequency reported. Call the existing `radial.py` for legacy columns without changing its arithmetic. For new ratios, compute in float64 after rescaling numerator and denominator by the same channel maximum to avoid underflow. Do not accidentally remove the shared-scale amplitude from non-ratio features.

## 3. Individual tests: 19 configurations

`B=all22`; `G=B+log10(s)`; `L=B+legacy C+R`; `A=G+legacy C+R`. Every row below is an independently fitted configuration. Unless specified, only the named change differs from A.

| ID | Inputs/change | Decision it answers |
|---|---|---|
| B | all22 | Original baseline |
| G | B + log10(s) | Does the retained intensity scale help by itself? |
| L | B + legacy radial | Reproduce the reported gain |
| A | G + legacy radial | Common reference for new definitions |
| C | G + legacy C only | How much does the model contribute? |
| R | G + legacy R only | How much does the residual contribute? |
| P | G + PSF radial block | Does PSF context help by itself? |
| AP | A + PSF radial block | Does it add information beyond C+R? |
| Circle | Replace elliptical radii by equal-area circular radii | Is beam-shaped geometry useful? |
| C-linear | Change only C edges to 0,1,2,3,4,end | Do regular model radii beat the existing finer core? |
| R-linear | Change only R edges to 0,4,8,12,16,end | Do regular residual radii beat the existing near-source detail? |
| R-level | A + whole-field `RMS(R/s)` | Did R contrast discard useful absolute amplitude? |
| R-shared | Replace R contrast by positive/negative `mean((R/s)²)` in each ring | Is direct shared-scale energy easier to learn than contrast plus level? |
| Peaks | R-level + `max_S(abs(C/s))`, `max_S(abs(R/s))` in their five respective rings | Do localized extremes add information beyond energy and residual level? Compare directly with R-level. |
| Grid-control | A + positive/negative energy and mean intensity of the complete angular-analysis rings, without angular subdivision, plus availability metadata | Does the changed radial coverage or intensity statistic help by itself? |
| Cells-4 | Grid-control + signed energy in radial × angular cells, K=4 | Does direction help beyond the same radial coverage? |
| Cells-8 | Same with K=8 | Is finer angular localization useful? |
| Cells-mean | Grid-control + positive/negative mean intensity in K=8 cells, replacing cell energy | Are less outlier-sensitive cell statistics more useful? |
| Pooled-8 | Grid-control + angular concentration summaries of the same K=8 cells | Is concentration enough, without absolute sector labels? |

The PSF radial block is 10 positive/negative mean-square features on the **R grid**, without a per-ring or PSF-pixel denominator. Use `AP−A` and `P−G` to distinguish contextual benefit from a standalone PSF signal. C and R comparisons include `A−C` and `A−R`, not just separate rankings.

R-level and R-shared largely encode the same amplitude/profile information in different forms: the per-ring absolute energies recover the whole-field energy when weighted by area. Their comparison tests representation; their comparisons with A test whether discarding amplitude mattered. Do not describe both as independent new physical information.

### Full polar grid: actual cells and metrics

Partition native image pixels by **both radius and angle**, with equal angular widths over `[0,2π)`. No image interpolation is needed for these energy cells.

- C angular regions: `[1,2)`, `[2,4)`. Retain A's inner and outer annular features.
- R angular regions: `[2,4)`, `[4,8)`, `[8,16)`, `[16,r_full)`, where `r_full` is the largest complete ellipse inside valid support. Keep A's full-field outer annulus separately.
- Grid-control contains up to 24 ring statistics before deduplication: positive/negative energy and mean intensity, plus common ring-validity flags and geometric areas. It is mandatory: the cropped R interval `[16,r_full)` is different from A's `[16,end)`. A cell experiment beating A alone does not establish useful directionality.
- Each cell contributes `E+` and `E−`; C uses the shared scale, R the same whole-field contrast denominator as A. Cells-4 adds at most 48 cell values and Cells-8 at most 96 **above Grid-control**. Compare both with Grid-control and with one another.
- Cells-mean replaces those 96 cell values by `mean_S max(±x,0)`, using all cell pixels in the denominator. Divide R values by whole-field RMS(R/s), rather than its square, while C stays on the shared scale. Compare with Cells-8 to test first versus second moments at fixed geometry, and with Grid-control to test angular information beyond the matching ring means.
- Pooled-8 uses Grid-control plus two summaries per sign and ring: maximum density share and concentration `sum(p_k²)`, where `p_k=E_k/sum(E)`. These compare angular energy density, using each cell's actual pixel count. A zero sign-energy sum produces missing concentration. This adds at most 24 values. It is invariant to cyclic sector relabelling in the selected coordinates, not exactly to arbitrary rotations across pixel/bin boundaries.
- Require at least four native pixels and one restoring-beam area per K=8 sector. Use the **same per-case ring-validity rule** for Grid-control and all four polar variants, even K=4. Unsupported ring signals are missing and the shared validity flag is false. Fix these rules from training geometry, retain every case, and report train/val missingness. Drop columns missing in all training rows before fitting, using the same column selection on val. Do not invent a finer sampling grid to pass the beam-area check.

Do not start with 5° sectors. In the circular-beam approximation, a sector of `[0.5,1)` contains only 0.029 beam areas at 5°, versus 0.26 even at K=8. That is not independent angular detail. Angular cells therefore start farther out; the Fourier plan allows lower angular orders closer to the centre.

Square corners must not masquerade as angular structure: per-pixel normalization alone does not remove different radial coverage in different directions. Angular cells use complete rings; the existing full-field radial statistics continue to retain corner information.

## 4. Combine only changes worth investigating

Use the scoring rules below. Choose the lowest-eC edit to A, then the lowest-J remaining compatible edit, then at most one supported improvement with the largest relative reduction in either lead score. Break exact score ties by fewer columns, then recipe ID. Keep conflicting eC/J winners in the individual leaderboard and disclose which was excluded from the combination pool. Practical ties affect recommendations, not the numerical leaderboard.

Encode edits as recipe settings, not unions of incompatible feature tables: channels C/R/both, beam/circular geometry, C edges, R edges, R statistic (contrast/shared), retained R RMS, peaks, angular representation, and PSF inclusion. Conflicting values of one setting cannot coexist. Peaks retains its R-level dependency even alongside R-shared. C-linear requires C. R-linear, R-level, R-shared and Peaks require R. Angular recipes apply to the retained channels. Grid-control/Cells-4/Cells-8/Cells-mean/Pooled-8 are alternatives, with the latter four retaining Grid-control. Call an angular edit supported only against Grid-control, not merely against A. Geometry changes apply to the complete recipe, including PSF and angular cells, while C-linear/R-linear change only the five-bin ordinary profiles. Keep the angular-analysis ring edges fixed in this round. R-shared also removes the whole-field RMS normalization from R cell/control means and energies, preserving their shared-s scale consistently.

Run **every subset of those edits**, including none and each singleton. With three edits this is eight configurations; A and the three singletons already exist, so at most **four new fits**. Show each combination versus A and versus its best constituent. Inconclusive individual intervals do not exclude the eC/J numerical winners: the FFT campaign demonstrated that individually weak blocks can help together. If no edit improves either point estimate, test one pair of the best compatible numerical alternatives, then stop expanding. “Best combination” means best within the explicitly listed candidate pool.

Keep up to two **G-anchored** radial finalists: the lowest-eC and lowest-J configurations, including G and A as fallbacks. B and L remain eligible overall recommendations, but must not be silently relabelled as G-based recipes by adding a new scale column. The [Fourier plan](radial_fourier_plan.md#5-combinations-and-the-joint-decision) specifies the final radial × harmonic comparisons. Do not append every winning-looking feature automatically.

## 5. Common training and reporting protocol

This section governs **both plans**.

- Original matched-v2 train/val rows and source groups; `all22 + xgb_mlp`, dirty tasks enabled, seeds **42,43,44**. Fit on train; evaluate, early-stop and select on val using the existing protocol. No training gradients, fitted scalers, imputation or PCA on validation rows. Preserve train OOF expert predictions and the current tuning budget, losses, weights and target scales.
- Use [fit_set](../ml/image_feature_experiment.py) and the verified metric/bootstrap machinery in [fft_ablation_report.py](../ml/fft_ablation_report.py). Reuse only results with matching data, features, code, seeds and fitting provenance. An HTML summary alone is insufficient for reuse or recomputing J.
- Lead every leaderboard with **eC RMSE and J**, then eC RMSE for `<0.1` and `>1`. J is the existing aggregate objective, **not a twelfth predicted target**. Recompute J from saved raw predictions and check it equals `multitask.raw_losses`.
- Report all 11 outputs for every configuration: eC/eD RMSE, MAE and R²; `d_amp,d_phase,d_noise` and dirty `p_amp,p_phase,p_noise` RMSE/MAE/R², active/absent results and leakage; three presence AUROC, AP, precision/recall/F1 and BCE. Include the components of J, sample/source counts and undefined-metric markers. Do not omit the non-winning configurations.
- Rank by the **mean of each seed's score**, with seed range; do not score an ensemble of predictions. Show absolute and percentage changes with paired **1,000-source-bootstrap** intervals, using the same resamples across configurations. Retain per-source differences and leave-one-source-out winner stability without refitting.
- Use the existing **1% practical margin**: distinguish numerical best, supported improvement, trade-off and inconclusive. A recommendation needs an improvement in one lead metric with the other's upper uncertainty bound allowing no more than 1% worsening. Show both eC and J winners when they disagree, and flag regressions in either eC slice. Selection on this repeatedly used val set is exploratory; bootstrap intervals do not correct the adaptive search.

The report should answer, in this order: **best individual version; best combination; C versus R; whether PSF helps; whether angular cells help; recommended features and unresolved trade-offs.** Add a compact all-target table/export and plots of C/R/PSF, ring boundaries, cell-energy maps and per-source gains. Choose explanatory training examples before examining validation errors; show validation failures afterwards as diagnostics.

## 6. Implementation, checks and cost

1. Add `scripts/features/polar_geometry.py` for shared coordinates, complete-aperture support and cached cell masks; `radial_variants.py` for these definitions. Define `r_full` using the entire enclosed valid disk/ellipse, not just its boundary, and reserve the interpolation footprint used by the harmonic companion. Keep `radial.py` and its 25 columns unchanged.
2. Add declarative `config/radii_ablations.json` and a shared `extract_polar_features.py` for both plans. Read each case once, reuse C convolution and geometry, save named columns, case/source IDs, masks, numerical-definition version and provenance. Keep geometry caches bounded to two source geometries and group extraction by source, restoring the original row order by ID. Verify joins exactly; never drop difficult cases to improve a variant's score.
3. Add a thin `ml/radial_ablation.py` driver and report for `radii`, `harmonics` and `combined`. Reuse the existing fitting and scoring functions. The FFT Builder and report comparisons are Fourier-specific: parameterize/extract only the small reusable pieces; do not route polar features through FFT reference normalization or copy the entire runner. A dry run must print resolved recipes, comparators, dependencies, column counts and the maximum remaining fits before training. Preserve report-only/resume behavior and reject stale results.
4. Before extraction/training, check legacy equality; rotated/anisotropic WCS and off-centre catalogues; a constant field; isotropic noise; a Gaussian model; positive/negative rings and spokes; zero/tiny channels; partial support. Summing cell energies or means with pixel-count weights must recover their parent annulus. A whole-sector polar-angle shift should permute cells up to pixelization error. Test a radial gradient too: changed outer support can change ring statistics without any angular structure. Pure feature functions must receive no targets/truth images, and changing those external labels must not change feature values.
5. Run a small training-only extraction check across different beams/grids, then one end-to-end fitting/report smoke. Audit identities, all outputs, J, cached-result invalidation and deterministic recipe selection. Cache all required features once; do not reimage with CASA or repeat backend training comparisons for image-space energy sums.

**Cost:** 19 individual configurations + at most 4 combinations = **23 configurations / 69 MLP seed fits**, plus the existing XGB tuning/OOF work per configuration. Grid-control already includes support metadata, so no hidden extra control is needed. Reuse exact baselines from other campaigns. Print measured time/configuration and projected remaining time after the first fit.

One optional radius follow-up: if the 90th/10th percentile ratio of `r_full` across unique training source geometries exceeds 1.2, test R edges `0, r_full/8, r_full/4, r_full/2, r_full, end` against A. This asks whether field-relative residual location transfers better; do not apply equal-area whole-field rings to compact C. Keep the optional experiment separate from the core leaderboard.

Defer per-annulus self-RMS normalization, pointwise PSF division, repeated RMS/variance/standard-deviation duplicates, arbitrary power-law/peak fits on five bins, and percentile sweeps. They either erase the signal, risk unstable ratios, or lack a distinct first-round decision. A later p99 replacement would need its own declared budget and adequate cell populations. Recovered-centre and source-fitted ellipse experiments need offset/shape-retention controls. Dirty-image polar descriptors and raw-component-model radii are also deferred: this campaign prioritizes the convolved model tied to eC and the residual. None of these deferred ideas is silently included in the run ceiling.

## 7. Implementation (2026-12-01)

Implemented together with the Fourier companion; no production extraction or training has been run.

- `scripts/features/polar_geometry.py` handles the shared coordinates.
  - Beam axes come from the case header and must equal the reference beam.
  - The centre is the catalogue position from `reference.json`.
  - Offsets use the linear tangent plane at that position. The beam geometry must reproduce the stored `rho` to 1e-4 relative, measured as |r - rho|/(1 + rho). On the full matched-v2 train/val data (121 sources) the worst case is 2.6e-5, about 1e-3 beam at the image edge, from the flat tangent-plane versus spherical offset; near the centre it is ~1e-6. A centring error of one pixel would exceed the tolerance by orders of magnitude.
  - Native-pixel beam statistics use the stored `rho` itself, so the legacy columns are bit-identical.
  - `r_full` is the largest radius whose whole ellipse or disk, plus a √2-pixel bilinear footprint, lies inside valid support and the image. It is used by both plans.
  - The geometry cache is bounded (4 frames).
- `scripts/features/radial_variants.py` computes, for both geometries, profiles for the legacy and linear C/R edges plus per-ring peaks, the PSF block, and the polar rings/cells.
  - The polar output covers K = 1 (whole ring), 4 and 8: pos/neg mean square and mean, validity, and area in beam areas.
  - Values are stored on the shared s scale together with `radial.R.field_ms`. The builder applies the R contrast (÷ field mean square for energies, ÷ field RMS for means), or leaves values unchanged for `R-shared`.
  - Pooled-8 shares are formed in the builder from the K=8 energies.
  - Ring validity, the same rule for every polar variant, requires all of:
    - the ring is complete (hi ≤ r_full);
    - every K=8 sector has ≥ 4 pixels;
    - every K=8 sector has ≥ one beam area.
  - The PSF block stays on the legacy R edges; `R-linear` changes only the C/R five-bin profiles.
- `scripts/features/extract_polar_features.py` is one extractor for both plans.
  - Each case is read once; work is grouped by source and the original row order restored.
  - Per case it checks legacy equality and eC.
  - The table records the split/plan hashes, code sha and `FEATURE_VERSION`.
  - The sidecar holds missing counts, r_full per source and the sampling check.
  - `--preview` draws the preflight figure: C, R and PSF with ring edges and r_full, an R K=8 cell-energy map and the R harmonic reconstruction, for control, gain-only, noise-only and mixed training cases of the first three sources.
- `config/radii_ablations.json` holds the 19 recipes as setting overrides of A, the edit flags, the supported-improvement comparators, the dependency rules and the 23 matched comparisons.
- `ml/radial_ablation.py` is the driver; `ml/radial_ablation_report.py` is the report.
  - The driver reuses `fft_ablation.Runner` (hash-keyed reuse and aliases), `fit_set` and the FFT report's scoring, verdicts and recommendation. The recommendation is now `fft_ablation_report.recommend`.
  - Columns missing in every training row are dropped, with the same selection applied to val. Identical names are merged once, and only if their values are identical.
  - `--dry-run` prints the resolved recipes, comparators, column counts and the maximum number of fits.
  - Before fitting, the driver refuses tables with a failed sampling check, or with stale or mismatched code.
- The optional field-relative R edges are detected: the report shows r_full p90/p10 over the training geometries and whether the condition is triggered. They are **not fitted** (pending).

Commands:

```
python -m scripts.features.extract_polar_features --run runs/dataset-v2-matched-train --output runs/polar-ablations-v1/train.npz --jobs 8
python -m scripts.features.extract_polar_features --run runs/dataset-v2-matched-val --output runs/polar-ablations-v1/val.npz --jobs 8
python -m scripts.features.extract_polar_features --run runs/dataset-v2-matched-train --preview runs/polar-ablations-v1/preview.png
python -m ml.radial_ablation --output ml/runs/polar-ablations-v1 --dry-run
python -m ml.radial_ablation --output ml/runs/polar-ablations-v1 --jobs 8
```
