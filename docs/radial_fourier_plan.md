# Radial Fourier features: angular structure across radii

Status: implementation plan, reviewed and corrected 2026-12-01. Implemented 2026-12-01 (§7); production extraction and training are pending. Companion: [radii and polar-grid ablations](radii_ablation_plan.md).

**Decision:** do image-space angular harmonics improve prediction beyond all22 and ordinary radial profiles? Which channel, angular orders and representation help, and which combinations retain their benefit?

Here **radial Fourier** means Fourier decomposition **around the source in each radial region**. Radius remains an image-space distance; harmonic order m counts angular cycles. This is separate from the 2-D image FFT and its radial uv-background correction in [fft_ablation_plan.md](fft_ablation_plan.md).

## 1. What the papers support

- [Odewahn et al. (2002), §2.2–2.3](https://arxiv.org/pdf/astro-ph/0110275), linked in Week 13 and the Features summary, fits angular brightness profiles in elliptical annuli. It uses 17 regular radial bins, orders through m=5, and amplitude/phase profiles with PCA. Its ellipse geometry approximately removes galaxy inclination; that is different from normalizing our restoring beam. Its normalization by mean brightness is unsuitable for signed residuals. The useful adaptation is radial angular structure and phase persistence, not its galaxy-classification performance or exact bin count.
- [Massey & Refregier (2005), *Polar shapelets*](https://adsabs.harvard.edu/pdf/2005MNRAS.363..197M), develops components with explicit rotational symmetries and addresses scale, truncation, pixelization and PSF effects. This supports resolution-aware polar descriptors, but a full shapelet reconstruction introduces another radial basis/scale search; defer it.
- [Kimball et al. (2026), §4](https://arxiv.org/pdf/2606.27414) reports residual-image Fourier peaks for stripe-artifact QA. It motivates a residual comparison, but does not validate annular harmonics or eC regression. [GRIDflag](https://arxiv.org/pdf/1711.00128) uses within-uv-cell visibility redundancy; it is not this image-space operation.

Our hypotheses: low orders capture asymmetry; higher orders may distinguish repeated angular structure; persistence across radii may distinguish aligned spokes from changing directions. A fringe can occupy several angular orders, and harmonic order does not identify an antenna. Model features may reveal artifacts already absorbed by CLEAN; residual features may reveal what remains. Test both.

Research context: [Week 13](</Users/u1528314/Documents/Obsidian Vault/Inbox/Week 13 RadioastroML Update 2026-11-25.md>) and [Features to try Summary, Polar-style features and conclusion](</Users/u1528314/Documents/Obsidian Vault/Inbox/Features to try Summary.md>). This plan includes raw descriptors, whole-aperture versus radial profiles, circular geometry, phase information, engineered summaries, and a conditional PCA check.

## 2. Define the transform before training

Use the companion plan's C, R, shared positive scale s, catalogue centre, beam coordinates and PSF convention. Preserve signed pixel values. Never divide by a signed annular mean, a PSF pixel or a tiny harmonic coefficient.

### Aperture and sampling

- Let `r_full` be the largest enclosed valid ellipse for beam coordinates, or disk for circular coordinates. Every bilinear interpolation donor pixel must be valid too. Use angular analysis on `[0.5,r_full)`; keep ordinary radial features to describe the unresolved centre and excluded corners. Stop before fitting if the aperture is empty rather than silently producing an all-missing feature family.
- C radial edges: **0.5,1,2,4,r_full**. R edges: **0.5,2,4,8,16,r_full**. The broad outer C bin is a low-cost check, not an assumption that C and R have the same radial extent. Clip finite bins to `r_full`; nonexistent bins are missing. Record area and availability.
- Form a polar image with equally spaced angles, **at least 64 per ring, increasing with radius**. Choose the next power of two large enough that the longest tangential sampling step at the ring's outer edge is at most half a native pixel; account for the beam transform and WCS. A fixed 64-angle grid can alias outer-image fringes into low harmonics even when only m≤6 is requested. Sample radii at midpoint locations spaced no farther than half a native pixel in the transformed coordinates; bilinear interpolation uses only valid neighbouring pixels. Average each ring with radial area weights proportional to r, obtaining `f_j(theta)`. Use bounded geometry caches and stream at most one million polar samples per chunk, accumulating sums rather than retaining all polar images. Use the same sampling in every harmonic variant.
- Require complete angular coverage for a fitted ring. Do not zero-fill holes or square corners. If missingness varies by geometry, keep identical support/availability metadata in the harmonic baseline and its candidates.
- Limit angular order by native pixel sampling and beam resolution. Require an angular wavelength of at least two beam FWHM at the **inner ring edge**, not the midpoint (`2π r_lo/m >= 2` in beam coordinates). For circular coordinates, use the worst tangent beam width over angle, `w(t)=1/sqrt((t_X/a)^2+(t_Y/b)^2)` for a unit sky tangent t. Also require at least four native pixels per angular wavelength. This conservative guard is not an exact PSF band-limit theorem. In beam coordinates it allows only m=1 in `[0.5,1)`, m≤3 in `[1,2)`, and m≤6 from radius 2. Thus “m≤6” is a ceiling, not six reliable modes in the unresolved core. Report eligibility and drop columns unsupported on all train rows, never manufacture resolution through interpolation.

### Coefficients and feature quantities

For each signed angular profile, compute

`mu_j = mean_theta(f_j)`

`a_jm = 2 mean_theta[f_j cos(m theta)]`, `b_jm = 2 mean_theta[f_j sin(m theta)]`

`z_jm = a_jm + i b_jm`, `A_jm = abs(z_jm)`.

The reconstruction convention is `f_j ≈ mu_j + sum_m[a_jm cos(m theta)+b_jm sin(m theta)]`. A numerical reference fit of the intercept/cosines/sines on the same equally spaced samples must agree. The m=0 term is a radial mean, not new directional information. Also store `L1_j=mean_(r,theta) |x|` with the same radial area weights, before angular/radial averaging can cancel signs. Together mu and L1 determine the positive/negative radial means and control for that non-angular information.

Let Q be the area-weighted RMS of a channel's polar image over the common aperture. Use one Q **per channel**, across all its rings, when testing scale-free shape. Keep Q in the baseline even when using `A/Q`; handle an exactly zero channel as zero amplitudes with an explicit zero flag. Compute ratios after rescaling the input by its maximum magnitude, so tiny absolute images cannot underflow. The primary amplitudes already use the safe common scale s and need no additional division.

Because Q is retained, A versus A/Q tests a different representation of the same information, not recovery of a new physical signal.

Three representations to compare:

| Representation | Exact content | What it preserves |
|---|---|---|
| Amplitudes | A for every supported ring/order | Strength independent of an angular shift in the selected polar coordinates |
| Absolute orientation | A plus a and b | Sign/orientation without wrapped phase angles |
| Radial phase information | A, adjacent amplitude products, and real/imaginary parts of `z_jm conj(z_(j+1)m)` | Amplitude-weighted alignment and change of direction across adjacent supported rings |

Cross-products naturally vanish when either coefficient is small; there is no division by their magnitudes. Call these **phase-sensitive cross-products**, not unit-normalized phase coherence. For display only, phase is `atan2(b,a)/m`, modulo `2π/m`; suppress low-amplitude arrows. A shift of polar angle multiplies each z at a fixed m by the same phase factor, leaving magnitudes and cross-products unchanged. **This does not imply invariance to rotating a sky image inside a fixed elliptical beam frame.** Jointly rotating image and beam preserves their relative geometry. Test these cases separately.

The sign-split alternative rectifies the **same interpolated signed polar samples** into `max(x,0)` and `max(-x,0)` before ring averaging, then analyzes both separately. It tests whether signed cancellation/global sign ambiguity loses useful information. Do not switch to rectifying native pixels before interpolation, which would also change the interpolation behavior.

### Circularization and numerical checks

Dividing the beam-axis coordinates by a and b already circularizes the **coordinate system**. Resampling a stretched Cartesian image and then doing the same polar transform is not a distinct scientific feature. Compare the two numerically on training examples; train a second variant only if there is a substantive definition difference. The actual geometry ablation is beam-elliptical versus equal-area circular coordinates.

Do not estimate a new ellipse from each corrupted source in the first round. It can normalize away the asymmetry being predicted. Do not repeat the CASA `ia.fft` versus NumPy 2-D FFT campaign: that transform is different. Validate this operation with analytic angular modes, direct trigonometric sums and reconstruction.

## 3. Individual tests: 16 configurations

Use `G=all22+log10(s)` from the companion plan. Define **H0 = G + both channels' mu_j, L1_j, Q and required zero/availability flags** in beam coordinates. H0 controls for ordinary radial brightness, positive/negative means, amplitude and geometry. All harmonic candidates add to H0 unless stated otherwise. A claimed angular gain must beat its matched non-angular control, not only G.

**H3 is the reference harmonic recipe:** both channels, beam coordinates, separate radial regions, signed input, amplitudes for m=1…4. Every variant below changes that recipe as stated.

| ID | Definition | Decision |
|---|---|---|
| H0 | Radial-mean/amplitude controls only | Is a reported gain actually non-angular? |
| H1 | C amplitudes, m=1…4 | Model angular information alone |
| H2 | R amplitudes, m=1…4 | Residual angular information alone |
| H3 | C+R amplitudes, m=1…4 | Complementarity of the two channels |
| H4 | H3 with m=1…2 | Are low orders sufficient? |
| H5 | H3 with m=1…6 | Do more angular cycles add information at supported radii? |
| H6 | One whole-aperture amplitude vector per channel, m=1…4 | Is radial resolution useful? |
| H7-control | H0 with circular-coordinate mu, L1 and Q | Does circular radial coverage help without harmonics? |
| H7 | H7-control + circular C+R amplitudes, m=1…4 | Does circular geometry help the full recipe? Also compare H7−H7-control with H3−H0. |
| H8 | H3 replacing A by A/Q; Q remains in H0 | Shared intensity scaling versus channel-normalized shape |
| H9 | H3 + a,b | Does absolute angular orientation/sign help? |
| H10-control | H3 + adjacent-ring amplitude products `A_jm A_(j+1)m` | Does explicitly providing amplitude interactions help? |
| H10 | H10-control + real/imaginary adjacent-ring complex cross-products | Does phase add information beyond the matched amplitude products? |
| H11 | H0 + PSF harmonic amplitudes on the R grid | Is PSF context useful alone? |
| H12 | H3 + the same PSF block | Does it complement C+R harmonics? |
| H13 | H3 amplitudes from separate positive/negative images | Does sign separation help? |

For H6, area-average the **complex coefficients**, then take magnitudes. By linearity this is the transform of the area-averaged signed angular profiles, and accommodates different angular sample counts per ring. Do not average magnitudes: that would remove cancellation between radii. Use exactly H3's supported radii for each m, so the comparison changes radial aggregation rather than coverage/resolution. “Whole aperture” excludes the same centre and corners in both variants; it is not a claim to use every square-image pixel.

H0 and H7-control share the union of geometry/availability flags required by the candidates, including PSF availability, but their mu/L1/Q signal columns use their respective geometries. Changing geometry changes both radial weights and the largest complete physical aperture, so do not call H7−H3 a pure orientation effect. H1/H2 answer which channel supplies **angular information conditional on the common radial controls**; ordinary C-only versus R-only attribution comes from the radii plan. H13 is compared with H3 and H0: L1 in the control prevents rectified radial brightness alone from being mistaken for directional information.

PSF features use its own correctly centred image and the same coordinate convention. Compare H12−H3 and H11−H0. PSF context may encode imaging geometry; do not interpret a gain as successful PSF deconvolution. No quotient between image and PSF harmonics is proposed.

## 4. Cheap correctness checks before the ML campaign

1. **Known angular modes:** constant and purely radial images; positive and signed `g(r) cos(m theta + phi)` with m=1,2,4,6; straight versus twisting spokes; shifted/elliptical Gaussians; stripes; PSF-like sidelobes. Verify recovered order, amplitude, phase convention and adjacent-ring cross-products.
2. **Sampling:** rotate analytic fixtures rather than repeatedly rotating raster images. Compare the adaptive angular sample count versus twice that count, and half radial step, on representative training geometries. Include outer-image fringes to test aliasing. Freeze tolerances before seeing val scores: target <1% relative change for resolved non-negligible modes and <0.01 Q absolute error for near-zero modes. If that fails, refine sampling or exclude unresolved modes before any fitting. A radial Gaussian must not produce a material directional signal from pixelization alone.
3. **Window contamination:** explicitly test a constant image on the square-clipped outer annulus. A planning check on a 257×257 grid with radius≥140 pixels gave apparent naive m=4 amplitude **1.7112** for unit brightness. A complete annulus gave approximately zero. This is why unrestricted `mean(x exp(-im theta))` over clipped pixels is not the default. A joint least-squares intercept/harmonic fit fixes the constant example, but does not automatically fix arbitrary radial gradients or missing directions.
4. **Invariance and degeneracy:** polar-angle shift, joint image/beam rotation, and sky rotation inside a fixed elliptical frame (the last need not preserve amplitudes). Also check sign reversal, positive rescaling, zero/near-zero images, undefined phase, empty rings, off-centre source and non-square/rotated WCS. Sign reversal preserves magnitudes, while orientation or sign-split features must capture the intended additional information. Verify `mean(x+)=(L1+mu)/2`, `mean(x−)=(L1−mu)/2` and `abs(z_j conj(z_next))=A_j A_next`. Do not add a meaningless phase for zero amplitude.
5. **Real-data preflight:** training examples spanning at least three source geometries, controls, gain-only, noise-only and mixed cases. Show support and order eligibility, magnitude versus radius/order, original/polar/reconstructed images, and interpolation error. Include C, R and PSF. Use truth only for existing target-integrity checks, outside feature construction.

These are definition/implementation checks, not gates requiring an attractive correlation with validation eC. A numerically valid but individually weak harmonic recipe still receives the mandatory incremental radial comparison below.

## 5. Combinations and the joint decision

For the harmonic family, choose at most three compatible changes to H3 using the radii plan's deterministic eC/J selection rule. Recipe axes are channel, order, geometry, radial/global pooling, shared/channel normalization, signed/split input, absolute-orientation inclusion, radial products (none/amplitude/complex), and PSF inclusion. Global pooling cannot combine with adjacent-ring products. Alternative settings of one axis cannot coexist. H10-control is a valid amplitude-only alternative, not evidence for phase. H7-control is a non-angular comparator, not a harmonic edit.

Composition order is fixed: geometry/sampling → optional sign split → ring coefficients → optional complex-coefficient pooling → normalization → amplitudes/orientation/products. Channel normalization divides **z**, so orientation and cross-products use the same normalized coefficients. Both sign channels share their parent signed channel's Q. Complex products retain their amplitude-product controls. H0 signal controls switch to the selected geometry, while H0 remains available even if one angular channel is removed. PSF stays peak-normalized and uses the selected geometry/order/pooling. Record these resolved choices in every recipe.

Fit all subsets: at most eight configurations, with H3 and its three single-edit configurations already available, hence **at most four new fits**. List the pool explicitly. Attribute mechanisms from matched comparisons, not from the combination rank alone. This is not exhaustive optimization of every possible recipe.

Retain up to two harmonic finalists, the numerical eC and J winners among recipes containing harmonics; retain H0/G as fallbacks in the report. Then combine the families:

| Comparison | Purpose |
|---|---|
| G, G+R*, G+H*, G+R*+H* | All four subsets for each radial/harmonic finalist pairing; at most two R* and two H* |
| G+R*+matched non-angular controls, versus G+R* | Separate extra radial means/amplitude controls from genuine harmonics |
| G+R*+H*, versus that matched control | Measure angular information beyond the radial winner |
| A+H3 additions, versus A+H0 additions and A | Mandatory check beyond legacy radial features, even if H3 did not win individually |

Here R* and H* mean the **added feature columns**, not duplicated copies of all22. H* includes the non-angular controls for its selected geometry. Merge identical column definitions once; never discard a column merely because its name resembles another definition. Cache-identical matrices are aliases. This stage needs at most **ten new configurations**: four finalist pairings, up to four matched controls if harmonic finalists use different geometries, and the mandatory legacy pair if not already present. Keep legacy A and the no-addition alternatives eligible in the final recommendation.

Apply the [common training, all-target reporting and decision protocol](radii_ablation_plan.md#5-common-training-and-reporting-protocol): train on train, evaluate/select on val; seeds 42–44; **eC and J first**, all 11 outputs, both eC slices, paired source bootstrap, numerical winners versus supported recommendations and trade-offs.

**Final check against the completed FFT campaign:** freeze `F = Cpeak & Cpatch & Rscore+H` from [fft-ablations-v1](file:///Users/u1528314/Documents/chpc-radioastroml-sync/reports/ml-runs/fft-ablations-v1/report.html). Its full incumbent is `all22 + energy + legacy radial + F` (eC 0.07860, J 0.5684). For up to two joint finalists, fit `all22 + energy + F + selected radial/harmonic columns`, replacing legacy radial only when the selected recipe calls for replacement. Merge identical scale/energy columns once. Compare directly against the frozen incumbent; do not redo the FFT search. Include one incumbent fit if exact-provenance predictions cannot be reused: **at most three further configurations**. Keep both the simpler radial alternative and the full incumbent eligible to win.

The report must state whether the gain came from radial means, angular strength, angular orientation, radial phase information, or PSF context. Include individual and combination leaderboards, exact feature lists/counts, and the best tested configurations for eC and J. Report when no harmonic version improves the existing radial features.

## 6. Conditional follow-ups and implementation

After the core tests, allow only focused follow-ups with a named comparator:

- **Engineered summary — one configuration, if H10 improves on H10-control under the common decision rule:** per channel/order, replace ring amplitudes and adjacent products by maximum amplitude, `sum(A_j r_mid,j)/sum(A_j)` and real/imaginary sums of adjacent cross-products. Add the dominant order, defined by the largest area-weighted mean `A_jm²` on the intersection of rings supporting all compared orders, one-hot encoded per channel. Zero amplitude or empty common support makes that summary missing. Keep H0 unchanged and compare against H10. This tests compression/persistence without unstable decay fits on a few bins.
- **PCA — one configuration, if the best-J harmonic finalist beats its non-angular control and has more than 16 harmonic columns:** train-only standardization, `k=min(16, k95, numerical_rank)`, where k95 reaches 95% variance and rank is capped by training rows minus one. Report achieved variance when the cap prevents 95%. Preserve H0 and ordinary features unchanged, and use no raw wrapped phase angles. Fit imputation/scaling/PCA separately inside each training OOF fold and on full train for final experts and the meta-model's input coordinates. OOF predictions stay in target coordinates even when fold PCA bases differ. Implement this optional path correctly or leave it explicitly pending rather than applying full-train PCA to held-out OOF expert rows. Compare against that exact uncompressed finalist.
- **Shared best radii — at most two configurations:** if the radii campaign selects new bin boundaries, recompute the selected harmonic recipe and its mu/L1 controls on those boundaries (still excluding the unresolved centre and clipping to complete support). Compare each corresponding joint finalist with fixed versus shared radii. This tests the whole binning recipe, not an isolated angular gain, because the radial controls also change. Use it for choosing a final feature set, without a new mechanistic claim or another full bin sweep.

Implementation uses `scripts/features/radial_fourier.py`, `config/radial_fourier_ablations.json`, and the shared geometry/extractor/runner in the companion plan. Save coefficients as reusable intermediates: different orders, magnitudes, Cartesian components, summaries and combinations should not reread FITS or recompute the polar image. Keep clear prefixes for `radial.*`, `polar_cell.*`, `radial_fourier.*` and existing `fft.*`.

Tests should cover the analytical fixtures above and a small end-to-end train/val smoke, including all-target metrics, J reconstruction, row identity, train-only references, missing values and stale-cache rejection. No production implementation or training is performed by this document.

**Budget across both plans:** 19 radii + 16 harmonic individual configurations, at most 4+4 within-family combinations, 10 joint configurations and 3 checks against the completed FFT incumbent = **56 configurations / 168 MLP seed fits**, before exact-result reuse, plus XGB tuning/OOF work. The optional field-relative radii, summary, PCA and two shared-radius checks add at most five configurations: **hard ceiling 61 configurations / 183 MLP fits**. All support and matched-control fits above are included. The existing energy–FT interaction bootstrap needs no new fits. Log skips and aliases, and estimate actual wall time from measured fits. The previous FFT report records approximately 49–89 seconds per configuration on its run environment; measure again rather than assuming the larger polar inputs cost the same. Conditional checks are not an automatic extra sweep.

## 7. Implementation (2026-12-01)

Shared geometry, extractor and driver: see [radii plan §7](radii_ablation_plan.md#7-implementation-2026-12-01). No production extraction or training has been run.

- `scripts/features/radial_fourier.py`, per geometry and channel (C, R, PSF/max|PSF| on its own centre):
  - **Rings:** the §2 edges, clipped to r_full.
  - **Angles:** power of two ≥ 64, with the tangential step ≤ 0.5 px at the outer edge (largest singular value of the transformed-to-pixel map).
  - **Radii:** midpoints ≤ 0.25 px apart. (At ≤ 0.5 px the frozen sampling check failed on CHPC val data, 2026-12-01: `circ.C.r1.mu` changed by 1.1× tolerance at half the step on 3/21 sources, the steep convolved-model core. At ≤ 0.25 px all 121 train+val sources pass, worst 0.27 of tolerance.)
  - **Interpolation:** bilinear. A ring with any invalid donor is unavailable.
  - **Streaming:** chunks of ≤ 1e6 samples.
  - **Radial weights:** ∝ r.
  - **Coefficients:** an rFFT gives mu and z = 2·conj(F_m) for m ≤ 6, which equals the least-squares intercept/cos/sin fit (tested).
  - **Sign split:** the same interpolated samples, rectified.
  - **Stored per channel:** L1, Q and the zero flag.
  - **Order guard:** m ≤ min(π r_lo / w_max, π r_lo σ_min / 2), where w_max is the largest beam FWHM in transformed units and σ_min the smallest pixels-per-unit. Other orders are NaN, and NaN-everywhere columns are dropped before fitting.
- **Sampling check** (frozen before any fit): |Δz| (amplitude and phase) and |Δmu| ≤ 0.01·max(|z|, Q) for 2× angles and for half the radial step, on the first case of every source in both splits. An empty C/R/PSF aperture, or a value that is finite at one sampling and missing at the other, fails the check. The driver refuses to fit if it failed. Local smoke: 614 modes, worst 0.42 of tolerance.
- `config/radial_fourier_ablations.json` holds the 16 recipes as overrides of H3, the 20 matched comparisons, the H7−H7-control vs H3−H0 interaction, and the global-pooling/product conflict.
- **Builder:**
  - Every harmonic recipe includes G, the H0 controls of its geometry, and the availability flags of both geometries for C, R and PSF.
  - Channel normalization divides z by the parent signed channel's Q (Q = 0 → 0).
  - H6 pools complex coefficients with area weights over the rings that are finite for that row and order.
  - Products are |z_j||z_{j+1}|; the complex products are Re/Im of z_j·conj(z_{j+1}).
  - PSF contributes amplitudes only.
  - The plan's ratio rescaling (by max magnitude) is unnecessary in float64 because x is already divided by s, so it is not applied.
- **Combined stage:**
  - R*×H* pairings, R* + the matched controls of H*'s geometry, and A + H3 / A + H0.
  - Then the frozen incumbent `INC = all22 + energy + legacy radial + F`, with F = Cpeak ∪ Cpatch ∪ Rscore+H transformed as in the FFT runner, and ≤ 2 joint finalists + energy + F. Legacy radial is kept unless the finalist's own radial recipe replaces it.
  - INC is refitted in this output; predictions are not reused across output folders.
  - The energy × FFT interaction is recomputed from `--fft-ablation-output` predictions when they are present, otherwise marked pending.
- **Conditional follow-ups** (engineered summary, PCA, shared best radii): the report evaluates their trigger conditions. They are **not implemented — pending**, as §6 allows.
- **Review fixes (2026-12-01):**
  - H6 gives missing rings zero weight.
  - H8 keeps unsupported coefficients and missing Q as missing; only a supported coefficient with Q = 0 becomes 0.
  - The feature hash includes the extractor and `convolve_model`.
  - Partial reports skip comparisons against unfitted baselines.
  - `fft_ablation_report.recommend` enforces the joint guard on the final recommendation, fallbacks included. A configuration is recommended only if, against every simpler reference **and against the incumbent whatever its size**, it is better on its lead metric and the other metric's upper bound allows ≤ 1% worsening.
    - Candidates are tried in order: the numerical winner, then the references by score.
    - If none passes, the incumbent (status quo) is kept.
    - A simpler configuration equivalent on both eC and J replaces the choice only if it passes the guard too.
    - This also applies to future FFT reports.
  - Missing complex coefficients are nan+nanj, so H8/H9 orientation and pooled orientation never turn a missing coefficient into a zero imaginary (or real) part.
