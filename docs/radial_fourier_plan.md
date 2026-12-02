# Radial Fourier features: angular structure across radii

Status: core implementation and first production campaign complete; results in [polar-ablations-v1](</Users/u1528314/Documents/chpc-radioastroml-sync/reports/ml-runs/polar-ablations-v1/report.html>). **§8 adds the paper-style comparison requested 2026-12-02; implemented 2026-12-02 (§8 Implementation), not yet extracted or trained on CHPC.** Companion: [radii and polar-grid ablations](radii_ablation_plan.md).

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
- **Original optional PCA check (superseded for the new paper branch by mandatory §8 tests):** one configuration, if the best-J harmonic finalist beats its non-angular control and has more than 16 harmonic columns. Use train-only standardization, `k=min(16, k95, numerical_rank)`, where k95 reaches 95% variance and rank is capped by training rows minus one. Report achieved variance when the cap prevents 95%. Preserve H0 and ordinary features unchanged, and use no raw wrapped phase angles. Fit imputation/scaling/PCA separately inside each training OOF fold and on full train for final experts and the meta-model's input coordinates. OOF predictions stay in target coordinates even when fold PCA bases differ. Implement this optional path correctly or leave it explicitly pending rather than applying full-train PCA to held-out OOF expert rows. Compare against that exact uncompressed finalist. This gate did not trigger in v1; it does not establish that profile PCA is unhelpful.
- **Shared best radii — at most two configurations:** if the radii campaign selects new bin boundaries, recompute the selected harmonic recipe and its mu/L1 controls on those boundaries (still excluding the unresolved centre and clipping to complete support). Compare each corresponding joint finalist with fixed versus shared radii. This tests the whole binning recipe, not an isolated angular gain, because the radial controls also change. Use it for choosing a final feature set, without a new mechanistic claim or another full bin sweep.

Implementation uses `scripts/features/radial_fourier.py`, `config/radial_fourier_ablations.json`, and the shared geometry/extractor/runner in the companion plan. Save coefficients as reusable intermediates: different orders, magnitudes, Cartesian components, summaries and combinations should not reread FITS or recompute the polar image. Keep clear prefixes for `radial.*`, `polar_cell.*`, `radial_fourier.*` and existing `fft.*`.

Tests should cover the analytical fixtures above and a small end-to-end train/val smoke, including all-target metrics, J reconstruction, row identity, train-only references, missing values and stale-cache rejection. No production implementation or training is performed by this document.

**Original campaign budget across both plans (§§1–7; §8 has a separate incremental budget):** 19 radii + 16 harmonic individual configurations, at most 4+4 within-family combinations, 10 joint configurations and 3 checks against the completed FFT incumbent = **56 configurations / 168 MLP seed fits**, before exact-result reuse, plus XGB tuning/OOF work. The optional field-relative radii, summary, PCA and two shared-radius checks add at most five configurations: **hard ceiling 61 configurations / 183 MLP fits**. All support and matched-control fits above are included. The existing energy–FT interaction bootstrap needs no new fits. Log skips and aliases, and estimate actual wall time from measured fits. The previous FFT report records approximately 49–89 seconds per configuration on its run environment; measure again rather than assuming the larger polar inputs cost the same. Conditional checks are not an automatic extra sweep.

## 7. Implementation (2026-12-01)

Shared geometry, extractor and driver: see [radii plan §7](radii_ablation_plan.md#7-implementation-2026-12-01). The core campaign has now run; §8 remains a proposed extension.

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

## 8. Paper-style profiles and PCA: compare with the current version

**Question:** does a closer implementation of [Odewahn et al., §2.2–2.3](https://arxiv.org/pdf/astro-ph/0110275)—17 regular radial bins, locally normalized harmonic amplitudes, phase profiles and profile PCA—outperform our coarse harmonic features? Run the PCA versions regardless of how their uncompressed counterpart performs. This is a small new comparison, not a repeat of the full sweep.

### What follows the paper, and what must differ

| Part | Paper | New `Paper17` branch |
|---|---|---|
| Coefficients | Cosine/sine moments, orders 1–5 | Same equations and order ceiling; keep the existing resolution guard. |
| Radial profiles | 17 equal-width annuli to an outer optical isophote | 17 equal-width bins over `[0.5, r_full)` for each C/R channel. Keep the complete aperture fixed for comparison; a signed residual has no equivalent optical isophote. |
| Geometry | Galaxy-isophote ellipses; angle relative to the galaxy major axis | Catalogue centre and beam-aligned coordinates, as in H3. This is beam normalization, not galaxy deprojection. |
| Relative amplitude | `abs(z_jm) / mu_j` | `abs(z_jm) / L1_j`, with L1 computed before signed cancellation. This agrees with the paper's denominator for nonnegative images and remains defined for signed rings with zero mean. |
| Phase | Phase angle versus radius | Same angle information, encoded by cosine/sine of `atan2(b,a)` to avoid a wrap discontinuity. |
| Compression | PCA of individual amplitude/phase radial profiles | Train-only PCA per channel/order/profile, up to three components per profile; mandatory comparison with raw profiles. |

Call this **paper-style, adapted for signed radio images**, not an exact reproduction of the galaxy classifier. In particular, it does not test fitted galaxy ellipses or an isophotal outer cutoff. Do not silently reuse the current four/five rings or the global-PCA recipe from §6.

### Freeze the feature definition

- Reuse C/s and R/s, the current interpolation, radial area weighting, adaptive angles and complete-ring checks. Set edges to `linspace(0.5, r_full, 18)`. Report each bin width in beam units; 17 bins do not imply 17 independent resolved regions. Exclude PSF harmonics here so they cannot account for a claimed C/R gain.
Current definition = **feature version 2** (`scripts/features/paper_profiles.py`, `FEATURE_VERSION = 2`; changes from v1 in "§8 post-review fixes"). Q is the channel RMS over its available bins; L1_j is ring j's mean absolute brightness, computed before signed cancellation.

- Let `u_jm=abs(z_jm)/L1_j`. Compute the ratio after rescaling that ring's samples by their maximum absolute value, avoiding absolute underflow. **Faint ring (v2):** when `L1_j <= 1e-6*Q`, the ring's supported amplitudes are set to 0 and its phases omitted (this includes an exactly zero ring); its unnormalized mean and L1 stay in the controls. Unavailable rings/orders remain missing. Retain the unnormalized radial means, L1, channel Q and intensity scale as controls. On supported rings, `0 <= u <= 2` is an analytic check, not a clipping rule.
- For phase use `psi=atan2(b,a)=m*theta0`, represented by `(cos(psi),sin(psi))`. **Phase (v2):** on a non-faint ring, keep the phase only when `u > 0.05`, i.e. `abs(z) > 0.05*L1_j` (5% of that ring's own mean absolute brightness); otherwise mark it missing. *Version 1* (the CHPC Paper17 results) instead kept phase when `abs(z) > 0.05*Q` of the channel and had no faint-ring cutoff. Both cutoffs (1e-6 Q and 5%) are chosen implementation rules, fixed before validation selection; they are not statistically calibrated reliability tests and do not come from the paper. Carry the same phase-availability flags in all three angular arms below, including the amplitude-only control. This circular encoding and the thresholds are explicit adaptations; do not call them the paper's literal scalar-angle PCA.
- For each C/R channel and supported order, PCA the 17-value amplitude profile separately. PCA the concatenated cosine/sine phase profile as one 34-value group. Fit training-median imputation and mean centring within each group; keep `min(3, numerical_rank, n_fit_rows-1)` components, without whitening or a validation-tuned variance threshold. Drop all-missing training columns and report retained variance and dimensions. Keep nonangular controls and availability flags outside PCA.
- Fit preprocessing separately inside each training OOF fold, then refit on full train for validation prediction. Never stack PC coordinates from differently fitted fold bases as if their axes matched. OOF expert predictions remain in target coordinates; any direct PC inputs to the meta-model must use one declared basis fitted on train only. Keep the existing train/val split, targets, J scales, seeds 42–44 and model/tuning budget fixed.

### Four individual configurations

Every row includes all22 and the same new nonangular controls. `P0` means log10(s), 17-bin C/R means and L1, Q, zero flags and geometric availability; it contains no harmonic amplitudes or phases.

| ID | Added angular information | Comparison and decision |
|---|---|---|
| `P0` | None | Control for the new radial summaries. |
| `P17-raw` | All normalized amplitudes and circular phase profiles | Versus P0: does the uncompressed paper-style representation help? |
| `P17-amp` | PCA scores of amplitude profiles only | Versus P0: do compressed angular strengths help? |
| `P17-paper` | Amplitude-profile PCA plus phase-profile PCA | Versus P17-raw: does compression help? Versus P17-amp: does phase add value after compression? |

Compare P17-raw and P17-paper directly with H3, and with the best radial recipe AP. These are **whole-recipe comparisons**: they cannot attribute a difference specifically to 17 bins because normalization, orders and phase representation also changed. No bin-count, PCA-rank or geometry sweep in this extension.

### Does it help the complete model?

Use `S = all22 + energy + legacy radial + original C0+R0 FFT`, the numerical winner of the updated FFT report. This replaces the earlier redesigned-FFT incumbent **for this new comparison**.

Always fit `S + P0` and `S + P17-paper`, even if the paper arm is weak individually. Compare the latter both with S (practical benefit) and with S+P0 (angular benefit beyond new radial summaries). Merge duplicate columns once; P17-paper already includes P0. Also test **at most one** alternative on S: choose P17-raw or P17-amp only if it has lower individual eC than P17-paper; if neither does, choose one with lower J, otherwise skip. Break ties by fewer inputs. Keep P17-paper as the mandatory reference.

**Incremental ceiling: 10 configurations / 30 MLP seed fits**, plus the unchanged XGB/OOF work: four individual arms, up to three complete-model arms, and up to three reference refits (H3, AP, S). Reuse references only when rows/order, feature definitions, preprocessing, seeds and fitting provenance match; never substitute rounded HTML scores for paired predictions. No old sweep is rerun.

### Evidence required in the report

- Lead with eC and J, then all 11 target metrics and the two eC slices. Show paired source-bootstrap intervals and separate numerical winners from supported gains. Answer: **paper-style versus current; compressed versus raw; phase versus amplitudes; added value in the complete model**.
- For one fixed training control and its amplitude-corrupted counterpart, show coarse versus 17-bin boundaries, amplitude and phase versus radius, and PCA-reconstructed profiles. Show missing/unresolved modes and suppressed weak phases. Include both C and R, a signed reconstruction, and retained-variance counts; these figures illustrate the representation, not validation performance.
- Before ML, verify the paper's amplitude formula on nonnegative analytic rings, signed zero-mean rings, zero images, phase wrap and varying phase across radius; repeat the sampling check on the finer grid. Check train-only PCA provenance and missing-profile handling. Change cache keys for binning, normalization, phase rules and PCA settings; retain the original features and reports.

Planned: extend `scripts/features/radial_fourier.py`, `config/radial_fourier_ablations.json`, `ml/radial_ablation.py` and its report. **This section specifies work to implement; no new extraction, PCA fit or model training has been performed.**

### §8 Implementation (2026-12-02)

| File | Role |
|---|---|
| `scripts/features/paper_profiles.py` (new) | 17 bins `linspace(0.5, r_full, 18)` of the beam geometry, C and R sampled together with `radial_fourier.ring_profiles` (same interpolation, weights, adaptive angles, complete-ring rule) and `coefficients`; orders 1–5 under `radial_fourier.max_order`. Columns `paper.{C,R}.r{j}.{valid,mu,L1}`, `.m{m}.{u,cos,sin,ok}`, `paper.{C,R}.{Q,zero}`, `paper.{r_full,width}`. |
| `scripts/features/extract_paper_profiles.py` (new) | Separate table + sidecar (sampling check on the 17-bin grid, bin widths in beam units, phase kept/suppressed counts, max u); `--preview` figure. |
| `ml/profile_pca.py` (new) | Group PCA and the fit path for PCA arms. |
| `config/radial_fourier_ablations.json` | `paper`: the four arms, eight planned comparisons, complete model S. |
| `ml/radial_ablation.py`, `ml/fft_ablation.py` (Runner), `ml/radial_ablation_report.py` | Stages `paper` and `paper-complete`, table gate, PCA dispatch, report §7. |

Decisions:
- **Why a new module instead of extending `radial_fourier.py`:** any edit to the polar extractor's hashed files makes the completed polar tables, and every fit tied to them, refuse to resume. The new table shares the hashed sampling code by import, and its own hash covers `radial_fourier.py`.
- **Rescaling:** u is computed from the ring's radially averaged angular profile divided by max(max |profile|, L1). Identical to the unscaled ratio in exact arithmetic; it only avoids underflow.
- **Missing values:**
  - u is missing for an unavailable bin or an unsupported order, and 0 for a faint ring (L1 ≤ 10⁻⁶ Q, which includes an exactly zero ring; see "Post-review fixes").
  - cos/sin are missing when the bin is unavailable, the order unsupported, the ring faint, or u ≤ 0.05 (v1: |z| ≤ 0.05 Q).
  - `ok` is 1 when the phase is kept, 0 when it is suppressed or the bin is unavailable, and missing for an unsupported order. Columns missing in every training row are dropped as everywhere else.
- **Arms:**
  - **P0:** log10 s + `paper.*.{valid,mu,L1}` + Q + zero.
  - **P17-raw:** P0 + every `ok`, u, cos and sin.
  - **P17-amp:** P0 + every `ok` + 10 amplitude groups (C/R × m), 17 columns each.
  - **P17-paper:** P17-amp + 10 phase groups (cos then sin), 34 columns each.
- **PCA (fit time, `ml/profile_pca.py`):**
  - Per group: training median imputation and mean centring.
  - k = min(3, numerical rank, n − 1), no whitening, sign fixed (largest |loading| positive).
  - The full-train basis feeds the XGB grid search, the validation experts and the MLP inputs.
  - Each of the 3 OOF folds (the same source GroupKFold) refits the basis on its own training rows; its experts are trained and predict through that basis. Only expert predictions (target space) are stacked.
  - Everything else is the shared `image_feature_experiment.fit_set`: only `multitask.expert_stage` is swapped for the fold-local version during the fit. `multitask.py` and `fit_set` are untouched, so every completed fit keeps its key.
  - `configs/<id>/pca.json` records the groups, dropped all-missing columns, rank, components and retained variance for the full basis and each fold.
- **Resume keys:**
  - A paper definition carries the table's code hash, and for PCA arms the PCA settings and source hash.
  - The matrix hash of a PCA arm includes its groups, so P17-raw and P17-paper (identical raw matrices) are never aliased.
  - The leaderboard's input count for a PCA arm is its maximum post-compression count.
- **Complete model:**
  - S = `settings(L)` legacy radial + energy + `C0+R0` from `config/fft_ablations.json`.
  - Fitted: S, S + P0 and S + P17-paper.
  - At most one alternative: P17-raw or P17-amp if its individual eC is below P17-paper's, otherwise if its J is, otherwise skipped. Ties go to fewer inputs.
  - Report comparisons: each arm vs S; each angular arm vs S + P0; the alternative vs S + P17-paper.
  - S is added to the recommendation references.
  - H3 and AP come from the same output (reused, not refitted).
- **Report §7:**
  - the comparison table and the alternative rule;
  - PCA dimensions and retained variance (full basis and per fold);
  - the amplitude, faint-ring and phase rules of the feature version recorded in the table sidecars (v1 and v2 text differ; a train/val version mismatch is flagged, an absent sidecar states no rule);
  - table checks (sampling, bin widths, faint-ring counts when the sidecar has them, max u); for v2 the phase cells per channel/order are split into faint ring / weak harmonic / kept, derived from the loaded table and checked against the sidecar totals (combined counts if the recorded floor is absent);
  - `load_paper` takes the version from the NPZ and rejects a sidecar whose `feature_version` or `code_sha256` differs from it.
  - the representation figure.
  The Answer box gains four §8 bullets: paper vs current, compressed vs raw, phase vs amplitudes, complete model.
- **Figure:**
  - Source: the first training source with a control and a mask-1 (amplitude-only) row in the same slot.
  - Panels: C and R with the 17 bins over the coarse rings, the signed reconstruction from the stored columns, amplitude and phase profiles with suppressed phases marked, and PCA reconstructions from the full-train table basis.

Checks (`tests/test_paper_profiles.py`, 19 tests at first implementation, 23 after the post-review fixes):
- the analytic fixtures above;
- u ≤ 2 on signed noise;
- the sampling check passes on a smooth image and fails on an empty aperture;
- reconstruction;
- that the polar hashes exclude the new code;
- PCA rank, missing-column and n − 1 caps, training-median imputation, row independence and deterministic sign;
- fold bases fitted on exactly the fold-training rows, and the no-PCA path equal to `multitask.expert_stage` bit for bit;
- builder arms, groups, the no-alias hash, definitions, and the alternative rule.

Local smoke (1 real source, 85 rows, fake 5 sources for folds):
- extraction 5 s per split, sampling check PASS (worst 0.015 of tolerance);
- bin width 1.02 beam FWHM;
- every u ≤ 2.

Observation from the v1 smoke figure: with the frozen 5%-of-Q floor most C phases were suppressed, because C's Q is dominated by the bright core. R phases were mostly kept.

### §8 post-review fixes (2026-12-02, feature version 2)

A review of the v1 code found two bugs and two design problems. All four are fixed in feature version 2. The CHPC Paper17 results describe version 1 only; no version-2 production results exist yet. Assessing version 2 requires fresh paper-profile extraction and fitting on CHPC; local extraction and smoke fits verify the implementation, not its performance.

1. **Faint rings (design).** C = model ⊗ restoring beam is computed by FFT, so outside a compact model the rings hold only round-off or negligible beam tails. In the smoke table, 82% of the C rings with a supported order were ~10⁻¹⁶ Q. In those rings |z|/L1 is bounded but meaningless: a real 2×10⁻¹⁸ ring gave u = 0.708, and 0.035 after a negligible perturbation.
   - **Fix:** a chosen numerical floor on ring brightness, `RING_FLOOR` = 10⁻⁶ Q (Q = channel RMS over its available bins). At or below it, u = 0 and no phase, exactly like a zero ring.
   - The ring's mu and L1 stay in P0, so faintness itself remains visible to every arm.
   - The floor sits 10 orders of magnitude above float64 round-off, and such a ring contributes < 10⁻⁶ of the channel RMS.
   - The sidecar reports the faint-ring counts.
2. **Preview crash (bug).** For a small aperture, the coarse ring list plus r_full was not increasing (…, 16, 9.52). The levels are now clipped to r_full, sorted and de-duplicated (`ring_levels`).
3. **Reported PCA input counts (bug).** The builder counted min(3, columns) per group instead of the fitted rank: 351 reported vs 291 actual in a rank-deficient reproduction. Those counts feed the tie-breaks against simpler configurations.
   - **Fix:** `n_model_inputs` now comes from the full-train `GroupPCA` itself, the same deterministic basis the fit uses.
   - `profile_pca.fit_set` refuses to run if the registered and fitted counts differ.
4. **Phase floor (design).** In v1, |z| ≤ 0.05 Q compared an outer ring with the channel RMS. Over 85 real cases of one source it removed 94.3% of the C phases (R: 20.7%), and 2/3 of them even on non-faint rings (L1 > 10⁻⁶ Q).
   - **Fix:** the floor is now relative to the ring's own brightness. A phase is kept on a non-faint ring when u > 0.05 (|z| > 5% of its L1).
   - Smoke table (1,445 available rings per channel; 1,122 C rings faint, 0 R): phases suppressed went from 94.3% to 86% for C and from 20.7% to 17% for R.
   - On non-faint C rings, the suppressed share fell from 67% to about 20%. The remaining C suppression is almost entirely numerically empty rings, which no phase rule can recover.
   - The amplitude-corrupted preview example now keeps the C m=2 phase.

Checks:
- 4 new tests: faint-ring gating and round-off stability, the ring-relative floor keeping a phase that the Q floor drops, small-aperture contour levels, and the input count equal to the fitted width with a refused mismatch.
- `tests/test_paper_profiles.py` + radial + FFT: 70 pass.
- Smoke: re-extraction passes the sampling check, and the paper and paper-complete stages refit end to end (7 fits, about 2 min). Registered inputs equal `pca.json` for every PCA arm.

On CHPC: the v1 paper tables, the preview and the v1 paper fits must be moved aside first. Extraction refuses an existing output, and the runner never overwrites a fit whose definition changed. S itself is not a paper arm and is reused.
```
cd runs/polar-ablations-v1 && mkdir -p paper-v1 && mv paper_train.npz* paper_val.npz* paper_preview.png* paper-v1/ && cd -
cd ml/runs/polar-ablations-v1 && mkdir -p paper-v1 && mv configs/P0 configs/P17-* "configs/S + P"* paper-v1/ && cd -
bin/submit ml-cpu python -m scripts.features.extract_paper_profiles --run runs/dataset-v2-matched-train --output runs/polar-ablations-v1/paper_train.npz --jobs 8
bin/submit ml-cpu python -m scripts.features.extract_paper_profiles --run runs/dataset-v2-matched-val --output runs/polar-ablations-v1/paper_val.npz --jobs 8
bin/submit ml-cpu python -m scripts.features.extract_paper_profiles --run runs/dataset-v2-matched-train --preview runs/polar-ablations-v1/paper_preview.png --table runs/polar-ablations-v1/paper_train.npz
bin/submit ml-cpu python -m ml.radial_ablation --output ml/runs/polar-ablations-v1 --jobs 8
```
