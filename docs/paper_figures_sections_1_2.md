# Paper figures for Sections 1 and 2

Figures to make for Sections 1 (Introduction, incl. Targets) and 2 (Simulated data) of the RadioAstroML paper (`/Users/u1528314/Documents/Obsidian Vault/Assets/Latex/RadioAstroML Paper/RadioAstroML Paper.tex`). All of them must follow the "Paper-ready figures" rules in `AGENTS.md` (final size, fonts, at most 3 panels per row, PNG at 300 dpi, plain numbers, paper symbols, error-type colors). The requests come from my comments in the tex (2026-12-17).

General:
- Make the figures on CHPC with one script, e.g. `bin/run ml python scripts/paper_figures.py --output runs/paper-figures-<date>`, and write them to that run folder so the report sync brings them over. Add a small `report.html` that shows each PNG at its real size, with the numbers needed for the caption (see each figure).
- First extract the small data each figure needs (CSV or npz in the run folder), then plot only from it, so a figure can be restyled without recomputing.
- Do not change the dataset, the targets or any existing run. Read-only on existing runs.
- Name files after the LaTeX label. Do not copy them into the paper folder (I do that).

Images: every image panel uses the repo's standard image style, the one of `scripts/imaging/plot_utils.py` (`casa_image_to_png`, with `shared_fits_display_limits` for a shared scale). That is the `inferno` colormap, a linear symmetric range at the 99.5th percentile of $\lvert$values$\rvert$, the full field, mJy/beam on the colorbar, and the beam ellipse. Reuse those functions (or factor their style out) instead of writing a new `imshow` setup per figure. Adapt only what the paper needs: figure size, fonts and line widths from the paper style, no titles, panel letters, and one shared colorbar where panels are compared. Do not change the colormap, the scaling or the field of view per figure. If a figure needs a crop to be readable, say so in the report.

Error types and labels: amplitude, phase, Gaussian noise (in text and legends "amplitude", "phase", "noise"). Combinations in the order: control, amp, phase, noise, amp+phase, amp+noise, phase+noise, amp+phase+noise (same as `MASK_LABELS`). The noise strength is always $r=a/\mathrm{SNR}_0$. Never put $a$ on an axis.

## 1. `fig-snrcorr`: same visibility change, different damage (Section 1.4, Targets)

Revised 2026-12-17. The first version (scatter plus two images with "similar" values) is not what I want.

Purpose: one example showing that the same visibility change in noise units $\lVert\Delta V/\sigma\rVert_2$, spread differently over the visibilities, gives very different image damage. Gaussian noise spreads it over all visibilities, a phase error puts it on the baselines of one antenna.

Cases: one template, two single-error cases with the same noise realization:
- (a) Gaussian noise alone.
- (b) a phase error alone on one antenna, with clear damage (e.g. $e_C$ about 0.1 to 0.3). The phase case of the first version is a good start (1119-030, $\phi=-90^\circ$ on antenna 7, $\lVert\Delta V/\sigma\rVert_2=235$, $e_C=0.164$).

Make $\lVert\Delta V/\sigma\rVert_2$ equal, not similar. Compute it for the phase case first. For noise, $\Delta V=(a-1)\,n$, so $\lVert\Delta V/\sigma\rVert_2=(a-1)\lVert n/\sigma\rVert_2$ is linear in $a$. Solve $a$ so that it equals the phase value, simulate that noise case on CHPC with the dataset imaging (Section 2.3 of the paper), and measure both values after the simulation. They must agree to about 0.1%. Measure $\Delta V$ against the same uncorrupted visibilities with the same thermal noise, for both cases. Use the gain-only $\Delta V$ (before the noise), as in the first version.

Layout: images only, no scatter plot. Two panels side by side with one shared colorbar, two thirds of the width (4.4 in, `width=.66\linewidth`), about 2.2 in high.
- Show the restored image $I$ of each case, in the standard image style (see "Images" below), on one shared color scale.
- No text inside the panels (revised 2026-12-17: the white text over the image was not legible, so remove it). The error, $\lVert\Delta V/\sigma\rVert_2$ and $e_C$ go in the caption instead, and the panel letters (a), (b) stay above the panels.
- Report for the caption: template, antenna, $\phi$, $a$ and $r$, both measured $\lVert\Delta V/\sigma\rVert_2$ and their relative difference, both $e_C$.

## 2. `fig-census`: the templates (Section 2, replaces `band-config.png` and `source-flux.png`)

Purpose: describe the 220 templates. The text says the figure shows time on source, array configuration, observing band and flux density. The current figure does not show this.

Data: `runs/v220-source-census/sources.csv` (or `sources.json`). Band, configuration and time on the calibrator come from the extracted measurement sets, the flux is the simulated flux (`flux_spec.flux_jy`).

Layout: full width, 2 x 2 panels, about 4.4 in high.
- (a) Time on source: histogram, x in minutes (plain numbers).
- (b) Array configuration: bar counts for A, B, C, D.
- (c) Observing band: bar counts for L, S, C, X, Ku (frequency order).
- (d) Simulated source flux density: histogram on a log x axis (Jy, ticks 0.5, 1, 2, 5, ...).
- Revised 2026-12-17: do not stack the splits. In every panel draw the three splits (train, val, test) as grouped bars next to each other within each category or bin, in three neutral shades, with one shared legend.
- y = fraction of the templates of each split (train has 154 templates, val and test 33 each, so raw counts cannot be compared). Write the counts per split in the report, not on the bars.
- For the two histograms, use few wide bins (about 6 to 8) so the grouped bars stay readable. Time on source: bins in minutes with the last one open (e.g. "> 20"), since one template has 58 min. Flux: bins evenly spaced in log (e.g. 0.05 to 0.2, 0.2 to 0.5, 0.5 to 1, 1 to 2, 2 to 5, 5 to 11 Jy), labeled with plain numbers.
- Do not include the flux checks of the old figure (simulated against original CLEAN flux, recovered flux). They are not needed here.
- Report for the caption: median and range of time on source, counts per band and configuration, flux range.

## 3. `fig-interactions`: how errors interact (Section 2.1, replaces `gain-noise-example.png`)

Purpose: show briefly the three main interactions behind negative damage. The text will be shortened to these three.
1. Amplification rescues a source buried in noise (CLEAN stops early and misses flux, amplifying one antenna adds flux on its baselines but not noise).
2. Attenuation hides a phase error on the same antenna.
3. Noise reduces the damage of a strong amplitude error (CLEAN stops earlier and fits less fake structure).

Revised 2026-12-17 (data). The first version used `runs/negative-damage-examples-20261109-1654` (set up from `dataset-v2-matched-train`). The vault report I referred to (`Assets/HTML/negative-damage-dimming-20261109/report.html`) came from a different, local run (`runs/negative-damage-dimming-20261109`, set up from `dataset-v2-matched-smoke-20261105`). The case ids differ. The phase sweep (b) agrees, but the two sweeps with strong noise do not (rescue: noise alone $e_C=0.84$ against 1.07, strongest damage $-0.45$ at $A=12.5$ against $-0.31$ at $A=20$). At $r=0.5$ the image SNR is about 2, so one noise realization is not representative. So re-simulate the sweeps over several noise realizations.

Data: new CHPC run, e.g. `runs/negative-damage-realizations-<date>`, with `scripts/negative_damage_examples.py` extended by an option for the number of realizations (do not change the existing runs).
- Template 0449+113 (train split of v220). Set up from the configuration of the v220 training part that contains it, so imaging, flux and reference match the paper dataset. Say which in the report.
- Same three experiments, antennas, fixed values and sweep grids as before ($r=0.5$ fixed with $A$ swept on antenna 3, $\phi=180^\circ$ fixed with $A$ swept on antenna 6, $A=14.5$ fixed with $r$ swept on antenna 3).
- 10 noise realizations (noise seeds `stream_seed(config_seed, source, f"noise:{i}")`, $i=0..9$). Every case of one realization (control, fixed error alone, each sweep value) uses that realization, so the damage is a matched difference.
- For each realization and sweep value, damage $\Delta e_{C,k}=e_C(\text{fixed}+\text{swept})-e_C(\text{fixed alone})$.
- Estimate the CASA cost from a smoke run first (one realization) and report it. If the full run is too expensive, use 5 realizations and say so.

Layout: full width, one row, 3 panels, about 2.3 in high.
- x = the swept parameter: $A$ (log axis, plain ticks 1, 2, 5, 10, 20) in (a), $A$ (log axis, plain ticks 0.01, 0.1, 1) in (b), $r$ (log axis) in (c).
- Revised 2026-12-28: (a) on a **linear** $A$ axis (1 to 20, plain ticks e.g. 1, 5, 10, 15, 20), with no log minor ticks. The log axis with plain major ticks looked like a linear axis with odd minor ticks. (b) and (c) stay as they are. See `docs/paper_figures_sections_3_4.md` §0.
- y = the damage of the swept error, i.e. the change of $e_C$ when it is added to the fixed error, $\Delta e_{C,k}=e_C-e_C^{(-k)}$ with $k$ the swept type. y label e.g. "amplitude damage $\Delta e_{C,k}$" in (a) and (b) and "noise damage $\Delta e_{C,k}$" in (c).
- A thin horizontal line at 0. Below 0 means adding the error improved the recovery. Shade the region below 0 very lightly or label it once.
- The fixed error and its $e_C$ go in a short text inside each panel (e.g. "noise $r=0.5$ fixed, $e_C=0.84$"), not as a title.
- Simplify: no "strongest" circles, no grid, line plus markers in the color of the swept error type.
- Across realizations: draw the median as line plus markers, and a shaded band from the 16th to the 84th percentile in the same color (light). Optionally the single realizations as very thin, faint lines if it stays readable.
- Report for the caption: fixed values, the median and range of $e_C$ of the fixed error alone over the realizations, the most negative median damage with its parameter, and for each sweep value the fraction of realizations with negative damage.

## 4. `fig-ranges`: choosing the error strengths (Section 2.2, replaces Table `tab:ranges`)

Purpose: replace the ranges table with the sweeps it came from, with x = error strength and y = $e_C$, simple and readable.

Data: `runs/simulation-parametrization-v2-20261104` (`metrics.csv`, `bounds.json`). Its report is in the vault at `Assets/HTML/simulation-parametrization-v2-20261104/report.html` (plots `overview_*_interpolated.svg`, left panels only). Take the ranges that the dataset actually uses from the code, not from the report: `RANGES` in `scripts/dataset_v2.py` (strong ranges) and `WEAK_RANGES` in `scripts/dataset_v2_matched.py` (weak bands, a quarter of the draws). They differ for noise (the report marks the outermost 0.9 crossing, $r=0.518$, the dataset uses the earliest, $r=0.1915$).

Layout: full width, one row, 3 panels, about 2.4 in high.
- (a) Amplitude: x = $A$ (log axis, plain ticks 0.01, 0.1, 1, 10), attenuation and amplification in one panel, a thin vertical line at the neutral $A=1$.
- (b) Phase: x = $\lvert\phi\rvert$ in degrees (linear, 0 to 180). Positive and negative phase give the same curves, so plot one and say so in the report.
- (c) Noise: x = $r$ (log axis), starting at $10^{-3}$ (revised 2026-12-17: the decades below are empty and waste space).
- y = $e_C$ for each error alone.
- Revised 2026-12-17 (second time): no per-template or per-antenna lines and no legend for them. In every panel draw one mean line over all measured curves (template, antenna and seed, i.e. 36 curves in (a) split into attenuation and amplification, 18 in (b), 9 in (c)), plus a light gray band between the lowest and the highest curve. All three panels then look alike, even though only (c) varies the noise realization.
- The curves are sampled at different x (e.g. noise $r=a/\mathrm{SNR}_0$ differs per template), so first interpolate each curve onto one common x grid (log in $A$ and $r$, linear in $\phi$, as in the report's interpolated plots). Take the mean and the min and max only where all curves of the panel are defined, and say in the report where the band is cut.
- Mean line in the error-type color, band light gray. Keep the sampled-range spans (strong darker, weak lighter) but make them light enough that the gray band stays visible on top, e.g. a pale tint of the error-type color.
- x covers the full tested range of each sweep, as in the report (for noise down to the smallest tested $r$, about $10^{-5}$, not cut at 0.002).
- Background spans for what was sampled: strong range darker, weak band lighter (no weak band for noise). Dashed horizontal lines at $e_C=0.05$ and $0.9$.
- Panels may have different y ranges. If amplification (up to about 3.6) squeezes the rest, cut the y axis at about 1.5 and say so in the report. The caption explains the mean line and the band, so no legend is needed.
- Report for the caption: the final ranges (strong range, weak band, sampling linear or log) for each error, as in the current table, so they can go in the caption.

## 5. `fig-targets`: target distributions (Section 2.3, replaces `figure1.pdf`)

Purpose: show the distributions of $e_C$ and $e_D$ in the final dataset, overall and per error combination.

Data: the v220 labels of all splits (train, val and test, 18,700 cases), as used by `ml/paper_final/dataset.py` (`figure1`). Drop the damage panels and the per-split colors of the current figure.

Layout: full width, 2 rows (top $e_C$, bottom $e_D$), about 4.4 in high, shared x.
- In each row, one distribution per column: all cases, then control, amp, phase, noise, amp+phase, amp+noise, phase+noise, amp+phase+noise (9 columns).
- Vertical distributions: y = the target value, and each column shows a histogram drawn sideways (or a violin), normalized to the same maximum width. Add a short median tick. Columns of single errors use their error-type color, mixtures and "all" a neutral gray.
- y axis: linear if the shapes are readable. If the controls and weak errors are squeezed at 0, use a log axis with plain tick labels (0.001, 0.01, 0.1, 1) and say which in the report.
- Revised 2026-12-28: try a **linear** y axis (see `docs/paper_figures_sections_3_4.md` §0), and keep the log version next to it for comparison.
- Dashed horizontal lines at $e_C=0.05$ and $0.9$ in the top row.
- Short x labels (e.g. "amp+ph+noise") without rotation if possible. Counts per column go in the report, not the ticks.
- Report for the caption: the number of cases per column and the medians.

## Done when

- All five PNGs exist at the sizes above, pass the checks of the "Paper-ready figures" section in `AGENTS.md`, and appear in the run's `report.html` with the caption numbers.
- The report states any choice left open here (log or linear axes, cut y axis, whether `e_TM_2` is $e_C$, which negative-damage run was used).
