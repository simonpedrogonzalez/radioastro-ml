# Paper figures for Sections 1 and 2

Figures to make for Sections 1 (Introduction, incl. Targets) and 2 (Simulated data) of the RadioAstroML paper (`/Users/u1528314/Documents/Obsidian Vault/Assets/Latex/RadioAstroML Paper/RadioAstroML Paper.tex`). All of them must follow the "Paper-ready figures" rules in `AGENTS.md` (final size, fonts, at most 3 panels per row, PNG at 300 dpi, plain numbers, paper symbols, error-type colors). The requests come from my comments in the tex (2026-12-17).

General:
- Make the figures on CHPC with one script, e.g. `bin/run ml python scripts/paper_figures.py --output runs/paper-figures-<date>`, and write them to that run folder so the report sync brings them over. Add a small `report.html` that shows each PNG at its real size, with the numbers needed for the caption (see each figure).
- First extract the small data each figure needs (CSV or npz in the run folder), then plot only from it, so a figure can be restyled without recomputing.
- Do not change the dataset, the targets or any existing run. Read-only on existing runs.
- Name files after the LaTeX label. Do not copy them into the paper folder (I do that).

Error types and labels: amplitude, phase, Gaussian noise (in text and legends "amplitude", "phase", "noise"). Combinations in the order: control, amp, phase, noise, amp+phase, amp+noise, phase+noise, amp+phase+noise (same as `MASK_LABELS`). The noise strength is always $r=a/\mathrm{SNR}_0$. Never put $a$ on an axis.

## 1. `fig-snrcorr`: visibility change versus image damage (Section 1.4, Targets)

Purpose: show that the visibility change in noise units $\lVert\Delta V/\sigma\rVert_2$ does not determine the image damage. A large value can barely change the image for one error type, and equal values can mean very different damage for different types. It motivates image-domain targets. Currently a placeholder in the tex.

Data: `runs/simulation-parametrization-v2-20261104/metrics.csv` (single-error sweeps on 3 templates, low, middle and high SNR, 2 antennas each). `SNR_corr_actual` is $\lVert\Delta V/\sigma\rVert_2$ (`docs/constant_antenna_error_refactor_plan.md`) and `e_TM_2` the recovery error. Confirm that `e_TM_2` is the paper's $e_C=\lVert C-T\rVert_2/\lVert T\rVert_2$ before using it, and say so in the report. The images are under `sources/<src>/recovery/cases/<id>/imaging/`.

Layout: full width (6.7 in), one row, about 2.4 in high, 3 panels.
- (a) Scatter, x = $\lVert\Delta V/\sigma\rVert_2$ (log axis, it spans several decades), y = $e_C$, one color per error type, all valid sweep cases. Dashed horizontal line at $e_C=0.05$.
- (b), (c) Restored images $I$ of two single-error cases with similar $\lVert\Delta V/\sigma\rVert_2$ (within about 20%) but very different $e_C$, preferably of different error types on the same template. Same color scale for both (shared colorbar, Jy/beam, or divided by the source flux $F$), axes in beam units, central region only (about ±8 beams). Mark both cases in (a) with an open circle and the panel letter.
- Report for the caption: the template, error type, parameter, $\lVert\Delta V/\sigma\rVert_2$ and $e_C$ of the two cases.

## 2. `fig-census`: the templates (Section 2, replaces `band-config.png` and `source-flux.png`)

Purpose: describe the 220 templates. The text says the figure shows time on source, array configuration, observing band and flux density. The current figure does not show this.

Data: `runs/v220-source-census/sources.csv` (or `sources.json`). Band, configuration and time on the calibrator come from the extracted measurement sets, the flux is the simulated flux (`flux_spec.flux_jy`).

Layout: full width, 2 x 2 panels, about 4.4 in high.
- (a) Time on source: histogram, x in minutes (plain numbers).
- (b) Array configuration: bar counts for A, B, C, D.
- (c) Observing band: bar counts for L, S, C, X, Ku (frequency order).
- (d) Simulated source flux density: histogram on a log x axis (Jy, ticks 0.5, 1, 2, 5, ...).
- All 220 templates. Optionally stack the bars by split (train, val, test) in neutral shades if it stays readable, else leave splits out.
- Do not include the flux checks of the old figure (simulated against original CLEAN flux, recovered flux). They are not needed here.
- Report for the caption: median and range of time on source, counts per band and configuration, flux range.

## 3. `fig-interactions`: how errors interact (Section 2.1, replaces `gain-noise-example.png`)

Purpose: show briefly the three main interactions behind negative damage. The text will be shortened to these three.
1. Amplification rescues a source buried in noise (CLEAN stops early and misses flux, amplifying one antenna adds flux on its baselines but not noise).
2. Attenuation hides a phase error on the same antenna.
3. Noise reduces the damage of a strong amplitude error (CLEAN stops earlier and fits less fake structure).

Data: the dimming sweeps of `scripts/negative_damage_examples.py` on template 0449+113, one of `runs/negative-damage-examples-20261109-{1508,1556,1654}` (use the run whose report has exactly these three sweeps: $r=0.5$ fixed with $A$ swept on antenna 3, $\phi=180^\circ$ fixed with $A$ swept on antenna 6, $A=14.5$ fixed with $r$ swept on antenna 3). A copy of that report is in the vault at `Assets/HTML/negative-damage-dimming-20261109/report.html`. Use only its three line plots, not the image panels.

Layout: full width, one row, 3 panels, about 2.3 in high.
- x = the swept parameter: $A$ (log axis, plain ticks 1, 2, 5, 10, 20) in (a), $A$ (log axis, plain ticks 0.01, 0.1, 1) in (b), $r$ (log axis) in (c).
- y = the damage of the swept error, i.e. the change of $e_C$ when it is added to the fixed error, $\Delta e_{C,k}=e_C-e_C^{(-k)}$ with $k$ the swept type. y label e.g. "amplitude damage $\Delta e_{C,k}$" in (a) and (b) and "noise damage $\Delta e_{C,k}$" in (c).
- A thin horizontal line at 0. Below 0 means adding the error improved the recovery. Shade the region below 0 very lightly or label it once.
- The fixed error and its $e_C$ go in a short text inside each panel (e.g. "noise $r=0.5$ fixed, $e_C=0.84$"), not as a title.
- Simplify: no "strongest" circles, no grid, line plus markers in the color of the swept error type.
- Report for the caption: fixed values, $e_C$ of the fixed error alone, and the most negative damage with its parameter.

## 4. `fig-ranges`: choosing the error strengths (Section 2.2, replaces Table `tab:ranges`)

Purpose: replace the ranges table with the sweeps it came from, with x = error strength and y = $e_C$, simple and readable.

Data: `runs/simulation-parametrization-v2-20261104` (`metrics.csv`, `bounds.json`). Its report is in the vault at `Assets/HTML/simulation-parametrization-v2-20261104/report.html` (plots `overview_*_interpolated.svg`, left panels only). Take the ranges that the dataset actually uses from the code, not from the report: `RANGES` in `scripts/dataset_v2.py` (strong ranges) and `WEAK_RANGES` in `scripts/dataset_v2_matched.py` (weak bands, a quarter of the draws). They differ for noise (the report marks the outermost 0.9 crossing, $r=0.518$, the dataset uses the earliest, $r=0.1915$).

Layout: full width, one row, 3 panels, about 2.4 in high.
- (a) Amplitude: x = $A$ (log axis, plain ticks 0.01, 0.1, 1, 10), attenuation and amplification in one panel, a thin vertical line at the neutral $A=1$.
- (b) Phase: x = $\lvert\phi\rvert$ in degrees (linear, 0 to 180). Positive and negative phase give the same curves, so plot one and say so in the report.
- (c) Noise: x = $r$ (log axis).
- y = $e_C$ for each error alone. One color per template SNR (low, middle, high, neutral colors, not the error-type colors) and line style per antenna (solid large, dashed small). For noise, average the seeds per template or show them as thin lines of the same color.
- Background spans for what was sampled: strong range darker, weak band lighter (no weak band for noise). Dashed horizontal lines at $e_C=0.05$ and $0.9$.
- Panels may have different y ranges. If amplification (up to about 3.6) squeezes the rest, cut the y axis at about 1.5 and say so in the report.
- Report for the caption: the final ranges (strong range, weak band, sampling linear or log) for each error, as in the current table, so they can go in the caption.

## 5. `fig-targets`: target distributions (Section 2.3, replaces `figure1.pdf`)

Purpose: show the distributions of $e_C$ and $e_D$ in the final dataset, overall and per error combination.

Data: the v220 labels of all splits (train, val and test, 18,700 cases), as used by `ml/paper_final/dataset.py` (`figure1`). Drop the damage panels and the per-split colors of the current figure.

Layout: full width, 2 rows (top $e_C$, bottom $e_D$), about 4.4 in high, shared x.
- In each row, one distribution per column: all cases, then control, amp, phase, noise, amp+phase, amp+noise, phase+noise, amp+phase+noise (9 columns).
- Vertical distributions: y = the target value, and each column shows a histogram drawn sideways (or a violin), normalized to the same maximum width. Add a short median tick. Columns of single errors use their error-type color, mixtures and "all" a neutral gray.
- y axis: linear if the shapes are readable. If the controls and weak errors are squeezed at 0, use a log axis with plain tick labels (0.001, 0.01, 0.1, 1) and say which in the report.
- Dashed horizontal lines at $e_C=0.05$ and $0.9$ in the top row.
- Short x labels (e.g. "amp+ph+noise") without rotation if possible. Counts per column go in the report, not the ticks.
- Report for the caption: the number of cases per column and the medians.

## Done when

- All five PNGs exist at the sizes above, pass the checks of the "Paper-ready figures" section in `AGENTS.md`, and appear in the run's `report.html` with the caption numbers.
- The report states any choice left open here (log or linear axes, cut y axis, whether `e_TM_2` is $e_C$, which negative-damage run was used).
