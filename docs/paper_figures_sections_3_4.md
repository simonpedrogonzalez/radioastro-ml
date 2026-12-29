# Paper figures and numbers for Sections 3 and 4

Requested 2026-12-28, from my comments in the paper tex (`/Users/u1528314/Documents/Obsidian Vault/Assets/Latex/RadioAstroML Paper/RadioAstroML Paper.tex`). The old Sections 5 and 6 are now one section, Section 4 "Results", with subsections 4.1 "Held-out simulated cases" and 4.2 "QA after target self-calibration". Section 3.3 is Features.

All figures follow the "Paper-ready figures" rules in `AGENTS.md` and the general rules of `docs/paper_figures_sections_1_2.md` (one script, extract small data first and plot only from it, `--plot-only`, `report.html` with each PNG at its real size and the caption numbers, files named after the LaTeX label, read-only on existing runs, do not copy into the paper folder).

New rule for these figures [USER]: **no log axes.** Use linear axes everywhere. Where a few extreme values squeeze the rest, cut the axis, draw the points beyond the cut on the edge with a different marker (e.g. a small triangle), and give their number in the report.

Error combinations [USER]: every case-level scatter colours **and** shapes its points by error combination, with the same mapping in every figure. Define it once in `scripts/paper_style.py` (e.g. `COMBO_STYLE`), in the `MASK_LABELS` order: control, amp, phase, noise, amp+phase, amp+noise, phase+noise, amp+phase+noise. Single errors use their error-type colour (amplitude `#0072B2`, phase `#D55E00`, noise `#009E73`), control `#7F7F7F`. Mixtures get four further colourblind-safe colours (e.g. Okabe-Ito `#E69F00`, `#56B4E9`, `#CC79A7`, `#000000`). Each combination also gets its own marker, so the figure reads in grayscale. One shared legend.

Run source [USER, 2026-12-28]: the paper adopts `ml/runs/paper-final-v220-templatefolds` (template-grouped folds, validation $e_C$ RMSE 0.1014). Use its predictions for every Section 4 figure and number. `ml/runs/paper-final-v220` is no longer used for the paper.

## 0. Fixes to the Sections 1 and 2 figures

Re-plot these three with `--plot-only` into one new run folder (e.g. `runs/paper-figures-<date>-v4`). No new extraction is needed. The other two Sections 1-2 figures (census, ranges) stay as they are.

- `fig-snrcorr` (Section 1.4). The revision of `docs/paper_figures_sections_1_2.md` §1 (no text inside the panels) was not committed until now, so the synced `fig-snrcorr.png` still has the white text. Remove the `ax.text` in `fig_snrcorr` of `scripts/paper_figures.py`, keep the panel letters.
- `fig-interactions` (Figure 3, Section 2.1). Panel (a) has a log $A$ axis with plain major ticks (1, 2, 5, 10, 20), so it reads like a linear axis with strange minor ticks. Make (a) a plain linear $A$ axis from 1 to 20 (ticks e.g. 1, 5, 10, 15, 20, no log minor ticks). Leave (b) and (c) unchanged.
- `fig-targets` (Figure 5, Section 2.3). Try the $e_C$ and $e_D$ rows on linear y axes instead of log. The controls and weak errors will sit near 0, and a few cases reach $e_C\approx8$ and $e_D\approx10$. Cut each y axis where most of the distribution stays readable (e.g. $e_C$ at 1.5 to 2, $e_D$ at about 6), say in the report how many cases per column lie above the cut, and draw them as a short mark at the top edge. Keep the histogram bins linear (equal width in the target). Keep the log version too (as `fig-targets-log.png`) so I can compare.

## 1. `fig-parity`: even and odd parts (Section 3.3, replaces the appendix figure `parity-residual.png`)

Purpose: a small figure next to the even and odd paragraph. It shows what the two maps look like and how the two strengths change as the phase error grows.

Layout: full width (6.7 in), about 5 in high, 6 panels in a 2 + 2x2 arrangement:
- Top row, two plot panels: (a) residual even strength $q_E$ and (b) residual odd strength $q_O$ (Eq. `eq:parity` of the paper, the columns `log1p_even_energy_over_mad2`, `log1p_odd_energy_over_mad2`) against the injected $\lvert\phi\rvert$ in degrees (linear, 0 to 180). Training templates, phase-only cases. Per phase bin, the median as line plus markers in the phase colour and the 25 to 75% range as a light band. Optionally the phase+noise cases as a second, dashed line (if it stays readable). Shared y axis. Data: the existing run `runs/parity-vs-phase-v220-train` (`ml.parity_vs_phase`, re-extract only what is missing).
- Bottom 2x2 image panels: the even part $E=(R+R_{180})/2$ (left column) and the odd part $O=(R-R_{180})/2$ (right column) of the residual, for one training case without the phase error (top row, (c) and (d)) and the matched case with the phase error (bottom row, (e) and (f)): same template, same draw, same noise realization. Pick a phase error with clear structure (e.g. $\lvert\phi\rvert$ between 30 and 90 degrees). Same rotation centre as the parity features (`ml.nn_common.parity_channels`). Standard image style, one shared colour scale and colorbar for the four maps, a crop to the central region is allowed if the structure is too small at full field (say so).
- Also make the variant where the top image row is the amplitude-only case of the same draw instead of the case without error (amplitude error mostly even, phase error mostly odd), so I can choose. Name it `fig-parity-ampphase.png`.
- Report for the caption: template, antenna, $\phi$ (and $A$ for the variant), the four $q_E$, $q_O$ values of the shown cases, the bins and the number of cases per bin.

## 2. `fig-pred`: predicted against true recovery error (Section 4.1, replaces `figure2.pdf`)

Purpose: show how well the model predicts $e_C$ on the test set. Only $e_C$, no damage panels.

Layout: full width, one row, about 3 in high, two panels, the scatter wider (about 3:2).
- (a) Predicted against true $e_C$, test cases, linear axes with the same range on x and y, identity line. Points are the mean of the three seed predictions (say so in the report). Colour and marker by error combination (see above). Small markers with transparency. Cut both axes at a value that keeps most cases readable (e.g. 1.5 or 2) and mark the cut points on the edge.
- (b) $e_C$ RMSE by true severity: the existing severity bins (fixed from the training deciles), as points with the 95% source-bootstrap interval as error bars, linear y. x = the bin (category labels with plain numbers, short). No log axis.
- Report for the caption: number of cut points per axis, bin edges and counts, the RMSE and interval per bin.

## 3. `fig-recall`: which errors are hard to detect (Section 4.1, replaces `figure3.pdf`)

My comment: the precision-recall curves are not useful. It is more useful to find which combinations and strengths are hard to classify, and what explains the dips in the recall curve. The current curves show, on the test set (old field-grouped run, the template-grouped run is close): amplitude recall 0.43 for the weakest amplification, rising to 0.99, but for attenuation it falls as the attenuation gets weaker (0.68 for $A<0.18$ to 0.44 for $A>0.73$), and it does not rise above 0.68 even for the strongest attenuation. Phase recall is 0.58 for $\lvert\phi\rvert<20^\circ$.

Analysis first (validation and test, report both, the figure uses test):
- Recall (threshold 0.5) of each error type by injected strength bin (the existing development bins) **and** by context: alone, with the other gain error, with noise, with all three. Counts per cell.
- Recall by the true damage $\lvert\Delta e_{C,k}\rvert$ of that error, in a few bins (e.g. $<0.01$, 0.01 to 0.05, 0.05 to 0.1, 0.1 to 0.3, $>0.3$). Cases with almost no damage may simply be undetectable, which would explain part of the dips.
- For attenuation: is the low recall at strong attenuation explained by the attenuated antenna almost dropping out of the image (an image like one with fewer antennas)? Check recall against $A$ alone and with phase (attenuation hides the phase error, Section 2.1).
- For missed noise cases and for false positives (cases without the error but predicted present), which combinations they come from.
- Write the findings as short sentences in the report, each with the numbers behind it.

Figure: full width, one row, about 2.6 in high, three panels (amplitude, phase, noise). x = injected strength bin (for amplitude, attenuation bins left of $A=1$ and amplification bins right of it), y = recall (linear, 0 to 1). One line per context (alone, with the other gain error, with noise, with all three), in the error-type colour with different line styles and markers, 95% source intervals as error bars or a light band. If the damage bins explain the dips better than the strength bins, tell me and propose the damage version instead.

## 4. `fig-selfcal`: recovery error before and after self-calibration (Section 4.2, replaces `figure4.pdf`)

My comment: show the measured $e_C$ before and after the pipeline, coloured and shaped by error combination, in linear scale, and re-define the scatter plots around the change with respect to before the pipeline.

Layout: full width, one row, about 3 in high, two panels.
- (a) Measured $e_C$ after against before self-calibration, per case (the 2,746 scored cases), identity line, linear axes with the same range, colour and marker by error combination. Points below the line improved. Cut and edge-mark as above.
- (b) The change of the prediction error: absolute prediction error after against before ($\lvert\hat e_C-e_C\rvert$, mean of the seeds), same colours and markers, identity line, linear. Points above the line got worse predictions. Mark the 881 verified-unchanged cases (they lie on the line) lightly or leave them out and say so.
- Report for the caption: the number of cases per combination, the numbers above and below the line in each panel, and the cut counts.

## 5. Numbers for `tab:after` and `tab:families`

- `tab:after` now shows the prediction RMSE before, after and the change (after minus before, with its 95% source-bootstrap interval), for all scored cases, the changed cases and the verified unchanged cases. `table4.json` has the before RMSE and change only for all scored cases. Add the before RMSE and the paired change with interval for the changed and the verified-unchanged subsets (same 10000 draws, seed 20261214), and write them to `table4.csv/json` and the report. Do not refit anything.
- `tab:families` now has the image-model rows of `ml/runs/image-models-v220`. Their $e_D$ RMSE is not in the synced report (`table2_image_models.csv` and `supplement_image_models.csv` did not sync). Add the $e_D$ RMSE column to the report table, or make sure both CSVs sync.

## Done when

- `fig-snrcorr`, `fig-interactions` and `fig-targets` re-plotted (§0), `fig-parity` (and its variant), `fig-pred`, `fig-recall` and `fig-selfcal` exist at the sizes above, pass the `AGENTS.md` checks, and are in the run's `report.html` with their caption numbers. The new figures (§1 to §4) and the re-plotted `fig-targets` and `fig-interactions` (a) use no log axes.
- The `fig-recall` report has the findings sentences.
- The `tab:after` subset numbers and the image-model $e_D$ RMSE are in their reports.
