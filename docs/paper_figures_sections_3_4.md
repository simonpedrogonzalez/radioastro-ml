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

## 6. Revisions after the paper review (2026-12-29) [USER]

The figures of `reports/paper-figures` (runs/paper-figures-34-20261228) went into the paper. The review asks for the changes below. Re-plot into a new run folder (e.g. `runs/paper-figures-34-<date>-v2`), keep the old files, and keep the file names, so the paper only needs the new PNGs. All rules above still hold (no log axes, `COMBO_STYLE`, sizes, `AGENTS.md` checks). `fig-recall-damage` and `fig-targets-log` stay as they are.

### 6.1 `fig-parity`: amplitude E/O and phase E/O (instead of control and phase)

Use the layout of `fig-parity-ampphase` and make it the main `fig-parity.png`: (c, d) E and O of an amplitude-only case, (e, f) E and O of a phase-only case. Top row unchanged. Fixes:
- The phase case must show the odd signature clearly. The current one ($\phi=64.7^\circ$, $q_E=0.43$, $q_O=0.81$) already has a strong even part, and its E map looks almost the same as the amplitude E map. Choose a phase-only case with $20^\circ\le|\phi|\le45^\circ$ and the largest $q_O-q_E$, and an amplitude-only case with $|\ln A|\ge0.5$ and the largest $q_E-q_O$, on the same template, antenna and noise seed if possible (else the closest match, and say so).
- Check that the four maps are four different arrays (the amp E and phase E maps of the variant look nearly identical. Confirm this is real and not a plotting bug, e.g. print the hash and the RMS of each map in the report).
- Shared symmetric colour scale stays. Report template, antenna, $\phi$, $A$, $q_E$, $q_O$ of both cases.
- Explain the level of 0.40 in the report: for pure noise $\mathrm{mean}(E^2)=\mathrm{mean}(O^2)=\sigma^2/2$, so $q=\log 1.5=0.405$, which matches the control and the phase + noise curves. The phase-only medians at small $|\phi|$ ($q_E\approx0.02$) are far below that level. State whether the cases of `runs/parity-vs-phase-v220-train` include thermal noise, and how $\sigma_a$ is set when they do not, so the caption can say what the curves are.

### 6.2 `fig-pred` (b): round, readable bins

The training-decile bins give odd edges (0.03, 0.06, ...), very narrow low bins with tiny intervals and one open last bin ($e_C>0.63$) that holds the whole tail, so its interval is huge. Replace them:
- Fixed bins of true $e_C$ with round edges: 0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.9, 1.5, 2 (test counts about 464, 432, 717, 408, 373, 283, 73, 32). The 0.05 and 0.9 edges match the dashed lines of `fig-targets` and `fig-ranges`. The 23 cases with $e_C>2$ are the same ones cut from (a): leave them out of (b) and give their RMSE in the report.
- x axis: linear true $e_C$ from 0 to 2. Draw each bin as a point at the median true $e_C$ of its cases with a horizontal bar for the bin span and the 95% source-bootstrap interval as a vertical bar, so the bin widths are visible.
- Also give in the report, per bin: n, number of templates, RMSE with interval, and the RMSE divided by the median true $e_C$ (relative error). If one bin has fewer than 30 cases or fewer than 10 templates, merge it with its neighbour and say so.
- Optional variant `fig-pred-relative.png`: the same panel (b) with relative RMSE on y, for comparison.

### 6.3 `fig-recall`: add F1, not only recall

Review question: why recall and not F1? Recall per strength bin is the only measure that is defined there, because the cases without the error have no strength, so precision per strength bin does not exist. Keep the recall panels (a to c) and add a bottom row (d to f), one panel per type, with F1 by context:
- For error type $k$ and context $c$ (the set of other errors present: none, the other gain error, noise, both, and for noise: none, amplitude, phase, both), positives are the cases of combination $c\cup\{k\}$ and negatives the cases of combination $c$. So each F1 answers "given these other errors, can the model tell whether $k$ is there too". Threshold 0.5, mean of the three seeds, 95% source-bootstrap interval, test split.
- Draw precision, recall and F1 (positive class) as three markers per context (grouped points with error bars, not bars), contexts on x in the same order and style as the legend of (a to c).
- Report the table (n positives, n negatives, precision, recall, F1 with intervals) per type and context, and the same on validation. Figure height may grow to about 4.4 in.

### 6.4 `fig-selfcal`: predicted against measured $e_C$, before and after

Review: the after-against-before panel and the error-against-error panel are not useful. Replace both with the model's predictions:
- (a) Predicted against measured $e_C$ before self-calibration, (b) the same after self-calibration, on the 1,865 changed cases (the 881 verified unchanged cases are identical in both panels: leave them out and say so). Same linear axes in both panels (0 to 2, cut points as triangles on the edge, counts in the report), identity line, `COMBO_STYLE` colour and marker, legend on top as now.
- Report per panel and per combination: n, RMSE, and the mean measured $e_C$.
- Keep the current panel (a) (measured after against before) as the variant `fig-selfcal-measured.png`, one panel, 3.3 in wide.

## 7. Second review of `fig-parity` (2026-12-30) [USER]

Replaces the §6.1 layout. Write the outputs to `reports/paper-figures/v3-20261230/` (keep v2 as it is).
- **(a) one line plot instead of two panels.** Median $q_E$ and median $q_O$ against the injected phase error, phase-only cases of `runs/parity-vs-phase-v220-train` only, $15^\circ$ bins, each with its 25th to 75th percentile band (the band must be visible for both lines). Drop the phase + Gaussian noise curves. Two colours from `paper_style.py`, legend "$q_E$ (even)" and "$q_O$ (odd)". A thin grey dotted line at $\log 1.5$ labelled "pure noise" is optional, include it only if it stays readable.
- **(b to e) four maps:** (b) restored image $I$ of a control case, (c) odd part $O$ of its residual, (d) restored image of the same template, antenna and noise seed with a phase-only error, (e) odd part of its residual. Use the phase case of §6.1 (1445+099, $\phi=-37.5^\circ$) unless a case with a clearer odd pattern exists in $20^\circ\le|\phi|\le45^\circ$. Central $128\times128$ pixels, restoring-beam ellipse, one colour scale for (b, d) and one symmetric colour scale for (c, e).
- The features use the odd part of the residual. Check in the report that the odd part of $I$ is the same map up to noise (the centred point source is even) and say so, so the caption can call it "the odd part" without ambiguity.
- Layout: (a) left at about 40% of the width, the four maps as a 2×2 block on the right (rows control and phase error, columns $I$ and $O$), full text width, row and column labels on the maps.
- Report: template, antenna, $\phi$, $q_E$ and $q_O$ of both cases, number of cases per bin in (a), and the medians per bin.

## 8. Third review (2026-12-30) [USER]

Write everything to `reports/paper-figures/v4-20261230/` (figures) and `ml/runs/paper-review3-20261230/` (numbers). All fits in the final-run configuration (template folds, Intel `--constraint='skl|csl'`, seeds 45 to 47), as in `paper-final-v220-templatefolds`. In the paper, "base features" are now called BS+E/O (BS = basic image statistics, plus the even and odd features, 22 inputs). Use these names in reports and tables.

### 8.1 `fig-parity`: new layout (replaces §7)
- **Row 1, (a), full width:** the §7 line plot of median $q_E$ and $q_O$ against $|\phi|$ (phase-only cases, $15^\circ$ bins, 25th to 75th percentile bands). Replace the dotted $\log1.5$ line by the measured pure-noise level: the median $q_E$ and $q_O$ of the 154 training controls, drawn as a horizontal grey band (25th to 75th percentile) with its median line, labelled "controls (noise only)". This shows that the noise level is measured, not assumed.
- **Rows 2 and 3, (b to g), six small maps in a 2×3 grid:** columns restored image $I$, even part $E$ and odd part $O$ of the residual. Row 2 an amplitude-only case, row 3 a phase-only case, same template, antenna and noise seed (use the §6.1 selection rules, the amplitude case with $|\ln A|\ge0.5$ and largest $q_E-q_O$, the phase case with $20^\circ\le|\phi|\le45^\circ$ and largest $q_O-q_E$, closest match if not the same template, and say so).
- **One colour scale and one colour bar for all six maps.** Choose a symmetric scale that shows the error patterns (e.g. the 99.5th percentile of $|E|$ and $|O|$ over both cases), so the source in $I$ saturates. Draw the colour bar once, at the right of the grid.
- Share the axes: tick labels only on the left column and the bottom row, column titles on top, row labels ("amplitude error", "phase error") on the left. Central $128\times128$ pixels, beam ellipse in the first map only.
- Report: both cases (template, antenna, $A$, $\phi$, $q_E$, $q_O$), the control medians and quartiles, and the colour scale.

### 8.2 `fig-stack-products`: thumbnails for the model diagram
The paper draws the MLP stack in TikZ (`fig:stack`) and needs a stack of real imaging products at its input. Save six square thumbnails of one case (the phase case of 8.1), one PNG each: `D.png`, `PSF.png`, `M.png`, `C.png`, `R.png`, `I.png` in `v4-20261230/stack/`. 600×600 px, central $128\times128$ pixels, no axes, no colour bar, no text, thin black frame, each with its own symmetric asinh scale so its structure is visible (the PSF and $M$ included).

### 8.3 `fig-rings`: the radial rings (new, Section 3.3)
One figure, about 6.7×2.6 in, two panels: (a) the smoothed model $C$ of one case with the ring boundaries $\rho=0.5, 1, 2, 4$ drawn as beam-shaped ellipses, (b) the residual $R$ of the same case with the boundaries $\rho=2, 4, 8, 16$. Use a case with a visible error pattern (e.g. the amplitude case of 8.1). Crop each panel so its outer ring fits. Label the rings by their $\rho$ value. Same image style as the other maps.

### 8.4 `fig-pred` (a): visible markers
Larger markers (about twice the current area) with alpha around 0.5, so overlapping cases stay readable, keeping `COMBO_STYLE`. The triangles at the edge stay opaque. Panel (b) unchanged.

### 8.5 `fig-selfcal-examples`: what the pipeline did (new, Section 4.2)
Like the per-case images of `runs/vla-pipeline-qa-v2-220-test-256-center-on-20261207-compare`, but paper-ready. Four rows: Solved, Improved, Similar and Degraded (the report's recovery labels), one typical test case each (closest to the median change of its label, not the most extreme). Columns: restored image before, restored image after, and the residual after. One shared colour scale per row. Above each row: the error combination, the injected $A$ and $\phi$, $e_C$ before and after, and the predicted $e_C$ before and after (mean of the three seeds). Report the selection rule and how many test cases have each label.

### 8.6 Rerun of `tab:families-ablation` on the final split
The table was run on the earlier split (100 training and 21 validation templates) and its numbers (e.g. $J=0.72$ for BS+E/O) cannot be compared with `tab:sets` ($J=1.192$ on the 33 validation templates). Rerun its six rows on the final split (154 training, 33 validation templates): BS+E/O, + amplitude, + Fourier (its best blocks alone), + radial, + amplitude + radial, + amplitude + radial + Fourier, with the same columns ($J$, $e_C$ RMSE, its change against BS+E/O) plus $\overline{F}_1$. The BS+E/O row must reproduce `tab:sets` (1.192, 0.2006), else stop and report. State the exact blocks of each row.

### 8.7 Which part of $J$ the selected set improves
For BS+E/O, all candidates and the selected set (validation, mean of three seeds), give each term of $J$ separately: the scaled squared error of each of the 7 regression outputs ($e_C$, $e_D$, $\Delta e_{C,k}$, $\Delta D_k$) and the BCE of each of the 3 presence outputs, with their share of $J$. Also give the per-template paired $J$ differences of the selected set against BS+E/O (how many of the 33 templates improve, and which templates drive the upper end of the interval).

## Done when

- `fig-snrcorr`, `fig-interactions` and `fig-targets` re-plotted (§0), `fig-parity` (and its variant), `fig-pred`, `fig-recall` and `fig-selfcal` exist at the sizes above, pass the `AGENTS.md` checks, and are in the run's `report.html` with their caption numbers. The new figures (§1 to §4) and the re-plotted `fig-targets` and `fig-interactions` (a) use no log axes.
- The `fig-recall` report has the findings sentences.
- The `tab:after` subset numbers and the image-model $e_D$ RMSE are in their reports.
- §6: `fig-parity` (amp and phase E/O), `fig-pred` (round bins), `fig-recall` (with the F1 row) and `fig-selfcal` (predicted against measured, before and after) re-plotted with their report tables, plus the variants `fig-selfcal-measured` and (optional) `fig-pred-relative`.
- §7: `fig-parity` remade (one line plot with $q_E$ and $q_O$ of the phase-only cases, control and phase-error $I$ and $O$ maps) in `paper-figures/v3-20261230/` with its report table.
- §8: `fig-parity` (new layout), the six stack thumbnails, `fig-rings`, `fig-pred` (a) with larger markers, `fig-selfcal-examples` in `paper-figures/v4-20261230/`, and the rerun of `tab:families-ablation` and the $J$ breakdown in `ml/runs/paper-review3-20261230/`.
