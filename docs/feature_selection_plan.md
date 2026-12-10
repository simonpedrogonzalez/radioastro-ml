# Feature selection over the ablated features: Boruta, leave-one-out, then Optuna

Status: **implemented 2026-12-02 (§12), uncommitted; local smoke only.** The CHPC extraction (§4) and runs (§10) are pending.

## 1. Goal and order

Start from a **user-chosen subset** of the features already built for the ablations (all22, image-feature blocks, the FFT
variants, peaks and phase, polar/radial, Paper17 and energy variants). Then:

1. **Boruta** (§5) and **leave-one-out** (§6) run independently on the same candidate set. Each produces a report.
2. A **screening rule** (§7) combines the two. It drops units that both methods call useless, always includes units
   that clearly help, and leaves the rest for the search.
3. **Optuna** (§8) searches combinations of the remaining units, then confirms its best few with fresh seeds. It
   produces the third report.

Each step is a separate script with its own report. All three share one feature catalogue (§3), one fit runner and
one report format (§9).

## 2. Fixed protocol

| Setting | Value |
|---|---|
| Train | `runs/dataset-v2-220-train/manifest.json` (13,090 rows; parts v2, ext62, small28) |
| Validation (selection) | `runs/dataset-v2-220-val/manifest.json` (2,805 rows, 33 sources) |
| Test | **never loaded.** The scripts refuse any path containing `test`. |
| Model | `xgb_mlp`, `with_dirty=True`, 11 outputs, unchanged targets, loss weights, XGB grids, early stopping and source-held-out OOF experts (`image_feature_experiment.fit_set`) |
| Seeds | Leave-one-out and confirmation: 3 seeds. Optuna trials: 1 seed (§8). |
| Fitted on train only | Imputation, scaling, control z, fold-local asinh and PCA, exactly as in the ablation Builders |
| Bootstrap | 1,000 resamples of validation sources, the same resamples for every compared model |

**Baselines in every report:**
- **FULL**: `xgb_mlp` fit on every candidate unit. All improvements are reported relative to FULL.
- **B**: all22 only. Shown for context. Refit under this runner so it has the same rows, code and seeds;
  `ml/runs/matched-v2-220-all22-dirty` is not reused.

Selecting on validation makes the chosen set look better than it really is, and bootstrap intervals do not correct
for that. Every report says so. A claim of a real gain needs a later test evaluation, which is outside this plan.

## 3. Specifying features: one catalogue, one config

There is no shared list today. Each ablation family has its own config (`config/{fft,radial_fourier,radii,energy}_ablations.json`),
its own extracted tables and its own `Builder`. The plan adds:

- **`ml/feature_catalogue.py`**: a thin wrapper that hands each unit to its family's existing Builder:
  - `fa.Builder` for FFT variants, peaks and phase;
  - `ra.Builder` for polar, radii, harmonics and Paper17;
  - `energy_ablation.Builder` for energy variants;
  - the image-feature tables for context blocks.

  It concatenates the columns and checks that row_ids match across all tables. It keeps every family's
  train-only transforms and the gates that run when a table is loaded (code hashes, diag columns, zero spectra).
  It contains no feature code of its own.
- **`python -m ml.feature_catalogue --list`** prints every available unit: name, family, recipe or column, number of
  columns, and whether its transform is fold-local. Use this list to pick units.
- **`config/feature_selection.json`**, edited by the user:

```json
{
  "data": {"train": "runs/dataset-v2-220-train/manifest.json", "val": "runs/dataset-v2-220-val/manifest.json"},
  "tables": {"image": "runs/feature-selection-v220/tables/{part}/image_{split}.npz",
             "fft": "…/{part}/fft_{split}.npz", "peaks": "…/{part}/peaks_{split}.npz", "phase": "…",
             "polar": "…", "paper": "…", "energy": "…"},
  "fixed": ["all22"],
  "candidates": ["fft:C0", "fft:R0", "fft:Rscore+H", "phase:Ramp", "phase:M2", "phase:M4",
                 "radial:H1", "paper:P17", "energy:E0", "energy:E-tail"],
  "split_columns": [],
  "seeds": [42, 43, 44], "trial_seed": 42, "confirm_seeds": [45, 46, 47],
  "boruta": {"perc": 75, "alpha": 0.1, "two_step": true, "max_iter": 300, "importance": "total_gain"},
  "screen": {"margin": 0.01, "corr": 0.9},
  "optuna": {"trials": 120, "sampler": "tpe", "objectives": ["eC_rmse", "J"], "confirm_top": 3}
}
```

The unit names in `candidates` above are placeholders; the real names are whatever `--list` prints.

**What a unit is:**
- A **unit** is one recipe block (for example `fft:R0`, `energy:E0`), so it matches the ablations and keeps blocks
  that only make sense together, such as the Ramp shares, PCA bases or a peak block with its control.
- `split_columns` lists blocks to break into single columns. This is allowed only for blocks whose transforms work
  column by column. PCA blocks always stay whole.
- `fixed` units are always included and never tested. The default is all22, so the question is which ablated features
  to add.

## 4. Prerequisite: extract every table on v2-220

**`dataset-v2-220-{train,val}` are dataset-v2.1 manifests** (`runs/dataset-v2-220-<split>/manifest.json`). Each one
joins three verified runs (parts `v2`, `ext62` and `small28`) and prefixes row and case ids with the part tag. The
extractors work on one run folder at a time. So every table is extracted **per part** into
`runs/feature-selection-v220/tables/<part>/<family>_<split>.npz` (the `{part}` pattern in the config).

The catalogue loads each part's table with the family loader, gated against that part's own run (split npz and
plan hashes, case and row ids). It then places the rows in the manifest's order and runs the cross-table checks on
the joined tables. All parts must share column names and feature code.

The existing ablation tables cover only the `v2` part, and some were extracted with older code (the energy tables
must be re-extracted), so extract all of them fresh. The extractors refuse existing outputs, and the originals stay
untouched. The exact commands (one per family, split and part, with the run folders read from the manifests and a
missing/exists marker) come from:

```bash
python -m ml.feature_catalogue --config config/feature_selection.json --commands
# e.g. bin/submit ml-cpu python -m scripts.features.extract_fourier_variants --run <part run> \
#        --output runs/feature-selection-v220/tables/<part>/fft_<split>.npz --jobs 8
```

Only families that the `fixed` and `candidates` units need are listed and loaded. Before any fit, `--dry-run` builds
the FULL matrices and prints the columns, NaN counts and dropped all-missing columns. The table gates run while
loading.

## 5. Step 1 — Boruta (`ml/feature_boruta.py`)

**Why not `BorutaPy` on `xgb_mlp` as written.**
- `xgb_mlp` has no `feature_importances_`. Each fit also tunes an XGB grid and trains OOF experts plus an MLP, about
  1–2 minutes. Boruta runs up to 300 iterations with the feature count doubled, once per output, so that would be
  11 × 300 full fits. That is too many.
- `BorutaPy.fit(X, y)` takes no sample weights. The damage targets are masked: only observed rows count, with
  weight o/π, as in `multitask.raw_losses`. Unweighted fits would score damage on rows where it is not defined.

**What runs instead:** the same Boruta algorithm, about 60 lines of our own code, applied to the **XGB stage of
`xgb_mlp`**, one Boruta per output, following your sketch.
- **Estimator:** for each of the 11 outputs, the `xgb_independent` model with the hyperparameters chosen for that
  output on the FULL fit (including `n_estimators`). The targets come from `mt.targets`, in the same scaled form the
  experts train on.
  - Damage regressions (d_*, dirty_*) use only observed rows, with weight o/π.
  - presence_* are classifiers with `binary:logistic`.
- **Each iteration:**
  1. Make shadows: rows permuted independently per unit. A multi-column unit is permuted as one block, so its
     internal correlation survives.
  2. Fit, and take each unit's importance as `total_gain` summed over its columns.
  3. The bar is the `perc`-th percentile of the shadow importances.
  4. A unit scores a hit when it beats the bar.
- **Test:** a two-sided binomial test of hits. With `two_step`, Benjamini–Hochberg first, then Bonferroni over
  iterations, as BorutaPy does.
- **Parameters** (from your settings):
  - `perc=75`: a unit has to beat most shadows, not the best one, which protects weak and correlated features.
  - `alpha=0.1` with `max_iter=300`: a real but weak unit is less likely to be rejected.
  - Tentative units are kept.
- **Result:** a unit is **Boruta-kept** if it is confirmed or tentative for **any** output (`support_ | support_weak_`
  across outputs). It is **Boruta-rejected** only if every output rejects it.
- **Data:** fits use train only. Validation is not touched in Boruta itself.

**Then three `xgb_mlp` fits on validation, 3 seeds each:**
- FULL;
- FULL minus Boruta-rejected;
- FULL minus (rejected + tentative).

**Report** (`boruta.html`, format in §9):
- a unit × output grid of confirmed, tentative or rejected, with hit counts and median importance ÷ the shadow bar;
- correlation clusters of units (Spearman |ρ| > `corr` on train), because Boruta splits importance among correlated
  units;
- the metrics and eC-bin curves of the three fits against FULL.

**Limitation, stated in the report:** importance comes from the XGB experts, so it does not see what the MLP head does
with the raw features. §6 and §8 use real `xgb_mlp` fits and cover that.

**Cost:** 11 outputs × ≤300 XGB fits on ≤2× the columns, a few seconds each, parallel across outputs. About 1–3 h
with 8 jobs; it stops early once every unit is decided.

## 6. Step 2 — leave-one-out (`ml/feature_loo.py`)

**Fits:**
- FULL, plus FULL minus each candidate unit: U + 1 `xgb_mlp` fits, 3 seeds.
- Leave-one-cluster-out: units correlated above `corr` hide each other when removed one at a time, so each cluster
  of ≥2 units also gets a fit with the whole cluster removed.

**Each removal gets a paired source-bootstrap interval of Δ = (FULL − unit) − FULL** on every decision metric (§9).

| Label | Rule |
|---|---|
| **needed** | Removal makes eC RMSE or J worse by more than `margin` (relative), the interval excludes 0, and neither improves |
| **harmful** | Removal improves eC RMSE or J by more than `margin`, the interval excludes 0, and neither worsens |
| **trade-off** | Removal improves one and worsens the other (added at implementation; searched, never forced or dropped) |
| **neutral** | Everything else |

Other targets (eD, d, dirty, presence F1) do not set the label. They are shown so a trade-off is visible, and a loss
larger than the margin is flagged.

**Report** (`loo.html`):
- the units ranked by Δ eC RMSE and by Δ J, with the label, the change on every other target and the cluster rows;
- eC-bin curves for FULL and for each needed or harmful removal.

**Cost:** about 1.5–2 min per fit on 13k rows (scaled from 50–90 s on 8.5k), so 30 units take about 1 h. The Runner
resumes, so an interrupted run only fits what is missing.

## 7. Screening: what goes to Optuna

`python -m ml.feature_screen` reads both outputs and writes `screen.json` plus a one-page table:

- **drop**: Boruta-rejected **and** LOO neutral or harmful. Both methods must agree, so one method alone never
  removes a unit.
- **force in**: LOO needed. It is included in every Optuna trial and not searched.
- **search**: everything else, including LOO harmful units that Boruta kept.

You can override any unit in `config/feature_selection.json` (`"screen_override": {"unit": "search"}`). The report lists
overrides. If the search set has more than about 25 units, the report warns that 120 trials cover the space thinly and
suggests merging a cluster or raising `trials`.

## 8. Step 3 — Optuna (`ml/feature_optuna.py`)

**Search space:** one boolean per search unit (`suggest_categorical(unit, [True, False])`). Fixed and forced units
are always on. Every trial is one `xgb_mlp` fit with the full protocol and **1 seed** (`trial_seed`).

**Objectives:**
- multi-objective (validation eC RMSE, validation J), both minimised, using `TPESampler(multivariate=True,
  group=True, seed=0)`;
- J already combines all 11 outputs; eC is the main target. The result is a Pareto front, not one number.

**Starting trials:** FULL, FULL minus drops (the screened set), Boruta-kept, and fixed + forced only. These are
queued first so the search starts from the known points.

**Repeats and resume:**
- A trial that repeats an earlier subset reuses that fit, keyed by `fa.matrix_hash` through the Runner, and costs no
  new fit.
- The study is stored in `optuna.journal` (Optuna JournalStorage) inside the output folder, so rerunning the same
  command continues the study.

**Confirmation:**
- Refit with **fresh seeds 45/46/47**, so neither the subset nor the seed favoured in the search is reused:
  - FULL;
  - the screened set;
  - the ≤ `confirm_top` Pareto points (the best eC, the best J, the balanced point, then spread points; §15, §19);
  - B.
- The final recommendation reuses the existing guard (`fft_ablation_report.recommend`) on eC and J against FULL as
  incumbent:
  - per metric, a set is used if it is better than FULL (and than B) on that metric (≥ margin, interval below 0)
    with the other metric worsening at most the margin (upper bound);
  - otherwise FULL is kept, and a smaller set replaces the choice when it is "same" (interval within ±margin) on
    both eC and J;
  - if eC and J choose differently, the result is "inconclusive";
  - the verdict also names every other target on which a chosen set is worse than FULL.

**Report** (`optuna.html`):
- the Pareto plot, with every trial and the confirmed points marked;
- how often each unit appears in the top 10% of trials;
- the confirmation tables and eC-bin curves (§9);
- the verdict;
- the selection-optimism note.

**Cost:** about 0.7–1 min per 1-seed trial, so 120 trials take about 1.5–2 h, plus about 6 confirmation fits.

## 9. Shared report contents (all three reports)

**Every compared set gets the mean of 3 seeds, the seed range, and the change against FULL** (relative %, 95%
paired source-bootstrap interval, better/worse/unclear):

| Target | Metrics |
|---|---|
| **eC** | RMSE (decision), MAE, R², RMSE for eC < 0.1 and eC > 1 |
| **J** | Total (decision) and its five components |
| **eD** | RMSE, MAE, R² |
| d_amp / d_phase / d_noise | RMSE, R² overall and active; absent-row RMSE |
| dirty_amp / dirty_phase / dirty_noise | RMSE, R² overall and active |
| presence_amp / phase / noise | macro F1 at 0.5, AUROC, AP, BCE |
| **detection, any corruption** | F1 when "positive" means any presence p ≥ 0.5 and truth is any b. Derived from the three presence outputs; not a separate model output. |

**Your "classification F1" and "detection F1" map to the model this way:** the model has no separate classification
target. The three presence outputs are the per-kind detection classifiers, so the report shows their macro F1 and
the derived any-corruption F1 above. If you meant something else, say so before implementation.

**Per-eC-bin curves**, the same as `ml.compare_val_by_ec`:
- 10 equal-count bins of validation eC, shared by all sets;
- a shared log eC axis, with the val and train eC distributions on top;
- per bin, with source-bootstrap intervals: RMSE, relative RMSE, within-bin R² and bias;
- added panels: eD RMSE and mean presence macro F1 per eC bin;
- a table of paired per-bin differences against FULL.

The binning and plotting functions are imported from `compare_val_by_ec`, not copied.

**Output files:**
- `leaderboard.csv` and `summary.json` in each output folder;
- predictions per seed under `<set>/seed<k>/`.

## 10. Files, tests, commands

**New files:**
- `ml/feature_catalogue.py`
- `ml/feature_selection_common.py` (runner, metrics, bootstrap, eC-bin report, guard)
- `ml/feature_boruta.py`, `ml/feature_loo.py`, `ml/feature_screen.py`, `ml/feature_optuna.py`
- `config/feature_selection.json`
- `tests/test_feature_selection.py`

**Shared code:** the existing modules are only imported (`fa.Runner`, `fa.matrix_hash`, `fit_set`, the family
Builders, `compare_val_by_ec`, `recommend`), not edited.

**New dependency:** `optuna`, added to `ml/pyproject.toml`. `boruta` is not needed (§5).

**Tests (synthetic, no CHPC):**
- the catalogue reproduces each family Builder's matrix bit for bit;
- block shadows keep within-block correlation;
- Boruta confirms planted signal columns and rejects noise columns on a toy problem, with weights honoured;
- the LOO labels and cluster removals;
- the screening rule and overrides;
- Optuna resume and the duplicate-subset cache, with a stub fit;
- the any-corruption F1;
- a test path is refused.

**Local smoke:** a small v2 fixture with a few units, `max_iter` 20 and 5 trials, run end to end.

**CHPC order:**
```bash
python -m ml.feature_catalogue --commands        # then submit the printed extraction commands (per part and split)
bin/submit ml-cpu python -m ml.feature_catalogue --config config/feature_selection.json --dry-run
bin/submit ml-cpu python -m ml.feature_boruta --output ml/runs/feature-selection-v220/boruta --jobs 8
bin/submit ml-cpu python -m ml.feature_loo    --output ml/runs/feature-selection-v220/loo    --jobs 8
python -m ml.feature_screen --boruta ml/runs/feature-selection-v220/boruta --loo ml/runs/feature-selection-v220/loo \
    --output ml/runs/feature-selection-v220/screen.json          # review; optional overrides in the config
bin/submit ml-cpu python -m ml.feature_optuna --screen ml/runs/feature-selection-v220/screen.json \
    --output ml/runs/feature-selection-v220/optuna --jobs 8
```
Boruta and LOO are independent and can run at the same time. Each script fits FULL in its own output folder
(sharing one fit folder between concurrent jobs was not safe); that is one extra fit of about 2 min each.

## 11. Decisions to confirm before implementation

1. **The candidate list.** Which units go in `candidates` (from `--list`), and whether all22 stays fixed (the default).
2. **The detection metric.** The meaning of "detection F1" (§9). The default is per-kind presence macro F1 plus the
   derived any-corruption F1.
3. **Boruta's estimator.** Boruta runs on the XGB stage, per output (§5). The default is per-output
   `xgb_independent` with the FULL-selected parameters.
4. **The search budget.** Optuna trials (120) and the margin (1%, the same as the ablations).

## 12. Implementation (2026-12-02)

**Code** (only imports of the existing modules; none of them edited):
- `ml/feature_catalogue.py`: unit specifications from the four ablation configs, table loading with each family's
  loader and gate, the `Catalogue` builder (a `fa.Runner` builder), `--list`, `--dry-run`, unit correlation and
  clusters.
- `ml/feature_selection_common.py`: setup, per-row metrics, `Scores` (seed means, bootstrap changes, eC bins), the
  shared report, `metrics.csv` and `bins.csv`.
- `ml/feature_boruta.py`, `ml/feature_loo.py`, `ml/feature_screen.py`, `ml/feature_optuna.py`.
- `config/feature_selection.json`.
- `tests/test_feature_selection.py` (17 tests; 130 with the phase, FFT, energy, paper and radial tests).
- One shared edit, behaviour-preserving: `fa.load_peaks` and `fa.load_phase` were split into per-split
  `peaks_table`/`phase_table` plus `peaks_checks`, so the catalogue can load one part at a time.
  `fft_ablation.py` is not in the fit-code hash, so completed FFT-ablation fits stay valid. The FFT and phase tests
  pass unchanged.
- `optuna` 5.1.0 added with `uv add` (`ml/pyproject.toml`, `ml/uv.lock`). The CHPC environment needs the same sync.

**Decisions made while implementing:**
- **Default candidates.** The four §11 questions were not answered, so the defaults are:
  - fixed all22;
  - candidates `energy:E0`, `energy:E-tail`, `fft:C0+R0`, `fft:Cpeak`, `fft:Cpatch`, `fft:Rscore+H`,
    `phase:Ramp`, `phase:M2`, `phase:M4`, `radii:AP`, `harmonic:H3`, `paper:P17-paper`;
  - detection = presence macro F1 plus the derived any-corruption F1;
  - Boruta per output on `xgb_independent`;
  - 120 trials at a 1% margin.

  Edit the config before running.
- **Shared columns.** A column shared by units (for example `energy.log10_s` in radii, harmonic, paper and energy
  units) appears once and is present while any selected unit holds it. Consequences:
  - Leave-one-out of a unit whose columns all belong to another selected unit is an alias of FULL (for example
    `energy:E0` inside `energy:E-tail`).
  - In Boruta, such a unit gets the shared columns' importance too.
- **Refused combinations.** The catalogue refuses:
  - same-named columns with different values (for example `image:radial` from the image table next to `radii:*`
    from the polar table);
  - a column that is PCA-grouped or asinh-compressed in one unit and plain in another;
  - PCA and asinh units in one set;
  - splitting a PCA unit into single columns.
- **All-missing columns.** Columns missing in every training row are dropped, as `radial_ablation` already does, and
  `--dry-run` lists them.
- **Boruta implementation.**
  - One shadowed matrix per iteration serves all 11 outputs; a unit stays in the matrix while any output has not
    rejected it.
  - Each output's shadow bar uses only the units that output has not rejected.
  - The state is checkpointed every iteration (`boruta_state.npz`) and resumed when its key (FULL matrix hash,
    parameters, settings, units) matches.
- **Leave-one-out.** It has the extra **trade-off** label (§6).
- **Optuna.**
  - Trials interrupted by a crash are marked failed on rerun.
  - Duplicate subsets reuse their fit: folder ids are `T-<hash of units>`.

**Local smoke** (85-row fixture with 5 fake sources, val = train rows, so the numbers are meaningless; 9 candidates;
Boruta 12 iterations; 6 trials). Driver and outputs are in the session scratchpad (`fsel/`):
- **Boruta:** 1.5 min. It rejected `phase:M2` for every output, and the kept-set fit ran.
- **Leave-one-out:** 3.3 min, 13 sets; `energy:E0` aliased to FULL; two clusters.
- **Screen:** 5 forced, 4 search, 0 dropped.
- **Optuna:** 3 min. Two repeated subsets reused one fit. A rerun did 0 fits. The verdict was "inconclusive" and
  flagged worse eD/dirty_noise for the eC choice.

**Manifest smoke:** a two-part manifest (the smoke run under tags a and b, tables in `tables/a`, `tables/b`).
- Every feature column of the joined FULL matrix equals the single-run matrix stacked twice. The two exceptions are
  the smoke driver's random CLEAN2 placeholders.
- A Boruta step ran on it end to end.

**Checks run:**
- The catalogue matrices equal `fa.Builder` and `ra.Builder` column for column (PCA groups and model-input counts
  included).
- The metrics reproduce `task_metrics`, `raw_losses` J and the scikit-learn macro F1 to 1e-12.
- Boruta confirms a planted signal unit and rejects a noise unit, using real `fit_xgb` experts.
- The manifest join places part rows in manifest order with part-local ids, refuses parts with different code, and
  requires `{part}` in the table patterns.
- A fresh rerun of the whole smoke (after the manifest change) reproduced the earlier results exactly.

## 13. Config with every ablation feature (2026-12-03)

`config/feature_selection_all.json` is the default config with `candidates` = every unit `--list` prints (92 blocks;
all22 fixed). Five units are left out:
- `paper:P17-raw`: its profile columns are PCA-grouped in P17-amp/P17-paper, and one column can't be both;
- `energy:E-asinh`: asinh of E0's columns, and asinh and PCA can't share a set;
- exact duplicates: `image:energy` (= `energy:E0`), `image:radial` (= `radii:L`), `energy:G` (= `radii:G`).

Size on the smoke fixture: 1,654 columns, 1,334 model inputs after the paper PCA. The smoke run also dropped 102
share columns that are missing in every row there; on real data, with control rows, expect about 1,750 columns.

The blocks overlap heavily:
- 57 of the 92 have every column inside other blocks. Their leave-one-out removal changes nothing, so it is recorded
  as an alias with no fit; leave-one-out says nothing about them, and Boruta decides them.
- The correlation clusters are huge (39 and 46 units), so the two cluster removals take out most of the features.

Run it with its own outputs (`--config config/feature_selection_all.json --output ml/runs/feature-selection-v220-all/...`).

## 14. Reduced candidate list (2026-12-03)

`config/feature_selection_reduced.json` has all22 fixed and 15 candidate units:
- energy: `energy:E0`, `energy:E-tail`;
- FFT: `fft:C0`, `fft:R0`, `fft:Cpeak`, `fft:Cpatch`, `fft:Rscore`, `fft:Rscore+H`, `fft:Rpatchwin`, `fft:R-P10`,
  `fft:R-RI10`;
- phase: `phase:Ramp`, `phase:M2`, `phase:M4`;
- radial: `radii:AP`.

That is **188 features (all22 + 166)**, the union of the chosen ablation groups. Some chosen groups have no columns
of their own, so they are covered by these units rather than listed:
- E (= E0), F (= Cpeak + Cpatch + Rscore+H), INC (= E + L + F, with L inside AP);
- S (= E + L + C0+R0);
- R-level (its extra `energy.R.rms` is already in E0).

P0 (106 columns) was dropped: S + P0 vs S was worse on eC (+12.6%) and J (+6.3%). Nested pairs (E0 ⊂ E-tail,
Rscore ⊂ Rscore+H, and R-P10/R-RI10 sharing 33 columns) give leave-one-out no information on the smaller unit while
the larger one is selected; Optuna covers neither, the smaller and the larger. Tables needed: image, fft, peaks,
phase, polar, energy (not paper).

Run with its own outputs: `--config config/feature_selection_reduced.json --output ml/runs/feature-selection-v220-reduced/...`.

**One-command run (added 2026-12-03):** `ml/feature_selection.py` runs Boruta, leave-one-out, screen and Optuna in
order for one config. Each config now has an `output` root: `ml/runs/feature-selection-v220`, `-all` or `-reduced`.
Every step resumes (completed fits, the Boruta checkpoint, the Optuna journal), so after a time limit the same
command continues where it stopped. `--steps` runs a subset; `--report-only` rebuilds the reports.

```bash
python -m ml.feature_catalogue --config config/feature_selection_reduced.json --commands   # submit these first
bin/submit ml-cpu python -m ml.feature_selection --config config/feature_selection_reduced.json --jobs 8
```

## 15. Review fixes (2026-12-03)

An external review found six problems that the 130 tests missed. All six were reproduced and fixed.

1. **Screening.**
   - It treated Boruta-*unresolved* units as rejected. A unit is now dropped only if the test rejected it for
     *every* output (`boruta.json` gains `rejected_all`); unresolved units are labelled "undecided" and searched.
   - It ignored cluster removals. A member of a cluster whose joint removal is needed (or a trade-off) is never
     dropped.
2. **Balanced Pareto pick.** On a two-objective Pareto front the eC rank and the J rank of every point sum to the
   same number, so "smallest rank sum" always returned an extreme. The balanced point is now the one closest to the
   front's ideal corner after min-max scaling each objective; ties go to fewer units. The report's "top trials" use
   the same distance.
3. **Recommendation (`fft_ablation_report.recommend`, shared).** It tried only the numerical winner and then the
   references, so a passing runner-up was missed. It now tries every candidate in score order, then the references.
   This changes the FFT, polar and energy reports too; for example, the polar report said "keep INC" although
   AP + E + F vs INC passed (eC −7.4%, J upper bound +0.8%). Regenerate those reports with `--report-only` (no
   refitting).
4. **Optuna resume.** The journal now stores an identity on creation and refuses any mismatch on load: data and
   table provenance, catalogue columns, trial seed, fixed/forced/search units, settings and starting trials.
   Before, a changed screen (for example M2 newly forced) still continued an old study.
5. **Boruta block-size bias.** Summed block importance was compared with one bar over shadow blocks of different
   sizes, which favoured large blocks; the review's probe confirmed an uninformative 43-column block and rejected the
   1- and 8-column ones. Each unit is now compared with **its own shadow block** (same columns, rows permuted, so the
   same size and marginals). For an uninformative unit the two are exchangeable, so P(hit) = 1/2 whatever its size,
   which is exactly the binomial test's null. `perc` no longer applies and was removed from the configs. The
   laxness now comes from alpha 0.1, two-step and keeping tentative units. The checkpoint key includes the
   algorithm version, so old states are never resumed.
6. **Matched baselines.**
   - AP is split into `radii:A` (legacy rings + `log10 s`) and `radii:P` (PSF rings); A ∪ P = AP column for column.
     With this split the search can rebuild S and INC.
   - New config key `baselines` ({name: units}): INC, S, AP, AP+E0+F (all config). They are refitted on the dataset
     with the protocol, in leave-one-out (3 seeds) and in the Optuna confirmation (fresh seeds).
   - They are references for the recommendation, and their projections onto the search units are queued as
     starting trials.
   - The rebuilt INC and S equal the radial Builder's originals column for column.

Tests: 22 in `tests/test_feature_selection.py` (135 in total). New tests cover:
- the undecided and cluster-protection rules;
- a passing runner-up (which gave "keep FULL" before);
- the balanced pick on the review's three-point example;
- a refused journal;
- size calibration (uninformative 1-, 8- and 43-column blocks: none kept).

A fresh full smoke run (`ml.feature_selection`) ran end to end with baselines; a rerun accepted its own journal.

## 16. Per-feature Boruta; the 22 base features removable (2026-12-03)

The size-matched own-shadow comparison of §15 fixed the demonstrated block-size bias, but its calibration was never
verified, and scoring groups at all invites size effects. It is replaced:

**Boruta runs on single columns,** BorutaPy's standard procedure:
- Every column of every candidate unit is tested: the 166 block columns and the 22 base features, 188 in the reduced
  config.
- Each tested column gets its own shadow (rows permuted independently per column) every iteration.
- Per output, a hit is the column's total_gain above the `perc` (75) percentile of the shadow columns' total_gain.
  `perc` is back in the configs.
- The binomial tests, two-step correction and tentative rule are as before.
- Columns are raw catalogue columns. Trees are invariant to asinh, and a PCA unit's raw profile columns are tested
  one by one.

**Results are per feature.** Groups are never scored by summed importance or by the number of accepted columns:
- a unit counts as Boruta-rejected only if every one of its columns is rejected for every output;
- a unit is kept if any of its columns is kept (that is all the screen uses);
- the report has a per-feature table, and a per-unit table that is descriptive only.

**Boruta's xgb_mlp checks are column-level sets:**
- FULL minus the columns rejected for every output;
- FULL minus the columns confirmed for no output.

`Catalogue.build` accepts `exclude` (column names). PCA groups keep whichever members remain.

**The 22 base features are individually removable.**
- All configs now have `"fixed": []`, `"all22"` as a candidate and `"split_columns": ["all22"]`, so each base feature
  is a unit `all22/<name>`.
- B (all22 only) stays as a comparison baseline. It and the baselines that name `all22` are expanded to the 22 units
  (`Catalogue.expand`).

**Leave-one-out's first pass is therefore the 22 base features one by one plus the feature blocks** (16 in the
reduced config), not 188 single-column removals, plus the cluster removals and baselines.

## 17. Full-run budget: unit mode, 300 trials (2026-12-03)

Chosen granularity for the reduced run: **unit mode** (the 22 base features split, every other block whole). Full
column flexibility (`split_columns` = every candidate) was costed and rejected for now: at ~180 s per one-seed fit,
leave-one-out on 188 columns is ~630 fits (~32 h) and Optuna over ~100+ switches needs ~1000+ trials (~50 h), while a
single column's removal is mostly below seed noise. Unit mode: leave-one-out ~145 fits (~7 h), Optuna 300 trials
(~15 h), confirmation ~30 fits (~1.5 h), about 24 h in all (fits run sequentially; resubmit to continue).

`config/feature_selection_reduced.json`: `optuna.trials` 120 → 300, `optuna.startup` 10 → 20 (random trials before TPE
models, sized for ~20–25 switches; the 7 queued starting trials come first). `trials` is not part of the study identity,
so it can be raised later and the same journal continues. If a block turns out to matter (e.g. always kept by Optuna),
open it in a second small run with only that block in `split_columns`.

## 18. Best set vs B report (`ml/feature_compare.py`, 2026-12-03)

Same every-target tables, per-eC-bin curves, metrics.csv and bins.csv as the step reports, for two sets only: the best
set so far and B (all22 only), changes relative to B. No fitting: the fits are read from a finished step folder
(`--source`, default `<output>/loo`; also `boruta` or `optuna/confirm`, whose seeds 45–47 are used automatically) and
verified exactly as a resumed run verifies them (definition, input matrices, data, code, seeds); a set that is not
complete stops the script. The source folder is never written (registry.json untouched). `--best` names the set (e.g.
`AP+E0+F`); default the lowest mean validation eC RMSE in that folder. Output `<output>/compare-<best>-vs-<ref>/`.

    bin/run ml python -m ml.feature_compare --config config/feature_selection_reduced.json --best AP+E0+F

**Leaderboards and scatter (2026-12-03).** Every feature-selection report (Boruta, leave-one-out, Optuna confirmation,
compare) now opens with a leaderboard like the ablation reports: every set sorted by eC RMSE with seed range,
improvement vs the report's reference and vs B (eC, eC < 0.1 / > 1, J), presence / any-corruption F1, rank eC / J; also
`leaderboard.csv`. The Optuna report adds a trials leaderboard (30 lowest-eC one-seed trials, Pareto and pick marks,
search units on; every trial in `trials_leaderboard.csv`). `ml.feature_compare` adds per-row scatter plots
(`assets/scatter.png`): predicted vs true eC for each model, and per-row J and |eC error| of the best set against B,
with the share of rows where the best set is lower. Existing reports gain these with `--report-only` (no fitting).

## 19. Wider Optuna confirmation and ratio-removed starts (2026-12-07)

Review of the synced Boruta / leave-one-out / screen reports (Optuna not yet run). Search unchanged: 37 search units,
`radii:A` forced (removing it worsens eC by 31%), 300 trials, startup 20, trial seed 42. Units labelled harmful in the
leave-one-out (removal from FULL helps) stay searchable: P and Cpeak are in AP+E0+F (best eC, 0.1144 vs FULL 0.1412)
and C0 is in S (best eC < 0.1 RMSE). Boruta's 17 rejected columns still do not carry into Optuna (every unit kept).

- **More finalists.** `picks()` keeps the lowest-eC, lowest-J and balanced Pareto points, then fills up to
  `confirm_top` distinct subsets by spread: the front point farthest (eC, J min-max scaled over the front and the next
  Pareto layer) from every pick so far, then the next Pareto layer once the front is used up (`why` = `spread` /
  `spread (2nd front)`). Reduced config `confirm_top` 6: 13 confirmation sets (FULL, SCREENED, ≤ 6 picks, B, INC, S,
  AP, AP+E0+F) × seeds 45–47.
- **Extra starts** (superseded for the reduced config by §20: not used). `optuna.starts` = `{name: {"baseline": b, "remove": [units]}}`, queued with the other starts but
  not confirmed. Reduced config: AP+E0+F and S without `all22/model.flux_over_restored_peak_per_beam` (its removal from
  FULL: eC +7.3% better, interval [+0.4, +9.0]). The starts are part of the study identity: an existing
  `optuna.journal` made before this change is refused; use a fresh `--output` (or move the old folder).

Fresh seeds measure training variability only; the picks are still selected on the same validation sources, so the
final choice needs the reserved test evaluation.

## 20. Continue the finished 300-trial study (2026-12-07)

The reduced study finished (300 trials, confirmed with seeds 45–47): PICK1 (trial 279, 99 inputs) eC .1070 / J .9745,
eC 25.3% better than FULL (interval 4.1–32.7%); PICK2 (trial 25) best J .8638 and lowest eC < 0.1 RMSE; PICK3
(trial 160) worse than FULL on any-corruption macro F1. The verdict "keep FULL" is the guard's fallback (no set
improves one objective with the other's interval bounded at +1%), not evidence that FULL is best.

- **No new search.** The two §19 extra starts are removed from `config/feature_selection_reduced.json`, so the study
  identity equals the finished journal's (same starts, startup, search, data and feature hashes) and the run
  continues it: trials are already 300, so no trial is added. `confirm_top` 6 is not in the identity and not in the
  fit provenance, so PICK1–3 and the references are reused as they are (same ids and units: the three anchors are
  unchanged) and only PICK4–6 (spread points of the front, then the next layer) are fitted with seeds 45–47.

      bin/run ml python -m ml.feature_selection --config config/feature_selection_reduced.json --steps optuna

  (equivalently `python -m ml.feature_optuna --config config/feature_selection_reduced.json --screen
  ml/runs/feature-selection-v220-reduced/screen.json --output ml/runs/feature-selection-v220-reduced/optuna`).
  If it stops with "belongs to a different experiment", something else changed: do not use a fresh output; compare
  the journal's `identity_detail` with the current one.

- **Direct paired comparisons** from saved confirmation predictions (no fitting, `ml.feature_compare` reads the
  confirm folder read-only; the changes and source-bootstrap intervals are relative to `--ref`):

      C=ml/runs/feature-selection-v220-reduced/optuna/confirm
      bin/run ml python -m ml.feature_compare --config config/feature_selection_reduced.json --source $C --best PICK1 --ref AP+E0+F
      bin/run ml python -m ml.feature_compare --config config/feature_selection_reduced.json --source $C --best PICK2 --ref INC

  After the continuation PICK4 (trial 282, 99 inputs) had the lowest eC (.1042, J .936), so it is checked against the
  current eC leader and the strongest hand-built set (each report goes to its own `compare-PICK4-vs-<ref>` folder):

      bin/run ml python -m ml.feature_compare --config config/feature_selection_reduced.json --source $C --best PICK4 --ref PICK1
      bin/run ml python -m ml.feature_compare --config config/feature_selection_reduced.json --source $C --best PICK4 --ref AP+E0+F

- **Next, not implemented:** refine around the strongest confirmed combinations, keeping the objectives and search
  units. The picks are still selected on the validation sources; the final choice needs the reserved test.

**Review fixes (2026-12-07).** (1) Picks are distinct by input columns, not by unit lists: overlapping units can give
the same matrix (an audit found six picks with five distinct matrices; the duplicate wasted a slot). `picks(key=)`;
`run()` passes `cat.columns(units)`. (2) The eC-bin figure holds at most 8 sets, so with six picks the references
dropped out of it. `fs.report(plot_groups=...)` draws one figure per group; Optuna draws "picks against FULL"
(FULL + PICK1–6) and "references against FULL" (FULL, SCREENED, B, INC, S, AP, AP+E0+F). Other reports unchanged.
If PICK1–3 of the finished study had shared a matrix, their numbering would now change; the audit found them distinct.

## Individual-column Optuna search (v220)

Run from the CHPC checkout with the existing v220 tables and v1 confirmation fits.

    bin/submit ml-cpu python -m ml.column_optuna

Each of the 188 distinct columns in reduced FULL has its own on/off switch. The search
starts with PICK4, FULL, PICK4 without its six residual amplitude shares, and PICK4
with each share removed individually. After those starting trials, all columns are free.
The default objectives are validation eC RMSE and J, as in the grouped search.
Use about nine hours for the single-seed search and allow roughly another hour for
confirmation and reporting. Actual time and trial count depend on the node and subset sizes.

Refit the finalists, including the highest mean presence F1 seen, and the three reference
sets with seeds 45–47. The report gives the exact columns, F1, eC and J, and a separate
table for the six single-share removals at seed 42. These comparisons use the same 33
validation sources used to select the features.

The job writes `ml/runs/column-optuna-v220/report.html`. Rerun the submit command
after an interruption to resume. Once the report exists, run the sync command below.

    bin/sync-reports ml/runs/column-optuna-v220

### PICK4-only column search

    bin/submit ml-cpu python -m ml.column_optuna --space pick4 --search-hours 5 \
        --output ml/runs/column-optuna-pick4-v220

Only PICK4's 99 columns have switches. The other 89 reduced-FULL columns are always excluded, so a trial
can remove PICK4 columns but never add new ones. The search starts from PICK4, PICK4 without the six residual
amplitude shares, and the six single-share removals. Confirmation and the report are the same as above
(PICK4, FULL and PICK4 minus amp are refitted as references).
