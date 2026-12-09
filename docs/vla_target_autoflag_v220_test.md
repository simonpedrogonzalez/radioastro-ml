# Optional target autoflagging on v220 test

Does automatic flagging before self-calibration improve the recovered image? Run the existing VLA pipeline once with autoflagging enabled. Use the December 7 test run as the baseline. It already covers all 2,805 cases from 33 sources with recipe `B:phase_amp:flagging_on`, 256-pixel images and the center mask. Both runs use that recipe, including its existing self-calibration flagging. [Original run instructions](vla_pipeline_qa_experiment_draft.md#dataset-manifests-as-source-2026-12-07)

## Add the switch

1. Add `--target-autoflag {off,on}` to experiment B at plan creation. Default to `off`, including when reading older plans. Save the setting in the plan and case records, show it in report labels, and use it when deciding whether a run can resume. `--target-autoflag off` skips only the new step. [Pipeline runner](../scripts/vla_pipeline_qa.py)
2. When enabled, flag the target on its working copy of `pipe_in.ms`, after import and the existing template stage, before self-calibration. Follow the installed pipeline’s `target-vla` settings for the available correlations. Run CASA `flagdata` in the same order, starting with `rflag` and `tfcrop` and ending with the final target `rflag` pass. Read `DATA`, where this runner stores the observed visibilities. Identify this as a target-only adaptation. Fix the settings before running test and save the actual calls. The flagger uses the observed data alone. [VLA calibration recipe](https://science.nrao.edu/facilities/vla/data-processing/pipeline/cipl_666) · [CASA flagdata](https://casadocs.readthedocs.io/en/v6.6.6/api/tt/casatasks.flagging.flagdata.html)
3. Record how many samples were already flagged, how many the autoflagger newly flagged, and how many self-calibration flagged afterward. Save available and newly flagged sample counts by antenna pair before the working copy is removed. Divide new flags by the samples available at the start of the autoflagger. Feed the new stage into the existing evaluation decision. If flags changed, evaluate the resulting data and rebuild the dirty reference with matching flags and weights, even when self-calibration applied no gain correction. If every sample is flagged, record “no usable output”.

## Run on CHPC

After implementing the switch, use these commands to plan and submit the autoflagging-on run.

```bash
OUT=runs/vla-pipeline-qa-v2-220-test-256-center-autoflag-on
bin/run ml scripts/vla_pipeline_qa.py --output "$OUT" --plan \
    --source-run runs/dataset-v2-220-test/manifest.json --cases all \
    --experiment B --recipes B:phase_amp:flagging_on \
    --selfcal-imsize 256 --selfcal-masking center --verify-regeneration --target-autoflag on
bin/submit ml-cpu scripts/vla_pipeline_qa.py --output "$OUT" --execute --parallel 8
```

## Deliver two reports

- **Run report** (`$OUT/report.html`). Use the previous report’s Tables 0–3, outcome definitions, plots, before/after images and per-case evidence. Add the autoflagger counts to each case. [Existing report builder](../scripts/vla_pipeline_qa_compare.py)
- **Paired comparison** (`$OUT-compare/comparison.html`). Extend the comparison report with an on/off section. Match cases by manifest part and case ID. Verify the same case set, input and pre-pipeline eC. Account for all 2,805 cases, including failures and cases with usable output in only one run.
- Lead the comparison with the mean paired difference in **final eC** (on minus off, lower is better) and a 95% interval from resampling the 33 sources with their cases together. State the number of usable pairs. Show how often the Recovery and Pipeline Result labels changed, how much data autoflagging removed, and how often usable output was lost or gained. Break these results down by clean control and the seven corruption groups. For antenna-error cases, compare the newly flagged fraction on baselines touching the injected antenna with the fraction on other baselines. Use the injection record only to score the flags afterward. Link each paired row to its two case records.

After execution completes, generate both reports from the CHPC run directories. The `BASE` path below comes from the December 7 case records. If the run has moved, use its directory containing `plan.json`.

```bash
BASE=/uufs/chpc.utah.edu/common/home/astro/tanmoy/sgonzalez/radioastroml/runs/repository/vla-pipeline-qa-v2-220-test-256-center-on-20261207
bin/run ml scripts/vla_pipeline_qa.py --output "$OUT" --report
bin/run ml scripts/vla_pipeline_qa_compare.py --output "${OUT}-compare" "$BASE" "$OUT"
bin/sync-reports "$OUT" "${OUT}-compare"
```

## Implementation

`scripts/vla_pipeline_qa.py` (switch, flagging, counts, decision) and `scripts/vla_pipeline_qa_compare.py` (case table, paired section). Tests: `TargetAutoflagTests` and `AutoflagPairTests` in `tests/test_vla_pipeline_qa.py`. These tests check the call sequence and bookkeeping without CASA. The flagdata calls themselves have not been run yet; the CHPC test run is their first execution.

- **Switch.** `--target-autoflag off|on` goes into `plan.json` options for experiment B and is refused for A and for flagging_off recipes. A B plan without the key reads as `off` and resumes without being rewritten; switching it in an existing output is refused. Result records carry `target_autoflag`, and a stored result made with the other setting stops the unit. Only `on` changes the variant and report label (`…, target autoflag on` / `· autoflag on`).
- **Settings.** `TARGET_AUTOFLAG` fixes the settings before the test run, mirroring pipeline 2025.1.0.36 `hifv_checkflag(checkflagmode='target-vla')` without cont.dat:
  - rflag ABS_RL/LR 4.0 and ABS_RR/LL 4.5. Each uses calculate, then `RflagDevHeuristic`, then apply, followed by an extend pass with growtime and growfreq 100.
  - tfcrop on the same four correlations at 3.0, with ntime = max integration time, a line fit in frequency, and the same extend pass.
  - A final rflag on `ABS_<parallel hands>` at 4.0/4.0 with savepars.
  - Correlations are skipped as the pipeline does: absent, or null under `mssel_valid`. `datacolumn='data'` throughout.
  - The record names this a target-only adaptation (no CORRECTED_DATA, no cont.dat path, no flag backup or weblog MS).
- **Placement.** It runs on the pipeline's MS, checked to be `pipe_in.ms`, after `hifv_flagtargetsdata` and before `hif_checkproductsize`/`hif_selfcal`.
- **Counts and decision.**
  - Saved counts: before/after summaries, every actual call (calculate and apply arguments, derived timedev/freqdev, skips), and per-baseline available and newly flagged samples from FLAG|FLAG_ROW. All are stored in `recipe_record.target_autoflag` in the result JSON, so they survive the work-copy cleanup.
  - The stage `target autoflag` enters `decide_b`. Added flags force evaluation with a rebuilt dirty reference, even when nothing was applied (DATA of the working copy is split with its flags).
  - If every sample is flagged, the case ends as `no_usable_output` before self-calibration.
  - `flag_counts` reports already flagged / newly flagged (fraction of samples available at the autoflagger's start) / flagged by self-calibration's applycal. This is the run report's "Flags" column.
- **Paired comparison.**
  - It appears when the compared runs include an autoflag-on B run and exactly one off run of the same configuration and recipe.
  - Cases are keyed by (manifest part, case id). Every case of either run is counted: usable pair, output lost, output gained, neither, missing from one run, or input differs. A case counts as "input differs" if its case parameters, gain or audited data hashes differ, or its archived or pre-pipeline eC differs; such cases are excluded from the means.
  - It leads with the mean paired final-eC difference (on − off) and a 95% interval from 10,000 resamples of sources. It also reports Recovery and Pipeline Result changes with their transitions, autoflag-removed and self-cal flags, and usable output lost or gained.
  - All of these are given overall, for the clean control and for the seven corruption groups.
  - For amplitude and phase error cases, the new-flag fraction on cross-correlation baselines touching the injected antenna is compared with the other baselines. The case's `antenna` is used only for this scoring.
  - Each case row links both evidence files.

## Suggested CHPC sequence

The new flagdata path has never run in CASA, so smoke-test it on a few cases before the full run. Run from the repository root on CHPC.

1. **Update and test.** After `git pull`, check that the pure logic passes on CHPC:
   ```bash
   bin/run ml python -m unittest tests.test_vla_pipeline_qa
   ```
2. **Pick smoke cases.** Take one clean control and one amplitude or phase antenna-error case from the December 7 baseline, for example from its report's Cases table. Alternatively, print the first case of each corruption group:
   ```bash
   bin/run ml python -c "import sys; from pathlib import Path; from scripts.vla_pipeline_qa_compare import load; \
   r = load(Path(sys.argv[1]))[0]; seen = {}; [seen.setdefault(c['corruption'], c['case']) for c in r['cases']]; print(seen)" "$BASE"
   ```
3. **Smoke run** into its own folder. A plan cannot be changed in place, so never reuse `$OUT`. `--keep-work` keeps the working MS for inspection.
   ```bash
   SMOKE=runs/vla-pipeline-qa-v2-220-test-autoflag-smoke
   bin/run ml scripts/vla_pipeline_qa.py --output "$SMOKE" --plan \
       --source-run runs/dataset-v2-220-test/manifest.json --cases CONTROL_ID,ANTENNA_ID \
       --experiment B --recipes B:phase_amp:flagging_on \
       --selfcal-imsize 256 --selfcal-masking center --verify-regeneration --target-autoflag on --keep-work
   bin/submit ml-cpu scripts/vla_pipeline_qa.py --output "$SMOKE" --execute --parallel 2
   ```
   Check the following in each `$SMOKE/results/*.json` → `recipe_record.target_autoflag`:
   - `calls` lists the rflag and tfcrop passes and the final rflag, with no unexpected `skipped`. A cross-hand pass is skipped only if the MS lacks RL/LR.
   - `stage.status` is `added` or `unchanged`, not `unknown`.
   - `baseline_totals_match_summary` is `true`.
   - The disposition is not `runtime_failure`.

   Then build the report and a paired comparison with the baseline. The comparison will show nearly every baseline case as "not in the autoflag-on run"; this is expected for a smoke run.
   ```bash
   bin/run ml scripts/vla_pipeline_qa.py --output "$SMOKE" --report
   bin/run ml scripts/vla_pipeline_qa_compare.py --output "${SMOKE}-compare" "$BASE" "$SMOKE"
   bin/sync-reports "$SMOKE" "${SMOKE}-compare"
   ```
   Compare the per-case recipe time with the December 7 run to size the full run. Delete `$SMOKE` afterwards: `--keep-work` leaves the MSs on disk.
4. **Full run.** Plan and submit with the commands in [Run on CHPC](#run-on-chpc). The `ml-cpu` walltime and memory come from `config/chpc.env` (`ML_CPU_TIME`, `ML_CPU_MEM`), which is sourced after your environment, so change them there rather than inline. If a job reaches its walltime, resubmit the same `--execute` command: finished cases are skipped and the report counts elapsed time across calls. Logs are in `slurm/logs/radioastro-ml-cpu-<jobid>.{out,err}`.
5. **Check before reporting.** `ls "$OUT/results" | wc -l` should reach 2,805. Look for `runtime_failure` dispositions whose reason starts with `target autoflag:`; they indicate a problem in the new step rather than in self-calibration. Then build both reports with the commands above. The comparison leads with the paired section only when `$BASE` and `$OUT` share the same configuration apart from autoflagging. Otherwise a "Not paired" note says why.
