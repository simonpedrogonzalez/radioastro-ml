"""VLA pipeline QA experiment: do gain calibration / automated self-calibration repair matched-v2 cases?

Design: docs/vla_pipeline_qa_experiment_draft.md. Two experiments, each a set of named recipes run on
regenerated matched-v2 cases, always evaluated with the unchanged matched-v2 imaging:

  A  known-model gain recovery: gaincal/applycal against the exact injected sky (MODEL_DATA = noiseless V)
  B  automated target self-calibration: NRAO imaging pipeline hif_selfcal on the case as a target field

Each gain recipe runs with flagging_off and flagging_on (A: applycal calonly/calflag. B: calonly and no
hifv_flagtargetsdata versus the documented calflag + hifv_flagtargetsdata). The source run is only read.

Stages (ML runtime; CASA work is launched as subprocesses, B uses bin/run casa-pipeline):
  python -m scripts.vla_pipeline_qa --output OUT --plan --source-run runs/dataset-v2-matched-smoke-20261105 \
        --experiment A --cases all
      (--source-run may also be a dataset manifest, e.g. runs/dataset-v2-220-test/manifest.json: every part)
  python -m scripts.vla_pipeline_qa --output OUT --execute --parallel 3
  python -m scripts.vla_pipeline_qa --output OUT --report
Per case: regenerate observed.ms (audited against the committed case only with --verify-regeneration) ->
optional re-imaging check of the committed before result (--reproduce) -> every recipe -> common evaluation
imaging (recipe flags/weights, fixed grid, beam, mask) -> dirty-only reference I_r(V0) rebuilt with the
recipe's flags/weights when they changed -> eC, eD, features and optional frozen-model predictions.
B decides from hif_selfcal's application records and the pipeline flag summaries: no application and no
added flags reuses the archived before metrics without imaging. B options: --selfcal-imsize N,
--selfcal-masking auto|center, --native-diagnostics, --target-autoflag off|on (the pipeline's target-vla RFI flagging
before hif_selfcal, docs/vla_target_autoflag_v220_test.md). Work MSs are deleted after the case.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# [USER] 2026-11-09: phase-only recipes dropped (amplitude correction is the sensible standard choice).
# B "default" equals phase-only in pipeline 2025.1.0.36 (amplitude_selfcal=False), so it is dropped too.
GAINS = {"A": ("phase_amp",), "B": ("phase_amp",)}
# Experiment A solver settings: provisional, to be frozen after the pilot (design: open decision).
A_SETTINGS = dict(
    phase=dict(calmode="p", solint="int", minsnr=3.0, minblperant=4, gaintype="G", solnorm=False),
    amp=dict(calmode="ap", solint="inf", combine="", minsnr=3.0, minblperant=4, gaintype="G", solnorm=False),
    interp="linear", calwt=False,
    model="MODEL_DATA = exact noiseless injected-sky visibilities V0",
    refant_rule="antenna with the most unflagged input visibilities, ties -> lowest antenna id (metadata only)",
    amplitude_normalization="solnorm=False: amplitudes solved against the known model flux")
# Experiment B: pinned to the pipeline that runs it (recorded per run).
B_SETTINGS = dict(maximsize=16384,
                  # [USER] 2026-11-09: the regcal hif_makeimages before hif_selfcal is never run. It makes the
                  # pipeline's deliverable images, which hif_selfcal and this experiment do not use.
                  makeimages_before_selfcal=False,
                  gain=dict(phase_amp=dict(amplitude_selfcal=True)),
                  flagging_off=dict(apply_cal_mode_default="calonly", flagtargetsdata=False),
                  flagging_on=dict(apply_cal_mode_default=None, flagtargetsdata=True))
# Optional target autoflagging before hif_selfcal (docs/vla_target_autoflag_v220_test.md). Fixed before the test run:
# the installed pipeline's hifv_checkflag(checkflagmode='target-vla') without cont.dat (pipeline 2025.1.0.36,
# hifv/tasks/flagging/checkflag.py: _select_rfi_standard, do_rfi_flag, do_vla_targetflag), same flagdata calls in the
# same order, adapted to this runner's target-only input.
TARGET_AUTOFLAG = dict(
    source="pipeline hifv_checkflag checkflagmode='target-vla', no cont.dat (checkflag.py, pipeline 2025.1.0.36)",
    adaptation=("target-only adaptation: runs on the simulated target field after import and hifv_flagtargetsdata, "
                "before hif_selfcal, not after calibrator-based calibration; datacolumn='data' (this runner keeps the "
                "observed visibilities in DATA; there is no CORRECTED_DATA or MODEL_DATA); no cont.dat line-free path, "
                "flag-version backup or weblog averaged MS. The flagger uses the observed data alone."),
    datacolumn="data",
    rflag=(("ABS_RL", 4.0), ("ABS_LR", 4.0), ("ABS_RR", 4.5), ("ABS_LL", 4.5)),   # timedevscale = freqdevscale
    tfcrop=(("ABS_RL", 3.0), ("ABS_LR", 3.0), ("ABS_RR", 3.0), ("ABS_LL", 3.0)),  # timecutoff = freqcutoff
    extend=dict(growtime=100., growfreq=100.),           # separate flagdata(mode='extend') after each rflag/tfcrop
    final_rflag=dict(timedevscale=4.0, freqdevscale=4.0),  # do_vla_targetflag: ABS_<parallel hands>, single pass
    rflag_thresholds="flagdata action='calculate', then the pipeline's RflagDevHeuristic(ms), then action='apply'")
AUTOFLAG_STAGE = "target autoflag"
FLAG_COLUMNS = ("FLAG", "FLAG_ROW")
WEIGHT_COLUMNS = ("WEIGHT", "WEIGHT_SPECTRUM")          # what imaging uses. SIGMA* are recorded, not compared
SIGMA_COLUMNS = ("SIGMA", "SIGMA_SPECTRUM")


def recipe_names(experiment):
    return [f"{experiment}:{g}:{f}" for g in GAINS[experiment] for f in ("flagging_off", "flagging_on")]


def parse(recipe):
    experiment, gain, flagging = recipe.split(":")
    return experiment, gain, flagging == "flagging_on"


def safe(name):
    return name.replace(":", "__")


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    tmp.replace(path)


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- plan (ML)

def spread_sources(source_plan, n):
    """n sources evenly spaced in nominal source S/N (all when n is None)."""
    snr = {x["id"]: x["nominal_source_snr"] for x in source_plan["prepared_sources"]}
    ids = sorted(snr, key=snr.get)
    if n is None or n >= len(ids):
        return set(ids)
    return {ids[round(i * (len(ids) - 1) / max(1, n - 1))] for i in range(n)}


def select_cases(source_plan, committed, spec, partial=False):
    """'all', 'representative[:N]' (control + masks 1..7 of the first recipe), 'controls[:N]'
    (N sources evenly spread in S/N) or comma-separated case ids (partial: keep the ids in committed, the caller
    checks the rest; used per part of a manifest)."""
    if spec == "all":
        return sorted(committed)
    kind, _, count = spec.partition(":")
    if kind in ("representative", "controls"):
        sources = spread_sources(source_plan, int(count) if count else None)
        picked = []
        for sp in source_plan["source_plans"]:
            if sp["source"] not in sources:
                continue
            if kind == "controls":
                picked.append(next(r["case"] for r in sp["rows"] if r["mask"] == 0))
                continue
            control = next(r["case"] for r in sp["rows"] if r["mask"] == 0)
            first = sp["recipes"][0]["id"]
            by_mask = {r["mask"]: r["case"] for r in sp["rows"] if r["recipe"] == first}
            picked += [control] + [by_mask[m] for m in (1, 2, 4, 3, 5, 6, 7) if m in by_mask]
        return [c for c in picked if c in committed]
    ids = [x.strip() for x in spec.split(",") if x.strip()]
    if partial:
        return [c for c in ids if c in committed]
    missing = set(ids) - set(committed)
    if missing:
        raise ValueError(f"Cases not committed in the source run: {sorted(missing)}")
    return ids


def check_imsize(n):
    """hif_makeimlist/hif_selfcal explicit sizes: even, only prime factors 2, 3, 5, 7."""
    if n is None:
        return None
    m = int(n)
    if m <= 0 or m % 2:
        raise ValueError(f"--selfcal-imsize must be a positive even integer, got {n}")
    for f in (2, 3, 5, 7):
        while m % f == 0:
            m //= f
    if m != 1:
        raise ValueError(f"--selfcal-imsize {n} has prime factors other than 2, 3, 5, 7")
    return int(n)


def variant_label(options):
    """Run label for B: internal self-cal image size and masking (eC/eD evaluation is unchanged)."""
    if not options:
        return None
    if "selfcal_masking" not in options:
        return None
    size = options.get("selfcal_imsize")
    label = f"imsize={size or 'auto'}, masking={options.get('selfcal_masking', 'auto')}"
    label += "" if options.get("calonly_model_fix", True) else ", calonly model fix OFF (unmodified pipeline)"
    return label + (", target autoflag on" if target_autoflag(options) == "on" else "")


def target_autoflag(options):
    """The plan's --target-autoflag setting; plans written before the option existed are 'off'."""
    return (options or {}).get("target_autoflag", "off")


def manifest_parts(path):
    """(run folder, case ids of its manifest rows) per part of a dataset manifest (scripts/dataset_v21.py): part
    hashes and the row filter are checked on load, so a manifest selects exactly the cases of its rows."""
    from scripts.dataset_v21 import _resolve, load_manifest
    manifest = json.loads(path.read_text())
    rows = load_manifest(path)
    out = []
    for e in manifest["parts"]:
        ids = {str(c).split("/", 1)[1] for c, t in zip(rows["case_ids"], rows["part"]) if t == e["tag"] and str(c)}
        out.append((_resolve(e["run"]).resolve(), ids))
    return out


def source_runs(p):
    """Source run folders of a plan: the manifest parts, else the one source run."""
    return [Path(x["run"]) for x in p["parts"]] if p.get("parts") else [Path(p["source_run"])]


def case_runs(p):
    """{case id: its source run folder} for every planned case."""
    return {u["case"]: Path(u.get("source_run", p["source_run"])) for u in p["units"]}


def plan(output, source_run, experiment, recipes, cases, reproduce, model, model_names, verify_regeneration=False,
         native_diagnostics=False, selfcal_imsize=None, selfcal_masking="auto", calonly_model_fix=True, keep_work=False,
         pipeline_weblog=False, target_autoflag="off"):
    output, source_run = output.resolve(), source_run.resolve()
    parts = manifest_parts(source_run) if source_run.is_file() else None
    run_of, selected, repro = {}, [], set()
    for run, keep in (parts or [(source_run, None)]):
        sp = json.loads((run / "plan.json").read_text())
        committed = {p.parent.name for p in (run / "cases").glob("*/case.seal.json")}
        if keep is not None:
            committed &= keep
        picked = select_cases(sp, committed, cases, partial=parts is not None)
        if reproduce != "none":
            repro |= set(select_cases(sp, committed, reproduce, partial=parts is not None)) & set(picked)
        for c in picked:
            if c in run_of:
                raise ValueError(f"Case {c} is in two source runs: {run_of[c]}, {run}")
            run_of[c] = run
        selected += picked
    if parts is not None and cases.partition(":")[0] not in ("all", "representative", "controls"):
        missing = {x.strip() for x in cases.split(",") if x.strip()} - set(selected)
        if missing:
            raise ValueError(f"Cases not committed in any manifest part: {sorted(missing)}")
    recipes = recipes or recipe_names(experiment)
    if any(parse(r)[0] != experiment for r in recipes):
        raise ValueError("All recipes must belong to the chosen experiment")
    if experiment == "A" and (native_diagnostics or selfcal_imsize or selfcal_masking != "auto" or not calonly_model_fix
                              or pipeline_weblog):
        raise ValueError("--native-diagnostics, --selfcal-imsize, --selfcal-masking, --no-calonly-model-fix and "
                         "--pipeline-weblog apply to experiment B only")
    if target_autoflag not in ("off", "on"):
        raise ValueError(f"--target-autoflag must be off or on, got {target_autoflag!r}")
    if target_autoflag == "on" and experiment != "B":
        raise ValueError("--target-autoflag on applies to experiment B only")
    if target_autoflag == "on" and any(not parse(r)[2] for r in recipes):
        raise ValueError("--target-autoflag on adds flags, so it cannot run with a flagging_off recipe")
    options = dict(native_diagnostics=bool(native_diagnostics), selfcal_imsize=check_imsize(selfcal_imsize),
                   selfcal_masking=selfcal_masking, calonly_model_fix=bool(calonly_model_fix),
                   pipeline_weblog=bool(pipeline_weblog), target_autoflag=target_autoflag) if experiment == "B" else {}
    options["keep_work"] = bool(keep_work)
    payload = dict(schema=2, design="docs/vla_pipeline_qa_experiment_draft.md", experiment=experiment,
                   verify_regeneration=bool(verify_regeneration), reproduce=reproduce, options=options,
                   variant=variant_label(options),
                   source_run=str(source_run),
                   source_plan_sha256=file_sha(source_run if parts else source_run / "plan.json"),
                   recipes=recipes, settings=dict(A=A_SETTINGS, B=B_SETTINGS)[experiment],
                   model=None if model is None else dict(path=str(Path(model).resolve()), names=model_names),
                   units=[dict(case=c, reproduce=c in repro) for c in selected])
    if parts is not None:              # a dataset manifest: every case records the part run it comes from
        payload["parts"] = [dict(run=str(run), plan_sha256=file_sha(run / "plan.json")) for run, _ in parts]
        for u in payload["units"]:
            u["source_run"] = str(run_of[u["case"]])
    path = output / "plan.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("experiment") == "B":                 # plans from before --target-autoflag ran without it
            old.setdefault("options", {}).setdefault("target_autoflag", "off")
        if old != json.loads(json.dumps(payload, default=str)):
            raise ValueError("Plan changed (including --target-autoflag); use a fresh output directory")
    else:
        write_json(path, payload)
    print("PLAN", experiment, len(selected), "cases" + (f" from {len(parts)} manifest parts" if parts else ""), "x", len(recipes), "recipes;", len(repro), "reproduction checks;",
          "regeneration audit", "on" if verify_regeneration else "off", "; target autoflag", target_autoflag, ";",
          variant_label(options) or "")


# ---------------------------------------------------------------- execute (ML orchestration)

def runtime_command(runtime, *args):
    return [str(ROOT / "bin/run"), runtime, "scripts/vla_pipeline_qa.py", *map(str, args)]


THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS")


def cap_threads(parallel):
    """Give each concurrent case CPUs // parallel threads (CASA uncapped sizes its pools to the whole node: on CHPC
    8 cases then ran ~1400 threads on 32 CPUs). Values set by the user are kept; bin/run's job-wide defaults
    (marked RADIOASTRO_THREADS_DEFAULTED) are replaced by the per-case share."""
    slurm = int(os.environ.get("SLURM_CPUS_PER_TASK") or 0)
    try:
        cpus = len(os.sched_getaffinity(0))          # Linux: CPUs of the Slurm cpuset
    except AttributeError:
        cpus = os.cpu_count() or 1
    if slurm and cpus > 2 * slurm:                    # cpuset not restricted: use the request
        cpus = slurm
    n = max(1, cpus // parallel)
    default = os.environ.pop("RADIOASTRO_THREADS_DEFAULTED", None)    # the value bin/run filled in, if any
    for v in THREAD_VARS:
        if not os.environ.get(v) or os.environ[v] == default:
            os.environ[v] = str(n)
    return {v: os.environ[v] for v in THREAD_VARS}


def execute(output, parallel):
    from scripts.create_dataset_v2_matched import ml_python, run_pool
    output = output.resolve()
    p = json.loads((output / "plan.json").read_text())
    pending = [u["case"] for u in p["units"] if not (output / "units" / f"{u['case']}.json").exists()]
    jobs = [(c, [*ml_python(), "-m", "scripts.vla_pipeline_qa", "--output", str(output), "--unit", c],
             output / "logs" / f"unit_{c}.log") for c in pending]
    threads = cap_threads(parallel)                   # inherited by every case and its CASA subprocesses
    print(f"EXECUTE {len(p['units'])} cases, {len(pending)} pending, parallel {parallel}, "
          f"OMP_NUM_THREADS {threads['OMP_NUM_THREADS']}", flush=True)
    log = output / "execute.json"            # concurrency and elapsed time of each --execute call (report runtime)
    calls = json.loads(log.read_text()) if log.exists() else []
    calls.append(dict(parallel=parallel, cpu_count=os.cpu_count(), slurm_cpus=os.environ.get("SLURM_CPUS_PER_TASK"),
                      host=os.uname().nodename, pending=len(pending), threads=threads, started=time.time()))
    write_json(log, calls)                   # recorded at once: a killed/preempted call still counts (report)
    failed = [n for n, code in run_pool(jobs, parallel, "case") if code]
    calls[-1].update(finished=time.time(), failed=len(failed))
    write_json(log, calls)
    if failed:
        raise RuntimeError(f"{len(failed)} cases failed: {failed[:10]}; see {output / 'logs'}")


def unit(output, case_id):
    """ML: one case, all recipes. Science outcomes (incl. recipe failures) are results, not exceptions."""
    output = output.resolve()
    p = json.loads((output / "plan.json").read_text())
    u = next(x for x in p["units"] if x["case"] == case_id)
    autoflag = target_autoflag(p.get("options")) if p["experiment"] == "B" else None
    log = output / "logs" / f"unit_{case_id}"
    started, work = time.time(), output / "work" / case_id

    def casa(runtime, *args, label):
        res = subprocess.run(runtime_command(runtime, "--output", output, *args), cwd=ROOT,
                             capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))  # no display on nodes
        Path(f"{log}_{label}.log").write_text(res.stdout + "\n--- stderr ---\n" + res.stderr)
        return res.returncode

    def finish(summary):
        summary["seconds"] = round(time.time() - started, 1)
        write_json(output / "units" / f"{case_id}.json", summary)
        os.chdir(output)
        if not p.get("options", {}).get("keep_work"):
            shutil.rmtree(work, ignore_errors=True)

    def invalidate(summary, reason):
        """A failed enabled validation invalidates every comparison of this case (design: opt-in validation)."""
        summary["invalid"] = reason
        for recipe in p["recipes"]:
            experiment, gain, flagging = parse(recipe)
            write_json(output / "results" / f"{case_id}__{safe(recipe)}.json", dict(
                case=case_id, recipe=recipe, experiment=experiment, gain=gain, flagging=flagging,
                variant=p.get("variant"), target_autoflag=autoflag,
                recipe_record=dict(disposition="not_run", reason=reason),
                evaluation=dict(status="invalid", reason=reason)))
        finish(summary)

    if casa("casa", "--casa-regen", case_id, label="regen"):
        raise RuntimeError(f"Regeneration failed: {case_id}")
    regen = json.loads((work / "regen.json").read_text())
    summary = dict(case=case_id, regen=regen, recipes={})
    if regen["verification"]["status"] == "FAILED":
        return invalidate(summary, "regeneration audit failed: " + "; ".join(regen["verification"]["mismatches"]))
    if u["reproduce"]:
        code = casa("casa", "--casa-image", case_id, "before_repro", work / "observed.ms", "auto", label="repro")
        summary["reproduction"] = reproduction(output, p, case_id) if code == 0 else dict(status="imaging failed")
        if summary["reproduction"]["status"] != "agree":
            return invalidate(summary, f"reproduction check {summary['reproduction']['status']}")
    else:
        summary["reproduction"] = dict(status="not performed")
    for recipe in p["recipes"]:
        target = output / "results" / f"{case_id}__{safe(recipe)}.json"
        if target.exists():
            done = json.loads(target.read_text())
            if p["experiment"] == "B" and done.get("target_autoflag", "off") != autoflag:
                raise ValueError(f"{target} was made with target autoflag {done.get('target_autoflag', 'off')}, "
                                 f"the plan says {autoflag}; use a fresh output directory")
            continue
        experiment, gain, flagging = parse(recipe)
        result = dict(case=case_id, recipe=recipe, experiment=experiment, gain=gain, flagging=flagging,
                      variant=p.get("variant"), target_autoflag=autoflag)
        runtime = "casa" if experiment == "A" else "casa-pipeline"
        code = casa(runtime, "--casa-recipe", case_id, recipe, label=safe(recipe))
        rpath = work / safe(recipe) / "recipe.json"
        rec = json.loads(rpath.read_text()) if rpath.exists() else dict(
            disposition="runtime_failure", reason=f"recipe process exit {code}, no record")
        if experiment == "B":
            rec["pipeline_notes"] = pipeline_notes(Path(f"{log}_{safe(recipe)}.log"))
        result["recipe_record"] = rec
        decision = rec.get("evaluation_decision", {})
        if decision.get("reuse"):
            # No recorded calibration application and no flags added: after = before, no imaging at all.
            result["evaluation"] = reused_evaluation(output, p, case_id, decision["reason"])
        elif rec.get("output_ms") and rec["disposition"] not in ("runtime_failure", "unsupported", "no_usable_output"):
            code = casa("casa", "--casa-image", case_id, safe(recipe), rec["output_ms"],
                        decision.get("dirty_reference", "auto"), label=safe(recipe) + "_image")
            if code:
                result["evaluation"] = dict(status="unavailable", reason=f"evaluation imaging failed (exit {code})")
            else:
                result["evaluation"] = evaluate(output, p, case_id, safe(recipe))
        else:
            result["evaluation"] = dict(status="unavailable", reason=rec.get("reason", rec["disposition"]))
        write_json(target, result)
        if not p.get("options", {}).get("keep_work"):
            shutil.rmtree(work / safe(recipe), ignore_errors=True)
    finish(summary)


NOTE_PATTERNS = ("Estimated SNR per solint", r"^\s*(inf_EB|inf|int|[0-9.]+s): [0-9.]+$", "No regions found by aut",
                 "mask file .* is empty", "Peak SNR", "Peak intensity of source", r"^rms: ", r"^Beam ",
                 "Final solint", "Final SNR", "Starting with solint", "Continuing with solint", "REASON:",
                 "[Ss]top", "[Pp]assed", "[Ff]ailed")


def pipeline_notes(log, limit=400):
    """Self-calibration decision lines from the pipeline log (the stated reason for a skip or rejection)."""
    import re
    if not log.exists():
        return []
    notes = []
    for line in log.read_text(errors="replace").splitlines():
        text = line.split("INFO: ", 1)[-1].split("\t")[-1].strip()
        if any(re.search(p, text) for p in NOTE_PATTERNS) and "update path" not in text:
            notes.append(text[:200])
    return notes[:limit]


def source_paths(p, case_id):
    source_run = case_runs(p)[case_id] if p.get("parts") else Path(p["source_run"])
    sp = json.loads((source_run / "plan.json").read_text())
    source_plan = next(s for s in sp["source_plans"] if any(c["id"] == case_id for c in s["cases"]))
    prepared = next(x for x in sp["prepared_sources"] if x["id"] == source_plan["source"])
    return source_run, sp, source_plan, prepared


def reproduction(output, p, case_id):
    """Re-imaged regenerated case versus the committed before result."""
    from scripts.dataset_v2_matched_extract import extract
    source_run, _, _, prepared = source_paths(p, case_id)
    committed = json.loads((source_run / "cases" / case_id / "case.json").read_text())
    record = json.loads((output / "cases" / case_id / "before_repro" / "record.json").read_text())
    noiseless = json.loads((source_run / "sources" / prepared["id"] / "recovery" / "noiseless" / "record.json").read_text())
    ref = dict(noiseless, products={k: str(source_run / v) for k, v in noiseless["products"].items()})
    got = extract(output, record, source_run / prepared["reference_masks"], prepared["nominal_rms"], ref)
    same_images = all(file_sha(output / record["products"][k]) == committed["product_sha256"].get(k)
                      for k in ("dirty", "model")) if "product_sha256" in committed else None
    return dict(status="agree" if abs(got["eC"] - committed["eC"]) < 1e-6 and abs(got["eD"] - committed["eD"]) < 1e-6
                else "DISAGREE", eC=got["eC"], eC_committed=committed["eC"], eD=got["eD"], eD_committed=committed["eD"],
                identical_product_files=same_images)


def metric_summary(eC, eD, X, model_flux, iterations, flux):
    from scripts.dataset_v2_matched_extract import FEATURES
    rms = FEATURES.index("metrics.residual.scaled_mad_jy_per_beam")
    return dict(eC=eC, eD=eD, flux_error=model_flux / flux - 1, residual_rms_jy=X[rms],
                clean_iterations=iterations.get("iterdone"), X=X)


def archived_features(source_run, case_id):
    """All FEATURES of a committed source case. Cases committed with the 20 BASE20 features get CLEAN2 from their
    sealed sidecar (create_dataset_v2_matched --backfill-features) or, without one, computed in memory from the
    retained model FITS and stored convergence (read-only)."""
    from scripts.create_dataset_v2_matched import EXTRA, _sealed
    from scripts.dataset_v2_matched_extract import BASE20, CLEAN2, FEATURES, clean2
    path = Path(source_run) / "cases" / case_id / "case.json"
    rec = json.loads(path.read_text())
    if rec["feature_names"] == list(FEATURES):
        return rec["X"]
    if rec["feature_names"] != list(BASE20):
        raise ValueError(f"Case has an unknown feature schema: {path}")
    side = path.with_name(EXTRA)
    if _sealed(side):
        extra = json.loads(side.read_text())
        if extra["feature_names"] != list(CLEAN2):
            raise ValueError(f"CLEAN2 sidecar has an unknown schema: {side}")
        return rec["X"] + extra["X"]
    from astropy.io import fits
    with fits.open(Path(source_run) / rec["products"]["model"], memmap=False) as hdul:
        model = np.asarray(np.squeeze(hdul[0].data), np.float64)
    return rec["X"] + clean2(model, rec["convergence"])


def before_metrics(p, case_id):
    """Archived before result of the committed case (all FEATURES), and the known source flux."""
    source_run, _, _, prepared = source_paths(p, case_id)
    committed = json.loads((source_run / "cases" / case_id / "case.json").read_text())
    flux = json.loads((source_run / "sources" / prepared["id"] / "recovery" / "reference.json").read_text())["flux_jy"]
    before = metric_summary(committed["eC"], committed["eD"], archived_features(source_run, case_id),
                            committed["model_flux"]["sum_all_pixels"], committed["convergence"], flux)
    return before, flux


def reused_evaluation(output, p, case_id, reason):
    """No calibration applied and no flags added: the archived before metrics are the after metrics."""
    from scripts.dataset_v2_matched_extract import FEATURES
    before, _ = before_metrics(p, case_id)
    out = dict(status="measured", evaluation_reused=True, reason=reason, dirty_reference="not rebuilt (reused)",
               before=before, after=dict(before), feature_names=list(FEATURES),
               regeneration_validation="verified" if p.get("verify_regeneration") else
               "disabled (archived baseline reused under the reproducibility assumption)")
    if p.get("model"):
        out["predictions"] = predictions(p["model"], [before["X"], before["X"]])
    return out


def evaluate(output, p, case_id, label):
    """ML: after metrics against the recipe-specific dirty reference, plus optional frozen-model predictions."""
    from scripts.dataset_v2_matched_extract import FEATURES, extract
    source_run, _, _, prepared = source_paths(p, case_id)
    cell = output / "cases" / case_id / label
    record = json.loads((cell / "record.json").read_text())
    samples = json.loads((cell / "samples.json").read_text())
    if samples["dirty_reference"] == "source_noiseless":
        noiseless = json.loads((source_run / "sources" / prepared["id"] / "recovery" / "noiseless" / "record.json").read_text())
        ref = dict(noiseless, products={k: str(source_run / v) for k, v in noiseless["products"].items()})
    else:
        ref = json.loads((cell / "dirty_reference" / "record.json").read_text())
    masks = source_run / prepared["reference_masks"]
    after = extract(output, record, masks, prepared["nominal_rms"], ref)
    before, flux = before_metrics(p, case_id)
    out = dict(status="measured", evaluation_reused=False, dirty_reference=samples["dirty_reference"], samples=samples,
               before=before,
               after=metric_summary(after["eC"], after["eD"], after["X"], after["model_flux"]["sum_all_pixels"],
                                    after["iterations"], flux),
               feature_names=list(FEATURES))
    if p.get("model"):
        out["predictions"] = predictions(p["model"], [out["before"]["X"], out["after"]["X"]])
    return out


def predictions(model, rows):
    """Frozen multitask models (exploratory): decoded outputs for the before and after feature rows."""
    from ml import multitask as mt
    from scripts.dataset_v2_matched_extract import FEATURES, CLEAN2, DIRTY6, MODEL6
    from ml.logreg import COMBINED8_FEATURES
    path = Path(model["path"])
    summary = json.loads((path / "results.json").read_text())
    view = summary.get("feature_view", "combined8")
    selected = (tuple(COMBINED8_FEATURES) + (DIRTY6 if view in ("combined8_dirty6", "all20", "all22") else ())
                + (MODEL6 if view in ("combined8_model6", "all20", "all22") else ()) + (CLEAN2 if view == "all22" else ()))
    x = np.asarray([[np.nan if r[FEATURES.index(n)] is None else r[FEATURES.index(n)] for n in selected] for r in rows], float)
    names = model["names"] or ["xgb_xgb"]
    needed = set(names) | ({"xgb_independent", "xgb_shared"} if set(names) & set(mt.STACKED) else set())
    fitted = {n: mt.load_frozen(path, n) for n in needed}
    out = dict(model=str(path), feature_view=view, outputs=list(mt.outputs(mt.has_dirty(fitted[names[0]]["scale"]))))
    for n in names:
        obj = fitted[n]
        xi = np.column_stack((x, mt._expert_matrix(fitted["xgb_independent"], fitted["xgb_shared"], x))) if n in mt.STACKED else x
        raw = mt.predict_mlp(obj, xi) if n in mt.MLP_NAMES else mt.predict_xgb(obj["model"], xi)
        decoded = mt.decode(raw, obj["scale"])
        out[n] = dict(before=decoded[0].tolist(), after=decoded[1].tolist())
    return out


# ---------------------------------------------------------------- CASA steps

def table_hash(ms, columns):
    from casatools import table
    tb = table(); tb.open(str(ms))
    try:
        out = {}
        for key in columns:
            if key not in tb.colnames():
                continue
            h = hashlib.sha256()
            for start in range(0, tb.nrows(), 4096):
                h.update(np.ascontiguousarray(tb.getcol(key, startrow=start, nrow=min(4096, tb.nrows() - start))).tobytes())
            out[key] = h.hexdigest()
        return out
    finally:
        tb.close()


def flag_stats(ms):
    from casatools import table
    tb = table(); tb.open(str(ms))
    try:
        flagged = total = 0
        weight = 0.
        for start in range(0, tb.nrows(), 4096):
            n = min(4096, tb.nrows() - start)
            f = tb.getcol("FLAG", startrow=start, nrow=n) | tb.getcol("FLAG_ROW", startrow=start, nrow=n)[None, None, :]
            flagged += int(f.sum()); total += f.size
            weight += float(tb.getcol("WEIGHT", startrow=start, nrow=n).sum())
        return dict(rows=tb.nrows(), flagged_fraction=flagged / total, weight_sum=weight)
    finally:
        tb.close()


def same_rows(a, b):
    from casatools import table
    ta, tb = table(), table()
    ta.open(str(a)); tb.open(str(b))
    try:
        if ta.nrows() != tb.nrows():
            return False
        return all(np.array_equal(ta.getcol(k), tb.getcol(k)) for k in ("TIME", "ANTENNA1", "ANTENNA2", "DATA_DESC_ID", "FIELD_ID"))
    finally:
        ta.close(); tb.close()


def case_context(output, case_id):
    """The case and its thermal source, read with the source run's own configuration (thermal_dir of extension
    runs; legacy v2 runs have none and use the v1 thermal directory)."""
    from scripts.create_dataset_v2 import thermal_source
    p = json.loads((output / "plan.json").read_text())
    source_run, sp, source_plan, prepared = source_paths(p, case_id)
    c = next(x for x in source_plan["cases"] if x["id"] == case_id)
    config = sp["configuration"]
    return p, source_run, source_plan, prepared, c, thermal_source(config, prepared["id"]), config


def casa_regen(output, case_id):
    """CASA: rebuild observed.ms exactly as create_dataset_v2_matched.execute_unit.

    The regeneration audit (hashes and comparisons with the archived case, provenance, case-parameter and gain
    checks) runs only with plan verify_regeneration. A failed audit is recorded, never raised past the record."""
    import casatasks
    from scripts import create_dataset_v1 as g
    from scripts.create_dataset_v2 import _gain_inject, original_flux_spec
    from scripts.create_dataset_v2_matched import column_hash
    from scripts.injection_bounds_pilot import add_paired_noise, prepare_v
    from scripts.simulation import add_thermal_noise_inplace, initialize_weights

    output = output.resolve()
    p, source_run, source_plan, prepared, c, source, config = case_context(output, case_id)
    verify = bool(p.get("verify_regeneration"))
    mismatches = []
    flux_spec = original_flux_spec(source, config)
    noise_model, noise_params, sigma = g._noise_request(source)
    if verify:
        committed = json.loads((source_run / "cases" / case_id / "case.json").read_text())
        if committed["case"] != c:
            mismatches.append("committed case parameters differ from the source plan")
        if file_sha(source.simulation_metadata) != prepared["thermal_metadata_sha256"]:
            mismatches.append("parent simulation changed")
        if flux_spec != prepared["flux_spec"]:
            mismatches.append("original flux provenance changed")
        if sigma != prepared["sigma0_jy"]:
            mismatches.append("nominal noise changed")
    seed = source_plan["noise_seeds"][c["slot"]]
    work = output / "work" / case_id
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    os.chdir(work)
    v = prepare_v(source, work, flux_spec["sky"], v2=True, simulation_flags=config.get("simulation_flags"))
    initialize_weights(v, sigma)
    regular = work / "regular.ms"
    shutil.copytree(v, regular)
    add_thermal_noise_inplace(regular, noise_model=noise_model, noise_parameters=noise_params, seed=seed)
    initialize_weights(regular, sigma)
    hashes = {}
    if verify:
        hashes = dict(v_sha256=column_hash(v), nominal_noise_sha256=column_hash(regular, minus=v))
        if hashes["v_sha256"] != committed["v_sha256"]:
            mismatches.append("noiseless visibilities (v_sha256) differ from the committed case")
        if hashes["nominal_noise_sha256"] != committed["nominal_noise_sha256"]:
            mismatches.append("nominal-noise difference (nominal_noise_sha256) differs from the committed case")
    observed = work / "observed.ms"
    shutil.copytree(v, observed)
    (work / "gain").mkdir()
    gain = _gain_inject(v, observed, c, work / "gain")
    coupling = add_paired_noise(v, regular, observed, scale=c["a"], audit=verify)
    initialize_weights(observed, sigma)
    if verify:
        stored_gain, stored_noise = committed.get("gain_complex"), committed.get("paired_noise") or {}
        if json.loads(json.dumps(gain)) != json.loads(json.dumps(stored_gain)):
            mismatches.append(f"gain application differs: {gain} vs {stored_gain}")
        if stored_noise.get("noise_delta_sha256") and coupling["noise_delta_sha256"] != stored_noise["noise_delta_sha256"]:
            mismatches.append("paired noise realization (noise_delta_sha256) differs from the committed case")
    shutil.rmtree(regular)
    verification = (dict(status="disabled", note="regeneration audit not performed (--verify-regeneration off)")
                    if not verify else dict(status="FAILED" if mismatches else "passed", mismatches=mismatches,
                                            checked=["provenance", "case parameters", "v_sha256", "nominal_noise_sha256",
                                                     "gain_complex", "noise_delta_sha256"]))
    write_json(work / "regen.json", dict(
        case=c, v_ms=str(v), observed_ms=str(observed), gain_complex=gain, paired_noise=coupling,
        verification=verification, **hashes,
        casa=casatasks.version_string(), pipeline_default_amplitude_selfcal=pipeline_default(output)))


def pipeline_default(output):
    """Cached probe of the pinned pipeline's hif_selfcal amplitude_selfcal default (B only)."""
    p = json.loads((output / "plan.json").read_text())
    if p["experiment"] != "B":
        return None
    path = output / "pipeline_defaults.json"
    if not path.exists():
        res = subprocess.run(runtime_command("casa-pipeline", "--output", output, "--probe-pipeline"), cwd=ROOT,
                             capture_output=True, text=True)
        if not path.exists():
            raise RuntimeError("Pipeline probe failed: " + res.stdout[-2000:] + res.stderr[-2000:])
    return json.loads(path.read_text())["amplitude_selfcal"]


def probe_pipeline(output):
    import pipeline
    from pipeline.hif.tasks.selfcal import selfcal as sc
    defaults = {k: sc.SelfcalInputs.__dict__[k].default for k in
                ("amplitude_selfcal", "apply_cal_mode_default", "gaincal_minsnr", "minsnr_to_proceed", "n_solints")}
    import casatasks
    write_json(output / "pipeline_defaults.json", dict(defaults, pipeline=pipeline.revision,
                                                        casa=casatasks.version_string()))


def refant(ms):
    """Fixed metadata rule: most unflagged visibilities, ties -> lowest antenna id. Never the injection."""
    from casatools import table
    tb = table(); tb.open(str(ms))
    try:
        counts = {}
        for start in range(0, tb.nrows(), 4096):
            n = min(4096, tb.nrows() - start)
            good = (~tb.getcol("FLAG", startrow=start, nrow=n)).sum(axis=(0, 1)) * ~tb.getcol("FLAG_ROW", startrow=start, nrow=n)
            for key in ("ANTENNA1", "ANTENNA2"):
                for ant, k in zip(tb.getcol(key, startrow=start, nrow=n), good):
                    counts[int(ant)] = counts.get(int(ant), 0) + int(k)
    finally:
        tb.close()
    best = min(counts, key=lambda a: (-counts[a], a))
    tb = table(); tb.open(str(Path(ms) / "ANTENNA"))
    try:
        return best, str(tb.getcol("NAME")[best])
    finally:
        tb.close()


def solution_flags(caltable):
    from casatools import table
    tb = table(); tb.open(str(caltable))
    try:
        f = tb.getcol("FLAG")
        return dict(solutions=int(f.size), flagged_fraction=float(f.mean()))
    finally:
        tb.close()


def casa_recipe(output, case_id, recipe):
    """CASA (A) or CASA pipeline (B): run one recipe on a fresh copy of observed.ms -> out.ms (DATA = output)."""
    output = output.resolve()
    work_case = output / "work" / case_id
    regen = json.loads((work_case / "regen.json").read_text())
    experiment, gain, flagging = parse(recipe)
    work = work_case / safe(recipe)
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    os.chdir(work)
    record = dict(recipe=recipe, flagging=flagging)
    started = time.time()
    try:
        if experiment == "A":
            record.update(recipe_a(work, regen, gain, flagging))
        else:
            options = json.loads((output / "plan.json").read_text()).get("options", {})
            record.update(recipe_b(work, regen, gain, flagging, recipe=recipe, options=options, case_id=case_id,
                                   output=output))
    except Exception:
        record.update(disposition=record.get("disposition", "runtime_failure"), reason=traceback.format_exc()[-6000:])
    record["seconds"] = round(time.time() - started, 1)
    if experiment == "A" and record.get("output_ms") and Path(record["output_ms"]).exists():
        # A is our own gaincal/applycal: flag/weight changes are measured on the columns.
        observed = regen["observed_ms"]
        record["rows_match_input"] = same_rows(observed, record["output_ms"])
        record["input_samples"], record["output_samples"] = flag_stats(observed), flag_stats(record["output_ms"])
        record["new_flag_fraction"] = record["output_samples"]["flagged_fraction"] - record["input_samples"]["flagged_fraction"]
        before = table_hash(observed, FLAG_COLUMNS + WEIGHT_COLUMNS + SIGMA_COLUMNS)
        after = table_hash(record["output_ms"], FLAG_COLUMNS + WEIGHT_COLUMNS + SIGMA_COLUMNS)
        record["changed_columns"] = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
        record["flags_changed"] = any(k in FLAG_COLUMNS for k in record["changed_columns"])
        record["weights_changed"] = any(k in WEIGHT_COLUMNS for k in record["changed_columns"])
        if not flagging and record["flags_changed"]:
            record["flagging_off_violated"] = True     # labelled, never silently accepted
        if not record["rows_match_input"]:
            record.update(disposition="unsupported", reason="output rows cannot be matched to the input sampling")
        elif record["output_samples"]["flagged_fraction"] >= 1:
            record.update(disposition="no_usable_output", reason="all output visibilities flagged")
    write_json(work / "recipe.json", record)


def solve_a(work_case, regen, gain):
    """Solve the A gains once per case and gain recipe (flagging_off and flagging_on only differ in applymode)."""
    from casatasks import clearcal, gaincal
    from casatools import table
    solve = work_case / f"A_solve_{gain}"
    done = solve / "solve.json"
    if done.exists():
        return json.loads(done.read_text())
    shutil.rmtree(solve, ignore_errors=True); solve.mkdir(parents=True)
    ms = solve / "solve.ms"
    shutil.copytree(regen["observed_ms"], ms)
    clearcal(vis=str(ms), addmodel=True)
    a, b = table(), table()
    a.open(regen["v_ms"]); b.open(str(ms), nomodify=False)
    try:                                           # exact injected sky as the model (row order is a copy)
        for start in range(0, a.nrows(), 4096):
            n = min(4096, a.nrows() - start)
            b.putcol("MODEL_DATA", a.getcol("DATA", startrow=start, nrow=n), startrow=start, nrow=n)
    finally:
        a.close(); b.close()
    ref_id, ref_name = refant(ms)
    tables = [solve / "phase.G"]
    gaincal(vis=str(ms), caltable=str(tables[0]), refant=ref_name, **A_SETTINGS["phase"])
    if gain == "phase_amp":
        tables.append(solve / "amp.G")
        gaincal(vis=str(ms), caltable=str(tables[1]), refant=ref_name, gaintable=[str(tables[0])], **A_SETTINGS["amp"])
    shutil.rmtree(ms)
    missing = [t.name for t in tables if not t.exists()]
    out = dict(tables=[str(t) for t in tables], refant=dict(id=ref_id, name=ref_name), missing=missing,
               solutions={t.name: solution_flags(t) for t in tables if t.exists()})
    write_json(done, out)
    return out


def recipe_a(work, regen, gain, flagging):
    from casatasks import applycal, split
    solved = solve_a(work.parent, regen, gain)
    solutions, refant_info = solved["solutions"], solved["refant"]
    if solved["missing"]:
        return dict(disposition="no_valid_solutions", reason=f"gaincal wrote no table {solved['missing']}",
                    refant=refant_info)
    inp = work / "in.ms"
    shutil.copytree(regen["observed_ms"], inp)
    tables = solved["tables"]
    applycal(vis=str(inp), gaintable=tables, interp=[A_SETTINGS["interp"]] * len(tables),
             calwt=[A_SETTINGS["calwt"]] * len(tables), applymode="calflag" if flagging else "calonly", flagbackup=False)
    out = work / "out.ms"
    split(vis=str(inp), outputvis=str(out), datacolumn="corrected", keepflags=True)
    valid = any(x["flagged_fraction"] < 1 for x in solutions.values())
    return dict(output_ms=str(out), refant=refant_info, solutions=solutions,
                applymode="calflag" if flagging else "calonly", correction_applied=dict(
                    phase=solutions["phase.G"]["flagged_fraction"] < 1,
                    amplitude=gain == "phase_amp" and solutions.get("amp.G", {}).get("flagged_fraction", 1) < 1),
                disposition="applied" if valid else "no_valid_solutions",
                reason=None if valid else "every gain solution flagged (minsnr/minblperant)")


def flag_summary(summary):
    """flagged/total of one flagdata summary dict (top level, or a {'report0': {...}} wrapper)."""
    if isinstance(summary, dict) and "flagged" not in summary and len(summary) == 1:
        summary = next(iter(summary.values()))
    if not isinstance(summary, dict) or "flagged" not in summary or "total" not in summary:
        return None
    return dict(name=summary.get("name"), flagged=float(summary["flagged"]), total=float(summary["total"]))


def flag_stage(stage, summaries, before_name, after_name):
    """Flags added by one pipeline stage from its named before/after summaries.

    status: unchanged, added, or unknown (missing summaries, different sample scope, or fewer flags)."""
    named = {}
    for s in summaries or []:
        got = flag_summary(s)
        if got is not None and got["name"]:
            named[got["name"]] = got
    b, a = named.get(before_name), named.get(after_name)
    out = dict(stage=stage, before=b, after=a)
    if b is None or a is None:
        return dict(out, status="unknown", reason=f"missing summary {before_name!r} or {after_name!r}")
    if b["total"] != a["total"]:
        return dict(out, status="unknown", reason="before/after summaries cover different sample totals")
    added = a["flagged"] - b["flagged"]
    if added < 0:
        return dict(out, status="unknown", reason="flag count decreased (flags removed or restored)")
    return dict(out, added=added, status="added" if added > 0 else "unchanged", all_flagged=a["flagged"] >= a["total"])


def unwrap(result, attribute):
    """Task results carrying `attribute`. The CLI returns a single result or a pipeline ResultsList, which is
    iterable but not a Python list, possibly nested."""
    if result is None:
        return []
    if hasattr(result, attribute):
        return [result]
    if isinstance(result, (str, bytes, dict)) or not hasattr(result, "__iter__"):
        return []
    return [r for item in result for r in unwrap(item, attribute)]


def selfcal_applications(context, results, field, spws):
    """Calibration applications recorded by hif_selfcal (r.applied -> calapp.calto), deduplicated by MS and
    selection, each cross-checked with the pipeline's registered SELFCAL data column (metadata only)."""
    from pipeline.domain import DataType
    apps, problems = {}, []
    for res in results:
        for r in (res.applycal_result_contline or []):
            for calapp in getattr(r, "applied", []) or []:
                calto = calapp.calto
                key = (calto.vis, calto.field, calto.spw, calto.intent)
                entry = apps.setdefault(key, dict(vis=calto.vis, field_selection=calto.field, spw=calto.spw,
                                                  intent=calto.intent, gaintables=[]))
                for cf in getattr(calapp, "calfrom", []) or []:
                    entry["gaintables"].append(dict(gaintable=cf.gaintable, calwt=cf.calwt, interp=cf.interp))
    out = []
    for entry in apps.values():
        try:
            ms = context.observing_run.get_ms(entry["vis"])
            names = sorted({f.name for f in ms.get_fields(task_arg=entry["field_selection"], intent=entry["intent"])})
        except Exception as exc:
            problems.append(f"{entry['vis']}: cannot resolve field selection ({type(exc).__name__}: {exc})")
            continue
        entry["field_names"] = names
        if field not in names:
            problems.append(f"{entry['vis']}: application field {names} is not the target {field!r}")
        missing_spw = sorted(set(spws) - set(str(entry["spw"]).split(","))) if entry["spw"] else []
        entry["missing_target_spws"] = missing_spw
        columns = {}
        for dtype in (DataType.SELFCAL_CONTLINE_SCIENCE, DataType.SELFCAL_CONT_SCIENCE):
            try:
                columns[dtype.name] = ms.get_data_column(dtype, source=",".join(names), spw=entry["spw"] or None)
            except Exception as exc:
                columns[dtype.name] = f"error: {type(exc).__name__}: {exc}"
        entry["registered_columns"] = columns
        entry["registered_column"] = next((c for c in columns.values() if c == "CORRECTED_DATA"), None)
        if entry["registered_column"] is None:
            problems.append(f"{entry['vis']}: no SELFCAL data type registered as CORRECTED_DATA ({columns})")
        entry["any_calwt"] = any(g["calwt"] for g in entry["gaintables"])
        out.append(entry)
    return out, problems


def center_mask_region(work, field_direction, beam_major_arcsec):
    """CRTF circle at the field phase centre, diameter DEFAULT_MASK_NBEAMS fixed reference beams.

    Same rule as scripts.imaging.config.central_circle_mask, written in world coordinates so it is independent of
    the internal self-calibration grid (its angular size is preserved when hm_imsize changes)."""
    from scripts.imaging.config import DEFAULT_MASK_NBEAMS
    ra, dec = field_direction
    radius = 0.5 * DEFAULT_MASK_NBEAMS * float(beam_major_arcsec)
    path = work / "center_mask.crtf"
    region = f"circle[[{ra:.12g}rad, {dec:.12g}rad], {radius:.12g}arcsec]"
    path.write_text("#CRTFv0\n" + region + "\n")
    return str(path), dict(region=region, radius_arcsec=radius, diameter_beams=DEFAULT_MASK_NBEAMS,
                           reference_beam_major_arcsec=float(beam_major_arcsec))


def mask_usage(lines):
    """Count tclean usemask settings in the CASA log (runtime check that a user mask was not replaced)."""
    import re
    counts = {}
    for line in lines:
        m = re.search(r"usemask\s*=\s*['\"]?([A-Za-z-]+)", line)
        if m:
            counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    return counts


CALONLY_GUARD = 'if applymode == "calflag":\n'
CALONLY_FIX = 'if applymode == "calflag" or applycal_mode[band][target][iteration] == "calonly":\n'


def patch_calonly_model_write():
    """Runtime fix (this CASA process only, installation untouched): hif_selfcal writes the current CLEAN model
    into the MS before each gain solve only when applymode == 'calflag' (auto_selfcal.run_selfcal). A requested
    'calonly' never enters that branch, so gaincal solves against CASA's default 1 Jy point model and amplitude
    self-calibration rescales the source to 1 Jy. The rebuilt method also writes the reconstructed model when
    the requested mode is 'calonly'. A requested 'calflag' (whose calonly fallback reuses the model written in
    the same iteration) is unchanged. Raises if the pinned source text is not found."""
    import inspect
    import textwrap
    from pipeline.hif.heuristics.auto_selfcal import auto_selfcal as module
    cls = module.SelfcalHeuristics
    if getattr(cls.run_selfcal, "_calonly_model_fix", False):
        return dict(applied=True, already=True)
    source = textwrap.dedent(inspect.getsource(cls.run_selfcal))
    if source.count(CALONLY_GUARD) != 1:
        raise RuntimeError(f"calonly model fix: expected one {CALONLY_GUARD.strip()!r} in run_selfcal, "
                           f"found {source.count(CALONLY_GUARD)} (pipeline version differs)")
    namespace = {}
    first = inspect.getsourcelines(cls.run_selfcal)[1]      # keep traceback line numbers of the installed file
    code = compile("\n" * (first - 1) + source.replace(CALONLY_GUARD, CALONLY_FIX),
                   inspect.getsourcefile(cls.run_selfcal), "exec")
    exec(code, module.__dict__, namespace)
    fixed = namespace["run_selfcal"]
    fixed._calonly_model_fix = True
    cls.run_selfcal = fixed
    return dict(applied=True, file=inspect.getsourcefile(module), replaced=CALONLY_GUARD.strip(), by=CALONLY_FIX.strip())


def model_sample(vis, column="MODEL_DATA", nchunks=8, chunk=2000):
    """Median |column| over unflagged parallel-hand samples (RR/LL or XX/YY) in rows spread through the MS.

    Diagnostic, not a decision. A Stokes I model leaves the cross-hands zero, so they are excluded."""
    from casatools import table
    tb = table(); tb.open(str(vis))
    try:
        if column not in tb.colnames():
            return dict(column=column, present=False)
        n, values = tb.nrows(), []
        for start in np.linspace(0, max(0, n - chunk), nchunks).astype(int):
            k = min(chunk, n - start)
            data = tb.getcol(column, startrow=int(start), nrow=k)
            flag = tb.getcol("FLAG", startrow=int(start), nrow=k)
            hands = [0, data.shape[0] - 1] if data.shape[0] == 4 else list(range(data.shape[0]))
            values.append(np.abs(data[hands][~flag[hands]]))
        values = np.concatenate(values) if values else np.array([])
        return dict(column=column, present=True, median_abs=float(np.median(values)) if values.size else None,
                    samples=int(values.size))
    finally:
        tb.close()


def gain_sample(caltable):
    from casatools import table
    tb = table(); tb.open(str(caltable))
    try:
        g, f = tb.getcol("CPARAM"), tb.getcol("FLAG")
        amp = np.abs(g[~f])
        return dict(solutions=int(g.size), flagged_fraction=float(f.mean()),
                    median_amp=float(np.median(amp)) if amp.size else None,
                    min_amp=float(amp.min()) if amp.size else None, max_amp=float(amp.max()) if amp.size else None)
    finally:
        tb.close()


def log_gaincal_models(path):
    """Wrap the pipeline's gaincal JobRequest factory: before each solve record the model seen by gaincal,
    after it the solved gain amplitudes (one JSON line per solve). Must run before hif_selfcal builds its
    CasaTasks, which binds the module-level factories at construction."""
    from pipeline.infrastructure import casa_tasks
    original = casa_tasks.gaincal
    if getattr(original, "_logged", False):
        return

    def wrap(request, kw):
        run = request.execute

        def execute(*a, **k):
            entry = dict(vis=kw.get("vis"), caltable=kw.get("caltable"), calmode=kw.get("calmode"),
                         solnorm=kw.get("solnorm"), solint=kw.get("solint"), cwd=os.getcwd())
            try:
                entry["model_before"] = model_sample(kw["vis"])
            except Exception as exc:
                entry["model_before"] = dict(error=f"{type(exc).__name__}: {exc}")
            out = run(*a, **k)
            try:
                entry["gains"] = gain_sample(kw["caltable"])
            except Exception as exc:
                entry["gains"] = dict(error=f"{type(exc).__name__}: {exc}")
            with open(path, "a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
            return out
        request.execute = execute          # instance attribute: still a JobRequest for the executor's log
        return request

    def gaincal(*v, **k):
        return wrap(original(*v, **k), k)
    gaincal._logged = True
    casa_tasks.gaincal = gaincal


def recipe_b(work, regen, gain, flagging, recipe, options, case_id, output):
    import pipeline
    from casatasks import split
    from casatools import table
    pipeline.initcli()
    g = sys.modules["__main__"].__dict__
    task = lambda n: g.get(n) or getattr(pipeline.hif.cli, n, None) or getattr(pipeline.hifv.cli, n, None) \
        or getattr(pipeline.h.cli, n)
    inp = work / "pipe_in.ms"
    split(vis=regen["observed_ms"], outputvis=str(inp), datacolumn="data")   # explicit: DATA holds the corruption
    tb = table(); tb.open(str(inp))
    cols = tb.colnames(); tb.close()
    if "MODEL_DATA" in cols or "CORRECTED_DATA" in cols:
        raise ValueError(f"Pipeline input must hold only DATA, has {cols}")
    tb.open(str(inp / "STATE"), nomodify=False)
    try:                                           # register the simulated field as a science target
        tb.putcol("OBS_MODE", np.array(["OBSERVE_TARGET#ON_SOURCE"] * tb.nrows()))
    finally:
        tb.close()
    tb.open(str(inp / "FIELD"))
    try:
        field = str(tb.getcol("NAME")[0])
        phase_dir = tb.getcol("PHASE_DIR")[:, 0, 0]
    finally:
        tb.close()
    tb.open(str(inp / "SPECTRAL_WINDOW")); spws = [str(i) for i in range(tb.nrows())]; tb.close()
    planned = json.loads((work.parents[2] / "plan.json").read_text())["settings"]
    settings = planned["flagging_on" if flagging else "flagging_off"]
    kwargs = dict(planned["gain"][gain])
    if settings["apply_cal_mode_default"]:
        kwargs["apply_cal_mode_default"] = settings["apply_cal_mode_default"]
    size, masking = options.get("selfcal_imsize"), options.get("selfcal_masking", "auto")
    weblog = bool(options.get("pipeline_weblog", False))
    autoflag = target_autoflag(options)
    modification = ["no regcal hif_makeimages"] + (["calonly + no hifv_flagtargetsdata"] if not flagging else [])
    if autoflag == "on":
        modification.append("target autoflag (target-only adaptation of target-vla) before hif_selfcal")
    if size:
        kwargs["hm_imsize"] = [int(size), int(size)]
        modification.append(f"hm_imsize {size}x{size}")
    mask_info = None
    if masking == "center":
        p = json.loads((output / "plan.json").read_text())
        source_run, _, _, prepared = source_paths(p, case_id)
        beam = json.loads((source_run / "sources" / prepared["id"] / "recovery" / "reference.json").read_text())["beam"]
        mask_path, mask_info = center_mask_region(work, phase_dir, beam["major_arcsec"])
        kwargs["usermask"] = {field: mask_path}
        modification.append("central user mask")
    if kwargs.get("apply_cal_mode_default") == "calonly" and options.get("calonly_model_fix", True):
        calonly_fix = patch_calonly_model_write()
        modification.append("calonly model-write fix")
    else:
        calonly_fix = dict(applied=False, reason="not calonly" if kwargs.get("apply_cal_mode_default") != "calonly"
                           else "disabled (--no-calonly-model-fix): unmodified pipeline")
    solve_log = work / "solve_models.jsonl"
    if options.get("native_diagnostics"):
        log_gaincal_models(solve_log)
    record = dict(pipeline=pipeline.revision, field=field, spws=spws, selfcal_arguments=dict(kwargs, apply=True),
                  pipeline_weblog=weblog,
                  calonly_model_fix=calonly_fix,
                  flagtargetsdata=settings["flagtargetsdata"], selfcal_imsize=size, selfcal_masking=masking,
                  target_autoflag=dict(setting="off") if autoflag == "off" else None,
                  center_mask=mask_info, modified_recipe=True, modification=", ".join(modification))
    stages = []
    # The HTML weblog is rendered after every pipeline task and is not used by this experiment (results come from
    # the task return values and logs). Off unless --pipeline-weblog; old plans without the option also run without it.
    # h_init(weblog=...) sets pipeline.infrastructure.basetask.DISABLE_WEBLOG, which every task checks.
    context = task("h_init")(weblog=weblog)
    context.set_state("ProjectSummary", "observatory", "Karl G. Jansky Very Large Array")
    context.set_state("ProjectSummary", "telescope", "EVLA")
    applications, problems = [], []
    try:
        try:
            task("hifv_importdata")(vis=[str(inp)], datacolumns={"data": "regcal_contline_science"}, specline_spws="none")
        except Exception:
            return dict(record, disposition="unsupported", reason="hifv_importdata: " + traceback.format_exc()[-3000:])
        if settings["flagtargetsdata"]:
            ft = unwrap(task("hifv_flagtargetsdata")(), "summaries")
            if not ft:
                stages.append(dict(stage="hifv_flagtargetsdata", status="unknown", reason="no FlagtargetsdataResults"))
            for res in ft:
                if len(res.mses) != len(res.summaries) or len(res.flagcmds() or []) != len(res.summaries):
                    stages.append(dict(stage="hifv_flagtargetsdata", status="unknown",
                                       reason="MS, summary and command lists differ in length"))
                    continue
                for ms, summ, commands in zip(res.mses, res.summaries, res.flagcmds()):
                    flagging = [c for c in commands if "mode='summary'" not in c]
                    restoring = [c for c in flagging if "unflag" in c or "restore" in c]
                    if not flagging:
                        # template file absent: only the 'before' summary ran, no flag command was executed
                        st = dict(stage="hifv_flagtargetsdata", status="unchanged", added=0.,
                                  reason="no flag commands executed (no template file)")
                    else:
                        st = flag_stage("hifv_flagtargetsdata", summ, "before", "template")
                    st.update(ms=getattr(ms, "name", str(ms)), commands=list(commands)[:50])
                    if restoring:
                        st.update(status="unknown", reason=f"template commands may unflag: {restoring[:5]}")
                    stages.append(st)
        else:
            stages.append(dict(stage="hifv_flagtargetsdata", status="skipped"))
        if autoflag == "on":
            from pipeline.h.cli import utils as cli_utils
            mses = cli_utils.get_context().observing_run.measurement_sets
            names = [Path(m.name) if Path(m.name).is_absolute() else work / m.name for m in mses]
            if len(mses) != 1 or names[0].resolve() != inp.resolve():
                return dict(record, flag_stages=stages, disposition="runtime_failure",
                            reason=f"target autoflag: pipeline MS {[str(n) for n in names]} is not the working copy {inp}")
            try:
                record["target_autoflag"] = run_target_autoflag(mses[0], inp)
            except Exception:
                return dict(record, flag_stages=stages, disposition="runtime_failure",
                            reason="target autoflag: " + traceback.format_exc()[-3000:])
            stage = record["target_autoflag"]["stage"]
            stages.append(stage)
            if stage.get("all_flagged"):
                return dict(record, flag_stages=stages, applications=[], correction_applied=dict(any=False),
                            disposition="no_usable_output",
                            reason="no usable output: the target autoflagger flagged every sample")
        task("hif_checkproductsize")(maximsize=planned["maximsize"])
        task("hif_makeimlist")(specmode="cont", datatype="regcal", field=field)   # no hif_makeimages (decision)
        try:
            results = unwrap(task("hif_selfcal")(field=field, apply=True, **kwargs), "applycal_result_contline")
        except Exception:
            return dict(record, flag_stages=stages, disposition="runtime_failure",
                        reason="hif_selfcal: " + traceback.format_exc()[-3000:])
        record["selfcal_result"] = summarize_selfcal(results)
        from pipeline.h.cli import utils as cli_utils
        live = cli_utils.get_context()
        if not results:
            return dict(record, flag_stages=stages, disposition="runtime_failure",
                        reason="hif_selfcal returned no SelfcalResults")
        applications, problems = selfcal_applications(live, results, field, spws)
        for res in results:
            for r in (res.applycal_result_contline or []):
                st = flag_stage("hif_selfcal applycal", getattr(r, "summaries", None), "before", "applycal")
                st["ms"] = next((a.calto.vis for a in getattr(r, "applied", []) or []), None)
                stages.append(st)
        record["contfile_present"] = (work / "cont.dat").exists()    # line flagging is restored by hif_selfcal
    finally:
        try:
            task("h_save")()
        except Exception:
            pass
    record.update(applications=applications, application_problems=problems, flag_stages=stages)
    if options.get("native_diagnostics"):
        try:
            crops, errors, found = save_native(work, Path(regen["observed_ms"]).parents[2] / "native" /
                                               f"{Path(regen['observed_ms']).parent.name}__{safe(recipe)}.npz")
            record.update(native_crops=crops, native_crops_errors=errors, native_images_found=found)
        except Exception:
            record["native_crops"] = None
            record["native_crops_error"] = traceback.format_exc()[-1500:]
    else:
        record["native_diagnostics"] = "disabled"
    if solve_log.exists():
        record["solve_models"] = [json.loads(l) for l in solve_log.read_text().splitlines() if l.strip()]
    record["automask_log"] = automask_log()
    record["mask_usage"] = mask_usage(automask_log(pattern="usemask").get("lines", []))
    if masking == "center" and (not record["mask_usage"].get("user") or record["mask_usage"].get("auto-multithresh")):
        record["center_mask_fallback"] = True    # requested user mask did not (only) reach tclean: labelled
    weblogs = sorted(work.glob("pipeline-*"))
    if weblogs:
        record["weblog"] = str(weblogs[-1])

    decision = decide_b(applications, problems, stages, flagging)
    record.update(decision["record"])
    if decision["split"] is None:
        return record
    vis, column = decision["split"]
    vis = Path(vis) if vis else inp
    vis = vis if vis.is_absolute() else work / vis
    record["output_from"] = f"{vis.name}:{column}"
    out = work / "out.ms"
    split(vis=str(vis), outputvis=str(out), datacolumn="corrected" if column == "CORRECTED_DATA" else "data",
          keepflags=True)
    record["output_ms"] = str(out)
    return record


def decide_b(applications, problems, stages, flagging):
    """Pure B decision from pipeline bookkeeping (no column-content comparison).

    Returns {'record': fields for recipe.json, 'split': None or (vis or None for the input MS, column)}.
    Reuse of the before metrics only with no recorded application, no stage that added flags or is unknown,
    and no applied table with calwt=True."""
    flags = [s for s in stages if s["status"] != "skipped"]
    unknown = [s for s in flags if s["status"] == "unknown"]
    added = any(s["status"] == "added" for s in flags)
    all_flagged = any(s.get("all_flagged") for s in flags)
    if problems or len({a["vis"] for a in applications}) > 1:
        return dict(split=None, record=dict(disposition="runtime_failure", reason=(
            "inconsistent calibration application records: " + "; ".join(problems or ["several MSs"]))))
    rec = {}
    weights = bool(applications) and any(a["any_calwt"] for a in applications)
    if weights:
        rec["weights_may_change"] = True
    if not flagging and added:
        rec["flagging_off_violated"] = True
    applied = bool(applications)
    column = applications[0]["registered_column"] if applied else "DATA"
    rec.update(correction_applied=dict(any=applied), disposition="applied" if applied else "not_applied",
               reason=None if applied else "hif_selfcal recorded no calibration application (see selfcal_result)")
    if all_flagged:
        rec.update(disposition="no_usable_output", reason="all output visibilities flagged (pipeline summary)")
        return dict(split=None, record=rec)
    if not applied and not added and not unknown and not weights:
        rec["evaluation_decision"] = dict(reuse=True, reason="no calibration applied and no flags changed")
        return dict(split=None, record=rec)
    # Dirty reference I_r(V0): the source's when flags/weights are known unchanged, else rebuilt dirty-only.
    rebuild = bool(added or unknown or weights)
    rec["evaluation_decision"] = dict(reuse=False, dirty_reference="rebuild" if rebuild else "reuse",
                                      reason=("flags added" if added else "flag bookkeeping unknown" if unknown
                                              else "weights may change" if weights
                                              else "calibration applied, flags unchanged"))
    return dict(split=(applications[0]["vis"] if applied else None, column), record=rec)


# ---------------------------------------------------------------- optional target autoflagging (B)

def autoflag_calls(corr_types, corrstring, tint, field, spw, intent="*TARGET*", settings=TARGET_AUTOFLAG):
    """The flagdata passes of the pipeline's target-vla mode (no cont.dat), in its order, for the correlations the MS
    has. Each pass: dict(name, polselect, args, calculate, extend), args without vis. A pass is skipped, as in
    checkflag.do_rfi_flag, when its correlation is neither in corr_types nor the parallel-hand string corrstring."""
    col = settings["datacolumn"]
    common = dict(field=field, scan="", intent=intent, spw=spw, combinescans=False, action="apply", display="",
                  extendflags=False, flagbackup=False)
    extend = dict(common, mode="extend", ntime="scan", extendpols=True, growaround=False, flagneartime=False,
                  flagnearfreq=False, savepars=False, **settings["extend"])

    def available(corr):
        pol = corr.split("_", 1)[1]
        return pol in corr_types or pol == corrstring
    passes = []
    for corr, scale in settings["rflag"]:
        if available(corr):
            passes.append(dict(name=f"rflag {corr}", polselect=corr.split("_", 1)[1], calculate=True, extend=extend,
                               args=dict(common, mode="rflag", correlation=corr, ntime="scan", datacolumn=col,
                                         winsize=3, timedevscale=scale, freqdevscale=scale, timedev="", freqdev="",
                                         savepars=False)))
    for corr, cutoff in settings["tfcrop"]:
        if available(corr):
            passes.append(dict(name=f"tfcrop {corr}", polselect=corr.split("_", 1)[1], calculate=False, extend=extend,
                               args=dict(common, mode="tfcrop", correlation=corr, ntime=tint, datacolumn=col,
                                         freqcutoff=cutoff, timecutoff=cutoff, freqfit="line", flagdimension="freq",
                                         savepars=False)))
    passes.append(dict(name="final rflag", polselect=None, calculate=False, extend=None,
                       args=dict(common, field="", spw="", mode="rflag", correlation="ABS_" + corrstring, ntime="scan",
                                 datacolumn=col, winsize=3, savepars=True, **settings["final_rflag"])))
    return passes


def baseline_flags(vis):
    """{(ant1, ant2): [flagged, total]} samples (correlation x channel x row, FLAG or FLAG_ROW) of the whole MS."""
    from casatools import table
    tb = table(); tb.open(str(vis))
    try:
        counts = {}
        for start in range(0, tb.nrows(), 4096):
            n = min(4096, tb.nrows() - start)
            f = tb.getcol("FLAG", startrow=start, nrow=n) | tb.getcol("FLAG_ROW", startrow=start, nrow=n)[None, None, :]
            per_row, size = f.sum(axis=(0, 1)), f.shape[0] * f.shape[1]
            for a1, a2, k in zip(tb.getcol("ANTENNA1", startrow=start, nrow=n), tb.getcol("ANTENNA2", startrow=start, nrow=n),
                                 per_row):
                c = counts.setdefault((int(a1), int(a2)), [0, 0])
                c[0] += int(k); c[1] += size
        return counts
    finally:
        tb.close()


def baseline_table(before, after):
    """Per antenna pair: samples available at the start of the autoflagger and samples it newly flagged."""
    out = []
    for key in sorted(before):
        (f0, total), (f1, total1) = before[key], after[key]
        if total1 != total or f1 < f0:
            raise ValueError(f"baseline {key}: sample count changed or flags removed")
        out.append(dict(ant1=key[0], ant2=key[1], available=total - f0, newly_flagged=f1 - f0))
    return out


def antenna_flag_split(baselines, antenna):
    """Newly flagged fraction on cross-correlation baselines touching `antenna` and on the other baselines (pooled
    samples). Scores flags against the injection afterwards; never used by the flagger."""
    if antenna is None or not baselines:
        return None
    out = {}
    for name, touch in (("touching", True), ("other", False)):
        sel = [b for b in baselines if b["ant1"] != b["ant2"] and (antenna in (b["ant1"], b["ant2"])) == touch]
        avail, new = sum(b["available"] for b in sel), sum(b["newly_flagged"] for b in sel)
        out[name] = dict(baselines=len(sel), available=avail, newly_flagged=new,
                         fraction=new / avail if avail else None)
    return out


def run_target_autoflag(ms, vis, settings=TARGET_AUTOFLAG):
    """CASA pipeline process: target-vla flagging on the working MS (ms: the pipeline's MeasurementSet domain object
    for vis). Returns the record: setting, actual calls, named before/after summaries, the flag stage and per-baseline
    counts. Flags are written to vis; the observed DATA column is the only data read."""
    from casatasks import flagdata
    from pipeline.hifv.heuristics import RflagDevHeuristic, mssel_valid
    field = ",".join(str(f.id) for f in ms.get_fields(intent="TARGET"))
    spw = ",".join(str(s.id) for s in ms.get_spectral_windows(science_windows_only=True))
    sci = {int(s) for s in spw.split(",") if s}
    pols = {p.id: p for p in ms.polarizations}       # by POLARIZATION row id: the list need not be indexable by it
    corr_types = sorted({c for dd in ms.data_descriptions if dd.spw.id in sci
                         for c in pols[dd.pol_id].corr_type_string})
    # = MeasurementSet.get_vla_corrstring() (parallel hands of the first data description's polarization), but with
    # the polarization looked up by id: the pipeline indexes the list by pol_id, which fails when they differ.
    first = pols[ms.data_descriptions[0].pol_id].corr_type_string if pols and ms.data_descriptions else []
    corrstring = ",".join(sorted(set(first).difference({"RL", "LR", "XY", "YX"})))
    tint = float(ms.get_integration_time_stats(stat_type="max"))
    selection = dict(field=field, scan="", intent="*TARGET*", spw=spw)
    record = dict(setting="on", settings=settings, selection=selection, correlations=corr_types,
                  parallel_hands=corrstring, integration_time_s=tint, calls=[])
    per_baseline_before = baseline_flags(vis)
    summaries = [dict(flag_summary(flagdata(vis=str(vis), mode="summary", name="before", **selection)) or {},
                      name="before")]
    for step in autoflag_calls(corr_types, corrstring, tint, field, spw, settings=settings):
        args = dict(step["args"])
        if step["polselect"] and not mssel_valid(str(vis), field=field, spw=spw, correlation=step["polselect"],
                                                 scan="", intent="*TARGET*"):
            record["calls"].append(dict(name=step["name"], skipped="null data selection (pipeline mssel_valid)"))
            continue
        entry = dict(name=step["name"])
        if step["calculate"]:
            report = flagdata(vis=str(vis), **dict(args, action="calculate"))
            if report is not None and report.get("nreport", 1) == 0:      # pipeline: null selection, no apply/extend
                record["calls"].append(dict(entry, calculate=args, skipped="null rflag selection (nreport 0)"))
                continue
            ftdev = None if report is None else RflagDevHeuristic(ms, ignore_sefd=False)(report["report0"])
            entry["calculate"] = dict(args, action="calculate")
            if ftdev is not None:
                args.update(timedev=ftdev["timedev"], freqdev=ftdev["freqdev"])
        flagdata(vis=str(vis), **args)
        entry["apply"] = args
        if step["extend"]:
            flagdata(vis=str(vis), **step["extend"])
            entry["extend"] = step["extend"]
        record["calls"].append(jsonable(entry))
    summaries.append(dict(flag_summary(flagdata(vis=str(vis), mode="summary", name="after", **selection)) or {},
                          name="after"))
    stage = dict(flag_stage(AUTOFLAG_STAGE, [s for s in summaries if "flagged" in s], "before", "after"),
                 ms=str(vis), commands=[c["name"] for c in record["calls"]])
    baselines = baseline_table(per_baseline_before, baseline_flags(vis))
    record.update(summaries=summaries, stage=stage, baselines=baselines,
                  baseline_totals_match_summary=bool(stage.get("before") and
                                                     sum(b["available"] for b in baselines) ==
                                                     stage["before"]["total"] - stage["before"]["flagged"] and
                                                     sum(b["newly_flagged"] for b in baselines) == stage.get("added")))
    return record


def flag_counts(rec):
    """Samples already flagged, newly flagged by the target autoflagger (and its fraction of the samples available at
    its start) and flagged afterward by hif_selfcal's applycal, from a B recipe record. None where not recorded."""
    stages = rec.get("flag_stages") or []
    af = next((s for s in stages if s.get("stage") == AUTOFLAG_STAGE), None)
    sc = [s for s in stages if s.get("stage") == "hif_selfcal applycal"]
    out = dict(target_autoflag="on" if af else "off", autoflag_status=af and af.get("status"), already_flagged=None,
               total=None, available=None, autoflag_new=None, autoflag_new_fraction=None,
               selfcal_new=None, selfcal_total=None, selfcal_status="not run" if not sc else None)
    if af and af.get("before"):
        b = af["before"]
        out.update(already_flagged=b["flagged"], total=b["total"], available=b["total"] - b["flagged"])
        if af.get("status") in ("added", "unchanged"):
            out["autoflag_new"] = af["added"]
            out["autoflag_new_fraction"] = af["added"] / out["available"] if out["available"] else None
    if sc:
        known = all(s.get("status") in ("added", "unchanged") for s in sc)
        out.update(selfcal_status="known" if known else "unknown",
                   selfcal_new=sum(s["added"] for s in sc) if known else None,
                   selfcal_total=sum(s["after"]["total"] for s in sc) if known else None)
    return out


NATIVE = ("dirty.image.tt0", "initial.image.tt0", "initial.residual.tt0", "initial.psf.tt0", "initial.mask",
          "final.image.tt0", "final.mask")


def save_native(work, target, half=128):
    """Central crops of hif_selfcal's own images (secondary diagnostics), plus whole-image stats.

    One failing image never discards the others. Returns (path or None, per-image errors, candidates found)."""
    from casatools import image
    arrays, meta, errors = {}, {}, {}
    # hif_selfcal's own images (sc_workdir_*, any depth). Regcal pipeline products (oussid.*) are not wanted.
    candidates = sorted(p for p in work.rglob("*") if p.is_dir() and p.name.rsplit("_", 1)[-1] in NATIVE
                        and not p.name.startswith("oussid"))
    for path in candidates:
        key = path.name.rsplit("_", 1)[-1]
        if key in arrays:
            continue
        ia = image()
        try:
            ia.open(str(path))
            shape = [int(x) for x in ia.shape()]            # plain ints: casatools rejects numpy ints in blc/trc
            cx, cy = shape[0] // 2, shape[1] // 2
            rest = [0] * (len(shape) - 2)
            blc = [max(0, cx - half), max(0, cy - half)] + rest
            trc = [min(shape[0] - 1, cx + half - 1), min(shape[1] - 1, cy + half - 1)] + rest
            arrays[key] = np.squeeze(np.asarray(ia.getchunk(blc=blc, trc=trc), float)).T.astype(np.float32)
            stats = ia.statistics(verbose=False)
            cell = ia.coordsys().increment()["numeric"][:2]
            info = dict(path=str(path.relative_to(work)), shape=shape,
                        cell_arcsec=[float(abs(c)) * 206264.806 for c in cell],
                        full_max=float(stats["max"][0]), full_min=float(stats["min"][0]),
                        full_sum=float(stats["sum"][0]), full_rms=float(stats["rms"][0]))
            try:
                beam = ia.restoringbeam() if key.endswith("image.tt0") else {}
                if beam and "major" in beam:
                    info["beam_arcsec"] = [float(beam["major"]["value"]), float(beam["minor"]["value"])]
            except Exception:
                pass
            meta[key] = info
        except Exception as exc:
            errors[key] = f"{path.name}: {type(exc).__name__}: {exc}"[:500]
        finally:
            ia.close()
    found = [str(p.relative_to(work)) for p in candidates]
    if not arrays:
        return None, errors, found
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, meta=json.dumps(meta), **{k.replace(".", "_"): v for k, v in arrays.items()})
    return str(target), errors, found


def automask_log(limit=200, pattern=None):
    """auto-multithresh lines from the CASA log (sidelobe level, thresholds), which stdout does not carry."""
    try:
        from casatasks import casalog
        path = Path(casalog.logfile())
        keep = (lambda l: pattern in l) if pattern else (
            lambda l: "SDMaskHandler" in l or "idelobe" in l or "noise threshold" in l.lower())
        lines = [l.strip() for l in path.read_text(errors="replace").splitlines() if keep(l)]
        return dict(logfile=str(path), lines=[l[-300:] for l in lines[-limit:]])
    except Exception as exc:
        return dict(error=f"{type(exc).__name__}: {exc}")


def jsonable(x, depth=8):
    """Nested JSON-safe copy (dicts, lists, scalars, numpy scalars); anything else becomes its short repr."""
    if isinstance(x, (str, bool, type(None))):
        return x
    if isinstance(x, (int, float, np.integer, np.floating)):
        x = x.item() if hasattr(x, "item") else x
        return x if not isinstance(x, float) or np.isfinite(x) else str(x)
    if depth <= 0:
        return repr(x)[:200]
    if isinstance(x, dict):
        return {str(k): jsonable(v, depth - 1) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v, depth - 1) for v in x]
    if isinstance(x, np.ndarray) and x.size <= 100:
        return jsonable(x.tolist(), depth - 1)
    return repr(x)[:200]


def summarize_selfcal(result):
    """JSON-safe hif_selfcal targets, including the nested sc_lib decisions (Stop_Reason, SC_success,
    final_solint, per-MS/per-interval Pass and Fail_Reason, S/N, RMS, beam), kept before work cleanup."""
    out = dict(type=type(result).__name__)
    items = result if isinstance(result, (list, tuple)) else getattr(result, "results", None) or [result]
    targets = []
    for r in items:
        for t in (getattr(r, "targets", None) or []):
            if isinstance(t, dict):
                targets.append(jsonable(t))
    out["targets"] = targets
    out["repr"] = repr(result)[:2000]
    return out


def casa_image(output, case_id, label, ms, dirty_reference="auto"):
    """CASA: unchanged matched-v2 evaluation imaging of one MS, plus the noiseless dirty reference I_r(V0).

    dirty_reference: reuse (flags/weights known unchanged from pipeline bookkeeping, B), rebuild (changed or
    unknown, B) or auto (A: compare the FLAG/WEIGHT columns with V0). A rebuilt reference is dirty-only imaging
    (niter 0) of V0 with the output's flags and weights on the same evaluation grid."""
    from scripts.recovery_products import recovery_products
    output = output.resolve()
    p, source_run, source_plan, prepared, c, source, config = case_context(output, case_id)
    from scripts.create_dataset_v2 import original_flux_spec
    from scripts import create_dataset_v1 as g
    _, _, sigma = g._noise_request(source)
    regen = json.loads((output / "work" / case_id / "regen.json").read_text())
    v = Path(regen["v_ms"])
    folder = source_run / "sources" / prepared["id"] / "recovery"
    scratch = output / "work" / case_id / f"img_{label}"
    shutil.rmtree(scratch, ignore_errors=True); scratch.mkdir(parents=True)
    os.chdir(scratch)
    complete, image_cell = recovery_products(output, folder, source, original_flux_spec(source, config)["sky"], sigma,
                                             prepared["settings_hash"], v)
    cell = output / "cases" / case_id / label
    if cell.exists():
        shutil.rmtree(cell)
    seed = source_plan["noise_seeds"][c["slot"]]
    image_cell(cell, Path(ms), c["a"], c["slot"], seed, metadata=dict(case=c, evaluated_ms=str(ms)),
               require_same_samples=False)
    if label == "before_repro":
        os.chdir(output)
        shutil.rmtree(scratch, ignore_errors=True)
        return
    if dirty_reference == "auto":
        changed = table_hash(v, FLAG_COLUMNS + WEIGHT_COLUMNS) != table_hash(ms, FLAG_COLUMNS + WEIGHT_COLUMNS)
    else:
        changed = dirty_reference == "rebuild"
    samples = dict(flags_or_weights_changed=changed, decided_by="column hashes" if dirty_reference == "auto"
                   else "pipeline bookkeeping", dirty_reference="source_noiseless")
    if changed:
        if not same_rows(v, ms):
            raise ValueError("Cannot rebuild the dirty reference: output rows do not match V0")
        from casatools import table
        ref = scratch / "reference.ms"
        shutil.copytree(ms, ref)
        a, b = table(), table()
        a.open(str(v)); b.open(str(ref), nomodify=False)
        try:                                       # same flags/weights/sampling, noiseless sky, no gains applied
            for start in range(0, a.nrows(), 4096):
                n = min(4096, a.nrows() - start)
                b.putcol("DATA", a.getcol("DATA", startrow=start, nrow=n), startrow=start, nrow=n)
        finally:
            a.close(); b.close()
        image_cell.dirty_only(cell / "dirty_reference", ref, metadata=dict(reference="I_r(V0)", niter=0))
        samples["dirty_reference"] = "recipe_flags_weights"
    write_json(cell / "samples.json", samples)
    os.chdir(output)                               # CASA aborts at exit if its cwd was deleted
    shutil.rmtree(scratch, ignore_errors=True)


# ---------------------------------------------------------------- report (ML)

CRITERIA_VERSION = "my-criteria-v3 (2026-11-12, blocked versus preserved)"   # [USER] supersedes v1 and the eC < 0.05 outcome
TOLERANCE = 0.05   # [USER] acceptable remaining gain damage: boundary = matched reference eC + 0.05 (absolute eC)
EPSILON = 0.005    # PROVISIONAL meaningful-change tolerance (not user-approved). Justify before scientific counts
CATEGORIES = ("preserved", "solved", "improved", "degraded", "blocked", "rejected", "unchanged")
ACCOUNTING = ("pending", "error", "unavailable")
EMPTY_MODEL = ("No regions found by aut", "is empty", "Empty model", "empty model")
LOW_SNR = ("SNR_too_low_for_solint inf_EB", "S/N too low")


def gain_mask(case):
    """Injected corruptions as the matched-v2 mask: 1 amplitude, 2 phase, 4 noise."""
    return (case["A"] != 1) + 2 * (case["phi_deg"] != 0) + 4 * (case["a"] != 1)


def _finite(x):
    return isinstance(x, (int, float)) and bool(np.isfinite(x))


def _evidence(rec):
    return "\n".join(rec.get("pipeline_notes", [])) + json.dumps(rec.get("selfcal_result", {}), default=str)


def decision_evidence(rec):
    """Read native stop/interval decisions first; logs supplement older result records."""
    libraries = [t.get("sc_lib", {}) for t in rec.get("selfcal_result", {}).get("targets", [])]
    stops, failures, finals = [], [], []
    judged = False
    rollback = False
    def visit(value):
        nonlocal judged
        if isinstance(value, dict):
            reason = str(value.get("Fail_Reason") or "")
            if reason and reason != "None":
                failures.append(reason)
            # Prerequisite failures are not evaluated gain trials.
            if value.get("Pass") is True or (value.get("Pass") is False and
                    any(x in reason for x in ("S/N decrease", "Beam", "beam", "RMS", "successful solints later"))):
                judged = True
            for v in value.values():
                visit(v)
        elif isinstance(value, list):
            for v in value:
                visit(v)
    for lib in libraries:
        if not isinstance(lib, dict):
            continue
        stop = str(lib.get("Stop_Reason") or "")
        if stop and stop != "None":
            stops.append(stop)
        final = str(lib.get("final_solint") or "")
        if final and final != "None":
            finals.append(final)
        rollback |= bool(lib.get("inf_EB_SNR_decrease")) and final == "None"
        visit(lib)
    notes = rec.get("pipeline_notes", [])
    judged |= any("Selfcal passed" in n or "REASON:" in n for n in notes)
    blocked = any(x in " ".join(stops) for x in ("Empty model", "Estimated_SNR_too_low", "No viable calibrator"))
    if not stops:
        blocked = any(x in "\n".join(notes) for x in EMPTY_MODEL + LOW_SNR)
    return dict(stops=list(dict.fromkeys(stops)), failures=list(dict.fromkeys(failures)),
                finals=list(dict.fromkeys(finals)), judged=judged, blocked=blocked, rollback=rollback)


def pipeline_action(rec):
    """Application and prerequisite status, independent of injected truth or metric quality."""
    d = rec.get("disposition")
    if d in ("runtime_failure", "unsupported"):
        return "Error"
    if d == "applied" or (d == "no_usable_output" and (rec.get("correction_applied") or {}).get("any")):
        return "Applied"
    if d == "no_valid_solutions":
        return "Left unchanged"  # solver attempted, but produced no usable correction
    if d == "not_applied":
        evidence = decision_evidence(rec)
        if evidence["blocked"] and not evidence["judged"]:
            return "Could not start"
        return "Left unchanged" if evidence["judged"] else "Unknown"
    return "Unknown"


def matched_reference(source_plan, case_id, eC_of):
    """Archived eC of the same source case with amplitude and phase injections removed (same slot, noise seed and
    noise multiplier): the nominal-noise control for gain-only cases, the matched noise-only case otherwise."""
    rows = {r["case"]: r for r in source_plan["rows"]}
    params = {c["id"]: c for c in source_plan["cases"]}
    row = rows[case_id]
    want = row["mask"] & 4
    if want == row["mask"]:
        ref = row
    else:
        ref = next((r for r in source_plan["rows"] if r["slot"] == row["slot"] and r["mask"] == want and
                    r["recipe"] == (row["recipe"] if want else None)), None)
    if ref is None:
        return dict(status="unavailable", reason="no matched counterpart without gain injections in the source plan")
    a, b = params[case_id], params[ref["case"]]
    bad = [k for k in ("source", "slot", "noise_seed", "a") if a.get(k) != b.get(k)]
    if b["A"] != 1 or b["phi_deg"] != 0:
        bad.append("counterpart has gain injections")
    if bad:
        return dict(status="unavailable", reason=f"matched counterpart {ref['id']} differs: {', '.join(bad)}")
    eC = eC_of(ref["case"])
    if not _finite(eC):
        return dict(status="unavailable", reason=f"no archived eC for counterpart {ref['id']}")
    return dict(case=ref["case"], id=ref["id"], eC=float(eC))


def my_criteria(result, gain, reference):
    """[USER] 2026-11-11 My Criteria, applied in the design doc's precedence order. gain: amplitude or phase injected.
    Accounting states (error, unavailable) are not scientific categories; pending is assigned by the report."""
    rec, ev = result.get("recipe_record", {}), result.get("evaluation", {})
    action = pipeline_action(rec)
    out = dict(action=action, gain=bool(gain))
    if action == "Error" or ev.get("status") != "measured":
        return dict(out, category="error" if action == "Error" else "unavailable",
                    reason=str(ev.get("reason") or rec.get("reason") or ev.get("status"))[-300:])
    before, after = ev.get("before", {}).get("eC"), ev.get("after", {}).get("eC")
    if not (_finite(before) and _finite(after)):
        return dict(out, category="unavailable", reason="missing or nonfinite eC")
    if not _finite(reference.get("eC")):
        return dict(out, category="unavailable", reason=reference.get("reason", "no matched reference"))
    ref = reference["eC"]
    boundary, change = ref + TOLERANCE, before - after
    out.update(before=before, after=after, reference=ref, boundary=boundary, damage=before - ref,
               remaining=after - ref, reduction=change, nonpositive_damage=bool(gain and before - ref <= 0))
    if action == "Could not start":
        category = "blocked"
    elif change < -EPSILON:
        category = "degraded"
    elif before <= boundary and abs(change) <= EPSILON and action in ("Applied", "Left unchanged"):
        category = "preserved"
    elif gain and before > boundary and after <= boundary and change > EPSILON and action == "Applied":
        category = "solved"
    elif change > EPSILON:
        category = "improved"
    elif action == "Left unchanged":    # before > boundary, no meaningful change
        category = "rejected"
    elif action == "Applied":
        category = "unchanged"
    else:
        return dict(out, category="unavailable", reason="cannot distinguish rejected from unchanged")
    return dict(out, category=category)


# ---------------------------------------------------------------- v5 evaluation labels (report only)
# [USER] 2026-11-16 design doc "Requested v5 evaluation setup": one initial group per case fixed before processing
# (never from the outcome or a model), then independent Run, Recovery and Image dimensions and the Pipeline Result
# evaluation label derived from group + Recovery. Legacy My Criteria (v3) is kept only as historical metadata.

V5_VERSION = ("v5.1 (2026-11-18, initial groups/subgroups; Run, Recovery with Solved priority for Improvement expected, "
              "Image, Pipeline Result; recovery progress)")
SMALL_D = 0.01         # D below this amplifies progress >= 100x per eC unit: flagged in point details, never dropped
TOL_CHANGE = 0.05      # [USER] absolute eC: a recovery change counts only if |after - before| > this (strict)
TOL_REFERENCE = 0.05   # [USER] absolute eC: Solved if after <= reference + this; Small if 0 <= D <= this
TOL_IMAGE = 0.05       # [USER] relative RMS/SNR change counts only if > this (strict). Replaces the provisional 1%
ROUNDOFF = 1e-9        # float roundoff margin of the tolerance comparisons: e.g. 0.20 - 0.15 = 0.05000000000000002
                       # is AT the tolerance. Far below any reported precision; sign tests (D < 0) stay exact
EPSILON_RMS = EPSILON_SNR = TOL_IMAGE
GROUPS = ("improvement_expected", "no_improvement_expected")
SUBGROUPS = ("uncorrupted", "noise_only", "cancelling", "small")       # parent: no_improvement_expected
EXCEPTION = "exception"         # gain-only case with D < 0: unexpected, pending investigation (no parent group)
RECOVERY = ("solved", "improved", "similar", "degraded")
IMAGE = ("cleaner", "similar", "worse", "mixed")
RESULTS = ("success", "partial_success", "failure")
APPLICATION = ("applied", "blocked")
BLOCKED_REASONS = ("low_initial_snr", "solution_lowers_snr", "empty_model", "other", "reason_unknown")
ACCOUNTING_STATES = ("unavailable", "error", "unknown", "pending")      # never scientific outcomes
IMAGE_METRIC_VERSION = "restored-v1: annulus std/mean, peak in true-source ellipse (rho<=1), reference masks"


def check_tolerance(name, value):
    """Tolerances must be finite and nonnegative."""
    if not (_finite(value) and value >= 0):
        raise ValueError(f"{name} must be a finite nonnegative number, got {value!r}")
    return float(value)


def exceeds(x, tol):
    """x is beyond the tolerance (strict), with a value within ROUNDOFF of the tolerance counted as AT it."""
    return x > tol + ROUNDOFF


def initial_group(mask, before, reference, tol=TOL_REFERENCE):
    """Parent group and subgroup from injection metadata (mask: 1 amp, 2 phase, 4 noise; None = unknown), the
    archived eC before and the matched reference eC. D = before - reference is the signed joint gain damage."""
    D = float(before - reference) if _finite(before) and _finite(reference) else None
    out = dict(D=D, group_reason=None)
    if mask is None or mask not in range(8):
        return dict(out, group="unavailable", subgroup=None, group_reason="unknown injection metadata")
    if mask == 0:
        return dict(out, group="no_improvement_expected", subgroup="uncorrupted", group_reason="no injected corruption")
    if mask == 4:
        return dict(out, group="no_improvement_expected", subgroup="noise_only", group_reason="only noise injected")
    if D is None:
        return dict(out, group="unavailable", subgroup=None, group_reason="missing or nonfinite before/reference eC")
    if D < 0:
        if mask & 4:
            return dict(out, group="no_improvement_expected", subgroup="cancelling",
                        group_reason="noise + gains with negative joint gain damage")
        return dict(out, group=EXCEPTION, subgroup=None, group_reason="unexpected negative joint gain damage (gain only)")
    if not exceeds(D, tol):
        return dict(out, group="no_improvement_expected", subgroup="small", group_reason=f"0 <= D <= {tol}")
    return dict(out, group="improvement_expected", subgroup=None, group_reason=f"D > {tol}")


def _stop_texts(rec, evidence):
    notes = rec.get("pipeline_notes", [])
    return evidence["stops"] + evidence["failures"] + [n.split("REASON:", 1)[1].strip() for n in notes if "REASON:" in n]


def run_outcome(rec):
    """Run dimension: applied, or blocked with exactly one primary reason; error/unknown stay accounting states.
    Structured stop/interval records are read first (decision_evidence), log lines only supplement them."""
    action = pipeline_action(rec)
    evidence = decision_evidence(rec)
    texts = _stop_texts(rec, evidence)
    out = dict(stop_reasons=list(dict.fromkeys(texts)), blocked_reason=None)
    if action == "Applied":
        return dict(out, application="applied")
    if action in ("Error", "Unknown"):
        return dict(out, application=action.lower())
    joined = "\n".join(texts + ([] if evidence["stops"] else rec.get("pipeline_notes", [])))
    if action == "Could not start":          # prerequisite checks prevented correction trials
        reason = ("empty_model" if any(x in joined for x in EMPTY_MODEL) else
                  "low_initial_snr" if any(x in joined for x in ("Estimated_SNR_too_low",) + LOW_SNR) else
                  "other" if joined.strip() else "reason_unknown")
    else:                                    # Left unchanged: trials ran (or the solver failed), nothing retained
        reason = ("solution_lowers_snr" if any(x in joined for x in ("S/N decrease", "SNR decrease")) else
                  "other" if joined.strip() or rec.get("disposition") == "no_valid_solutions" else "reason_unknown")
    return dict(out, application="blocked", blocked_reason=reason)


def recovery_outcome(before, after, reference, tol_change=TOL_CHANGE, tol_ref=TOL_REFERENCE, group=None):
    """Recovery from change = after - before (positive = worse), independent of the Run decision.
    [USER] 2026-11-18 precedence: (1) Improvement expected AND remaining <= tol_ref -> Solved, whatever the size of
    the reduction (these cases start with D > tol_ref, so reaching the tolerance is the required repair);
    (2) Degraded; (3) Similar; (4) Improved; (5) Solved (meaningful reduction into tolerance, other groups).
    A meaningful reduction without a reference is Improved-versus-Solved unavailable."""
    if not (_finite(before) and _finite(after)):
        return dict(recovery="unavailable", recovery_reason="missing or nonfinite eC before/after", change=None,
                    remaining=None)
    change = float(after - before)
    remaining = float(after - reference) if _finite(reference) else None
    out = dict(change=change, remaining=remaining, recovery_reason=None)
    if group == "improvement_expected" and remaining is not None and not exceeds(remaining, tol_ref):
        return dict(out, recovery="solved")
    if exceeds(change, tol_change):
        return dict(out, recovery="degraded")
    if not exceeds(-change, tol_change):
        return dict(out, recovery="similar")
    if remaining is None:
        return dict(out, recovery="unavailable",
                    recovery_reason=f"eC reduced by {-change:.4f} but no matched reference (solved vs improved unknown)")
    return dict(out, recovery="improved" if exceeds(remaining, tol_ref) else "solved")


def recovery_progress(before, after, reference, tol_ref=TOL_REFERENCE):
    """Progress toward the matched reference: 100 (before - after) / (before - reference) = 100 (1 - remaining / D),
    defined only for D > 0 (0% unchanged, 100% after = reference, negative worse, >100% better than the reference;
    never clamped). required_pct: the progress at which remaining = tol_ref (the Solved cutoff, varies with D)."""
    if not (_finite(before) and _finite(after) and _finite(reference)):
        return dict(progress_status="missing", progress_pct=None, progress_required_pct=None)
    D = float(before - reference)
    if not D > 0:
        return dict(progress_status="not_applicable", progress_pct=None, progress_required_pct=None)
    return dict(progress_status="applicable", progress_pct=100 * (before - after) / D,
                progress_required_pct=100 * (1 - tol_ref / D), progress_small_D=D < SMALL_D)


def pipeline_result(group, recovery):
    """[USER] evaluation label (not the pipeline's own QA score) from the parent group and Recovery."""
    if recovery in ("pending", "error"):
        return recovery
    if group not in GROUPS or recovery not in RECOVERY:
        return "unavailable"
    if group == "improvement_expected":
        return {"solved": "success", "improved": "partial_success"}.get(recovery, "failure")
    return "failure" if recovery == "degraded" else "success"


def v5_labels(mask, before_archived, reference, result, finished=True, tol_change=TOL_CHANGE, tol_ref=TOL_REFERENCE):
    """All v5 labels of one case and recipe except Image. result: the QA result record, or None (pending if the case
    has not finished, error if it finished without a record)."""
    out = initial_group(mask, before_archived, reference, tol_ref)
    out.update(reference=reference if _finite(reference) else None)
    if result is None:
        state = "error" if finished else "pending"
        return dict(out, application=state, blocked_reason=None, stop_reasons=[], recovery=state,
                    recovery_reason="no result record", change=None, remaining=None, result=state,
                    eC_before=None, eC_after=None, **recovery_progress(None, None, None))
    out.update(run_outcome(result.get("recipe_record", {})))
    ev = result.get("evaluation") or {}
    before = (ev.get("before") or {}).get("eC") if ev.get("status") == "measured" else None
    after = (ev.get("after") or {}).get("eC") if ev.get("status") == "measured" else None
    if ev.get("status") == "measured":
        out.update(recovery_outcome(before, after, reference, tol_change, tol_ref, out["group"]))
    else:
        state = "error" if out["application"] == "error" else "unavailable"
        out.update(recovery=state, recovery_reason=str(ev.get("reason") or ev.get("status") or "no evaluation")[-300:],
                   change=None, remaining=None)
    return dict(out, result=pipeline_result(out["group"], out["recovery"]), eC_before=before, eC_after=after,
                **recovery_progress(before, after, reference, tol_ref))


def image_outcome(r_rms, r_snr, eps_rms=EPSILON_RMS, eps_snr=EPSILON_SNR):
    """Cleaner/Similar/Worse/Mixed from benefit-oriented fractional changes (positive = better for both); a change
    exactly at the tolerance is similar."""
    if not (_finite(r_rms) and _finite(r_snr)):
        return "unavailable"
    signs = [1 if exceeds(r, e) else -1 if exceeds(-r, e) else 0 for r, e in ((r_rms, eps_rms), (r_snr, eps_snr))]
    better, worse = 1 in signs, -1 in signs
    return "mixed" if better and worse else "cleaner" if better else "worse" if worse else "similar"


COMPARABLE_KEYS = ("BUNIT", "NAXIS1", "NAXIS2", "BMAJ", "BMIN", "BPA", "CDELT1", "CDELT2", "CRVAL1", "CRVAL2",
                   "CRPIX1", "CRPIX2")


def restored_metrics(path, masks):
    """Off-source RMS (population std over the fixed annulus), its mean, the peak in the true-source ellipse and
    peak SNR = (peak - mean) / RMS, from one restored CLEAN FITS image."""
    from astropy.io import fits
    with fits.open(path, memmap=False) as hdul:
        image = np.asarray(np.squeeze(hdul[0].data), np.float64)
        header = {k: hdul[0].header.get(k) for k in COMPARABLE_KEYS}
    annulus, source = masks["annulus"], masks["source"]
    if image.shape != annulus.shape:
        raise ValueError(f"image {image.shape} and reference masks {annulus.shape} differ")
    off = image[annulus & np.isfinite(image)]
    on = image[source & np.isfinite(image)]
    if off.size < 2 or not on.size:
        raise ValueError("no usable off-source or source pixels")
    mean, rms = float(off.mean()), float(np.sqrt(np.mean((off - off.mean()) ** 2)))
    if not (np.isfinite(rms) and rms > 0):
        raise ValueError("nonpositive or nonfinite RMS")
    peak = float(on.max())
    beam_px = (math.pi * header["BMAJ"] * header["BMIN"] / (4 * math.log(2)) / abs(header["CDELT1"] * header["CDELT2"])
               if all(_finite(header.get(k)) for k in ("BMAJ", "BMIN", "CDELT1", "CDELT2")) else None)
    return dict(rms=rms, mean=mean, peak=peak, snr=(peak - mean) / rms, off_pixels=int(off.size),
                source_pixels=int(on.size), off_beams=off.size / beam_px if beam_px else None, header=header)


NUMERIC_KEYS = COMPARABLE_KEYS[1:]                       # all but BUNIT


def comparability_problems(b, a):
    """Reasons the two restored images cannot be compared: required metadata missing/invalid on either side
    (missing on both is not a match), units not Jy/beam, or numeric metadata differing beyond rel 1e-6."""
    problems = []
    for name, h in (("before", b), ("after", a)):
        if str(h.get("BUNIT") or "").strip().lower().replace(" ", "") != "jy/beam":
            problems.append(f"{name} BUNIT {h.get('BUNIT')!r} is not Jy/beam")
        bad = [k for k in NUMERIC_KEYS if not _finite(h.get(k))]
        if bad:
            problems.append(f"{name} lacks valid {', '.join(bad)}")
        if _finite(h.get("BMAJ")) and _finite(h.get("BMIN")) and not (h["BMAJ"] > 0 and h["BMIN"] > 0):
            problems.append(f"{name} restoring beam is not positive")
    if problems:
        return problems
    diff = [k for k in NUMERIC_KEYS if not math.isclose(b[k], a[k], rel_tol=1e-6, abs_tol=1e-12)]
    return [f"metadata differs: {', '.join(diff)}"] if diff else []


def image_measure(before_path, after_path, masks):
    """Raw paired before/after restored-image metrics (no labels, so they can be cached independently of the
    tolerances), or image_reason when the pair cannot be measured or compared."""
    try:
        b, a = restored_metrics(before_path, masks), restored_metrics(after_path, masks)
    except Exception as exc:
        return dict(image_reason=str(exc)[:300], image_metric_version=IMAGE_METRIC_VERSION)
    problems = comparability_problems(b["header"], a["header"])
    if problems:
        return dict(image_reason="before/after images not comparable: " + "; ".join(problems),
                    image_metric_version=IMAGE_METRIC_VERSION)
    out = dict(rms_before=b["rms"], rms_after=a["rms"], mean_before=b["mean"], mean_after=a["mean"],
               peak_before=b["peak"], peak_after=a["peak"], snr_before=b["snr"], snr_after=a["snr"],
               r_rms=(b["rms"] - a["rms"]) / b["rms"], r_snr=(a["snr"] - b["snr"]) / b["snr"] if b["snr"] > 0 else None,
               off_pixels=b["off_pixels"], source_pixels=b["source_pixels"], off_beams=b["off_beams"],
               units=b["header"]["BUNIT"], image_metric_version=IMAGE_METRIC_VERSION, image_reason=None)
    bad = [w for w, x in (("before", b["snr"]), ("after", a["snr"])) if not (_finite(x) and x > 0)]
    if bad:
        out["image_reason"] = f"nonpositive or nonfinite SNR {', '.join(bad)}"
    return out


def image_label(raw, eps_rms=EPSILON_RMS, eps_snr=EPSILON_SNR):
    """Image outcome of raw metrics at the given tolerances (unavailable whenever raw carries a reason)."""
    label = "unavailable" if raw.get("image_reason") else image_outcome(raw.get("r_rms"), raw.get("r_snr"), eps_rms, eps_snr)
    return dict(raw, image=label, epsilon_rms=eps_rms, epsilon_snr=eps_snr)


def image_pair(before_path, after_path, masks, eps_rms=EPSILON_RMS, eps_snr=EPSILON_SNR):
    """Paired before/after restored-image metrics and the Image outcome, or unavailable with the reason."""
    return image_label(image_measure(before_path, after_path, masks), eps_rms, eps_snr)


BLOCKED_TEXT = dict(low_initial_snr="initial S/N checks prevented correction trials",
                    solution_lowers_snr="trials failed the S/N checks and no correction remains",
                    empty_model="the model/mask was empty", other="another stop reason",
                    reason_unknown="no stop reason recorded")


def describe(result, labels):
    """Plain-language Description: what was tried, skipped and why. Log-derived statements say so.
    labels: the case's v5 labels (application, blocked_reason, group, subgroup, recovery, D)."""
    rec = result.get("recipe_record", {})
    notes = rec.get("pipeline_notes", [])
    action, application = pipeline_action(rec), labels.get("application")
    reason = str(rec.get("reason") or "")
    parts = []
    evidence = decision_evidence(rec)
    if application == "applied":
        final = [n.split(":", 1)[1].strip() for n in notes if n.startswith("Final solint")]
        parts.append("Applied gain correction" + (f", final solint {final[-1]} (log)." if final else "."))
    elif application == "blocked":
        tried = "Tried self-calibration, no correction retained" if action == "Left unchanged" else "Could not start"
        if result.get("experiment") == "A" and action == "Left unchanged":
            tried = "No correction applied"
        parts.append(f"Blocked ({tried}): {BLOCKED_TEXT[labels['blocked_reason']]}.")
    elif application == "error":
        parts.append("Error: " + (reason.strip().splitlines() or ["unknown"])[-1][:200])
    else:
        parts.append(f"Outcome unknown ({rec.get('disposition')}). {reason[:200]}".strip())
    if evidence["stops"]:
        parts.append("Pipeline stop: " + "; ".join(evidence["stops"]) + ".")
    if evidence["finals"]:
        parts.append("Retained interval: " + ", ".join(evidence["finals"]) + ".")
    if evidence["rollback"]:
        parts.append("The provisional first interval reduced S/N and was revoked after no later interval succeeded.")
    if evidence["failures"]:
        parts.append("Interval decisions: " + "; ".join(evidence["failures"]) + ".")
    warnings = [n for n in notes if "QA execution failed" in n or "Template generation failed" in n]
    if warnings:
        parts.append("Pipeline QA-scoring warning (does not mean execution failed): " + warnings[0])
    tried = [n.split(":", 1)[1].strip() for n in notes if n.startswith("Starting with solint")]
    if tried and action != "Could not start":
        parts.append(f"First interval entered: {tried[0]} (log, not proof of a retained correction).")
    rejected = list(dict.fromkeys(n.split("REASON:", 1)[1].strip() for n in notes if "REASON:" in n))
    if rejected:
        parts.append("Rejected trial: " + "; ".join(rejected) + " (log).")
    for st in rec.get("flag_stages", []):
        if st.get("status") == "added":
            parts.append(f"{st['stage']} added flags ({100 * st['added'] / st['after']['total']:.2f}% of data).")
        elif st.get("status") == "unknown":
            parts.append(f"{st['stage']}: flag changes unknown ({st.get('reason')}).")
    if rec.get("flagging_off_violated"):
        parts.append("Flags were added although flagging was off.")
    if rec.get("center_mask_fallback"):
        parts.append("The requested central mask did not (only) reach tclean.")
    if result.get("evaluation", {}).get("evaluation_reused"):
        parts.append("Input left unchanged; archived metrics reused.")
    if labels.get("recovery") in ("solved", "improved") and application != "applied":
        parts.append("eC reduced without a retained gain correction (e.g. flagging), not a gain solution.")
    if labels.get("subgroup") == "noise_only" and labels.get("recovery") in ("solved", "improved"):
        parts.append("eC reduced although no gain errors were injected (thermal noise is not removed).")
    if labels.get("D") is not None and labels["D"] < 0:
        parts.append("Matched reference eC is above eC before (negative joint gain damage).")
    return " ".join(parts)


def report(output, eps_rms=EPSILON_RMS, eps_snr=EPSILON_SNR):
    """Report of one run: the comparison report (Tables 0-3 per configuration, then every case)."""
    from scripts.vla_pipeline_qa_compare import build
    build([output], output.resolve(), "report.html", eps_rms, eps_snr)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, required=True)
    st = ap.add_mutually_exclusive_group(required=True)
    st.add_argument("--plan", action="store_true")
    st.add_argument("--execute", action="store_true")
    st.add_argument("--report", action="store_true")
    ap.add_argument("--epsilon-rms", type=float, default=EPSILON_RMS,
                    help="--report: relative RMS change tolerance of the Image dimension (default 0.05 = 5%%)")
    ap.add_argument("--epsilon-snr", type=float, default=EPSILON_SNR,
                    help="--report: relative SNR change tolerance of the Image dimension (default 0.05 = 5%%)")
    st.add_argument("--unit", metavar="CASE", help=argparse.SUPPRESS)
    st.add_argument("--casa-regen", metavar="CASE", help=argparse.SUPPRESS)
    st.add_argument("--casa-recipe", nargs=2, metavar=("CASE", "RECIPE"), help=argparse.SUPPRESS)
    st.add_argument("--casa-image", nargs=4, metavar=("CASE", "LABEL", "MS", "DIRTY_REF"), help=argparse.SUPPRESS)
    st.add_argument("--probe-pipeline", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--source-run", type=Path,
                    help="A matched-v2 run folder, or a dataset manifest (e.g. runs/dataset-v2-220-test/manifest.json): "
                         "then the cases of its rows from every part; representative/controls pick N sources per part")
    ap.add_argument("--experiment", choices=("A", "B"))
    ap.add_argument("--recipes", nargs="*", help="Subset of recipe names (default: all of the experiment)")
    ap.add_argument("--cases", default="representative", help="all | representative | comma-separated case ids")
    ap.add_argument("--reproduce", default="none",
                    help="Cases whose committed before result is re-imaged and checked (same syntax as --cases, "
                         "default none)")
    ap.add_argument("--verify-regeneration", action="store_true",
                    help="Audit the regenerated case against the archived one (hashes, provenance, gain)")
    ap.add_argument("--native-diagnostics", action="store_true",
                    help="B: save central crops/statistics of hif_selfcal's own images (pilot diagnostics)")
    ap.add_argument("--selfcal-imsize", type=int, help="B: square internal self-cal image size N (hm_imsize)")
    ap.add_argument("--selfcal-masking", choices=("auto", "center"), default="auto",
                    help="B: hif_selfcal automasking, or a central circle of 6 reference beams (usermask)")
    ap.add_argument("--no-calonly-model-fix", action="store_true",
                    help="B: run flagging_off with the unmodified pipeline (no CLEAN model before calonly solves)")
    ap.add_argument("--keep-work", action="store_true", help="Keep work MSs and calibration tables for inspection")
    ap.add_argument("--pipeline-weblog", action="store_true",
                    help="B: render the pipeline HTML weblog after each task (off by default: not used, costs runtime)")
    ap.add_argument("--target-autoflag", choices=("off", "on"), default="off",
                    help="B, plan: run the pipeline's target-vla RFI flagging (target-only adaptation, DATA column) on "
                         "the working copy after import and the template stage, before hif_selfcal (default off)")
    ap.add_argument("--model", type=Path, help="Frozen ml.multitask output folder for exploratory predictions")
    ap.add_argument("--model-names", nargs="*", default=None)
    ap.add_argument("--parallel", type=int, default=1)
    a = ap.parse_args()
    if a.plan:
        if not a.source_run or not a.experiment:
            ap.error("--plan needs --source-run and --experiment")
        plan(a.output, a.source_run, a.experiment, a.recipes, a.cases, a.reproduce, a.model, a.model_names,
             a.verify_regeneration, a.native_diagnostics, a.selfcal_imsize, a.selfcal_masking,
             not a.no_calonly_model_fix, a.keep_work, a.pipeline_weblog, a.target_autoflag)
    elif a.execute:
        execute(a.output, a.parallel)
    elif a.report:
        report(a.output, a.epsilon_rms, a.epsilon_snr)
    elif a.unit:
        unit(a.output, a.unit)
    elif a.casa_regen:
        casa_regen(a.output, a.casa_regen)
    elif a.casa_recipe:
        casa_recipe(a.output, *a.casa_recipe)
    elif a.casa_image:
        casa_image(a.output, *a.casa_image)
    else:
        probe_pipeline(a.output.resolve())


if __name__ == "__main__":
    main()
