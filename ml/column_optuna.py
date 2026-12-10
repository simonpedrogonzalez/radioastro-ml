"""Search the v220 catalogue one column at a time. Use existing train/validation tables.

  bin/submit ml-cpu python -m ml.column_optuna
  bin/submit ml-cpu python -m ml.column_optuna --space pick4 --search-hours 5 \
      --output ml/runs/column-optuna-pick4-v220

--space pick4 only switches PICK4's own columns off; columns outside PICK4 stay out.
Allow nine hours for search, followed by three-seed confirmation. Rerun the same
command after an interruption. The chosen trials are frozen before confirmation.
"""
from __future__ import annotations

import argparse
import fcntl
import html
import json

import numpy as np
from optuna import TrialPruned
from optuna.trial import TrialState

from ml import feature_catalogue as fc
from ml import feature_optuna as fo
from ml import feature_selection_common as fs
from ml import fft_ablation as fa
from ml import fft_ablation_report as rep
from ml import fft_global_ablation as global_fft
from ml import image_feature_experiment as ife


OBJECTIVES = {"ec-j": ("eC", "J"), "f1": ("F1",), "f1-ec": ("F1", "eC")}


def finalists(study, metrics):
    """Keep the best of each objective and a balanced point, filling ties with other distinct masks."""
    complete = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
    if not complete:
        raise SystemExit("No trial finished. Increase --search-hours and rerun.")
    small_first = lambda t: (sum(t.params.values()), t.number)
    if len(metrics) == 1:
        ranked = sorted(complete, key=lambda t: (-t.value, *small_first(t)))
    else:
        front = study.best_trials
        sign = np.array([-1 if m == "F1" else 1 for m in metrics])
        xy = np.array([t.values for t in front]) * sign
        low = xy.min(axis=0)
        scale = np.ptp(xy, axis=0)
        scale[scale == 0] = 1
        def distance(t):
            return float(np.linalg.norm((np.asarray(t.values) * sign - low) / scale))
        ranked = [min(front, key=lambda t: (sign[i] * t.values[i], *small_first(t))) for i in range(2)]
        ranked += sorted(front, key=lambda t: (distance(t), *small_first(t)))
        ranked += sorted(complete, key=lambda t: (distance(t), *small_first(t)))
    numbers, seen = [], set()
    for t in ranked:
        mask = frozenset(n for n, on in t.params.items() if on)
        if mask not in seen:
            numbers.append(t.number)
            seen.add(mask)
        if len(numbers) == 3:
            break
    if "F1" not in metrics:
        detector = min(complete, key=lambda t: (-t.user_attrs["scores"]["F1"], *small_first(t)))
        if frozenset(n for n, on in detector.params.items() if on) not in seen:
            numbers.append(detector.number)
    return numbers


def search(runner, cat, columns, starts, hours, max_trials, metrics, all_columns=None):
    """Search unique input names. Overlapping catalogue units share the same switch.
    Columns in all_columns but not in columns are always excluded."""
    all_columns = columns if all_columns is None else all_columns
    identity = dict(protocol=1, provenance=runner.provenance, catalogue=fc.catalogue_hash(cat),
                    columns=columns, starts=starts, seeds=runner.seeds, objectives=metrics,
                    matrix=fa.matrix_hash(*cat.build(cat.definition(cat.units()))))
    directions = ["maximize" if m == "F1" else "minimize" for m in metrics]
    study = fo.study_for(runner.output / "optuna.journal", 20, identity, directions=directions)
    if study.user_attrs.get("finalists") is not None:
        return study
    for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study.tell(t.number, state=TrialState.FAIL)
    for cols in starts:
        on = set(cols)
        study.enqueue_trial({n: n in on for n in columns}, skip_if_exists=True)

    def objective(trial):
        selected = [n for n in columns if trial.suggest_categorical(n, [False, True])]
        if not selected:
            raise TrialPruned("No input columns selected")
        off = set(all_columns).difference(selected)
        cid = fs.set_id("T", selected)
        fitted = fs.ensure(runner, cat, cid, cat.units(), dict(stage="column search"), exclude=off)
        path = runner.output / "configs" / fitted / f"seed{runner.seeds[0]}" / "results.json"
        fit = json.loads(path.read_text())
        scores = dict(eC=fit["metrics"]["y_all"]["rmse"], J=fit["losses"]["J"],
                      F1=float(np.mean([fit["metrics"][k]["macro_f1"] for k in fs.KINDS])))
        trial.set_user_attr("scores", scores)
        return tuple(scores[m] for m in metrics)

    previous = study.get_trials(deepcopy=False, states=(TrialState.COMPLETE, TrialState.PRUNED))
    spent = sum(t.duration.total_seconds() for t in previous if t.duration is not None)
    remaining = max(0, hours * 3600 - spent)
    done = sum(t.state == TrialState.COMPLETE for t in previous)
    if remaining > 0 and done < max_trials:
        study.optimize(objective, n_trials=max_trials - done, timeout=remaining)
    study.set_user_attr("finalists", finalists(study, metrics))
    return study


def run(a, out):
    cfg, cat, prov, trials = fs.setup(a.config, out / "search", a.jobs, seeds=[42])
    pick, full = global_fft.saved_refs(ife._resolve(a.reference))
    references = {name: list(cat.build(d)[0]["feature_names"]) for name, d in
                  (("PICK4", pick), ("FULL", full))}
    all_columns = cat.columns(cat.units())
    ramp = cat.columns([global_fft.RAMP])
    p4 = references["PICK4"]
    if len(p4) != 99 or len(references["FULL"]) != 188 or len(ramp) != 6 or not set(ramp) <= set(p4):
        raise ValueError("The reconstructed PICK4, FULL or residual amplitude columns differ from the v220 reference")
    references["PICK4 minus amp"] = [n for n in p4 if n not in ramp]
    # Directly probe each amplitude share, then let TPE vary every column.
    probes = {f"PICK4 minus {share}": [n for n in p4 if n != share] for share in ramp}
    if a.space == "pick4":
        columns = p4
        starts = [p4, references["PICK4 minus amp"], *probes.values()]
    else:
        columns = all_columns
        starts = [*references.values(), *probes.values()]
    metrics = OBJECTIVES[a.objective]
    study = search(trials, cat, columns, starts, a.search_hours, a.max_trials, metrics, all_columns)
    by_number = {t.number: t for t in study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))}
    sets = dict(references)
    for number in study.user_attrs["finalists"]:
        sets[f"Trial {number}"] = [n for n in columns if by_number[number].params[n]]

    confirm = fa.Runner(out, cat, cfg["confirm_seeds"], a.jobs, prov)
    for name, selected in sets.items():
        fs.ensure(confirm, cat, name, cat.units(), dict(stage="confirmation", change=name),
                  exclude=set(all_columns).difference(selected))
    scores = fs.Scores(confirm, cat.val, cfg["bootstrap"], cfg["margin"], cfg["bins"])
    ranked = sorted(sets, key=lambda cid: -scores.load(cid)["point"]["f1_mean"])
    rows = [[name, str(len(sets[name])), fs.fmt(scores.load(name)["point"]["f1_mean"]),
             fs.cell(scores.change(name, "PICK4", "f1_mean")) if name != "PICK4" else "reference",
             fs.cell(scores.change(name, "FULL", "f1_mean")) if name != "FULL" else "reference",
             ", ".join(html.escape(n) for n in ramp if n in sets[name]) or "none"] for name in ranked]
    trial_for = {frozenset(n for n in columns if t.params[n]): t for t in by_number.values()}
    probes_to_show = {"PICK4": p4, "PICK4 minus amp": references["PICK4 minus amp"], **probes}
    probe_rows = []
    for name, selected in probes_to_show.items():
        t = trial_for.get(frozenset(selected))
        if t is not None:
            probe_rows.append([html.escape(name), str(len(selected)), fs.fmt(t.user_attrs["scores"]["F1"]),
                               fs.fmt(t.user_attrs["scores"]["eC"]), fs.fmt(t.user_attrs["scores"]["J"])])
    sections = [("Classification on validation", rep.table(
        ["Set", "Columns", "Mean presence F1", "Change vs PICK4", "Change vs FULL", "Residual amplitude shares kept"], rows, 1)),
        ("The six amplitude shares in PICK4", "<p>One search seed (42). Each single-share row removes only the named "
         "column from the original PICK4.</p>" + rep.table(
             ["Set", "Columns", "Mean presence F1", "eC RMSE", "Joint loss"], probe_rows, 1)),
        ("Columns in each set", "".join(f"<details><summary>{name}</summary>"
                                        f"<p>{', '.join(html.escape(n) for n in cols)}</p></details>"
                                        for name, cols in sets.items()))]
    scope = (" (PICK4's own columns; columns outside PICK4 are never added)" if a.space == "pick4" else "")
    fs.report(out, "Optuna over individual columns" + (" within PICK4" if a.space == "pick4" else ""),
              f"<p>{len(by_number)} completed trials over "
              f"{len(columns)} independently selectable columns{scope}. Search objectives: {', '.join(metrics)} "
              f"(validation, seed 42). The finalists include the best observed mean presence F1. "
              f"Confirmation seeds: "
              f"{', '.join(map(str, confirm.seeds))}.</p>", scores, ranked, {n: n for n in ranked},
              "PICK4", sections, train_eC=fs.train_eC(cat))
    print(f"Report: {out / 'report.html'}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=global_fft.PRIMARY_CONFIG)
    ap.add_argument("--objective", default="ec-j", choices=OBJECTIVES,
                    help="ec-j repeats the grouped search objectives; F1 is the mean presence macro F1")
    ap.add_argument("--space", default="full", choices=("full", "pick4"),
                    help="full: every reduced FULL column; pick4: only remove PICK4 columns, never add others")
    ap.add_argument("--reference", default=f"{global_fft.SOURCE}/optuna/confirm")
    ap.add_argument("--output", default="ml/runs/column-optuna-v220")
    ap.add_argument("--search-hours", type=float, default=9)
    ap.add_argument("--max-trials", type=int, default=1000)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    if not (np.isfinite(a.search_hours) and a.search_hours > 0 and a.max_trials > 0 and a.jobs > 0):
        ap.error("search hours, max trials and jobs must be positive")
    out = ife._resolve(a.output)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            ap.error(f"another job is using {out}")
        run(a, out)


if __name__ == "__main__":
    main()
