"""Step 3 of feature selection (docs/feature_selection_plan.md §8): Optuna over the screened search units.

  python -m ml.feature_optuna --screen ml/runs/feature-selection-v220/screen.json \
      --output ml/runs/feature-selection-v220/optuna --jobs 8

Search: one include/exclude choice per search unit; fixed and forced units are always in. Each trial is one xgb_mlp
fit with the full protocol and ONE seed (trial_seed), objectives (validation eC RMSE, validation J), both minimised,
TPESampler(multivariate, group, seed 0). Queued first: every search unit on (the screened set), the Boruta-kept search
units, and none (fixed + forced). A trial repeating an earlier subset reuses that fit (Runner folder + matrix-hash
alias). The study lives in <output>/optuna.journal; rerunning continues it until `trials` trials are complete.

Confirmation (<output>/confirm, fresh seeds confirm_seeds): FULL (fixed + every candidate), SCREENED (FULL − dropped),
the Pareto points with the lowest eC, the lowest J and the balanced point (smallest min-max-scaled distance to the
front's ideal corner), then spread points (farthest from the picks so far; front first, then the next Pareto layer)
up to confirm_top distinct subsets, B (all22) and the config's matched baselines (e.g. INC, S, AP,
AP+E0+F). Starting trials also include each baseline's projection onto the search units, and each optuna.starts entry
({"baseline": name, "remove": [units]}: that baseline minus those units; queued only, not confirmed). The study's identity (data,
feature definitions, seeds, screen decisions, settings, starts) is stored in the journal and checked on resume.
Verdict per lead metric by fft_ablation_report.recommend with FULL as incumbent and B + the baselines as references:
a set is used if it is better than FULL (and B) on that metric with the other worsening at most the margin; otherwise
FULL is kept, and a smaller set replaces the choice when it is the same (interval within ±margin) on both eC and J.
The verdict names every other target on which a chosen set is worse than FULL (status worse, margin m).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import warnings

import numpy as np

from ml import feature_catalogue as fc
from ml import feature_selection_common as fs
from ml import fft_ablation as fa
from ml import fft_ablation_report as rep
from ml import image_feature_experiment as ife
from scripts.preprocessing.schema import atomic_write_json


TRIAL_ROWS = 30


def study_for(path, n_startup=10, identity=None, directions=("minimize", "minimize")):
    """The resumable study in `path`. identity (a JSON-able dict: data, feature definitions, seeds, screen decisions,
    search settings and starting points) is stored on creation and must match on every later load: a journal from a
    different experiment is refused instead of silently continued."""
    import optuna
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    warnings.filterwarnings("ignore", category=optuna.exceptions.ExperimentalWarning)
    sampler = optuna.samplers.TPESampler(multivariate=True, group=True, seed=0, n_startup_trials=n_startup)
    study = optuna.create_study(storage=JournalStorage(JournalFileBackend(str(path))), study_name="feature-selection",
                                directions=directions, sampler=sampler, load_if_exists=True)
    if identity is not None:
        h = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        stored = study.user_attrs.get("identity")
        if stored is None and not study.trials:
            study.set_user_attr("identity", h)
            study.set_user_attr("identity_detail", json.dumps(identity, sort_keys=True))
        elif stored != h:
            raise SystemExit(f"{path} belongs to a different experiment (data, features, seeds, screen or search "
                             "settings changed); use a fresh --output")
    return study


def scaled_distance(front):
    """Distance of each point to the front's ideal corner (min eC, min J) after min-max scaling each objective over
    the front (0 where an objective does not vary). Rank sums cannot pick a balanced point: on a two-objective Pareto
    front the eC rank and the J rank of every point sum to the same number."""
    ec, J = np.array([t["eC"] for t in front]), np.array([t["J"] for t in front])
    norm = lambda x: (x - x.min()) / (x.max() - x.min()) if x.max() > x.min() else np.zeros_like(x)
    return np.hypot(norm(ec), norm(J))


def picks(front, k, second=(), key=None):
    """Pareto points: lowest eC, lowest J, the balanced point (smallest scaled distance to the ideal corner); distinct
    subsets, <= k; ties -> fewer units, then trial number. Remaining slots (k > 3) are filled by spread: the front
    point farthest (min-max-scaled eC, J over front + second) from every pick so far, then the same over `second`
    (the next Pareto layer) once the front is used up. key(trial) says when two trials are the same set (default its
    unit set; run() passes the input columns, since overlapping units can give the same matrix)."""
    if not front:
        return []
    ec, J, d = np.array([t["eC"] for t in front]), np.array([t["J"] for t in front]), scaled_distance(front)
    order = lambda v: min(range(len(front)), key=lambda i: (v[i], front[i]["n_units"], front[i]["number"]))
    key = key or (lambda t: frozenset(t["units"]))
    out = []
    new = lambda t: not any(key(o) == key(t) for o in out)
    for i, why in ((order(ec), "lowest eC"), (order(J), "lowest J"), (order(d), "balanced")):
        t = front[i]
        if new(t):
            out.append(dict(t, why=[why]))
        else:
            next(o for o in out if key(o) == key(t))["why"].append(why)
    pool = list(front) + list(second)
    lo = np.array([min(t["eC"] for t in pool), min(t["J"] for t in pool)])
    span = np.array([max(t["eC"] for t in pool), max(t["J"] for t in pool)]) - lo
    span[span == 0] = 1
    xy = lambda t: (np.array([t["eC"], t["J"]]) - lo) / span
    for layer, why in ((front, "spread"), (second, "spread (2nd front)")):
        while len(out) < k:
            cand = [t for t in layer if new(t)]
            if not cand:
                break
            gap = lambda t: min(np.hypot(*(xy(t) - xy(o))) for o in out)
            out.append(dict(min(cand, key=lambda t: (-gap(t), t["n_units"], t["number"])), why=[why]))
    return out[:k]


def pareto(trials):
    keep = []
    for i, t in enumerate(trials):
        if not any((u["eC"] <= t["eC"] and u["J"] <= t["J"] and (u["eC"] < t["eC"] or u["J"] < t["J"]))
                   for j, u in enumerate(trials) if j != i):
            keep.append(t)
    return keep


def pareto_plot(trials, front, confirm, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter([t["eC"] for t in trials], [t["J"] for t in trials], s=14, color="#9aa7ae", label="trial (1 seed)")
    f = sorted(front, key=lambda t: t["eC"])
    ax.plot([t["eC"] for t in f], [t["J"] for t in f], "o-", color="#2a78d6", ms=5, label="Pareto front")
    for name, t in confirm.items():
        ax.scatter([t["eC"]], [t["J"]], s=70, facecolors="none", edgecolors="#eb6834", lw=1.6)
        ax.annotate(name, (t["eC"], t["J"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel="validation eC RMSE (trial seed)", ylabel="validation J (trial seed)",
           title="Optuna trials: both objectives minimised")
    ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def trial_inputs(runner, cid):
    """Model inputs of a trial's set: from this run's registry, else from its saved config.json (report-only runs do
    not rebuild the trial registry); None if neither has it."""
    if cid in runner.registry:
        return runner.registry[cid]["n_features"]
    f = runner.output / "configs" / cid / "config.json"
    return json.loads(f.read_text()).get("n_features") if f.exists() else None


def run(a):
    cfg = fc.load_config(a.config)
    scr = json.loads(ife._resolve(a.screen).read_text())
    if scr["config"] != cfg["path"] and not a.allow_other_config:
        raise SystemExit(f"screen.json was made with config {scr['config']}, not {cfg['path']} (--allow-other-config)")
    opt = cfg["optuna"]
    out = ife._resolve(a.output)
    _, cat, prov, trial_runner = fs.setup(a.config, out / "trials", a.jobs, seeds=[cfg["trial_seed"]],
                                          fit=not a.report_only)
    if scr["fixed"] != cat.fixed or set(scr["forced"] + scr["search"] + scr["dropped"]) != set(cat.candidates):
        raise SystemExit("screen.json units differ from the config's fixed/candidate units")
    base = cat.fixed + scr["forced"]
    search = scr["search"]
    boruta = json.loads((ife._resolve(scr["boruta"]) / "boruta.json").read_text())
    trials = []

    def evaluate(units, number=None):
        cid = fs.set_id("T", units)
        got = fs.ensure(trial_runner, cat, cid, units, dict(stage="optuna", change=f"trial {number}"))
        if got is None:
            return None
        m = fa.stage_means(trial_runner.output, trial_runner.registry, [cid], trial_runner.seeds, cat.val)[cid]
        return cid, m

    baselines = fs.baselines(cfg, cat)
    extra = {}                                            # optuna.starts: a baseline minus some units (start only)
    for name, s in opt.get("starts", {}).items():
        b = baselines.get(s["baseline"])
        if b is None or not set(s["remove"]) <= set(b):
            raise SystemExit(f"optuna start {name}: needs a config baseline containing every unit in 'remove'")
        extra[name] = [u for u in b if u not in s["remove"]]
    starts = [{u: True for u in search}, {u: bool(boruta["kept"].get(u, True)) for u in search},
              {u: False for u in search}] + [{u: u in b for u in search}
                                             for b in [*baselines.values(), *extra.values()]]
    identity = dict(provenance=prov, catalogue=fc.catalogue_hash(cat), trial_seed=cfg["trial_seed"],
                    fixed=cat.fixed, forced=scr["forced"], search=search, startup=opt.get("startup", 10),
                    starts=starts, objectives=["eC_rmse", "J"])
    if search:
        study = study_for(out / "optuna.journal", opt.get("startup", 10), identity)
        if not study.trials:
            for start in starts:
                study.enqueue_trial(start, skip_if_exists=True)
        done = len([t for t in study.trials if t.state.name == "COMPLETE"])
        if not a.report_only:
            from optuna.trial import TrialState
            for t in study.trials:                                    # trials interrupted by a crash: mark failed
                if t.state == TrialState.RUNNING:
                    study.tell(t.number, state=TrialState.FAIL)

            def objective(trial):
                units = base + [u for u in search if trial.suggest_categorical(u, [True, False])]
                cid, m = evaluate(units, trial.number)
                trial.set_user_attr("cid", cid)
                trial.set_user_attr("units", units)
                return m["eC"], m["J"]
            if opt["trials"] > done:
                study.optimize(objective, n_trials=opt["trials"] - done)
        for t in study.trials:
            if t.state.name == "COMPLETE":
                trials.append(dict(number=t.number, eC=t.values[0], J=t.values[1], cid=t.user_attrs["cid"],
                                   units=t.user_attrs["units"], n_units=len(t.user_attrs["units"]),
                                   n_inputs=trial_inputs(trial_runner, t.user_attrs["cid"])))
    else:
        got = evaluate(base, 0)
        if got:
            trials.append(dict(number=0, eC=got[1]["eC"], J=got[1]["J"], cid=got[0], units=base, n_units=len(base),
                               n_inputs=trial_runner.registry[got[0]]["n_features"]))
    if not trials:
        raise SystemExit("No complete trial (run without --report-only)")
    front = pareto(trials)
    chosen = picks(front, opt["confirm_top"], pareto([t for t in trials if t["number"] not in {f["number"] for f in front}]),
                   key=lambda t: frozenset(cat.columns(t["units"])))
    # ---- confirmation with fresh seeds
    _, _, _, conf = fs.setup(a.config, out / "confirm", a.jobs, seeds=cfg["confirm_seeds"], fit=not a.report_only)
    sets = [("FULL", cat.fixed + cat.candidates, "fixed + every candidate"),
            ("SCREENED", base + search, "FULL − screen drops (fixed + forced + every search unit)")]
    sets += [(f"PICK{i + 1}", p["units"], f"Optuna trial {p['number']}: {', '.join(p['why'])}") for i, p in enumerate(chosen)]
    if fs.has_base(cat):
        sets.append(("B", [fc.BASE], "all22 only"))
    sets += [(name, units, f"matched baseline {name} (config baselines)") for name, units in baselines.items()]
    ids = []
    for i, (cid, units, change) in enumerate(sets):
        if fs.ensure(conf, cat, cid, units, dict(stage="confirm", change=change), len(sets) - i - 1):
            ids.append(cid)
    labels = {c: c for c in ids}
    labels["B"] = "B (all22)"
    if "FULL" not in ids:
        raise SystemExit("FULL is not fitted in the confirmation (run without --report-only)")
    an = rep.Analysis(rep.load_scores(conf.output, conf.registry, ids, conf.seeds, cat.val), cat.val,
                      cfg["bootstrap"], cfg["margin"])
    total = {c: conf.registry[c]["n_features"] for c in ids}
    complete = all(c in ids for c, _, _ in sets)
    refs = [c for c in ["B", *baselines] if c in ids]
    rec = rep.recommend(an, ids, total, refs, "FULL", cfg["margin"]) if complete else None
    if rec is None:
        verdict = "pending: not every confirmation set is fitted"
    elif rec["eC"]["use"] == rec["J"]["use"]:
        u = rec["eC"]["use"]
        verdict = "keep FULL" if u == "FULL" else f"use {u}"
    else:
        verdict = f"inconclusive: eC chooses {rec['eC']['use']}, J chooses {rec['J']['use']}"
    sc = fs.Scores(conf, cat.val, cfg["bootstrap"], cfg["margin"], cfg.get("bins", 10))
    flags = {}
    for u in dict.fromkeys(rec[k]["use"] for k in ("eC", "J")) if rec else ():
        if u != "FULL":
            flags[u] = [fs.LABEL[k] for k, _, _ in fs.METRICS if sc.change(u, "FULL", k)["status"] == "worse"]
            if flags[u]:
                verdict += f" (⚠ {u} is worse than FULL on {', '.join(flags[u])})"
    # ---- report
    (conf.output / "assets").mkdir(exist_ok=True)
    pts = {p: next(t for t in trials if set(t["units"]) == set(u)) for p, u, _ in sets
           if any(set(t["units"]) == set(u) for t in trials)}
    pareto_plot(trials, front, pts, conf.output / "assets" / "pareto.png")
    dist = scaled_distance(trials)
    best = [trials[i] for i in sorted(range(len(trials)), key=lambda i: (dist[i], trials[i]["number"]))]
    best = best[:max(1, len(trials) // 10)]
    freq = [[f"<code>{html.escape(u)}</code>", f"{sum(u in t['units'] for t in best)}/{len(best)}",
             f"{sum(u in t['units'] for t in trials)}/{len(trials)}"] for u in search]
    set_rows = [[f"<b>{c}</b>", html.escape(ch), str(conf.registry.get(fs.safe(c), {}).get("n_features", "—")),
                 fs.units_list([x for x in u if x not in cat.fixed], cat)] for c, u, ch in sets]
    rec_html = ("<p>Pending.</p>" if rec is None else
                "<ul class='answer'>" + "".join(f"<li><b>{k}</b>: {rec[k]['text']}</li>" for k in ("eC", "J")) + "</ul>")
    intro = (f"<p><b>Verdict: {html.escape(verdict)}.</b> {len(trials)} complete trials (seed {cfg['trial_seed']}) over "
             f"{len(search)} search units; fixed {fs.units_list(cat.fixed, cat)}, forced in "
             f"{fs.units_list(scr['forced'], cat)}, dropped by the screen {fs.units_list(scr['dropped'], cat)}. "
             f"Confirmation refits with fresh seeds {', '.join(map(str, conf.seeds))}.</p>")
    on_front = {t["number"] for t in front}
    picked = {p["number"]: f"PICK{i + 1}" for i, p in enumerate(chosen)}
    rank_J = {t["number"]: i + 1 for i, t in enumerate(sorted(trials, key=lambda t: (t["J"], t["number"])))}
    by_eC = sorted(trials, key=lambda t: (t["eC"], t["J"], t["number"]))
    with open(conf.output / "trials_leaderboard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank_eC", "rank_J", "trial", "eC", "J", "n_inputs", "pareto", "pick", "search_units_on", "set_id"])
        for i, t in enumerate(by_eC, 1):
            w.writerow([i, rank_J[t["number"]], t["number"], t["eC"], t["J"], t["n_inputs"], t["number"] in on_front,
                        picked.get(t["number"], ""), " ".join(u for u in search if u in t["units"]), t["cid"]])
    trial_rows = [[str(i), str(rank_J[t["number"]]), f"<b>{t['number']}</b>", fs.fmt(t["eC"]), fs.fmt(t["J"]),
                   str(t["n_inputs"]), ("Pareto" if t["number"] in on_front else "")
                   + (f" <b>{picked[t['number']]}</b>" if t["number"] in picked else ""),
                   fs.units_list([u for u in search if u in t["units"]], cat)]
                  for i, t in enumerate(by_eC[:TRIAL_ROWS], 1)]
    trial_lead = (f"<p class='note'>The {min(TRIAL_ROWS, len(trials))} trials with the lowest eC RMSE of {len(trials)} "
                  f"(one seed, {cfg['trial_seed']}; noisier than the confirmed sets above). Every trial is in "
                  "trials_leaderboard.csv.</p>" + rep.table(["rank eC", "rank J", "Trial", "eC RMSE", "J", "Inputs",
                                                             "Front / pick", "Search units on"], trial_rows, 3))
    sections = [("Recommendation (fft_ablation_report.recommend; incumbent FULL)", rec_html),
                ("Trials leaderboard (one seed)", trial_lead),
                ("Confirmed sets", rep.table(["Set", "What", "Inputs", "Units beyond the fixed ones"], set_rows, 1)),
                ("Search", "<img src='assets/pareto.png'>" + rep.table(
                    ["Search unit", f"in the {len(best)} trials closest to the ideal corner", "in all trials"], freq, 1))]
    pick_ids = [c for c, _, _ in sets if c.startswith("PICK")]
    fs.report(conf.output, "Feature selection 3: Optuna", intro, sc, ids, labels, "FULL", sections,
              train_eC=fs.train_eC(cat), plot_groups=[
                  ("Optuna picks against FULL", ["FULL", *pick_ids]),
                  ("References against FULL", ["FULL", "SCREENED", "B", *baselines])])
    atomic_write_json(out / "summary.json", dict(
        verdict=verdict, other_targets_worse=flags, trials=trials, pareto=[t["number"] for t in front], picks=chosen,
        sets={c: u for c, u, _ in sets}, recommendation=None if rec is None else
        {k: dict(use=rec[k]["use"], winner=rec[k]["winner"]) for k in ("eC", "J")}, screen=str(a.screen)))
    print("Verdict:", verdict, "\nOptuna report:", conf.output / "report.html", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=fc.CONFIG)
    ap.add_argument("--screen", required=True, help="ml.feature_screen output (screen.json)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--allow-other-config", action="store_true")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
