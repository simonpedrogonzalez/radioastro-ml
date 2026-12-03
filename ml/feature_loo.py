"""Step 2 of feature selection (docs/feature_selection_plan.md §6): leave one unit out of FULL.

  python -m ml.feature_loo --output ml/runs/feature-selection-v220/loo --jobs 8

Fits (xgb_mlp, 3 seeds): FULL (fixed + every candidate), FULL − u for every candidate u, and FULL − cluster for every
cluster of >= 2 correlated candidates (max |Spearman ρ| > corr; one-at-a-time removal hides a unit whose information a
correlated unit carries), and the config's matched baselines (e.g. INC, S, AP, AP+E0+F) for reference. A removal
that leaves the input matrix unchanged (every column shared with another selected
unit) is recorded as an alias of FULL. B (all22 only) is fitted for context.

Labels from the change of FULL − u against FULL (paired source bootstrap, margin m):
  needed     removal makes eC RMSE or J worse (change >= m, interval above 0) and neither better
  harmful    removal makes eC RMSE or J better (change <= −m, interval below 0) and neither worse
  trade-off  removal makes one better and the other worse (searched by Optuna, never forced or dropped)
  neutral    everything else
Other targets do not set the label; every one is shown, and a loss beyond the margin is flagged.
"""
from __future__ import annotations

import argparse
import html

import numpy as np

from ml import feature_catalogue as fc
from ml import feature_selection_common as fs
from ml import fft_ablation_report as rep
from scripts.preprocessing.schema import atomic_write_json


BADGE = {"needed": "worse", "harmful": "better", "neutral": "same", "trade-off": "Trade-off"}


def label(sc, cid, ref="FULL"):
    """(label, {metric: change of removing}) — change expressed as the removal's improvement."""
    ch = {k: sc.change(cid, ref, k) for k, _, _ in fs.METRICS}
    worse = [k for k in ("eC", "J") if ch[k]["status"] == "worse"]
    better = [k for k in ("eC", "J") if ch[k]["status"] == "better"]
    if worse and better:
        return "trade-off", ch
    if worse:
        return "needed", ch
    if better:
        return "harmful", ch
    return "neutral", ch


def run(a):
    cfg, cat, prov, runner = fs.setup(a.config, a.output, a.jobs, fit=not a.report_only)
    fixed, cands = cat.fixed, cat.candidates
    full = fixed + cands
    M = cat.unit_correlation(cands) if len(cands) > 1 else np.zeros((1, 1))
    cl = fc.clusters(M, cands, cfg["corr"])
    todo = [("FULL", full, "fixed + every candidate", None)]
    todo += [(f"FULL - {u}", [x for x in full if x != u], f"FULL without {u}", [u]) for u in cands]
    todo += [(f"FULL - cluster{i + 1}", [x for x in full if x not in c], f"FULL without cluster {', '.join(c)}", c)
             for i, c in enumerate(cl)]
    if fs.has_base(cat):
        todo.append(("B", [fc.BASE], "all22 only", None))
    todo += [(n, u, f"matched baseline {n} (config baselines)", None) for n, u in fs.baselines(cfg, cat).items()]
    ids, removed = [], {}
    for i, (cid, units, change, rm) in enumerate(todo):
        got = fs.ensure(runner, cat, cid, units, dict(stage="loo", change=change, removed=rm), len(todo) - i - 1)
        if got:
            ids.append(fs.safe(cid))
            if rm:
                removed[fs.safe(cid)] = rm
    if "FULL" not in ids:
        raise SystemExit("FULL is not fitted (run without --report-only)")
    sc = fs.Scores(runner, cat.val, cfg["bootstrap"], cfg["margin"], cfg.get("bins", 10))
    labels = {c: c for c in ids}
    labels["B"] = "B (all22)"
    result, rows = {}, []
    for cid, rm in removed.items():
        lab, ch = label(sc, cid)
        flags = [fs.LABEL[k] for k in fs.PER_OUTPUT + ("eD", "f1_mean", "f1_any") if ch[k]["status"] == "worse"]
        cols = len(set(cat.columns(fixed + cands)) - set(cat.columns([x for x in fixed + cands if x not in rm])))
        result[cid] = dict(removed=rm, label=lab, columns_removed=cols, alias_of=runner.registry[cid]["alias_of"],
                           change={k: v for k, v in ch.items()}, flagged_other_targets=flags,
                           cluster=len(rm) > 1)
    order = sorted(result, key=lambda c: (result[c]["change"]["eC"]["point"], c))       # most needed first
    head = ["Removed", "Columns removed", "Label", "Δ eC RMSE (removal's improvement)", "Δ J", "Δ eD RMSE",
            "Δ presence F1 (mean)", "Δ any-corruption F1", "Other targets worse"]
    for c in order:
        r = result[c]
        badge = f"<span class='badge b-{BADGE[r['label']]}'>{r['label']}</span>"
        rows.append([fs.units_list(r["removed"], cat) + (" <small>(cluster)</small>" if r["cluster"] else ""),
                     str(r["columns_removed"]) + (" <small>(alias of FULL)</small>" if r["alias_of"] else ""), badge,
                     *(fs.cell(r["change"][k]) for k in ("eC", "J", "eD", "f1_mean", "f1_any")),
                     html.escape(", ".join(r["flagged_other_targets"])) or "—"])
    by_J = sorted(result, key=lambda c: (result[c]["change"]["J"]["point"], c))
    ranks = rep.table(["Rank", "by Δ eC (most needed first)", "by Δ J (most needed first)"],
                      [[str(i + 1), fs.units_list(result[a]["removed"], cat), fs.units_list(result[b]["removed"], cat)]
                       for i, (a, b) in enumerate(zip(order, by_J))], 1)
    intro = (f"<p>Leave-one-out on FULL = fixed {fs.units_list(fixed, cat)} + {len(cands)} candidates, xgb_mlp, "
             f"seeds {', '.join(map(str, runner.seeds))}. A removal's improvement is positive when FULL without the "
             f"unit scores better. <b>needed</b>: removing it worsens eC RMSE or J beyond {100 * cfg['margin']:g}% "
             "(interval excludes 0) and improves neither; <b>harmful</b>: removing it improves eC or J and worsens "
             "neither; <b>trade-off</b>: one better, the other worse; <b>neutral</b>: otherwise.</p>"
             f"<p>Needed: {fs.units_list([u for c in order if result[c]['label'] == 'needed' and not result[c]['cluster'] for u in result[c]['removed']], cat)}"
             f"<br>Harmful: {fs.units_list([u for c in order if result[c]['label'] == 'harmful' and not result[c]['cluster'] for u in result[c]['removed']], cat)}</p>")
    cl_html = ("<p class='note'>Units whose own columns correlate above "
               f"{cfg['corr']} (max |Spearman ρ|, training rows) hide each other in one-at-a-time removal; each cluster "
               "is also removed as a whole (rows marked cluster).</p>"
               + ("<ul>" + "".join(f"<li>cluster {i + 1}: {fs.units_list(c, cat)}</li>" for i, c in enumerate(cl))
                  + "</ul>" if cl else "<p>No clusters.</p>"))
    plot = ["FULL"] + [c for c in order if result[c]["label"] != "neutral"][:6] + (["B"] if "B" in ids else [])
    fs.report(runner.output, "Feature selection 2: leave one out", intro, sc, ids, labels, "FULL",
              [("Removals", rep.table(head, rows, 1)), ("Ranking", ranks), ("Correlated units", cl_html)],
              plot_ids=plot, train_eC=fs.train_eC(cat))
    atomic_write_json(runner.output / "loo.json", dict(
        fixed=fixed, candidates=cands, clusters=cl, margin=cfg["margin"], config=cfg["path"],
        units={result[c]["removed"][0]: dict(label=result[c]["label"], columns_removed=result[c]["columns_removed"],
                                             eC=result[c]["change"]["eC"], J=result[c]["change"]["J"],
                                             flagged_other_targets=result[c]["flagged_other_targets"])
               for c in result if not result[c]["cluster"]},
        clusters_removed={c: dict(units=result[c]["removed"], label=result[c]["label"], eC=result[c]["change"]["eC"],
                                  J=result[c]["change"]["J"]) for c in result if result[c]["cluster"]}))
    print("Leave-one-out report:", runner.output / "report.html", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=fc.CONFIG)
    ap.add_argument("--output", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--report-only", action="store_true")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
