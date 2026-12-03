"""Best set found so far vs B (all22 only): the same every-target tables and per-eC-bin curves as the feature-selection
reports, for just those two sets, from fits that already exist (no fitting).

  bin/run ml python -m ml.feature_compare --config config/feature_selection_reduced.json
  python -m ml.feature_compare --config ... --source ml/runs/feature-selection-v220-reduced/optuna/confirm --best PICK-eC

--source is a finished step folder (default <output>/loo; any folder written by the Runner: boruta, loo, optuna/confirm).
--best names the set (as in its registry.json, e.g. "AP+E0+F" or "FULL - phase:M4"); default: the set with the lowest
validation eC RMSE (mean over seeds) in that folder, B excluded. Every change is relative to --ref (default B).
Each set's fit is checked exactly as a resumed run checks it (same definition, input matrices, data, code and seeds);
a set that is not complete there stops the script instead of being refitted. The source folder is never written:
the report goes to --output (default <output>/compare-<best>-vs-<ref>).
"""
from __future__ import annotations

import argparse
import html
import json
import re

import numpy as np

from ml import feature_catalogue as fc
from ml import feature_selection_common as fs
from ml import fft_ablation as fa
from ml import fft_ablation_report as rep
from ml import image_feature_experiment as ife


class ReadOnlyRunner(fa.Runner):
    """A Runner that only verifies and reuses completed fits: never fits, never writes registry.json."""

    def __init__(self, output, builder, seeds, jobs, provenance):
        super().__init__(output, builder, seeds, jobs, provenance, fit=False)

    def save(self):
        pass


def lowest_eC(source, saved, seeds, exclude):
    """Id in the saved registry with the lowest mean-over-seeds validation eC RMSE (results.json), aliases skipped."""
    best = None
    for cid, r in saved.items():
        if cid in exclude or r.get("alias_of"):
            continue
        try:
            ec = [json.loads((source / "configs" / cid / f"seed{s}" / "results.json").read_text())
                  ["metrics"]["y_all"]["rmse"] for s in seeds]
        except FileNotFoundError:
            continue
        m = sum(ec) / len(ec)
        if best is None or m < best[1]:
            best = (cid, m)
    if best is None:
        raise SystemExit(f"{source}: no complete set besides {sorted(exclude)}")
    return best[0]


def scatters(sc, best, ref, labels, path):
    """Two figures in one: per validation row (seed-mean prediction / per-row J):
    top: predicted vs true eC for the reference and the best set (log axes, y = x line);
    bottom-left: per-row J of the best set vs the reference (below the line = better); bottom-right: per-row absolute
    eC error, best vs reference. Colour = true eC. Returns a dict of row counts for the text."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    y = np.asarray(sc.val["eC"], float)
    pred = {c: sc.load(c)["dec"][:, :, 3].mean(0) for c in (ref, best)}
    J = {c: np.mean([p["J"] for p in sc.load(c)["per"]], 0) for c in (ref, best)}
    err = {c: np.abs(pred[c] - y) for c in (ref, best)}
    pos = y > 0
    lo = 10 ** np.floor(np.log10(np.quantile(y[pos], .01)))
    hi = 10 ** np.ceil(np.log10(max(y.max(), max(p.max() for p in pred.values()))))
    norm = LogNorm(max(lo, y[pos].min()), y.max())
    cy = np.clip(y, norm.vmin, None)
    fig, ax = plt.subplots(2, 2, figsize=(12, 11))
    for a, c in zip(ax[0], (ref, best)):
        p = np.clip(pred[c], lo, None)
        sca = a.scatter(np.clip(y, lo, None), p, c=cy, norm=norm, cmap="viridis", s=7, alpha=.6, lw=0)
        a.plot([lo, hi], [lo, hi], color="#24323a", lw=.8)
        rmse = np.sqrt(np.mean((pred[c] - y) ** 2))
        a.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="true eC",
              ylabel="predicted eC (mean over seeds)", title=f"{labels[c]}: eC RMSE {rmse:.4g}")
        a.set_aspect("equal")
    for a, (d, name) in zip(ax[1], ((J, "per-row J"), (err, "per-row |predicted − true eC|"))):
        x_, y_ = d[ref], d[best]
        m = np.isfinite(x_) & np.isfinite(y_) & (x_ > 0) & (y_ > 0)
        l2, h2 = min(x_[m].min(), y_[m].min()), max(x_[m].max(), y_[m].max())
        a.scatter(x_[m], y_[m], c=cy[m], norm=norm, cmap="viridis", s=7, alpha=.6, lw=0)
        a.plot([l2, h2], [l2, h2], color="#24323a", lw=.8)
        n_b = int(np.sum(y_ < x_))
        a.set(xscale="log", yscale="log", xlim=(l2, h2), ylim=(l2, h2), xlabel=f"{name}: {labels[ref]}",
              ylabel=f"{name}: {labels[best]}",
              title=f"{name}\n{labels[best]} lower on {n_b}/{len(y)} rows ({100 * n_b / len(y):.0f}%)")
        a.title.set_fontsize(10)
        a.set_aspect("equal")
    fig.colorbar(sca, ax=ax.ravel().tolist(), shrink=.6, label="true eC")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return dict(J_better=int(np.sum(J[best] < J[ref])), err_better=int(np.sum(err[best] < err[ref])), n=len(y))


def run(a):
    cfg = fc.load_config(a.config)
    root = ife._resolve(a.root or cfg.get("output") or "")
    source = ife._resolve(a.source) if a.source else root / "loo"
    reg_file = source / "registry.json"
    if not reg_file.exists():
        raise SystemExit(f"{reg_file} does not exist: --source must be a finished feature-selection step folder")
    saved = json.loads(reg_file.read_text())
    seeds = list(a.seeds or (cfg["confirm_seeds"] if "confirm" in source.name else cfg["seeds"]))
    if a.ref not in saved:
        raise SystemExit(f"--ref {a.ref} is not in {reg_file} (sets: {', '.join(saved)})")
    best = a.best or lowest_eC(source, saved, seeds, {a.ref})
    if fs.safe(best) not in saved:
        raise SystemExit(f"--best {best} is not in {reg_file} (sets: {', '.join(saved)})")
    best = fs.safe(best)

    cat, prov = fc.from_config(cfg)
    runner = ReadOnlyRunner(source, cat, seeds, 1, prov)
    for cid in (best, a.ref):                                    # an alias needs its target registered first
        for x in ([saved[cid]["alias_of"]] if saved[cid].get("alias_of") else []) + [cid]:
            if x not in runner.registry and runner.ensure(x, saved[x]["definition"], {}) is None:
                raise SystemExit(f"{source}/configs/{x} is not a complete fit for this config (data, code, seeds or "
                                 "inputs differ); nothing is refitted here")
    ids = [best, a.ref]
    labels = {best: best.replace("~", "/"), a.ref: "B (all22)" if a.ref == "B" else a.ref}
    sc = fs.Scores(runner, cat.val, cfg["bootstrap"], cfg["margin"], cfg.get("bins", 10))
    units = saved[best]["definition"]["units"]
    excl = saved[best]["definition"].get("exclude", [])
    rows = [[html.escape(fs.LABEL[k]), fs.fmt(sc.load(a.ref)["point"][k]), fs.fmt(sc.load(best)["point"][k]),
             fs.cell(sc.change(best, a.ref, k))] for k in fs.HEADLINE]
    intro = (f"<p><b>{html.escape(labels[best])}</b> ({runner.registry[best]['n_features']} inputs) against "
             f"<b>{html.escape(labels[a.ref])}</b> ({runner.registry[a.ref]['n_features']} inputs), xgb_mlp, seeds "
             f"{', '.join(map(str, seeds))}, fits reused from <code>{html.escape(str(source))}</code> (nothing refitted). "
             f"{'Chosen with --best.' if a.best else 'Chosen as the lowest validation eC RMSE in that folder.'} "
             "Every change is the improvement of the selected set over the reference.</p>"
             f"<p>Units: {fs.units_list(units, cat)}"
             + (f"<br>Columns excluded: {html.escape(', '.join(excl))}" if excl else "") + "</p>")
    summary = rep.table(["Target", labels[a.ref], labels[best], "Improvement (95% interval, status)"], rows, 1)
    out = ife._resolve(a.output) if a.output else root / re.sub(r"[^A-Za-z0-9+.=-]+", "_", f"compare-{best}-vs-{a.ref}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "assets").mkdir(exist_ok=True)
    n = scatters(sc, best, a.ref, labels, out / "assets" / "scatter.png")
    scatter_html = (f"<p class='note'>One point per validation row ({n['n']}); predictions and per-row J are means over "
                    f"the seeds; colour = true eC. Top: predicted vs true eC for each model (on the line = exact). "
                    f"Bottom: each row's J and absolute eC error, {html.escape(labels[best])} against "
                    f"{html.escape(labels[a.ref])}; below the line = {html.escape(labels[best])} is better on that row "
                    f"(J lower on {n['J_better']}/{n['n']} rows, eC error lower on {n['err_better']}/{n['n']}). Rows "
                    f"come from {len(set(map(str, sc.val['source_ids'])))} sources, so rows of one source are not independent.</p>"
                    "<img src='assets/scatter.png' style='max-width:100%'>")
    fs.report(out, f"{labels[best]} vs {labels[a.ref]}", intro, sc, ids, labels, a.ref,
              [("Summary", summary), ("Per-row scatter: eC and J", scatter_html)], plot_ids=ids,
              train_eC=fs.train_eC(cat))
    print("Comparison report:", out / "report.html", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=fc.CONFIG)
    ap.add_argument("--root", help="output root (default: the config's 'output')")
    ap.add_argument("--source", help="step folder holding the fits (default <root>/loo)")
    ap.add_argument("--best", help="set id to compare (default: lowest validation eC RMSE in --source)")
    ap.add_argument("--ref", default="B", help="reference set id (default B = all22 only)")
    ap.add_argument("--seeds", type=int, nargs="+", help="default: confirm_seeds for an optuna/confirm folder, else seeds")
    ap.add_argument("--output", help="report folder (default <root>/compare-<best>-vs-<ref>)")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
