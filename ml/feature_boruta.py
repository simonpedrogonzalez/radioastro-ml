"""Step 1 of feature selection (docs/feature_selection_plan.md §5, §16): Boruta per output and per COLUMN on the XGB
stage of xgb_mlp.

  python -m ml.feature_boruta --output ml/runs/feature-selection-v220/boruta --jobs 8

1. FULL (fixed + every candidate unit) is fitted with the full xgb_mlp protocol (3 seeds); its xgb_independent
   hyperparameters (one setting per output, selected on validation) define the Boruta estimator.
2. Boruta, BorutaPy's standard procedure on single columns (own implementation so the masked damage targets keep
   their o/pi weights): every tested column (every column of a candidate unit, including the all22 features when they
   are candidates; fixed units' columns are present but not tested) gets its own shadow (that column with its rows
   permuted) each iteration; the 11 per-output boosters of multitask.fit_xgb are fitted on real + shadow columns
   (same targets, weights and objectives as the experts, training rows only). Per output: hit = the column's
   total_gain above the `perc` percentile of the shadow columns' total_gain (shadows of columns not rejected for that
   output); two-sided binomial tests with Benjamini-Hochberg then Bonferroni over iterations (two_step). After
   max_iter, an undecided column is tentative-kept (support_weak_) if its median importance exceeds the median bar,
   else unresolved. Columns are raw catalogue columns (PCA and asinh are fit-time transforms; trees are invariant to
   asinh, and a PCA unit's raw profile columns are tested individually).
3. Results are PER FEATURE. Groups are never scored by summed importance or by counts of accepted columns: a unit is
   Boruta-rejected only if every one of its columns is rejected for every output, and kept if any column is kept.
   xgb_mlp fits on validation: FULL, FULL minus the columns rejected for every output, FULL minus the columns not
   confirmed for any output, and B (all22).
Importance comes from the XGB experts only; the MLP's direct use of features is judged by ml.feature_loo/optuna.
The Boruta state is checkpointed every iteration (boruta_state.npz) and resumed when its key matches.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import warnings

import numpy as np
from scipy.stats import binom

from ml import feature_catalogue as fc
from ml import feature_selection_common as fs
from ml import fft_ablation_report as rep
from ml import multitask as mt
from scripts.preprocessing.schema import atomic_write_json

OUTPUTS = mt.outputs(True)


# ---------------------------------------------------------------- statistics

def bh(p, alpha):
    """Benjamini-Hochberg: True where the hypothesis is rejected at FDR alpha."""
    p = np.asarray(p, float)
    if not p.size:
        return np.zeros(0, bool)
    order = np.argsort(p)
    ok = p[order] <= alpha * np.arange(1, len(p) + 1) / len(p)
    out = np.zeros(len(p), bool)
    if ok.any():
        out[order[:np.max(np.nonzero(ok)[0]) + 1]] = True
    return out


def decide(dec, hits, it, alpha, two_step):
    """One BorutaPy test round on the undecided entries of dec (per output row)."""
    dec = dec.copy()
    for o in range(dec.shape[0]):
        act = np.nonzero(dec[o] == 0)[0]
        if not len(act):
            continue
        h = hits[o, act]
        acc_p, rej_p = binom.sf(h - 1, it, .5), binom.cdf(h, it, .5)
        if two_step:
            acc = bh(acc_p, alpha) & (acc_p <= alpha / it)
            rej = bh(rej_p, alpha) & (rej_p <= alpha / it)
        else:
            acc, rej = acc_p <= alpha / dec.shape[1], rej_p <= alpha / dec.shape[1]
        dec[o, act[acc]] = 1
        dec[o, act[rej]] = -1
    return dec


# ---------------------------------------------------------------- Boruta

def importance(models, n_cols):
    out = np.zeros((len(models), n_cols))
    for o, m in enumerate(models):
        for k, v in m.get_score(importance_type="total_gain").items():
            out[o, int(k[1:])] = v
    return out


ALGORITHM = "per-column BorutaPy v3"     # enters the checkpoint key: states of another algorithm are never resumed


def boruta(tr, X, tested, params, opt, jobs, state_path, key, fit=mt.fit_xgb, log=print):
    """Per-output Boruta over the columns `tested` (indices of X); every other column is present and not tested.
    Returns per-column results (lists aligned with `tested`)."""
    tested = list(tested)
    n_out, n = len(OUTPUTS), len(tested)
    scale = mt.scales(tr)
    key = hashlib.sha256((key + ALGORITHM).encode()).hexdigest()
    state = None
    if state_path.exists():
        with np.load(state_path, allow_pickle=False) as z:
            if str(z["key"]) == key:
                state = {k: z[k] for k in z.files}
    if state is None:
        dec = np.zeros((n_out, n), int)
        hits = np.zeros((n_out, n), int)
        imp_hist = np.zeros((0, n_out, n))
        bar_hist = np.zeros((0, n_out))
        it = 0
        rng = np.random.default_rng(opt.get("seed", 0))
    else:
        dec, hits, imp_hist, bar_hist, it = state["dec"], state["hits"], state["imp_hist"], state["bar_hist"], int(state["it"])
        rng = np.random.default_rng()
        rng.bit_generator.state = json.loads(str(state["rng"]))
        log(f"Boruta resumed at iteration {it}")
    other = [j for j in range(X.shape[1]) if j not in set(tested)]
    while (dec == 0).any() and it < opt["max_iter"]:
        active = [i for i in range(n) if (dec[:, i] >= 0).any()]
        cols = [tested[i] for i in active]
        shadow = np.column_stack([X[rng.permutation(len(X)), j] for j in cols])
        mat = np.column_stack([X[:, other + cols], shadow])
        models = fit(mat, dict(tr, X=mat), params, scale, shared=False, jobs=jobs)
        imp = importance(models, mat.shape[1])
        it += 1
        real = imp[:, len(other):len(other) + len(cols)]
        shad = imp[:, len(other) + len(cols):]
        cur = np.full((n_out, n), np.nan)
        bars = np.full(n_out, np.inf)
        for o in range(n_out):
            ok = [k for k, i in enumerate(active) if dec[o, i] >= 0]
            if not ok:
                continue
            bars[o] = np.percentile(shad[o, ok], opt["perc"])
            for k in ok:
                cur[o, active[k]] = real[o, k]
                hits[o, active[k]] += real[o, k] > bars[o]
        imp_hist = np.concatenate([imp_hist, cur[None]])
        bar_hist = np.concatenate([bar_hist, bars[None]])
        dec = decide(dec, hits, it, opt["alpha"], opt["two_step"])
        np.savez(state_path, key=np.asarray(key), dec=dec, hits=hits, imp_hist=imp_hist, bar_hist=bar_hist,
                 it=np.asarray(it), rng=np.asarray(json.dumps(rng.bit_generator.state)))
        log(f"Boruta iteration {it}: confirmed {int((dec == 1).sum())}, rejected {int((dec == -1).sum())}, "
            f"undecided {int((dec == 0).sum())} (column x output)")
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)                     # rejected for an output: all NaN
        med = np.nanmedian(imp_hist, 0) if len(imp_hist) else np.full(dec.shape, np.nan)
        bar = np.where(np.isfinite(bar_hist), bar_hist, np.nan)
        bar_med = np.nanmedian(bar, 0) if len(bar_hist) else np.full(n_out, np.nan)
        ratio = med / np.where(bar_med[:, None] > 0, bar_med[:, None], np.nan)
    weak = (dec == 0) & (med > bar_med[:, None])
    status = np.where(dec == 1, "confirmed", np.where(dec == -1, "rejected",
                                                      np.where(weak, "tentative", "unresolved")))
    clean = lambda a: [[float(x) if np.isfinite(x) else None for x in row] for row in np.atleast_2d(a)]
    return dict(iterations=it, algorithm=ALGORITHM, outputs=list(OUTPUTS), status=status.tolist(), hits=hits.tolist(),
                median_importance=clean(med), median_bar=clean(bar_med)[0], ratio=clean(ratio),
                feature_kept=((dec == 1) | weak).any(0).tolist(), feature_confirmed=(dec == 1).any(0).tolist(),
                feature_rejected_all=(dec == -1).all(0).tolist())


def unit_summary(cat, names, res):
    """Per candidate unit, WITHOUT scoring: kept = any column kept; confirmed = any column confirmed; rejected_all =
    every column rejected for every output. Units with no tested column are untestable."""
    col = {n: i for i, n in enumerate(names)}
    kept, confirmed, rejected, untestable = {}, {}, {}, []
    for u in cat.candidates:
        idx = [col[n] for n in cat.owner[u] if n in col]
        if not idx:
            untestable.append(u)
            continue
        kept[u] = any(res["feature_kept"][i] for i in idx)
        confirmed[u] = any(res["feature_confirmed"][i] for i in idx)
        rejected[u] = all(res["feature_rejected_all"][i] for i in idx)
    return dict(kept=kept, confirmed=confirmed, rejected_all=rejected, untestable=untestable)


# ---------------------------------------------------------------- run and report

def feature_table(cat, names, res):
    colour = dict(confirmed="#d8f0e0", tentative="#fbf1d6", unresolved="#eef0f2", rejected="#f8dcd8")
    letter = dict(confirmed="C", tentative="T", unresolved="u", rejected="R")
    owners = {}
    for u in cat.candidates:
        for n in cat.owner[u]:
            owners.setdefault(n, []).append(u)
    head = ["Feature", "Units", "Result", *res["outputs"]]
    rows = []
    for i, n in enumerate(names):
        verdict = ("confirmed" if res["feature_confirmed"][i] else "kept (tentative)" if res["feature_kept"][i] else
                   "rejected everywhere" if res["feature_rejected_all"][i] else "undecided")
        cells = []
        for o in range(len(res["outputs"])):
            s, r = res["status"][o][i], res["ratio"][o][i]
            cells.append(f"<span style='background:{colour[s]};padding:0 .3rem'>{letter[s]}</span>"
                         f"<small> {res['hits'][o][i]}·{'—' if r is None else f'{r:.2g}×'}</small>")
        rows.append([f"<code>{html.escape(n)}</code>", "<small>" + html.escape(", ".join(owners.get(n, []))) + "</small>",
                     verdict, *cells])
    return rep.table(head, rows, 2)


def run(a):
    cfg, cat, prov, runner = fs.setup(a.config, a.output, a.jobs, fit=not a.report_only)
    opt = dict(cfg["boruta"])
    fixed, cands = cat.fixed, cat.candidates
    labels = {"FULL": "FULL", "B": "B (all22)", "BORUTA-KEPT": "FULL − columns rejected everywhere",
              "BORUTA-CONFIRMED": "only confirmed columns"}
    if not fs.ensure(runner, cat, "FULL", fixed + cands, dict(stage="boruta", change="fixed + every candidate")):
        raise SystemExit("FULL is not fitted (run without --report-only)")
    tr, _ = cat.build(cat.definition(fixed + cands))
    names = list(map(str, tr["feature_names"]))
    fixed_cols = set(cat.columns(fixed)) if fixed else set()
    tested = [j for j, n in enumerate(names) if n not in fixed_cols]
    params = json.loads((runner.output / "configs" / (runner.registry["FULL"]["alias_of"] or "FULL") /
                         f"seed{runner.seeds[0]}" / "results.json").read_text())["params"]["xgb_independent"]
    key = hashlib.sha256(json.dumps(dict(matrix=runner.registry["FULL"]["matrix_hash"], params=params, opt=opt,
                                         tested=[names[j] for j in tested]), sort_keys=True).encode()).hexdigest()
    path = runner.output / "boruta.json"
    done = json.loads(path.read_text()) if path.exists() else None
    if done is None or done.get("key") != key:
        if a.report_only:
            raise SystemExit("Boruta has not run for this FULL fit (run without --report-only)")
        res = boruta(tr, tr["X"], tested, params, opt, a.jobs, runner.output / "boruta_state.npz", key)
        res.update(key=key, settings=opt, features=[names[j] for j in tested], fixed=fixed, candidates=cands,
                   estimator="multitask.fit_xgb per output (xgb_independent, FULL-selected parameters), importance = "
                             "total_gain per column, one shadow per column")
        res.update(unit_summary(cat, res["features"], res))
        atomic_write_json(path, res)
        done = res
    res = done
    feats = res["features"]
    rej_cols = [n for i, n in enumerate(feats) if res["feature_rejected_all"][i]]
    unconf_cols = [n for i, n in enumerate(feats) if not res["feature_confirmed"][i]]
    sets = [("FULL", fixed + cands, "fixed + every candidate", ())]
    if rej_cols:
        sets.append(("BORUTA-KEPT", fixed + cands, f"FULL − {len(rej_cols)} columns rejected for every output", rej_cols))
    if unconf_cols and len(unconf_cols) < len(feats):
        sets.append(("BORUTA-CONFIRMED", fixed + cands, f"FULL − {len(unconf_cols)} columns confirmed for no output",
                     unconf_cols))
    if fs.has_base(cat):
        sets.append(("B", [fc.BASE], "all22 only", ()))
    ids = []
    for i, (cid, units, change, ex) in enumerate(sets):
        if fs.ensure(runner, cat, cid, units, dict(stage="boruta", change=change), len(sets) - i - 1, exclude=ex):
            ids.append(cid)
    sc = fs.Scores(runner, cat.val, cfg["bootstrap"], cfg["margin"], cfg.get("bins", 10))
    n_conf, n_kept = sum(res["feature_confirmed"]), sum(res["feature_kept"])
    intro = (f"<p>Boruta per feature (perc {opt['perc']}, alpha {opt['alpha']}, two-step {opt['two_step']}, ≤ "
             f"{opt['max_iter']} iterations; ran {res['iterations']}) on the XGB stage of xgb_mlp, one test per output "
             f"and column, training rows only. {len(feats)} features tested"
             + (f"; fixed, not tested: {fs.units_list(fixed, cat)}" if fixed else "") + ". "
             f"Confirmed for some output: {n_conf}; kept (confirmed or tentative): {n_kept}; rejected for every "
             f"output: {len(rej_cols)}.</p>"
             f"<p>Units (no group score: rejected only if <i>every</i> column is rejected everywhere, kept if any column "
             f"is kept): rejected {fs.units_list([u for u, v in res['rejected_all'].items() if v], cat)}.</p>"
             "<p class='note'>Limitation: importance is the XGB experts'; it does not see how the MLP head uses the "
             "raw features. ml.feature_loo and ml.feature_optuna judge sets with real xgb_mlp fits.</p>")
    usum = rep.table(["Unit", "Columns", "Any column kept", "Any column confirmed", "Every column rejected everywhere"],
                     [[f"<code>{html.escape(u)}</code>", str(len(cat.owner[u])), "yes" if res["kept"].get(u) else "no",
                       "yes" if res["confirmed"].get(u) else "no", "<b>yes</b>" if res["rejected_all"].get(u) else "no"]
                      for u in cands if u in res["kept"]], 1)
    sections = [("Per feature", "<p class='note'>C confirmed, T tentative (kept; support_weak_), u unresolved, R "
                 "rejected; small: hits · median importance ÷ median shadow bar. Each column competes with the shadow "
                 "columns (one per tested column) at the perc percentile, as BorutaPy.</p>"
                 f"<details open><summary>{len(feats)} features</summary>" + feature_table(cat, feats, res) + "</details>"),
                ("Per unit (descriptive, not a score)", usum)]
    fs.report(runner.output, "Feature selection 1: Boruta", intro, sc, ids, labels, "FULL", sections,
              train_eC=fs.train_eC(cat))
    atomic_write_json(runner.output / "summary.json", dict(
        confirmed=[n for i, n in enumerate(feats) if res["feature_confirmed"][i]],
        kept=[n for i, n in enumerate(feats) if res["feature_kept"][i]], rejected_everywhere=rej_cols,
        rejected_units=[u for u, v in res["rejected_all"].items() if v],
        sets={c: dict(units=u, exclude=list(ex)) for c, u, _, ex in sets}, config=cfg["path"]))
    print("Boruta report:", runner.output / "report.html", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=fc.CONFIG)
    ap.add_argument("--output", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--report-only", action="store_true")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
