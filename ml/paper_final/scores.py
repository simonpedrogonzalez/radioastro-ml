"""Scores of the final evaluation with source-bootstrap intervals (docs/paper_final_evaluation.md §3).

Every metric is computed per fit (seed) from the pooled rows, then averaged over the seeds; a bootstrap draw
resamples the held-out sources with replacement and keeps every eligible row of each drawn source (row weight =
times its source was drawn), the same draws for every model, seed and comparison. A metric that is undefined in a
draw (constant truth for R², a missing class for precision/recall/average precision, an empty slice) is NaN there:
its interval uses the eligible draws only and states their number. Draws are stored as source counts
(draws x sources), so they are small and identical everywhere they are reused.
"""
from __future__ import annotations

import numpy as np

from ml import multitask as mt
from ml.fft_ablation_report import row_J

KINDS = mt.KINDS
THRESHOLD = .5      # presence decision: probability >= 0.5 is "present"


def source_draws(sources, boots, seed):
    """(names, counts (boots, sources)): how often each source is drawn in each resample (multinomial, as
    ml.compare_val_by_ec.bootstrap_weights)."""
    names = np.unique(np.asarray(sources).astype(str))
    rng = np.random.default_rng(seed)
    return names, rng.multinomial(len(names), np.full(len(names), 1 / len(names)), size=boots)


def row_weights(counts, names, sources):
    """Row weights (draws, rows) of the drawn sources: every row of a source carries its draw count."""
    index = {s: i for i, s in enumerate(names)}
    try:
        cols = np.asarray([index[s] for s in np.asarray(sources).astype(str)])
    except KeyError as exc:
        raise ValueError(f"row source {exc} is not among the resampled sources") from None
    return counts[:, cols].astype(float)


def _div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def rmse(W, err2, sel=None):
    if sel is not None:
        W, err2 = W[:, sel], err2[sel]
    return np.sqrt(_div(W @ err2, W.sum(1)))


def mae(W, err, sel=None):
    if sel is not None:
        W, err = W[:, sel], err[sel]
    return _div(W @ np.abs(err), W.sum(1))


def r2(W, truth, pred):
    """Weighted R²; NaN when the weighted truth is constant (SS_tot <= 1e-15) or no row is drawn."""
    sw = W.sum(1)
    mean = _div(W @ truth, sw)
    ss_tot = (W * (truth[None, :] - mean[:, None]) ** 2).sum(1)
    ss_res = W @ (pred - truth) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ss_tot > 1e-15, 1 - ss_res / np.where(ss_tot > 1e-15, ss_tot, 1), np.nan)


def confusion(W, pos, truth):
    """Weighted tp, fp, fn, tn (each (draws,))."""
    pos, truth = pos.astype(bool), truth.astype(bool)
    return tuple(W @ x.astype(float) for x in (pos & truth, pos & ~truth, ~pos & truth, ~pos & ~truth))


def prf(tp, fp, fn, tn):
    """Positive-class precision, recall, F1 (NaN when undefined) and the historical yes/no macro F1 (an undefined
    class F1 counts 0, as scikit-learn's zero_division=0 and feature_selection_common.macro_f1)."""
    precision, recall = _div(tp, tp + fp), _div(tp, tp + fn)
    f1 = _div(2 * tp, 2 * tp + fp + fn)
    has_pos, has_neg = tp + fn > 0, fp + tn > 0
    f1 = np.where(has_pos, f1, np.nan)
    yes = np.where(2 * tp + fp + fn > 0, _div(2 * tp, 2 * tp + fp + fn), 0.)
    no = np.where(2 * tn + fp + fn > 0, _div(2 * tn, 2 * tn + fp + fn), 0.)
    macro = np.where(has_pos | has_neg, (np.nan_to_num(yes) + np.nan_to_num(no)) / 2, np.nan)
    return precision, recall, f1, macro


def average_precision(W, score, truth):
    """Weighted positive-class average precision Σ (R_i − R_{i−1}) P_i over distinct thresholds (scikit-learn's
    definition); NaN when a draw has no positive or no negative weight."""
    order = np.argsort(-score, kind="mergesort")
    s, y = score[order], truth[order].astype(float)
    Wo = W[:, order]
    tp, fp = np.cumsum(Wo * y, 1), np.cumsum(Wo * (1 - y), 1)
    ends = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]          # last index of each tie group
    tp, fp = tp[:, ends], fp[:, ends]
    P = _div(tp, tp + fp)
    total_pos, total_neg = tp[:, -1], fp[:, -1]
    R = _div(tp, total_pos[:, None])
    dR = np.diff(np.concatenate([np.zeros((len(W), 1)), R], 1), axis=1)
    ap = np.nansum(dR * np.nan_to_num(P), 1)
    return np.where((total_pos > 0) & (total_neg > 0), ap, np.nan)


def per_seed(raw, dec, scale, truth, W, sel=None):
    """Every Table 3 metric of one fit for row weights W (draws, rows): {key: (draws,)}."""
    dirty = raw.shape[1] == 11
    b = truth["b"].astype(bool)
    w = truth["o"] / truth["pi"]
    target = np.where(truth["o"], truth["d"], 0.)
    out = {}
    e = dec[:, 3] - truth["eC"]
    out["eC_rmse"], out["eC_mae"], out["eC_r2"] = rmse(W, e ** 2), mae(W, e), r2(W, truth["eC"], dec[:, 3])
    for name, cut in (("eC_rmse_lt0.1", truth["eC"] < .1), ("eC_rmse_gt1", truth["eC"] > 1)):
        out[name] = rmse(W, e ** 2, cut)
    out["J"] = _div(W @ row_J(raw, truth, scale), W.sum(1))
    for k, kind in enumerate(KINDS):
        err2 = w[:, k] * (dec[:, k] - target[:, k]) ** 2
        out[f"d_{kind}_rmse"] = rmse(W, err2)
        out[f"d_{kind}_rmse_active"] = rmse(W, err2, b[:, k])
        out[f"d_{kind}_rmse_absent"] = rmse(W, err2, ~b[:, k])
        if dirty:
            p2 = (dec[:, 7 + k] - truth["p"][:, k]) ** 2
            out[f"p_{kind}_rmse"] = rmse(W, p2)
            out[f"p_{kind}_rmse_active"] = rmse(W, p2, b[:, k])
        pos = dec[:, 4 + k] >= THRESHOLD
        precision, recall, f1, macro = prf(*confusion(W, pos, b[:, k]))
        out[f"precision_{kind}"], out[f"recall_{kind}"], out[f"f1_{kind}"] = precision, recall, f1
        out[f"macro_f1_{kind}"] = macro
        out[f"ap_{kind}"] = average_precision(W, dec[:, 4 + k], b[:, k])
    if dirty:
        out["eD_rmse"] = rmse(W, (dec[:, 10] - truth["eD"]) ** 2)
    out["macro_f1_mean"] = np.mean([out[f"macro_f1_{k}"] for k in KINDS], 0)
    any_pos, any_true = (dec[:, 4:7] >= THRESHOLD).any(1), b.any(1)
    *_, out["macro_f1_any"] = prf(*confusion(W, any_pos, any_true))
    return out


def evaluate(models, truth, names, counts, chunk=500):
    """models: {model: [(raw, decoded, scale) per fit]}. Returns {model: dict(point, seeds, boot)} where point is
    the seed mean of each metric on the observed rows, seeds the per-fit values and boot (draws,) seed means."""
    n = len(truth["eC"])
    one = np.ones((1, n))
    out = {}
    for m, fits in models.items():
        per = [per_seed(raw, dec, scale, truth, one) for raw, dec, scale in fits]
        keys = list(per[0])
        out[m] = dict(seeds={k: [float(p[k][0]) for p in per] for k in keys},
                      point={k: float(np.mean([p[k][0] for p in per])) for k in keys},
                      boot={k: np.empty(len(counts)) for k in keys})
    for start in range(0, len(counts), chunk):
        W = row_weights(counts[start:start + chunk], names, truth["source_ids"])
        for m, fits in models.items():
            per = [per_seed(raw, dec, scale, truth, W) for raw, dec, scale in fits]
            for k in out[m]["boot"]:
                out[m]["boot"][k][start:start + chunk] = np.mean([p[k] for p in per], 0)
    return out


def interval(boot, level=.95):
    """(lo, hi, eligible draws) over the finite draws; (None, None, 0) when no draw is eligible."""
    ok = np.isfinite(boot)
    if not ok.any():
        return None, None, 0
    a = (1 - level) / 2
    lo, hi = np.percentile(boot[ok], [100 * a, 100 * (1 - a)])
    return float(lo), float(hi), int(ok.sum())


def summary(res, draws):
    """JSON-ready {metric: dict(value, seeds, lo, hi, eligible, draws)} of one model; undefined values are None."""
    fin = lambda x: float(x) if x is not None and np.isfinite(x) else None
    out = {}
    for k, v in res["point"].items():
        lo, hi, ok = interval(res["boot"][k])
        out[k] = dict(value=fin(v), seeds=[fin(x) for x in res["seeds"][k]], lo=lo, hi=hi, eligible=ok, draws=draws)
    return out


def paired(a, b, key):
    """Difference a − b of one metric (seed means), with the interval of the per-draw differences (same draws)."""
    d = a["boot"][key] - b["boot"][key]
    lo, hi, ok = interval(d)
    value = a["point"][key] - b["point"][key]
    return dict(value=float(value) if np.isfinite(value) else None, lo=lo, hi=hi, eligible=ok, draws=len(d))


def constant_prediction(dev, n, scale):
    """Training-mean / prevalence baseline (multitask.fit_data's training_constant): raw (n, 11) and decoded."""
    w = dev["o"] / dev["pi"]
    damage = (w * np.where(dev["o"], dev["d"], 0.)).sum(0) / w.sum(0)
    prevalence = np.clip(dev["b"].mean(0), 1e-6, 1 - 1e-6)
    dec = np.column_stack([np.broadcast_to(damage, (n, 3)), np.full(n, float(dev["eC"].mean())),
                           np.broadcast_to(prevalence, (n, 3)), np.broadcast_to(dev["p"].mean(0), (n, 3)),
                           np.full(n, float(dev["eD"].mean()))])
    raw = np.column_stack([dec[:, :3] / scale[:3], dec[:, 3] / scale[3],
                           np.broadcast_to(np.log(prevalence / (1 - prevalence)), (n, 3)),
                           dec[:, 7:10] / scale[4:7], dec[:, 10] / scale[7]])
    return raw, dec


def confusion_counts(dec, truth):
    """Point confusion counts at the 0.5 threshold per type, any-error detection, and control false alarms."""
    b = truth["b"].astype(bool)
    control = np.asarray(truth["mask"]) == 0
    out = {}
    for k, kind in enumerate(KINDS):
        pos = dec[:, 4 + k] >= THRESHOLD
        out[kind] = dict(tp=int((pos & b[:, k]).sum()), fp=int((pos & ~b[:, k]).sum()),
                         fn=int((~pos & b[:, k]).sum()), tn=int((~pos & ~b[:, k]).sum()),
                         control_false_alarms=int((pos & control).sum()), controls=int(control.sum()))
    pos = (dec[:, 4:7] >= THRESHOLD).any(1)
    out["any"] = dict(tp=int((pos & b.any(1)).sum()), fp=int((pos & ~b.any(1)).sum()),
                      fn=int((~pos & b.any(1)).sum()), tn=int((~pos & ~b.any(1)).sum()),
                      control_false_alarms=int((pos & control).sum()), controls=int(control.sum()))
    return out


def custom(fits, truth_sources, names, counts, fn, chunk=500):
    """Seed-mean point value and bootstrap draws of any metric fn(decoded, W) -> (draws,), for fits [decoded]."""
    one = np.ones((1, len(truth_sources)))
    seeds = [float(fn(dec, one)[0]) for dec in fits]
    boot = np.empty(len(counts))
    for start in range(0, len(counts), chunk):
        W = row_weights(counts[start:start + chunk], names, truth_sources)
        boot[start:start + chunk] = np.mean([fn(dec, W) for dec in fits], 0)
    return dict(point=float(np.mean(seeds)), seeds=seeds, boot=boot)


def brief(res):
    """JSON-ready dict of a custom() result."""
    lo, hi, ok = interval(res["boot"])
    fin = lambda x: float(x) if x is not None and np.isfinite(x) else None
    return dict(value=fin(res["point"]), seeds=[fin(x) for x in res["seeds"]], lo=lo, hi=hi, eligible=ok,
                draws=len(res["boot"]))
