"""Shared parts of the feature-selection scripts (docs/feature_selection_plan.md §9): config + catalogue + Runner
setup, every-target validation metrics with a paired source bootstrap, per-eC-bin curves and the HTML/CSV report.

Metrics (mean over seeds of each seed's value; never a seed ensemble), all from the saved validation predictions:
  eC, eD, d_k, dirty_k RMSE (d_k weighted by o/pi exactly as multitask.task_metrics), J (multitask.raw_losses; the
  per-row mean must reproduce the saved J), presence_k macro F1 at 0.5 (as multitask.classification_scores), their
  mean, and the any-corruption macro F1 (positive = any presence p >= 0.5, truth = any b; derived from the three
  presence outputs, not a separate model output). eC RMSE on eC < 0.1 and eC > 1.
Changes are relative to the reference set (FULL): improvement = −(cand/ref − 1) for errors and losses, +(cand/ref − 1)
for F1, with a 95% interval from the same source resamples for every set. Status (margin m): better = improvement
>= m and interval above 0; worse = improvement <= −m and interval below 0; same = interval within ±m; else unclear.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
from pathlib import Path

import numpy as np

from ml import feature_catalogue as fc
from ml import fft_ablation as fa
from ml import fft_ablation_report as rep
from ml import image_feature_experiment as ife
from ml import multitask as mt
from ml.compare_val_by_ec import COLORS, STYLE, bootstrap_weights, equal_count_edges, weighted_metrics

KINDS = mt.KINDS
# (key, label, higher is better)
METRICS = (("eC", "eC RMSE", False), ("J", "J (joint loss, 11 outputs)", False), ("eD", "eD RMSE", False),
           ("f1_mean", "presence macro F1, mean of 3", True), ("f1_any", "any-corruption macro F1", True),
           ("lt", "eC RMSE, eC < 0.1", False), ("gt", "eC RMSE, eC > 1", False),
           *((f"d_{k}", f"d_{k} RMSE", False) for k in KINDS), *((f"dirty_{k}", f"dirty_{k} RMSE", False) for k in KINDS),
           *((f"f1_{k}", f"presence_{k} macro F1", True) for k in KINDS))
HIGHER = {k: h for k, _, h in METRICS}
LABEL = {k: l for k, l, _ in METRICS}
HEADLINE = ("eC", "J", "eD", "f1_mean", "f1_any", "lt", "gt")
PER_OUTPUT = tuple(k for k, _, _ in METRICS if k not in HEADLINE)
BIN_METRICS = (("rmse", "eC RMSE", False), ("rel_rmse", "relative eC RMSE", False), ("r2", "within-bin R²", True),
               ("eD", "eD RMSE", False), ("f1_mean", "presence macro F1 (mean of 3)", True))


# ---------------------------------------------------------------- setup

def setup(config, output, jobs, seeds=None, fit=True):
    """(cfg, catalogue, provenance, Runner) with the Runner writing to `output`."""
    cfg = fc.load_config(config)
    cat, prov = fc.from_config(cfg)
    out = ife._resolve(output)
    out.mkdir(parents=True, exist_ok=True)
    runner = fa.Runner(out, cat, list(seeds or cfg["seeds"]), jobs, prov, fit=fit)
    return cfg, cat, prov, runner


def baselines(cfg, cat):
    """{name: units} of the config's matched baselines (e.g. INC, S, AP, AP+E0+F rebuilt from catalogue units, so they
    are refitted on this dataset with this protocol). Every unit must be in the catalogue (fixed or candidate)."""
    out = {}
    for name, units in cfg.get("baselines", {}).items():
        missing = [u for u in units if u not in cat.owner and u not in cat.split_parts]
        if missing:
            raise SystemExit(f"baseline {name}: units {missing} are not fixed or candidate units of this config")
        if name in ("FULL", "B", "SCREENED") or name.startswith(("PICK", "T-", "FULL - ")):
            raise SystemExit(f"baseline name {name} is reserved")
        out[name] = cat.expand(units)
    return out


def has_base(cat):
    """True if every all22 feature is available (whole or split), so B = all22 only can be fitted."""
    return fc.BASE in cat.owner or fc.BASE in cat.split_parts


def safe(cid):
    return cid.replace("/", "~")


def ensure(runner, cat, cid, units, meta, remaining=0, exclude=()):
    """Fit or reuse the set `units` (minus the columns `exclude`) under id cid (folder-safe). Returns the id holding
    its predictions or None."""
    d = cat.definition(units, exclude)
    return runner.ensure(safe(cid), d, dict(meta, units=d["units"]), remaining)


def set_id(prefix, units):
    return f"{prefix}-" + hashlib.sha1(json.dumps(sorted(units)).encode()).hexdigest()[:10]


# ---------------------------------------------------------------- per-row scores

def _rows(raw, dec, scale, val):
    """Per-row ingredients of every metric for one seed."""
    w = val["o"] / val["pi"]
    target = np.where(val["o"], val["d"], 0.)
    b = val["b"].astype(bool)
    pos = dec[:, 4:7] >= .5
    out = dict(eC=(dec[:, 3] - val["eC"]) ** 2, J=rep.row_J(raw, val, scale), eD=(dec[:, 10] - val["eD"]) ** 2)
    for k, kind in enumerate(KINDS):
        out[f"d_{kind}"] = w[:, k] * (dec[:, k] - target[:, k]) ** 2
        out[f"dirty_{kind}"] = (dec[:, 7 + k] - val["p"][:, k]) ** 2
        out[f"cm_{kind}"] = np.stack([pos[:, k] & b[:, k], pos[:, k] & ~b[:, k], ~pos[:, k] & b[:, k],
                                      ~pos[:, k] & ~b[:, k]]).astype(float)
    pa, ba = pos.any(1), b.any(1)
    out["cm_any"] = np.stack([pa & ba, pa & ~ba, ~pa & ba, ~pa & ~ba]).astype(float)
    return out


def macro_f1(cm, w):
    """Macro (yes/no averaged) F1 from weighted confusion indicators cm (4, n) and row weights w (B, n)."""
    tp, fp, fn, tn = (w @ c for c in cm)
    with np.errstate(invalid="ignore", divide="ignore"):
        yes = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.)
        no = np.where(2 * tn + fp + fn > 0, 2 * tn / (2 * tn + fp + fn), 0.)
    return (yes + no) / 2


def seed_values(r, w, sel):
    """Every metric of one seed for row weights w (B, n); sel = dict(lt, gt) row masks."""
    sw = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = dict(eC=np.sqrt(w @ r["eC"] / sw), J=w @ r["J"] / sw, eD=np.sqrt(w @ r["eD"] / sw))
        for key in ("lt", "gt"):
            ws = w[:, sel[key]]
            out[key] = np.sqrt(ws @ r["eC"][sel[key]] / ws.sum(1))
        for k in KINDS:
            out[f"d_{k}"] = np.sqrt(w @ r[f"d_{k}"] / sw)
            out[f"dirty_{k}"] = np.sqrt(w @ r[f"dirty_{k}"] / sw)
            out[f"f1_{k}"] = macro_f1(r[f"cm_{k}"], w)
    out["f1_mean"] = np.mean([out[f"f1_{k}"] for k in KINDS], 0)
    out["f1_any"] = macro_f1(r["cm_any"], w)
    return out


class Scores:
    """Validation scores of fitted sets, loaded once from a Runner's folders (aliases followed)."""

    def __init__(self, runner, val, boots, margin, bins=10):
        self.runner, self.val, self.margin = runner, val, margin
        self.W = bootstrap_weights(np.asarray(val["source_ids"]).astype(str), boots, 0)
        y = val["eC"]
        self.sel = dict(lt=y < .1, gt=y > 1)
        self.edges = equal_count_edges(y, bins)
        self.which = np.digitize(y, self.edges[1:-1])
        self.cache = {}

    def load(self, cid):
        if cid in self.cache:
            return self.cache[cid]
        reg = self.runner.registry[cid]
        target = reg["alias_of"] or cid
        rows = np.asarray(self.val["row_ids"]).astype(str)
        per, dec_all, results = [], [], []
        for s in self.runner.seeds:
            folder = self.runner.output / "configs" / target / f"seed{s}"
            with np.load(folder / "predictions_val_xgb_mlp.npz", allow_pickle=False) as z:
                if not np.array_equal(z["row_ids"].astype(str), rows):
                    raise ValueError(f"{cid}/seed{s}: validation rows differ")
                raw, dec = z["raw"], z["decoded"]
            r = json.loads((folder / "results.json").read_text())
            rows_ = _rows(raw, dec, np.asarray(r["scale"]), self.val)
            if not np.isclose(rows_["J"].mean(), r["losses"]["J"], rtol=1e-9, atol=0):
                raise ValueError(f"{cid}/seed{s}: per-row J mean differs from the saved J")
            per.append(rows_); dec_all.append(dec); results.append(r)
        one = np.ones((1, len(rows)))
        point = [seed_values(p, one, self.sel) for p in per]
        boot = [seed_values(p, self.W, self.sel) for p in per]
        keys = point[0].keys()
        c = dict(point={k: float(np.mean([p[k][0] for p in point])) for k in keys},
                 seeds={k: [float(p[k][0]) for p in point] for k in keys},
                 boot={k: np.mean([b[k] for b in boot], 0) for k in keys},
                 per=per, dec=np.asarray(dec_all), results=results,
                 flat=rep.flat_metrics(results))
        self.cache[cid] = c
        return c

    def change(self, cand, ref, key):
        a, b = self.load(cand), self.load(ref)
        sign = 1 if HIGHER[key] else -1
        with np.errstate(invalid="ignore", divide="ignore"):
            p = sign * (a["point"][key] / b["point"][key] - 1)
            bt = sign * (a["boot"][key] / b["boot"][key] - 1)
        c = dict(point=float(p), lo=float(np.nanpercentile(bt, 2.5)), hi=float(np.nanpercentile(bt, 97.5)),
                 abs=float(a["point"][key] - b["point"][key]))
        m = self.margin
        c["status"] = ("unclear" if not np.isfinite(p) else "better" if p >= m and c["lo"] > 0 else
                       "worse" if p <= -m and c["hi"] < 0 else "same" if c["lo"] >= -m and c["hi"] <= m else "unclear")
        return c

    def bins(self, ids, ref):
        """Per eC bin and set: eC RMSE / relative RMSE / within-bin R², bias, eD RMSE, presence F1 (seed means with
        bootstrap intervals and the paired difference to ref)."""
        y = self.val["eC"]
        out = []
        for b in range(len(self.edges) - 1):
            m = self.which == b
            entry = dict(lo=float(y[m].min()), hi=float(y[m].max()), median_eC=float(np.median(y[m])), n=int(m.sum()),
                         sources=int(len(set(np.asarray(self.val["source_ids"])[m]))), sets={})
            vals = {}
            for cid in ids:
                c = self.load(cid)
                P = c["dec"][:, m, 3]
                W = self.W[:, m]
                one = np.ones((1, int(m.sum())))
                v = {}
                for w, tag in ((one, "point"), (W, "boot")):
                    em = [weighted_metrics(y[m], p, w) for p in P]
                    v[tag] = {k: np.nanmean([e[k] for e in em], 0) for k in ("rmse", "rel_rmse", "r2")}
                    with np.errstate(invalid="ignore", divide="ignore"):
                        v[tag]["eD"] = np.mean([np.sqrt(w @ r["eD"][m] / w.sum(1)) for r in c["per"]], 0)
                        v[tag]["f1_mean"] = np.mean([np.mean([macro_f1(r[f"cm_{k}"][:, m], w) for k in KINDS], 0)
                                                     for r in c["per"]], 0)
                vals[cid] = v
                entry["sets"][cid] = {"bias": float(np.median(P.mean(0) - y[m]))}
            for cid in ids:
                for k, _, _ in BIN_METRICS:
                    v, r = vals[cid], vals[ref]
                    with np.errstate(invalid="ignore"):
                        d = v["boot"][k] - r["boot"][k]
                    entry["sets"][cid][k] = dict(value=float(v["point"][k][0]),
                                                 lo=float(np.nanpercentile(v["boot"][k], 2.5)),
                                                 hi=float(np.nanpercentile(v["boot"][k], 97.5)),
                                                 diff=float(v["point"][k][0] - r["point"][k][0]),
                                                 diff_lo=float(np.nanpercentile(d, 2.5)),
                                                 diff_hi=float(np.nanpercentile(d, 97.5)))
            out.append(entry)
        return out


# ---------------------------------------------------------------- figures

def bin_figure(sc, bins, ids, labels, path, train_eC=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ml.compare_val_by_ec import _log_ec_ticks, _tidy, mark
    ids = ids[:len(COLORS)]
    y = sc.val["eC"]
    pos = y[y > 0]
    lo_x = 10.0 ** np.floor(np.log10(np.quantile(pos, .02)))
    hi_x = float(y.max()) * 1.1
    rows = 1 + len(BIN_METRICS) + 1
    fig, axes = plt.subplots(rows, 1, figsize=(13, 2.6 * rows), sharex=True)
    ax = axes[0]
    hb = np.geomspace(lo_x, hi_x, 121)
    ax.hist(y, bins=hb, weights=np.full(len(y), 1 / len(y)), color="#8a8a85", alpha=.45, label=f"validation (n={len(y)})")
    if train_eC is not None:
        ax.hist(train_eC, bins=hb, weights=np.full(len(train_eC), 1 / len(train_eC)), histtype="step", color="#24323a",
                lw=1.4, label=f"train (n={len(train_eC)})")
    ax.set(ylabel="fraction of rows", title="eC distributions; points below sit at each metric bin's median eC")
    _tidy(ax); ax.legend(frameon=False, fontsize=8)
    x = np.array([b["median_eC"] for b in bins])
    dodge = 10 ** ((np.arange(len(ids)) - (len(ids) - 1) / 2) * .004 * np.log10(hi_x / lo_x))
    panels = list(BIN_METRICS) + [("bias", "bias (median predicted − true eC)", None)]
    for ax, (key, label, _) in zip(axes[1:], panels):
        for c, cid in enumerate(ids):
            if key == "bias":
                v = np.array([b["sets"][cid]["bias"] for b in bins])
                ax.plot(x * dodge[c], v, "o-", ms=4.5, color=COLORS[c], label=labels[cid])
                continue
            v = np.array([b["sets"][cid][key]["value"] for b in bins])
            lo = np.array([b["sets"][cid][key]["lo"] for b in bins])
            hi = np.array([b["sets"][cid][key]["hi"] for b in bins])
            ax.errorbar(x * dodge[c], v, yerr=[np.maximum(v - lo, 0), np.maximum(hi - v, 0)], fmt="o-", ms=4.5,
                        lw=1.3, capsize=2.2, color=COLORS[c], label=labels[cid])
        if key == "r2":
            ax.set_yscale("symlog", linthresh=1)
        if key == "bias":
            ax.axhline(0, color="#24323a", lw=.7)
        ax.set_ylabel(label, fontsize=9)
        _tidy(ax, True)
        mark(ax)
    axes[1].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlim(lo_x, hi_x)
    _log_ec_ticks(list(axes), lo_x, hi_x)
    axes[-1].set_xlabel("true eC (log; 10 equal-count validation bins)")
    fig.tight_layout()
    fig.savefig(path, dpi=105)
    plt.close(fig)


# ---------------------------------------------------------------- report

def cell(c):
    if not c:
        return "—"
    return (f"<b>{100 * c['point']:+.1f}%</b> <small>[{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}]</small> "
            f"{rep.badge(c['status'])}")


def fmt(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:.4g}"


def metrics_tables(sc, ids, labels, ref):
    out = []
    for title, keys in (("Headline targets", HEADLINE), ("Every output", PER_OUTPUT)):
        head = ["Set", "Inputs"] + [html.escape(LABEL[k]) for k in keys]
        rows = []
        for cid in ids:
            c = sc.load(cid)
            n = sc.runner.registry[cid]["n_features"]
            cells = []
            for k in keys:
                v = f"{fmt(c['point'][k])} <small>({fmt(min(c['seeds'][k]))}–{fmt(max(c['seeds'][k]))})</small>"
                cells.append(v if cid == ref else v + "<br>" + cell(sc.change(cid, ref, k)))
            rows.append([f"<b>{html.escape(labels[cid])}</b>", str(n)] + cells)
        out.append(f"<h3>{title}</h3>" + rep.table(head, rows, 1))
    return "".join(out)


def flat_table(sc, ids, labels):
    flats = {cid: sc.load(cid)["flat"] for cid in ids}
    keys = list(next(iter(flats.values())))
    rows = [[html.escape(k)] + [fmt(flats[c][k]) for c in ids] for k in keys]
    return rep.table(["Metric (mean over seeds)"] + [html.escape(labels[c]) for c in ids], rows, 1)


def bin_table(bins, ids, labels, ref):
    head = ["Bin", "true eC range", "rows"] + [f"{html.escape(labels[c])}: eC RMSE (Δ vs {html.escape(labels[ref])})"
                                               for c in ids]
    rows = []
    for i, b in enumerate(bins, 1):
        cells = []
        for c in ids:
            e = b["sets"][c]["rmse"]
            d = "" if c == ref else (f"<br><small>{e['diff']:+.3g} [{e['diff_lo']:+.3g}, {e['diff_hi']:+.3g}]</small>")
            cells.append(f"{e['value']:.3g}{d}")
        rows.append([str(i), f"{b['lo']:.3g}–{b['hi']:.3g}", str(b["n"])] + cells)
    return rep.table(head, rows, 1)


def write_csv(output, sc, ids, labels, ref, bins):
    with open(output / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "label", "n_inputs", "metric", "value_mean", "seed_min", "seed_max",
                    f"improvement_vs_{ref}", "lo", "hi", "status"])
        for cid in ids:
            c = sc.load(cid)
            for k, _, _ in METRICS:
                x = sc.change(cid, ref, k) if cid != ref else {}
                w.writerow([cid, labels[cid], sc.runner.registry[cid]["n_features"], k, c["point"][k],
                            min(c["seeds"][k]), max(c["seeds"][k]), x.get("point"), x.get("lo"), x.get("hi"),
                            x.get("status")])
    with open(output / "bins.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bin", "eC_lo", "eC_hi", "rows", "set", "metric", "value", "lo", "hi", f"diff_vs_{ref}", "diff_lo",
                    "diff_hi"])
        for i, b in enumerate(bins, 1):
            for cid in ids:
                for k, _, _ in BIN_METRICS:
                    e = b["sets"][cid][k]
                    w.writerow([i, b["lo"], b["hi"], b["n"], cid, k, e["value"], e["lo"], e["hi"], e["diff"],
                                e["diff_lo"], e["diff_hi"]])


OPTIMISM = ("<p class='note'><b>Selection optimism.</b> Every choice here is made on the validation set, so the "
            "selected set's validation scores are optimistic; the bootstrap intervals do not remove that. A claim of "
            "a real gain needs the untouched test set, which these scripts never load.</p>")


LEAD_KEYS = ("eC", "J", "lt", "gt", "eD", "f1_mean", "f1_any")


def leaderboard(sc, ids, labels, ref, output=None):
    """Leaderboard like the ablation reports: every set sorted by eC RMSE (mean over seeds, seed range), improvement vs
    the reference and vs B (all22), ranks by eC and J. Writes leaderboard.csv to `output` if given. Returns HTML."""
    regs = sc.runner.registry
    pt = {c: sc.load(c)["point"] for c in ids}
    order = sorted(ids, key=lambda c: (pt[c]["eC"], regs[c]["n_features"], c))
    rank = {k: {c: i + 1 for i, c in enumerate(sorted(ids, key=lambda c: (pt[c][k], regs[c]["n_features"], c)))}
            for k in ("eC", "J")}
    refs = [r for r in dict.fromkeys([ref, "B"]) if r in ids]
    rows, csv_rows = [], []
    for c in order:
        seeds = sc.load(c)["seeds"]
        ch = {(r, k): (sc.change(c, r, k) if c != r else None) for r in refs for k in LEAD_KEYS}
        what = regs[c].get("change", "")
        alias = regs[c].get("alias_of")
        rows.append([f"<b>{html.escape(labels.get(c, c))}</b>" + (f"<br><small>= {html.escape(alias)}</small>" if alias else ""),
                     html.escape(what), str(regs[c]["n_features"]),
                     f"{fmt(pt[c]['eC'])}<br><small>[{fmt(min(seeds['eC']))}, {fmt(max(seeds['eC']))}]</small>",
                     *(cell(ch[(r, "eC")]) for r in refs),
                     f"{fmt(pt[c]['lt'])} / {fmt(pt[c]['gt'])}",
                     *(f"{cell(ch[(r, 'lt')])}<br>{cell(ch[(r, 'gt')])}" if ch[(r, 'lt')] else "—" for r in refs),
                     f"{fmt(pt[c]['J'])}<br><small>[{fmt(min(seeds['J']))}, {fmt(max(seeds['J']))}]</small>",
                     *(cell(ch[(r, "J")]) for r in refs),
                     f"{fmt(pt[c]['f1_mean'])} / {fmt(pt[c]['f1_any'])}",
                     f"{rank['eC'][c]} / {rank['J'][c]}"])
        for r in refs:
            csv_rows.append([c, labels.get(c, c), what, alias or "", regs[c]["n_features"], rank["eC"][c], rank["J"][c], r]
                            + [x for k in LEAD_KEYS for x in (pt[c][k], *((ch[(r, k)]["point"], ch[(r, k)]["lo"],
                               ch[(r, k)]["hi"], ch[(r, k)]["status"]) if ch[(r, k)] else ("", "", "", "")))])
    if output is not None:
        with open(Path(output) / "leaderboard.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["set", "label", "what", "alias_of", "n_inputs", "rank_eC", "rank_J", "reference"]
                       + [f"{k}_{x}" for k in LEAD_KEYS for x in ("value", "improvement", "lo", "hi", "status")])
            w.writerows(csv_rows)
    rl = [html.escape(labels.get(r, r)) for r in refs]
    head = (["Set", "What", "Inputs", "eC RMSE<br><small>[seed range]</small>"]
            + [f"Improvement vs {r}, eC" for r in rl] + ["eC RMSE, eC &lt; 0.1 / &gt; 1"]
            + [f"Improvement vs {r}, eC &lt; 0.1 / &gt; 1" for r in rl] + ["J<br><small>[seed range]</small>"]
            + [f"Improvement vs {r}, J" for r in rl] + ["presence F1 (mean of 3) / any-corruption F1", "rank eC / J"])
    return ("<p class='note'>Every set, sorted by validation eC RMSE (mean over seeds; seed range in brackets). "
            "Improvement: positive = better, 95% source-bootstrap interval, status at the margin. Inputs = all model "
            "inputs. Also in leaderboard.csv.</p>" + rep.table(head, rows, 3))


def leaderboard_plot(sc, ids, labels, path):
    """The ablation reports' leaderboard plot (fft_ablation_report.forest): every set's % change vs B in eC RMSE and J
    (lower is better), 95% source-bootstrap interval, B = vertical line at 0, dotted margin lines, colour = status.
    Sorted by eC RMSE; labels carry the number of model inputs. Returns False if B is not among the sets."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if "B" not in ids:
        return False
    regs = sc.runner.registry
    ids = sorted([c for c in ids if c != "B"], key=lambda c: (sc.load(c)["point"]["eC"], regs[c]["n_features"], c))
    fig, axes = plt.subplots(1, 2, figsize=(12, .28 * len(ids) + 1.4), sharey=True)
    y = np.arange(len(ids))[::-1]
    for ax, key, lab in ((axes[0], "eC", "eC RMSE"), (axes[1], "J", "J")):
        ch = [sc.change(c, "B", key) for c in ids]          # improvement (positive = better) -> change (lower = better)
        col = ["#0a7a3e" if c["status"] == "better" else "#b3261e" if c["status"] == "worse" else "#5a6a73" for c in ch]
        ax.hlines(y, [-100 * c["hi"] for c in ch], [-100 * c["lo"] for c in ch], color=col, lw=1.6)
        ax.scatter([-100 * c["point"] for c in ch], y, color=col, s=18, zorder=3)
        ax.axvline(0, color="#24323a", lw=.8)
        for m in (-100 * sc.margin, 100 * sc.margin):
            ax.axvline(m, color="#999", lw=.7, ls=":")
        ax.set_xlabel(f"{lab}: % change vs {labels.get('B', 'B')} (lower is better)")
        ax.grid(axis="x", alpha=.3)
    axes[0].set_yticks(y, [f"{labels.get(c, c)} ({regs[c]['n_features']})" for c in ids], fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)
    return True


def report(output, title, intro, sc, ids, labels, ref, sections=(), plot_ids=None, train_eC=None, plot_groups=None):
    """HTML report + metrics.csv + bins.csv: sections (list of (heading, html)) after the shared tables. The eC-bin
    figure shows plot_ids (default ids); plot_groups (list of (caption, ids)) draws one figure per group instead.
    Each figure holds at most len(COLORS) sets, ref always among them."""
    output = Path(output)
    (output / "assets").mkdir(exist_ok=True)
    bins = sc.bins(ids, ref)
    figures = []
    for i, (caption, group) in enumerate(plot_groups or [("", plot_ids or ids)]):
        group = [c for c in group if c in ids][:len(COLORS)]
        if ref in ids and ref not in group:
            group = [ref] + group[:len(COLORS) - 1]
        name = "bins.png" if i == 0 else f"bins_{i + 1}.png"
        bin_figure(sc, bins if group == ids else sc.bins(group, ref), group, labels, output / "assets" / name, train_eC)
        figures.append((f"<p class='note'><b>{html.escape(caption)}</b></p>" if caption else "") + f"<img src='assets/{name}'>")
    write_csv(output, sc, ids, labels, ref, bins)
    lead_plot = (("<p class='note'>Every set against B (all22 only, the vertical line at 0), sorted by eC RMSE: % "
                  "change in eC RMSE and J with the 95% source-bootstrap interval (lower is better; green = better "
                  f"beyond the {100 * sc.margin:g}% margin, red = worse, grey = inconclusive; dotted = margin). "
                  "Brackets: model inputs.</p><img src='assets/leaderboard_vs_B.png' alt='Change vs B'>")
                 if leaderboard_plot(sc, ids, labels, output / "assets" / "leaderboard_vs_B.png") else "")
    body = [f"<h1>{html.escape(title)}</h1>", intro, OPTIMISM,
            "<h2>Leaderboard</h2>", lead_plot,
            "<details><summary>Leaderboard table (every target, vs the reference and B)</summary>",
            leaderboard(sc, ids, labels, ref, output), "</details>",
            *(f"<h2>{html.escape(h)}</h2>{x}" for h, x in sections),
            f"<h2>All targets against {html.escape(labels[ref])}</h2>",
            f"<p class='note'>Mean over seeds ({', '.join(map(str, sc.runner.seeds))}); seed range in parentheses. "
            f"Second line: improvement vs {html.escape(labels[ref])} (positive = better; errors and losses lower, F1 "
            f"higher), 95% interval from {len(sc.W)} resamples of the {len(set(np.asarray(sc.val['source_ids'])))} "
            f"validation sources (same resamples for every set), status at margin {100 * sc.margin:g}%. "
            "Any-corruption F1 is derived from the three presence outputs (any p ≥ 0.5 vs any injected corruption); "
            "the model has no separate detection output.</p>",
            metrics_tables(sc, ids, labels, ref),
            "<h2>Performance per eC bin</h2>",
            "<p class='note'>Ten equal-count bins of validation eC, shared by all sets (as ml.compare_val_by_ec); "
            "intervals: 95% source bootstrap. Within-bin R² is unstable where a bin's eC spread is small. Dotted lines "
            "at eC = 0.05 and 1.</p>", *figures,
            bin_table(bins, ids, labels, ref),
            "<details><summary>Every per-output metric (task_metrics and raw_losses, mean over seeds)</summary>",
            flat_table(sc, ids, labels), "</details>",
            "<p class='note'>Files: leaderboard.csv, metrics.csv (every bootstrapped metric and change), bins.csv (per-bin values and "
            "differences), registry.json (definitions and input counts).</p>"]
    (output / "report.html").write_text(f"<!doctype html><meta charset='utf-8'><title>{html.escape(title)}</title>"
                                        f"{STYLE}{rep.CSS}" + "\n".join(body))
    return bins


def units_list(units, cat):
    return ", ".join(f"<code>{html.escape(u)}</code>" for u in units) or "—"


def train_eC(cat):
    return np.asarray(cat.train["eC"])
