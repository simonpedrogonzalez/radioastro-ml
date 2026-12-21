"""Tables (CSV), figures (PDF + PNG), captions and report.html of the final evaluation, from saved files only."""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import numpy as np

from ml import multitask as mt

KINDS = mt.KINDS
LINKS = (("Source census (template IDs, bands, configurations, on-source time)", "runs/v220-source-census/report.html"),
         ("Flux audit (original CLEAN vs pipeline flux)", "runs/dataset-v2-220-flux-check-20261201/report.html"),
         ("Negative-damage audit (original 143-template collection)",
          "runs/dataset-v2-negative-damage-audit-20261116/report.html"),
         ("Training parity vs phase strength", "runs/parity-vs-phase-v220-train/report.html"),
         ("Pipeline QA (target self-calibration, measured before vs after eC)",
          "runs/vla-pipeline-qa-v2-220-test-256-center-on-20261207/report.html"))
STYLE = ("<style>body{font:15px system-ui;max-width:1250px;margin:auto;padding:1.5rem;color:#24323a}"
         "img{max-width:100%}table{border-collapse:collapse;margin:.5rem 0 1.2rem;font-size:13px}td,th{padding:.25rem"
         " .5rem;border:1px solid #ccd;text-align:right}td:first-child,th:first-child{text-align:left}"
         "th{background:#eef3f6}.note{color:#4a5a63}.warn{color:#b3261e;font-weight:600}</style>")


def write_csv(path, rows):
    rows = list(rows)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else ("" if v is None else v)
                        for k, v in r.items()})


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def cell(m, d=4):
    """value [lo, hi] of a scores.summary entry; 'unavailable' when undefined."""
    if m is None or m.get("value") is None:
        return "unavailable" + (f" ({m['eligible']}/{m['draws']} draws)" if m and "eligible" in m else "")
    s = f"{m['value']:.{d}g}"
    if m.get("lo") is not None:
        s += f" [{m['lo']:.{d}g}, {m['hi']:.{d}g}]"
        if m.get("eligible") is not None and m["eligible"] < m.get("draws", m["eligible"]):
            s += f" ({m['eligible']}/{m['draws']} draws)"
    return s


def seeds_range(m, d=4):
    v = [x for x in (m or {}).get("seeds", []) if x is not None]
    return f"{min(v):.{d}g}–{max(v):.{d}g}" if len(v) > 1 else "—"


def table(head, rows):
    h = "".join(f"<th>{html.escape(str(x))}</th>" for x in head)
    b = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    _plt().close(fig)


# ---------------------------------------------------------------- figures

def figure2(pred, severity, stem):
    """Predicted vs true eC and signed damages (all and active only), and eC RMSE vs severity."""
    plt = _plt()
    truth, dec, mask = pred["truth"], pred["decoded"].mean(0), pred["mask"]
    b = pred["b"].astype(bool)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    colors = [mt.MASK_COLORS[m] for m in mask]
    ax = axes[0, 0]
    ax.scatter(truth["eC"], dec[:, 3], s=4, c=colors, alpha=.5, lw=0)
    lim = [max(1e-3, min(truth["eC"].min(), dec[:, 3].min())), max(truth["eC"].max(), dec[:, 3].max())]
    ax.plot(lim, lim, color="#24323a", lw=.8)
    ax.set(xscale="log", yscale="log", xlabel="true eC", ylabel="predicted eC (mean of seeds)", title="eC")
    for k, kind in enumerate(KINDS):
        for row, sel, label in ((0, np.ones(len(mask), bool), "all cases"), (1, b[:, k], "active only")):
            ax = axes[row, k + 1]
            t, p = np.where(b[:, k], truth["d"][:, k], 0.)[sel], dec[sel, k]
            ax.scatter(t, p, s=4, c=np.asarray(colors)[sel], alpha=.5, lw=0)
            lo, hi = min(t.min(), p.min()), max(t.max(), p.max())
            ax.plot([lo, hi], [lo, hi], color="#24323a", lw=.8)
            ax.axhline(0, color="#9aa", lw=.5); ax.axvline(0, color="#9aa", lw=.5)
            ax.set(xscale="symlog", yscale="symlog", xlabel=f"true ΔC {kind}", ylabel=f"predicted ΔC {kind}",
                   title=f"ΔC {kind}, {label} (n={int(sel.sum())})")
    ax = axes[1, 0]
    if severity:
        bins = severity["bins"]
        x = np.arange(len(bins))
        val = [b_["rmse"]["value"] if b_["rmse"]["value"] is not None else np.nan for b_ in bins]
        lo = [b_["rmse"]["lo"] if b_["rmse"]["lo"] is not None else np.nan for b_ in bins]
        hi = [b_["rmse"]["hi"] if b_["rmse"]["hi"] is not None else np.nan for b_ in bins]
        ax.errorbar(x, val, yerr=[np.subtract(val, lo), np.subtract(hi, val)], fmt="o", color="#2a78d6", capsize=3)
        ax.set_xticks(x, [f"{b_['label']}\nn={b_['n']}" for b_ in bins], rotation=60, fontsize=7)
        ax.set(yscale="log", ylabel="eC RMSE (95% source interval)", title="eC RMSE by true severity (training bins)")
    for m in range(8):
        axes[0, 0].scatter([], [], s=12, color=mt.MASK_COLORS[m], label=mt.MASK_LABELS[m])
    axes[0, 0].legend(fontsize=7, frameon=False, markerscale=1.5)
    for a in axes.flat:
        a.grid(color="#d9dee1", lw=.5, alpha=.7)
    fig.tight_layout()
    save(fig, stem)


def figure3(pred, strength, stem):
    """PR curves with prevalence baselines and recall at 0.5 versus injected strength."""
    from sklearn.metrics import precision_recall_curve
    plt = _plt()
    dec, b = pred["decoded"], pred["b"].astype(bool)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    for k, kind in enumerate(KINDS):
        ax = axes[0, k]
        for s in range(dec.shape[0]):
            p, r, _ = precision_recall_curve(b[:, k], dec[s, :, 4 + k])
            ax.plot(r, p, lw=1, alpha=.8, label=f"seed {pred['seeds'][s]}")
        ax.axhline(b[:, k].mean(), color="#24323a", ls=":", lw=1, label=f"prevalence {b[:, k].mean():.2f}")
        ax.set(xlabel="recall", ylabel="precision", title=f"{kind} presence (positive class)", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(fontsize=7, frameon=False)
    axes[0, 3].axis("off")
    for ax, (name, rows) in zip(axes[1], (strength or {}).items()):
        x = np.arange(len(rows))
        val = [r["recall"]["value"] if r["recall"]["value"] is not None else np.nan for r in rows]
        lo = [r["recall"]["lo"] if r["recall"]["lo"] is not None else np.nan for r in rows]
        hi = [r["recall"]["hi"] if r["recall"]["hi"] is not None else np.nan for r in rows]
        ax.errorbar(x, val, yerr=[np.subtract(val, lo), np.subtract(hi, val)], fmt="o", color="#eb6834", capsize=3)
        ax.set_xticks(x, [f"{r['label']}\nn={r['n']}" for r in rows], rotation=45, fontsize=7)
        ax.set(ylim=(0, 1.02), ylabel="recall at p ≥ 0.5", title=f"recall vs {name} (development bins)")
    for a in axes.flat:
        a.grid(color="#d9dee1", lw=.5, alpha=.7)
    fig.tight_layout()
    save(fig, stem)


def figure4(pairs, stem):
    """Predicted vs measured eC before and after on common pairs; identical axes; changed vs reused."""
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharex=True, sharey=True)
    vals = np.concatenate([pairs["before_true"], pairs["before_pred"], pairs["after_true"], pairs["after_pred"]])
    vals = vals[np.isfinite(vals) & (vals > 0)]
    lim = (vals.min() * .8, vals.max() * 1.25) if vals.size else (1e-3, 10)
    for ax, side in zip(axes, ("before", "after")):
        for status, marker, color in (("changed", "o", "#2a78d6"), ("reused", "s", "#eb6834")):
            sel = pairs["status"] == status
            ax.scatter(pairs[f"{side}_true"][sel], pairs[f"{side}_pred"][sel], s=6, marker=marker, color=color,
                       alpha=.5, lw=0, label=f"{status} (n={int(sel.sum())})")
        ax.plot(lim, lim, color="#24323a", lw=.8)
        ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=f"measured eC {side}",
               ylabel="predicted eC (mean of seeds)", title=f"{side} self-calibration")
        ax.grid(color="#d9dee1", lw=.5, alpha=.7)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, stem)


# ---------------------------------------------------------------- HTML

def html_report(out):
    """report.html linking every table, figure, caption, coverage table and provenance file that exists."""
    out = Path(out)
    parts = [f"<html><head><meta charset='utf-8'><title>Final evaluation</title>{STYLE}</head><body>",
             "<h1>Final evaluation — v1 PICK4, xgb_mlp (paper candidate)</h1>",
             "<p class='note'>Plan: docs/paper_final_evaluation.md. Validation results (Table 2) are selection "
             "evidence; Tables 3–4 are the held-out test results of the frozen model. Every interval is a 95% "
             "source-bootstrap interval conditional on the fitted models.</p>"]
    parts += section1(out) + section2(out) + section3(out) + section4(out) + comparison(out)
    files = sorted(f for f in (p.relative_to(out) for p in out.rglob("*") if p.is_file())
                   if f.suffix in (".csv", ".png", ".pdf", ".json", ".txt")
                   and not {"bundle", "predictions", "shadow"} & set(f.parts))
    parts.append("<h2>All small assets</h2><ul>" + "".join(f"<li><a href='{html.escape(str(f))}'>{html.escape(str(f))}"
                                                           "</a></li>" for f in files) + "</ul>")
    parts.append("<h2>Existing reports reused (CHPC run directories)</h2><ul>" + "".join(
        f"<li>{html.escape(t)}: <code>{html.escape(p)}</code></li>" for t, p in LINKS) + "</ul></body></html>")
    (out / "report.html").write_text("\n".join(parts))
    return out / "report.html"


def comparison(out):
    """Old run against this run for every quoted number (written by the compare stage)."""
    path = out / "comparison.json"
    if not path.exists():
        return []
    c = read_json(path)
    fmt = lambda v: "" if v is None else (f"{v:.5g}" if isinstance(v, float) else str(v))
    rows = "".join(f"<tr><td>{html.escape(r['group'])}</td><td>{html.escape(str(r['item']))}</td>"
                   f"<td>{html.escape(r['quantity'])}</td><td>{fmt(r['old'])}</td><td>{fmt(r['new'])}</td>"
                   f"<td>{fmt(r['change'])}</td></tr>" for r in c["rows"])
    return [f"<h2>Old run against this run</h2><p class='note'>Old: <code>{html.escape(c['old'])}</code> (field-grouped "
            f"expert folds); new: this run (template-grouped). <a href='comparison.csv'>comparison.csv</a></p>"
            f"<table><tr><th>group</th><th>item</th><th>quantity</th><th>old</th><th>new</th><th>new − old</th></tr>"
            f"{rows}</table>"]


def _img(out, stem, caption):
    if not (out / f"{stem}.png").exists():
        return [f"<p class='note'>{html.escape(stem)}: not produced yet.</p>"]
    (out / f"{stem}.caption.txt").write_text(caption)
    return [f"<figure><img src='{stem}.png'><figcaption>{html.escape(caption)} "
            f"<a href='{stem}.pdf'>PDF</a> · <a href='{stem}.caption.txt'>caption</a></figcaption></figure>"]


def section1(out):
    s = ["<h2>1. Dataset (Table 1, Figure 1)</h2>"]
    t1 = read_json(out / "dataset" / "table1.json")
    if t1:
        cols = ["split", "collection", "templates", "cases", "controls", "recipes", "per_combination"]
        s.append(table(cols, [[html.escape(str(r.get(c))) for c in cols] for r in t1]))
        s.append("<p><a href='dataset/table1.csv'>table1.csv</a> · <a href='dataset/supplement.csv'>supplement.csv</a>"
                 " (median, quartiles, 5–95% of eC, eD and active ΔC_k by split and mask; negative and tiny "
                 "negative counts) · <a href='dataset/checks.json'>checks.json</a></p>")
    s += _img(out, "dataset/figure1", "Figure 1. eC, eD and active signed damages ΔC_k by injected error combination, "
              "one colour per split (boxes 25–75%, whiskers 5–95%); zero line on damage panels. Test panels appear "
              "only after the frozen specification exists.")
    audit = read_json(out / "dataset" / "identity_audit.json")
    if audit:
        cross = audit["cross_split_links"]
        s.append(f"<p>Identity audit: {audit['sources']} templates in {audit['groups']} field/parent groups; "
                 f"{audit['repeated_training_objects']} repeated training objects ({audit['repeated_training_sources']}"
                 f" templates); <span class='{'warn' if cross else ''}'>{len(cross)} cross-split links</span>; "
                 f"{len(audit['unreadable'])} unreadable MS. <a href='dataset/identity_audit.json'>audit</a> · "
                 "<a href='dataset/source_keys.csv'>source key table</a> · <a href='dataset/groups.json'>groups</a></p>")
    else:
        s.append("<p class='warn'>Identity audit not run (scripts/paper_final_identity.py, then the dataset stage).</p>")
    return s


def section2(out):
    s = ["<h2>2. Validation: model families with the 99 PICK4 inputs (Table 2)</h2>"]
    t2 = read_json(out / "validation" / "table2.json")
    if t2:
        rows = []
        for r in t2["rows"]:
            m = r["metrics"]
            rows.append([html.escape(r["family"]), cell(m["eC_rmse"]), seeds_range(m["eC_rmse"]), cell(m["eC_r2"]),
                         cell(m["J"]), cell(m["macro_f1_mean"]), cell(m["macro_f1_any"]),
                         cell(r.get("eC_rmse_vs_candidate")) if r.get("eC_rmse_vs_candidate") else "reference"])
        s.append(table(["family", "eC RMSE", "seed range", "eC R²", "J (11 outputs)", "mean presence macro F1",
                        "any-error macro F1", "Δ eC RMSE vs xgb_mlp"], rows))
        s.append(f"<p class='note'>{t2['rows_n']} validation cases from {t2['sources']} sources; {t2['draws']} "
                 f"source draws (seed {t2['boot_seed']}). Per-output scores and settings: "
                 "<a href='validation/table2.csv'>table2.csv</a> · <a href='validation/supplement.csv'>supplement.csv</a>"
                 " · <a href='validation/settings.json'>settings.json</a></p>")
    rec = read_json(out / "validation" / "reconciliation.json")
    if rec:
        s.append("<p>PICK4 reconciliation (historical reference eC RMSE 0.1042): " + "; ".join(
            html.escape(f"{r['run']}: " + (r.get("error") or f"mean eC RMSE {r['eC_rmse_mean']:.4f}"
                        + (f", same matrix {r['same_matrix']}, same rows {r['same_rows']}, same epochs "
                           f"{r['same_epochs']}, max prediction difference {r['max_prediction_difference']:.3g}"
                           if 'vs' in r else ""))) for r in rec["runs"])
                 + " · <a href='validation/reconciliation.json'>details</a></p>")
    if (out / "spec.json").exists():
        s.append("<p>Frozen specification: <a href='spec.json'>spec.json</a> (written before test scoring).</p>")
    return s


def section3(out):
    s = ["<h2>3. Original test (Table 3, Figures 2–3)</h2>"]
    t3 = read_json(out / "test" / "table3.json")
    if t3:
        rows = []
        for key, label in t3["labels"]:
            rows.append([html.escape(label)] + [cell(t3["models"][m].get(key)) for m in t3["models"]])
        s.append(table(["measure"] + list(t3["models"]), rows))
        s.append(f"<p class='note'>{t3['rows_n']} test cases from {t3['sources']} sources; active counts "
                 f"{html.escape(json.dumps(t3['active']))}; {t3['draws']} source draws (seed {t3['boot_seed']}). "
                 "<a href='test/table3.csv'>table3.csv</a> · <a href='test/confusion.json'>confusion counts and "
                 "control false alarms</a></p>")
    s += _img(out, "test/figure2", "Figure 2. Predicted (mean of the three seeds, a display choice) versus true eC and "
              "signed damages ΔC_k on the original test set, both signs and active-only; colours are error "
              "combinations. Lower left: eC RMSE by true severity with bins fixed from training deciles (plus eC<0.1 "
              "and eC>1 summaries), counts and 95% source intervals.")
    s += _img(out, "test/figure3", "Figure 3. Precision–recall curves per error type (positive class, one curve per "
              "seed) with prevalence baselines; recall at threshold 0.5 among positives versus injected strength "
              "(development bins: attenuation, amplification, |φ|, a/SNR0) with 95% source intervals.")
    return s


def section4(out):
    s = ["<h2>4. After target self-calibration (Table 4, Figure 4)</h2>"]
    cov = read_json(out / "pipeline" / "coverage.json")
    if cov:
        s.append(f"<p>{cov['planned']} planned cases, {cov['measured']} with measured final eC; status "
                 f"{html.escape(json.dumps(cov['by_status']))}. <a href='pipeline/coverage.json'>coverage</a> · "
                 "<a href='pipeline/coverage.csv'>per case</a></p>")
        if cov["missing_products"]:
            s.append(f"<p class='warn'>{len(cov['missing_products'])} after products must be recovered from CHPC: "
                     "<a href='pipeline/missing_products.txt'>list</a></p>")
    t4 = read_json(out / "pipeline" / "table4.json")
    if t4:
        rows = [[html.escape(k), str(v["n"]), str(v.get("sources")), cell(v.get("rmse")), cell(v.get("mae")),
                 cell(v.get("r2"))] for k, v in t4["subsets"].items()]
        s.append(table(["after subset", "pairs", "sources", "eC RMSE", "eC MAE", "eC R²"], rows))
        s.append(f"<p>Counts: {html.escape(json.dumps(t4.get('counts', {})))}</p>")
        p = t4["paired"]
        s.append(f"<p>Common pairs (n={p['n']}): prediction RMSE before {cell(p['rmse_before'])}, after "
                 f"{cell(p['rmse_after'])}, change {cell(p['rmse_change'])}; observed eC change (after − before) "
                 f"{cell(p['observed_change'])}. Outcomes: {html.escape(json.dumps(t4['outcomes']))}. "
                 "<a href='pipeline/table4.csv'>table4.csv</a> · <a href='pipeline/v51_accounting.csv'>v5.1 "
                 "accounting</a></p>")
    s += _img(out, "pipeline/figure4", "Figure 4. Predicted versus measured eC before and after target "
              "self-calibration on the same case pairs, identical axes and identity lines; changed after images use "
              "features extracted from their own after products, reused cases their unchanged original inputs.")
    sens = read_json(out / "pipeline" / "autoflag_sensitivity.json")
    if sens:
        s.append("<p>Autoflag sensitivity (on − off final eC): " + html.escape(json.dumps(sens["pairs"])) + "</p>")
    return s
