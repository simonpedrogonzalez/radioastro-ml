"""Report of ml.energy_ablation (docs/energy_ablation_plan.md §4): ml/runs/energy-ablations-v1/report.html.

Scoring, verdicts, intervals, recommendation guard and the all-output table are those of ml.fft_ablation_report
(same 1,000 paired source resamples for every model, 1% practical margin, J recomputed per row and checked against
the saved raw_losses). Sign convention throughout: Δ = relative change of the candidate's score versus the reference
(negative = better); "improvement" columns show −Δ (positive = better).
"""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

import numpy as np

from ml import fft_ablation_report as rep
from ml.compare_val_by_ec import STYLE

KIND_TEXT = {"removal": "removes information", "representation": "changes representation",
             "new statistic": "adds a new statistic", "reference": "reference", "combination": "combination",
             "full model": "full model"}


def comparisons(an, doc, registry, stages):
    by_id = doc["by_id"]
    kind = lambda c: by_id[c]["kind"] if c in by_id else registry[c].get("kind", "")
    out = [dict(x, kind=kind(x["candidate"])) for x in
           (an.compare(c["candidate"], c["vs"], c["question"]) for c in doc["comparisons"]) if x]
    for c in stages.get("combination", []):
        for vs in [doc["reference"]] + registry[c]["blocks"]:
            x = an.compare(c, vs, f"Combination versus {vs}")
            if x:
                out.append(dict(x, kind="combination"))
    full = stages.get("full", [])
    if "K + E0" in full and "K" in full:
        out.append(dict(an.compare("K + E0", "K", "E0 benefit in the full model (K = AP + F)"), kind="full model"))
    for c in full:
        if c not in ("K", "K + E0"):
            for vs, q in (("K + E0", f"Replace E0 by the {registry[c]['arm']} recipe in the full model?"),
                          ("K", f"{registry[c]['arm']} energy recipe benefit in the full model")):
                x = an.compare(c, vs, q)
                if x:
                    out.append(dict(x, kind="full model"))
    return out


def expected_full(selection):
    """Configurations the full-model stage must contain before a verdict: K, K + E0 and every mapped finalist."""
    sel = selection.get("full")
    if not isinstance(sel, dict):
        return None
    return list(dict.fromkeys(["K", "K + E0", *sel.get("mapped", [])]))


def full_verdict(stages, registry, selection, rec_full):
    """The full-model verdict follows the joint guard (fft_ablation_report.recommend with reference K and incumbent
    K + E0) for BOTH lead metrics, so it can never contradict it:
      'pending'            the stage was skipped, or any expected configuration (K, K + E0, each mapped finalist) is
                           not complete — absence is never read as a negative result;
      'remove E0'          the guard chooses K (no energy columns) on both eC and J;
      'keep E0'            it chooses K + E0 on both;
      'replace E0 by X'    it chooses K + X on both;
      'inconclusive'       eC and J choose different configurations (both stated)."""
    sel = selection.get("full")
    expected = expected_full(selection)
    if expected is None:
        return "pending", ("full-model stage not run" + (f" ({sel})" if isinstance(sel, str) else ""))
    missing = [c for c in expected if c not in stages.get("full", [])]
    if missing:
        return "pending", "not complete: " + ", ".join(missing)
    if not rec_full:
        return "pending", "no guard result"

    def outcome(c):
        if c == "K":
            return "remove E0"
        if c == "K + E0":
            return "keep E0"
        return f"replace E0 by {registry[c].get('arm') or c[len('K + '):]}"
    use = {k: rec_full[k]["use"] for k in ("eC", "J")}
    out = {k: outcome(c) for k, c in use.items()}
    if out["eC"] == out["J"]:
        c = use["eC"]
        why = {"remove E0": "K without energy columns passes the joint guard against K + E0 (or is equivalent to the "
                            "guard's choice with fewer inputs) on both eC and J",
               "keep E0": "no full-model alternative passes the joint guard against K + E0 and the simpler K on eC or J"
               }.get(out["eC"], f"{c} passes the joint guard against K + E0 and K on both eC and J")
        return out["eC"], why
    return "inconclusive", (f"the guard chooses {use['eC']} on eC ({out['eC']}) but {use['J']} on J ({out['J']}); "
                            "keep E0 unless further evidence")


def leaderboard(an, ids, total, registry, ref):
    rank = {k: {c: i + 1 for i, c in enumerate(sorted(ids, key=lambda c: (an.point[c][k], total[c], c)))}
            for k in ("eC", "J")}
    out = []
    for c in sorted(ids, key=lambda c: (an.point[c]["eC"], total[c], c)):
        vb = an.compare(c, "B") if c != "B" and "B" in an.sc else None
        vr = an.compare(c, ref) if c != ref and ref in an.sc else None
        out.append(dict(id=c, stage=registry[c].get("stage", ""), kind=registry[c].get("kind", ""),
                        change=registry[c].get("change", ""), comparator=ref, n_features=total[c] - 22,
                        n_inputs=total[c], alias_of=registry[c]["alias_of"], eC=an.point[c]["eC"],
                        eC_min=min(an.seed[c]["eC"]), eC_max=max(an.seed[c]["eC"]), eC_lt=an.point[c]["lt"],
                        eC_gt=an.point[c]["gt"], J=an.point[c]["J"], J_min=min(an.seed[c]["J"]),
                        J_max=max(an.seed[c]["J"]), rank_eC=rank["eC"][c], rank_J=rank["J"][c],
                        d_eC_vs_B=vb and vb["eC"], d_J_vs_B=vb and vb["J"], d_gt_vs_B=vb and vb["gt"],
                        d_eC_vs_ref=vr and vr["eC"], d_J_vs_ref=vr and vr["J"]))
    return out


def scatter(an, ids, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for c in ids:
        col = "#1f77b4" if c.startswith("K") else "#d62728" if " + " in c else "#5a6a73"
        ax.scatter(an.point[c]["eC"], an.point[c]["J"], color=col, s=22)
        ax.annotate(c, (an.point[c]["eC"], an.point[c]["J"]), fontsize=7, xytext=(3, 2), textcoords="offset points")
    ax.set(xlabel="eC RMSE (lower is better)", ylabel="J (lower is better)",
           title="Seed-mean validation scores (grey: individual, red: combination, blue: full model)")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)


def asinh_figure(builder, doc, path):
    """Raw versus asinh(x / a) training distributions of the 15 compressed E0 columns (training-row scales; the fits
    refit them inside each OOF fold). Returns the scales."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ml.energy_asinh import Asinh
    from ml.energy_ablation import recipe
    cols = [(n, v[0]) for n, v, c in builder.columns(recipe(doc, ["E-asinh"])) if c]
    X = np.column_stack([v for _, v in cols])
    t = Asinh(range(len(cols))).fit(X)
    Y = t.transform(X)
    fig, axes = plt.subplots(3, 10, figsize=(24, 7))
    for j, (n, _) in enumerate(cols):
        r, c = divmod(j, 5)
        ax_raw, ax_t = axes[r, 2 * c], axes[r, 2 * c + 1]
        x, y = X[:, j][np.isfinite(X[:, j])], Y[:, j][np.isfinite(Y[:, j])]
        ax_raw.hist(x, bins=50, color="#5a6a73"); ax_t.hist(y, bins=50, color="#1f77b4")
        ax_raw.set_title(n.replace("energy.", ""), fontsize=8); ax_t.set_title(f"asinh(x / {t.a[j]:.3g})", fontsize=8)
        for ax in (ax_raw, ax_t):
            ax.tick_params(labelsize=6); ax.set_yticks([])
    fig.suptitle("Training distributions: raw (grey) versus asinh-compressed (blue). Illustration of the "
                 "representation, not validation performance.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(path, dpi=80); plt.close(fig)
    return {n: float(a) for (n, _), a in zip(cols, t.a)}


def asinh_fits(output, registry, ids):
    out = {}
    for c in ids:
        f = Path(output) / "configs" / (registry[c]["alias_of"] or c) / "asinh.json"
        if f.exists():
            d = json.loads(f.read_text())
            out[c] = {n: dict(full=a, folds=[fold.get(n) for fold in d["oof_folds"]]) for n, a in d["full_train"].items()}
    return out


def write(output, doc, registry, stages, selection, seeds, val, analysis, checks, variants, builder=None, preview=None):
    output = Path(output)
    assets = output / "assets"
    assets.mkdir(exist_ok=True)
    groups = {k: [c for c in stages.get(k, [])] for k in ("individual", "combination", "full")}
    ids = [c for k in groups for c in groups[k]]
    if "B" not in ids:
        (output / "report.html").write_text("<p>No configuration complete yet (B missing).</p>")
        return
    margin = doc["practical_margin"]
    an, total = analysis.of(ids), analysis.total(ids)
    comps = comparisons(an, doc, registry, stages)
    small = groups["individual"] + groups["combination"]
    rec = dict(individual=rep.recommend(an, small, total, [c for c in ("B", "G") if c in an.sc], "E0", margin)
               if "E0" in an.sc else {})
    expected = expected_full(selection)
    if expected and all(c in groups["full"] for c in expected):      # partial stage: no full-model guard (pending)
        rec["full"] = rep.recommend(an, groups["full"], total, [c for c in ("K",) if c in an.sc], "K + E0", margin)
    verdict = full_verdict(stages, registry, selection, rec.get("full"))
    leads = dict(individual=leaderboard(an, groups["individual"], total, registry, "E0"),
                 combination=leaderboard(an, groups["combination"], total, registry, "E0"),
                 full=leaderboard(an, groups["full"], total, registry, "K + E0" if "K + E0" in an.sc else "K"))
    figs = {}
    if len(small) > 1 and "E0" in an.sc:
        rep.forest(an, small, "E0", assets / "forest_vs_E0.png", registry); figs["forest"] = "assets/forest_vs_E0.png"
    if len(groups["full"]) > 1 and "K + E0" in an.sc:
        rep.forest(an, groups["full"], "K + E0", assets / "forest_full.png", registry)
        figs["forest_full"] = "assets/forest_full.png"
    scatter(an, ids, assets / "scatter.png"); figs["scatter"] = "assets/scatter.png"
    scales = None
    if builder is not None:
        try:
            scales = asinh_figure(builder, doc, assets / "asinh.png"); figs["asinh"] = "assets/asinh.png"
        except (ValueError, KeyError) as e:
            scales = f"not drawn: {type(e).__name__}: {e}"
    if preview and Path(preview).exists():
        shutil.copy(preview, assets / "preview.png"); figs["preview"] = "assets/preview.png"
    flat = {}
    for c in ids:
        items = list(rep.flat_metrics(an.sc[c]["results"]).items())
        at = [k for k, _ in items].index("eC R²") + 1
        flat[c] = dict(items[:at] + [("eC RMSE, eC < 0.1", an.point[c]["lt"]), ("eC RMSE, eC > 1", an.point[c]["gt"])]
                       + items[at:])
    write_csv(output, leads, comps, flat)
    winners = {k: min(ids, key=lambda c: (an.point[c][k], total[c], c)) for k in ("eC", "J")}
    fin = list(dict.fromkeys([c for r in rec.values() for k in r for c in (r[k]["winner"], r[k]["use"])]
                             + list(winners.values())))
    refs = [c for c in ("B", "E0", "K + E0") if c in an.sc]
    slices = [an.compare(c, r) for c in fin for r in refs if c != r and (c.startswith("K") == r.startswith("K"))]
    src_imgs = []
    for k, w in winners.items():
        ref = "K + E0" if w.startswith("K") else "E0"
        if w != ref and ref in an.sc:
            name = f"per_source_{k}.png"
            rep.source_plot(an.per_source(w, ref, val), w, ref, assets / name)
            src_imgs.append((f"{w} vs {ref} (numerical {k} winner)", f"assets/{name}"))
    omit = {k: an.omission(groups[k], val) for k in ("individual", "full") if len(groups[k]) > 1}
    tables = {s: variants[s].get("info") for s in ("train", "val")}
    summary = dict(seeds=seeds, margin=margin, winners=winners, verdict=verdict, recommendation=rec, leaderboards=leads,
                   comparisons=comps, selection=selection, slices=slices, omission=omit, all_metrics=flat,
                   checks=checks, tables=tables, asinh_scales_train=scales, asinh_fits=asinh_fits(output, registry, ids),
                   target_scales_identical=len({json.dumps(an.sc[c]["results"][0]["scale"]) for c in ids}) == 1,
                   figures=figs)
    (output / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (output / "report.html").write_text(render(summary, an, registry, val, src_imgs))


def write_csv(output, leads, comps, flat):
    """leaderboard.csv (one row per configuration and leaderboard; `reference` = the matched reference of that
    leaderboard, E0 or K + E0, with its relative deltas and 95% intervals, plus the deltas versus all22 B),
    comparisons.csv (with the comparison kind) and all_metrics.csv. Δ = relative change, negative = better."""
    import csv
    delta = lambda d: [d.get(x) for x in ("point", "lo", "hi", "status")] if d else [None] * 4
    with open(output / "leaderboard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["leaderboard", "id", "stage", "kind", "change", "reference", "n_energy_inputs_beyond_all22",
                    "n_inputs", "alias_of", "eC_rmse_mean", "eC_rmse_min_seed", "eC_rmse_max_seed", "eC_lt0.1_rmse",
                    "eC_gt1_rmse", "J_mean", "J_min_seed", "J_max_seed", "rank_eC", "rank_J",
                    *(f"{m}_rel_vs_reference_{x}" for m in ("eC", "J") for x in ("point", "lo", "hi", "status")),
                    *(f"{m}_rel_vs_B_{x}" for m in ("eC", "J", "eC_gt1") for x in ("point", "lo", "hi", "status"))])
        for board, rows in leads.items():
            for r in rows:
                w.writerow([board, r["id"], r["stage"], r["kind"], r["change"], r["comparator"], r["n_features"],
                            r["n_inputs"], r["alias_of"] or "", r["eC"], r["eC_min"], r["eC_max"], r["eC_lt"], r["eC_gt"],
                            r["J"], r["J_min"], r["J_max"], r["rank_eC"], r["rank_J"],
                            *delta(r["d_eC_vs_ref"]), *delta(r["d_J_vs_ref"]),
                            *delta(r["d_eC_vs_B"]), *delta(r["d_J_vs_B"]), *delta(r["d_gt_vs_B"])])
    with open(output / "comparisons.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "candidate", "reference", "question", "answer",
                    *(f"{k}_{x}" for k, _ in rep.METRICS for x in ("rel", "lo", "hi", "abs", "status"))])
        for c in comps:
            w.writerow([c.get("kind", ""), c["candidate"], c["comparator"], c["question"], c["answer"],
                        *(c[k][x] for k, _ in rep.METRICS for x in ("point", "lo", "hi", "abs", "status"))])
    labels = list(next(iter(flat.values())))
    with open(output / "all_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", *labels])
        for c, m in flat.items():
            w.writerow([c, *(m[l] for l in labels)])


def lead_table(rows, ref):
    head = ["ID", "Change", "Kind", "Inputs", "eC RMSE<br><small>[seed range]</small>", f"Improvement vs {ref}, eC",
            "Improvement vs all22 (B), eC", "J<br><small>[seed range]</small>", f"Improvement vs {ref}, J",
            "Improvement vs all22 (B), J", "eC RMSE, eC &lt; 0.1 / &gt; 1", "rank eC / J"]
    body = [[f"<b>{html.escape(r['id'])}</b>" + (f"<br><small>= {html.escape(r['alias_of'])}</small>" if r["alias_of"] else ""),
             html.escape(r["change"]), html.escape(KIND_TEXT.get(r["kind"], r["kind"])), r["n_inputs"],
             f"{rep.num(r['eC'])}<br><small>[{rep.num(r['eC_min'])}, {rep.num(r['eC_max'])}]</small>",
             rep.improvement_cell(r["d_eC_vs_ref"]), rep.improvement_cell(r["d_eC_vs_B"]),
             f"{rep.num(r['J'])}<br><small>[{rep.num(r['J_min'])}, {rep.num(r['J_max'])}]</small>",
             rep.improvement_cell(r["d_J_vs_ref"]), rep.improvement_cell(r["d_J_vs_B"]),
             f"{rep.num(r['eC_lt'])} / {rep.num(r['eC_gt'])}", f"{r['rank_eC']} / {r['rank_J']}"] for r in rows]
    return rep.table(head, body, left=3)


def render(s, an, registry, val, src_imgs):
    m = s["margin"]
    P = [f"<!doctype html><meta charset='utf-8'><title>Energy feature ablations</title>{STYLE}{rep.CSS}",
         "<h1>Energy features (all22 + xgb_mlp)</h1>",
         f"<p class='note'>Train fit, validation selection ({len(val['eC'])} rows, {len(set(map(str, val['source_ids'])))} "
         f"sources). Seeds {', '.join(map(str, s['seeds']))}; every score is the mean of the per-seed scores. Δ = relative "
         "change versus the reference with a paired 95% interval from 1,000 source resamples (identical for all models); "
         "lower scores are better, so negative Δ is better and “improvement” = −Δ. Selection on this repeatedly used "
         "validation set is exploratory; intervals do not correct the search. Plan: "
         "<code>docs/energy_ablation_plan.md</code>.</p>"]
    v, why = s["verdict"]
    w = s["winners"]
    items = [f"<li><b>Numerical eC winner: {html.escape(w['eC'])}</b> — {html.escape(registry[w['eC']].get('change', ''))} "
             f"(eC RMSE {rep.num(an.point[w['eC']]['eC'])}).</li>",
             f"<li><b>Numerical J winner: {html.escape(w['J'])}</b> — {html.escape(registry[w['J']].get('change', ''))} "
             f"(J {rep.num(an.point[w['J']]['J'])}).</li>",
             f"<li><b>Full model: {html.escape(v)}</b> — {html.escape(why)}.</li>"]
    for scope, r in s["recommendation"].items():
        for k, x in r.items():
            items.append(f"<li><b>Guard ({scope}, {k}):</b> numerical winner {html.escape(x['winner'])}. {x['text']}</li>")
    P.append(f"<div class='answer'><h2>Answer</h2><ul>{''.join(items)}</ul><p class='note'>“Yes” = better on a lead "
             f"metric (≥ {100 * m:g}% with the interval below zero) while the other cannot worsen by more than "
             f"{100 * m:g}% (joint improvement / non-inferiority guard). Numerical rank alone is not evidence.</p></div>")
    # 1. Comparisons.
    P.append("<h2>1. Plain-language comparisons</h2><p class='note'>Removing an energy column does not remove related "
             "information already in all22 (e.g. unnormalized model fluxes).</p>")
    rows = [[html.escape(c["question"]), html.escape(KIND_TEXT.get(c["kind"], c["kind"])),
             f"<b>{html.escape(c['candidate'])}</b> vs {html.escape(c['comparator'])}", rep.change_cell(c["eC"])[4:-5],
             rep.change_cell(c["J"])[4:-5], rep.badge(c["answer"])
             + (f"<br><small>slice regression: {html.escape(', '.join(c['slice_regression']))}</small>"
                if c["slice_regression"] else "")] for c in s["comparisons"]]
    P.append(rep.table(["Question", "Kind", "Comparison", "Δ eC RMSE [95% CI]", "Δ J [95% CI]", "Decision"], rows, left=3))
    # 2-4. Leaderboards.
    sel = s["selection"].get("combination")
    for i, (k, title, ref) in enumerate((("individual", "Individual configurations", "E0"),
                                         ("combination", "Combination", "E0"),
                                         ("full", "Full model (K = AP + F)", "K + E0")), start=2):
        P.append(f"<h2>{i}. {title}</h2>")
        if k == "combination" and sel:
            P.append(f"<p class='note'>Rule: {html.escape(sel.get('rule', ''))}. Lowest-eC edit "
                     f"{html.escape(sel['eC_best'])}, lowest-J edit {html.escape(sel['J_best'])}"
                     + (f"; excluded as incompatible: {html.escape(', '.join(sel['excluded']))}" if sel["excluded"] else "")
                     + (f". <b>Not fitted:</b> {html.escape(sel['skipped'])}" if sel.get("skipped") else "")
                     + ". “Best combination” means best within this small tested pool.</p>")
        if k == "full":
            fsel = s["selection"].get("full")
            P.append(f"<p class='note'>{html.escape(json.dumps(fsel) if isinstance(fsel, dict) else str(fsel or 'not run'))}"
                     "</p>")
        if s["leaderboards"][k]:
            P.append(lead_table(s["leaderboards"][k], ref if ref in an.sc else "K"))
        img = dict(individual="forest", full="forest_full").get(k)
        if img in s["figures"]:
            P.append(f"<img src='{s['figures'][img]}' alt='paired changes'>")
    P.append(f"<h2>5. eC versus J</h2><img src='{s['figures']['scatter']}' alt='eC versus J'>")
    # 6. Finalists.
    P.append("<h2>6. Finalists: slices, sources, omission</h2>")
    P.append(rep.table(["Comparison", "Δ eC RMSE", "Δ J", "Δ eC RMSE, eC &lt; 0.1", "Δ eC RMSE, eC &gt; 1", "Flag"],
                       [[f"<b>{html.escape(c['candidate'])}</b> vs {html.escape(c['comparator'])}",
                         rep.change_cell(c["eC"])[4:-5], rep.change_cell(c["J"])[4:-5], rep.change_cell(c["lt"])[4:-5],
                         rep.change_cell(c["gt"])[4:-5], "<span class='worse'>slice regression: "
                         + html.escape(", ".join(c["slice_regression"])) + "</span>" if c["slice_regression"] else "none"]
                        for c in s["slices"] if c]))
    for title, img in src_imgs:
        P.append(f"<h3>Per validation source: {html.escape(title)}</h3><img src='{img}' alt='{html.escape(title)}'>")
    cnt = lambda lst: ", ".join(f"{html.escape(a)} {b}×" for a, b in sorted(zip(*np.unique(lst, return_counts=True)),
                                                                          key=lambda t: -t[1]))
    for k, o in s["omission"].items():
        P.append(f"<p>{k}: winner with one validation source left out (no refitting): eC {cnt(o['eC'])}; J {cnt(o['J'])}</p>")
    fm = s["all_metrics"]
    labels = list(next(iter(fm.values())))
    order = [r["id"] for k in s["leaderboards"] for r in s["leaderboards"][k]]
    P.append("<h2>7. All targets, every configuration (mean over seeds; also all_metrics.csv)</h2><div style='overflow-x:auto'>"
             + rep.table(["Score", *map(html.escape, order)], [[html.escape(l), *(rep.num(fm[c][l]) for c in order)]
                                                              for l in labels]) + "</div>")
    # 8. Illustrations and checks.
    P.append("<h2>8. Illustrations (not validation evidence)</h2>")
    if "preview" in s["figures"]:
        P.append("<img src='assets/preview.png' alt='Energy variants on a training pair'>")
    else:
        P.append("<p class='note'>Training-pair figure not available (scripts.features.extract_energy_variants --preview).</p>")
    if "asinh" in s["figures"]:
        P.append("<img src='assets/asinh.png' alt='Raw versus asinh distributions'>")
    elif s["asinh_scales_train"]:
        P.append(f"<p class='note'>asinh figure {html.escape(str(s['asinh_scales_train']))}.</p>")
    ck = s["checks"]
    rows = [["Target scales identical across all fits", "yes" if s["target_scales_identical"] else "<span class='worse'>NO</span>"],
            ["Per-row J mean reproduces saved raw_losses J", "yes (checked for every seed on load)"]]
    rows += [[html.escape(k), html.escape(str(x))] for k, x in ck.get("equality", {}).items()]
    for split, t in (ck.get("tables") or {}).items():
        rows.append([f"{split}: log10(s) variant table vs energy table (max |Δ|)", f"{t['log10_s_max_abs_diff']:.2g}"])
        rows.append([f"{split}: R/nominal-RMS conversion vs direct pixels (max relative error)",
                     f"{t['conversion_max_rel_error']:.2g}"])
        rows.append([f"{split}: invalid nominal RMS (E-noise R columns missing)", t["invalid_nominal_rms"]])
        rows.append([f"{split}: residual tail available (non-zero residual)", t["tail_available"]])
    rows.append(["Aliases (identical input matrices and fit-time transforms)",
                 html.escape(", ".join(f"{r['id']} = {r['alias_of']}" for k in s["leaderboards"]
                                       for r in s["leaderboards"][k] if r["alias_of"]) or "none")])
    P.append("<h2>9. Checks</h2>" + rep.table(["Check", "Result"], rows))
    for c, d in s["asinh_fits"].items():
        P.append(f"<details><summary>asinh scales of <b>{html.escape(c)}</b> (full train; per OOF fold)</summary>"
                 + rep.table(["Column", "a (full train)", "a per fold"],
                             [[html.escape(n), rep.num(x["full"]), ", ".join(rep.num(f) for f in x["folds"])]
                              for n, x in d.items()]) + "</details>")
    P.append("<details><summary>Exact added columns per configuration</summary><ul class='note'>" + "".join(
        f"<li><b>{html.escape(c)}</b>: {html.escape(', '.join(registry[registry[c]['alias_of'] or c].get('added_features', [])))}</li>"
        for c in order) + "</ul></details>")
    return "".join(P)
