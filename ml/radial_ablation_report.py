"""Report of ml.radial_ablation (docs/radii_ablation_plan.md §5, docs/radial_fourier_plan.md §5).

Scoring, verdicts, intervals, recommendation and the all-output table are those of ml.fft_ablation_report (same
1,000 source resamples for every model, 1% practical margin, J recomputed per row and checked against raw_losses).
Answers in the order the plans ask: best individual version, best combination, C versus R, PSF, angular cells,
where a harmonic gain comes from, recommendation and trade-offs; then leaderboards, combinations, joint and
incumbent stages, finalists, all outputs, checks.
"""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

import numpy as np

from ml import fft_ablation_report as rep
from ml.compare_val_by_ec import STYLE

STAGES = ("radii", "radii-comb", "harmonics", "harmonics-comb", "combined", "incumbent")
QUESTIONS = {
    "C versus R": [("C", "G"), ("R", "G"), ("A", "C"), ("A", "R")],
    "Does PSF help?": [("P", "G"), ("AP", "A"), ("H11", "H0"), ("H12", "H3")],
    "Do angular cells help? (against the matched Grid-control)": [
        ("Grid-control", "A"), ("Cells-4", "Grid-control"), ("Cells-8", "Grid-control"),
        ("Cells-mean", "Grid-control"), ("Pooled-8", "Grid-control")],
    "Where does a harmonic gain come from?": [
        ("H0", "G"), ("H3", "H0"), ("H9", "H3"), ("H10", "H10-control"), ("H12", "H3"), ("H7", "H7-control")],
}
MECHANISM = {("H0", "G"): "radial means / L1 / Q", ("H3", "H0"): "angular strength", ("H9", "H3"): "angular orientation",
             ("H10", "H10-control"): "radial phase information", ("H12", "H3"): "PSF context",
             ("H7", "H7-control"): "circular-geometry harmonics"}


def added(registry, c):
    return registry[registry[c]["alias_of"] or c].get("added_features", [])


class Lazy:
    """Scores loaded once per configuration; Analysis over any subset (identical resamples every time)."""

    def __init__(self, output, registry, seeds, val, boots, margin):
        self.output, self.registry, self.seeds, self.val, self.boots, self.margin = output, registry, seeds, val, boots, margin
        self.cache = {}

    def of(self, ids):
        missing = [c for c in ids if c not in self.cache]
        if missing:
            self.cache.update(rep.load_scores(self.output, self.registry, missing, self.seeds, self.val))
        return rep.Analysis({c: self.cache[c] for c in ids}, self.val, self.boots, self.margin)

    def total(self, ids):
        return {c: self.registry[c]["n_features"] for c in ids}


def energy_fft_interaction(fft_output, arms, seeds, val, boots, margin):
    """(ERF/ER)/(RF/R) − 1 from the completed FFT campaign's saved predictions; None + reason if unavailable."""
    try:
        reg = json.loads((Path(fft_output) / "registry.json").read_text())
        missing = [x for x in arms if x not in reg]
        if missing:
            return None, f"configurations {missing} not in {fft_output}/registry.json"
        an = rep.Analysis(rep.load_scores(Path(fft_output), reg, arms, seeds, val), val, boots, margin)
        return {k: an.interaction(arms, k) for k in ("eC", "J")}, None
    except (OSError, ValueError, KeyError) as e:
        return None, f"{type(e).__name__}: {e}"


def availability(polar):
    """Mean ring availability per split for every .valid column (geometry x channel x ring)."""
    rows = []
    names = polar["train"]["names"]
    for j, n in enumerate(names):
        if n.endswith(".valid"):
            rows.append([html.escape(n)] + [f"{100 * np.nanmean(polar[s]['X'][:, j]):.1f}%" for s in ("train", "val")])
    return rows


def followups(an, stages, selection, defs, polar, registry):
    out = []
    rf = [v["beam"] for v in (polar["train"]["info"] or {}).get("r_full", {}).values()]
    if rf:
        ratio = float(np.percentile(rf, 90) / np.percentile(rf, 10))
        out.append(("Field-relative R edges (radii plan §6)", f"r_full p90/p10 over {len(rf)} training geometries = "
                    f"{ratio:.3f}", ratio > 1.2))
    x = an.compare("H10", "H10-control") if {"H10", "H10-control"} <= set(an.sc) else None
    if x:
        out.append(("Engineered summary (Fourier plan §6)", f"H10 vs H10-control: {x['answer']}", x["answer"] == "Yes"))
    fin = selection.get("finalists", {}).get("harmonics", [])
    if fin:
        best = min(fin, key=lambda c: an.point[c]["J"]) if all(c in an.sc for c in fin) else None
        if best:
            ctl = "H0" if defs[best]["harmonic"]["geometry"] == "beam" else "H7-control"
            y = an.compare(best, ctl)
            n_h = len([n for n in added(registry, best) if n.startswith("radial_fourier") and
                       (n.endswith((".A", ".a", ".b", ".AA", ".re", ".im")) or "_overQ" in n)])
            out.append(("PCA of harmonic columns (Fourier plan §6)", f"best-J finalist {best} vs {ctl}: {y['answer']}; "
                        f"{n_h} harmonic columns", y["answer"] == "Yes" and n_h > 16))
    rfin = selection.get("finalists", {}).get("radii", [])
    new_edges = [c for c in rfin if "linear" in (defs[c]["radii"]["c_edges"], defs[c]["radii"]["r_edges"])]
    if rfin:
        out.append(("Shared best radii (Fourier plan §6)", f"radii finalists {rfin}", bool(new_edges)))
    return out


def write(output, docs, registry, stages, selection, defs, seeds, val, polar, analysis, fft_output=None):
    output = Path(output)
    assets = output / "assets"
    assets.mkdir(exist_ok=True)
    ids = [c for st in STAGES for c in stages.get(st, [])]
    if "B" not in ids:
        (output / "report.html").write_text("<p>No configuration complete yet (B missing).</p>")
        return
    margin = docs["radii"]["practical_margin"]
    an = analysis.of(ids)
    total = analysis.total(ids)
    stage_of = {c: st for st in STAGES for c in stages.get(st, [])}
    change = {c: registry[c].get("change", "") for c in ids}
    comps = [an.compare(x["candidate"], x["vs"], x["question"]) for d in docs.values() for x in d["comparisons"]]
    comps = [c for c in comps if c]
    for c in stages.get("combined", []):
        r, h = registry[c]["parts"]
        for vs, q in ((r, f"{h} columns on top of radial recipe {r}"), (h, f"radial recipe {r} on top of {h}")):
            if vs in an.sc:
                comps.append(an.compare(c, vs, q))
    for c in stages.get("combined", []):
        r, h = registry[c]["parts"]
        ctl = f"{r} + {'H0' if defs[c]['harmonic']['geometry'] == 'beam' else 'H7-control'}"
        if h not in ("H0", "H7-control") and ctl in an.sc:
            comps.append(an.compare(c, ctl, f"Angular information of {h} beyond {r} + matched non-angular controls"))
    inc = next(c for c in ("INC", "A", "B") if c in an.sc)
    for c in stages.get("incumbent", []):
        if c != "INC":
            comps.append(an.compare(c, "INC", "Against the frozen FFT incumbent (all22 + energy + radial + F)"))
    references = [c for c in ("B", "G", "L", "A", "INC") if c in an.sc]
    rec = rep.recommend(an, ids, total, references, inc, margin)

    # Combinations: each versus its base and its best constituent.
    combo_rows = []
    for fam, st in (("radii", "radii-comb"), ("harmonics", "harmonics-comb")):
        base = docs[fam]["base"]
        for c in [c for c in stages.get(st, []) if all(p in an.sc for p in registry[c]["blocks"])]:
            parts = registry[c]["blocks"]
            best_part = min(parts, key=lambda p: an.point[p]["eC"])
            combo_rows += [an.compare(c, base, f"{fam} combination vs {base}"),
                           an.compare(c, best_part, f"{fam} combination vs its best constituent")]

    # Leaderboard.
    rank = {k: {c: i + 1 for i, c in enumerate(sorted(ids, key=lambda c: (an.point[c][k], total[c], c)))} for k in ("eC", "J")}
    lead = []
    for c in sorted(ids, key=lambda c: (an.point[c]["eC"], total[c], c)):
        vb = an.compare(c, "B") if c != "B" else None
        lead.append(dict(id=c, stage=stage_of[c], change=change[c],
                         comparator=", ".join(x["vs"] for d in docs.values() for x in d["comparisons"] if x["candidate"] == c),
                         n_features=total[c] - 22, n_inputs=total[c], alias_of=registry[c]["alias_of"],
                         eC=an.point[c]["eC"], eC_min=min(an.seed[c]["eC"]), eC_max=max(an.seed[c]["eC"]),
                         eC_lt=an.point[c]["lt"], eC_gt=an.point[c]["gt"], J=an.point[c]["J"], J_min=min(an.seed[c]["J"]),
                         J_max=max(an.seed[c]["J"]), rank_eC=rank["eC"][c], rank_J=rank["J"][c],
                         d_eC_vs_B=vb and vb["eC"], d_J_vs_B=vb and vb["J"], d_gt_vs_B=vb and vb["gt"],
                         d_lt_vs_B=vb and vb["lt"]))
    rep.forest(an, ids, "B", assets / "forest_vs_B.png", registry)
    flat = {}
    for c in ids:
        items = list(rep.flat_metrics(an.sc[c]["results"]).items())
        at = [k for k, _ in items].index("eC R²") + 1
        flat[c] = dict(items[:at] + [("eC RMSE, eC < 0.1", an.point[c]["lt"]), ("eC RMSE, eC > 1", an.point[c]["gt"])]
                       + items[at:])
    rep.write_csv(output, lead, comps + combo_rows, flat)

    finalists = list(dict.fromkeys(["B", "A", inc] + [rec[k][x] for k in rec for x in ("winner", "use")]
                                   + selection.get("finalists", {}).get("radii", [])
                                   + selection.get("finalists", {}).get("harmonics", [])))
    finalists = [c for c in finalists if c in an.sc]
    slices = [an.compare(c, ref) for c in finalists for ref in dict.fromkeys(("B", "A", inc)) if c != ref and ref in an.sc]
    src_imgs = []
    for k in rec:
        w = rec[k]["winner"]
        for ref in dict.fromkeys(("B", "A")):
            if w != ref and ref in an.sc:
                name = f"per_source_{k}_{ref}.png"
                rep.source_plot(an.per_source(w, ref, val), w, ref, assets / name)
                src_imgs.append((f"{w} vs {ref}", f"assets/{name}"))
    omit = an.omission(ids, val)
    inter = []
    for d in docs.values():
        for it in d.get("interactions", []):
            if all(x in an.sc for x in it["arms"]):
                inter.append((it["title"], {k: an.interaction(it["arms"], k) for k in ("eC", "J")}))
    fft_inter, fft_reason = (None, "no --fft-ablation-output") if fft_output is None else energy_fft_interaction(
        fft_output, docs["harmonics"]["fft_incumbent"]["interaction_arms"], seeds, val, docs["radii"]["bootstrap"], margin)
    follow = followups(an, stages, selection, defs, polar, registry)
    preview = Path(polar["train"]["path"]).parent / "preview.png"
    if preview.exists():
        shutil.copy(preview, assets / "preview.png")
    scales = {json.dumps(an.sc[c]["results"][0]["scale"]) for c in ids}
    summary = dict(seeds=seeds, margin=margin, incumbent=inc, selection=selection, recommendation=rec, leaderboard=lead,
                   comparisons=comps, combinations=combo_rows, finalists=finalists, slices=slices, omission=omit,
                   interactions=inter, energy_fft_interaction=fft_inter, energy_fft_reason=fft_reason, followups=follow,
                   all_metrics=flat, target_scales_identical=len(scales) == 1)
    (output / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (output / "report.html").write_text(render(summary, an, registry, stages, val, polar, src_imgs,
                                               (assets / "preview.png").exists()))


def render(s, an, registry, stages, val, polar, src_imgs, has_preview):
    m, inc = s["margin"], s["incumbent"]
    P = [f"<!doctype html><meta charset='utf-8'><title>Polar feature ablations</title>{STYLE}{rep.CSS}",
         "<h1>Radii, polar cells and radial Fourier features (all22 + xgb_mlp)</h1>",
         f"<p class='note'>Train fit, validation selection ({len(val['eC'])} rows, {len(set(map(str, val['source_ids'])))} "
         f"sources). Seeds {', '.join(map(str, s['seeds']))}; every score is the mean of the per-seed scores. Δ = relative "
         f"change vs the comparator with a 95% interval from 1,000 source resamples (identical for all models). Lower is "
         f"better. Plans: <code>docs/radii_ablation_plan.md</code>, <code>docs/radial_fourier_plan.md</code>.</p>"]
    imp = lambda x, k: f"{-100 * x[k]['point']:+.1f}% [{-100 * x[k]['hi']:+.1f}%, {-100 * x[k]['lo']:+.1f}%]"

    def vs(c, ref):
        if c == ref or c not in an.sc or ref not in an.sc:
            return ""
        x = an.compare(c, ref)
        return (f"improvement vs {html.escape(ref)} (positive = better): eC {imp(x, 'eC')}, eC&gt;1 {imp(x, 'gt')}, J {imp(x, 'J')} {rep.badge(x['answer'])}"
                + (f" <span class='worse'>slice regression: {', '.join(x['slice_regression'])}</span>" if x["slice_regression"] else ""))
    items = []
    for fam, st, base in (("radii", "radii", "A"), ("harmonic", "harmonics", "H3")):
        ind = [c for c in stages.get(st, []) if c not in ("B", "G")]
        for k in ("eC", "J"):
            if ind:
                w = min(ind, key=lambda c: an.point[c][k])
                items.append(f"<li><b>Best individual {fam} version for {k}: {html.escape(w)}</b> — "
                             f"{html.escape(registry[w].get('change', ''))}. {vs(w, 'B')}; {vs(w, base)}</li>")
        combos = stages.get(f"{st}-comb", [])
        if combos:
            w = min(combos, key=lambda c: an.point[c]["eC"])
            items.append(f"<li><b>Best {fam} combination (eC): {html.escape(w)}</b>. {vs(w, base)}</li>")
    for q, pairs in QUESTIONS.items():
        got = [(a, b, an.compare(a, b)) for a, b in pairs if a in an.sc and b in an.sc]
        if got:
            items.append(f"<li><b>{html.escape(q)}</b> " + "; ".join(
                f"{html.escape(MECHANISM.get((a, b), f'{a} vs {b}'))}"
                f"{'' if (a, b) not in MECHANISM else f' ({a} vs {b})'}: {rep.badge(x['answer'])}" for a, b, x in got) + "</li>")
    for k, r in s["recommendation"].items():
        items.append(f"<li><b>Recommendation ({k}):</b> numerical winner {html.escape(r['winner'])}. {r['text']}</li>")
    if s["recommendation"]:
        w = {k: r["winner"] for k, r in s["recommendation"].items()}
        if w["eC"] != w["J"]:
            items.append(f"<li><b>Unresolved trade-off:</b> the eC winner ({html.escape(w['eC'])}) and the J winner "
                         f"({html.escape(w['J'])}) differ.</li>")
    P.append(f"<div class='answer'><h2>Answer</h2><ul>{''.join(items)}</ul><p class='note'>“Yes” = better on a lead "
             f"metric (≥ {100 * m:g}% with the interval below zero) while the other cannot worsen by more than {100 * m:g}%. "
             "Selection on this repeatedly used validation set is exploratory; intervals do not correct the search.</p></div>")
    # 1. Planned comparisons.
    P.append("<h2>1. Individual changes (matched comparisons)</h2>")
    planned = [c for c in s["comparisons"] if registry[c["candidate"]].get("stage") in ("radii", "harmonics")]
    P.append(rep.table(rep.COMP_HEAD, rep.comparison_rows(planned), left=2))
    for title, e in s["interactions"]:
        P.append(f"<p class='note'><b>{html.escape(title)}</b>: eC {rep.pct(e['eC']['point'])} [{rep.pct(e['eC']['lo'])}, "
                 f"{rep.pct(e['eC']['hi'])}], J {rep.pct(e['J']['point'])} [{rep.pct(e['J']['lo'])}, {rep.pct(e['J']['hi'])}]"
                 " (ratio of ratios; an interval spanning 0 = no evidence that geometry changes the angular gain).</p>")
    # 2. Leaderboard.
    P.append("<h2>2. Leaderboard (every configuration)</h2><p class='note'>Sorted by eC RMSE. Improvement vs all22 (B): "
             "positive = better, 95% interval in brackets. Inputs = all model inputs (all22 = 22).</p>"
             "<img src='assets/forest_vs_B.png' alt='Change vs B'>")
    rows = [[f"<b>{html.escape(r['id'])}</b>" + (f"<br><small>= {html.escape(r['alias_of'])}</small>" if r["alias_of"] else ""),
             html.escape(r["change"]), html.escape(r["stage"]), r["n_inputs"],
             f"{rep.num(r['eC'])}<br><small>[{rep.num(r['eC_min'])}, {rep.num(r['eC_max'])}]</small>",
             rep.improvement_cell(r["d_eC_vs_B"]), rep.num(r["eC_lt"]), rep.improvement_cell(r["d_lt_vs_B"]),
             rep.num(r["eC_gt"]), rep.improvement_cell(r["d_gt_vs_B"]),
             f"{rep.num(r['J'])}<br><small>[{rep.num(r['J_min'])}, {rep.num(r['J_max'])}]</small>",
             rep.improvement_cell(r["d_J_vs_B"]), f"{r['rank_eC']} / {r['rank_J']}"] for r in s["leaderboard"]]
    P.append(rep.table(["ID", "Change", "Stage", "Inputs", "eC RMSE", "Improvement vs all22", "eC RMSE (eC &lt; 0.1)",
                        "Improvement vs all22 (eC &lt; 0.1)", "eC RMSE (eC &gt; 1)", "Improvement vs all22 (eC &gt; 1)",
                        "J", "Improvement vs all22, J", "rank eC / J"], rows, left=3))
    # 3. Combinations.
    P.append("<h2>3. Combinations of selected edits</h2>")
    for fam in ("radii", "harmonics"):
        sel = s["selection"].get(fam)
        if sel:
            P.append(f"<p class='note'><b>{fam}</b>: rule “{html.escape(sel.get('rule', ''))}”; lowest eC "
                     f"{html.escape(sel['eC_best'])}, lowest J {html.escape(sel['J_best'])}; pool "
                     f"<b>{html.escape(', '.join(sel['pool']))}</b>"
                     + (f"; excluded as incompatible: {html.escape(', '.join(sel['excluded']))}" if sel["excluded"] else "")
                     + ". Every subset of the pool was fitted.</p>")
    P.append(rep.table(rep.COMP_HEAD, rep.comparison_rows(s["combinations"]), left=2))
    # 4. Joint and incumbent.
    joint = [c for c in s["comparisons"] if registry[c["candidate"]].get("stage") in ("combined", "incumbent")]
    fin = s["selection"].get("finalists")
    if fin or joint:
        P.append(f"<h2>4. Radial × harmonic and the frozen FFT incumbent</h2><p class='note'>Finalists: radii "
                 f"{html.escape(', '.join(fin.get('radii', [])) if fin else '—')}, harmonics "
                 f"{html.escape(', '.join(fin.get('harmonics', [])) if fin else '—')}. "
                 f"Incumbent: {html.escape(json.dumps(s['selection'].get('incumbent', 'not run')))}.</p>")
        P.append(rep.table(rep.COMP_HEAD, rep.comparison_rows(joint), left=2))
    fi = s["energy_fft_interaction"]
    P.append("<p class='note'><b>Energy × FFT interaction (no training)</b>: "
             + (f"(ERF/ER)/(RF/R) − 1: eC {rep.pct(fi['eC']['point'])} [{rep.pct(fi['eC']['lo'])}, {rep.pct(fi['eC']['hi'])}], "
                f"J {rep.pct(fi['J']['point'])} [{rep.pct(fi['J']['lo'])}, {rep.pct(fi['J']['hi'])}]; a negative interval "
                "excluding zero supports a larger FT benefit with energy present." if fi else
                f"pending ({html.escape(s['energy_fft_reason'] or '')}).") + "</p>")
    # 5. Finalists.
    P.append("<h2>5. Finalists in detail</h2>")
    P.append(rep.table(["Comparison", "Δ eC RMSE", "Δ J", "Δ eC RMSE, eC &lt; 0.1", "Δ eC RMSE, eC &gt; 1", "Flag"],
                       [[f"<b>{html.escape(c['candidate'])}</b> vs {html.escape(c['comparator'])}",
                         rep.change_cell(c["eC"])[4:-5], rep.change_cell(c["J"])[4:-5], rep.change_cell(c["lt"])[4:-5],
                         rep.change_cell(c["gt"])[4:-5], "<span class='worse'>slice regression: "
                         + html.escape(", ".join(c["slice_regression"])) + "</span>" if c["slice_regression"] else "none"]
                        for c in s["slices"] if c]))
    for title, img in src_imgs:
        P.append(f"<h3>Per validation source: {html.escape(title)}</h3><img src='{img}' alt='{html.escape(title)}'>")
    if s["omission"]["eC"]:
        cnt = lambda lst: ", ".join(f"{html.escape(a)} {b}×" for a, b in sorted(zip(*np.unique(lst, return_counts=True)),
                                                                              key=lambda t: -t[1]))
        P.append(f"<p>Winner with one validation source left out (no refitting): eC {cnt(s['omission']['eC'])}; "
                 f"J {cnt(s['omission']['J'])}</p>")
    fm = s["all_metrics"]
    labels = list(next(iter(fm.values())))
    fin_ids = [c for c in s["finalists"] if c in fm]
    P.append("<h3>All 11 outputs, finalists (mean over seeds)</h3>"
             + rep.table(["Score", *map(html.escape, fin_ids)], [[html.escape(l), *(rep.num(fm[c][l]) for c in fin_ids)]
                                                                for l in labels]))
    order = [r["id"] for r in s["leaderboard"]]
    P.append(f"<details><summary>All outputs, every configuration (also all_metrics.csv)</summary><div style='overflow-x:auto'>"
             + rep.table(["Configuration", *map(html.escape, labels)],
                         [[html.escape(c), *(rep.num(fm[c][l]) for l in labels)] for c in order]) + "</div></details>")
    # 6. Checks.
    info = {k: polar[k]["info"] or {} for k in ("train", "val")}
    sc = info["train"].get("sampling_check", {})
    checks = [["Target scales identical across all fits", "yes" if s["target_scales_identical"] else "<span class='worse'>NO</span>"],
              ["Per-row J mean reproduces saved raw_losses J", "yes (checked for every seed on load)"],
              ["Legacy radial columns = generalized beam/legacy profile; eC recomputed", "exact, checked per case at extraction"],
              ["Sampling check (2× angles, half radial step; |ΔA| ≤ 1% max(A, Q))",
               f"{'PASS' if sc.get('passed') else 'FAIL'} on {len(sc.get('sources', {}))} training sources"],
              ["Aliases (identical input matrices)", html.escape(", ".join(f"{r['id']} = {r['alias_of']}"
                                                                         for r in s["leaderboard"] if r["alias_of"]) or "none")]]
    P.append("<h2>6. Checks</h2>" + rep.table(["Check", "Result"], checks))
    P.append("<h3>Conditional follow-ups (not fitted in this round)</h3>"
             + rep.table(["Follow-up", "Condition", "Triggered"], [[html.escape(a), html.escape(b),
                          "<b>yes — pending</b>" if t else "no"] for a, b, t in s["followups"]]))
    P.append("<details><summary>Ring availability per split (share of rows)</summary>"
             + rep.table(["Column", "train", "val"], availability(polar)) + "</details>")
    if has_preview:
        P.append("<details open><summary>Preflight: training examples (chosen by mask before any validation error)</summary>"
                 "<img src='assets/preview.png' alt='Polar preview'></details>")
    P.append("<details><summary>Exact added columns per configuration</summary><ul class='note'>" + "".join(
        f"<li><b>{html.escape(c)}</b> ({len(added(registry, c))}): {html.escape(', '.join(added(registry, c)))}</li>"
        for c in order) + "</ul></details>")
    return "".join(P)
