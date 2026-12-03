"""Report of ml.radial_ablation (docs/radii_ablation_plan.md §5, docs/radial_fourier_plan.md §5 and §8).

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
from scripts.features import paper_profiles as pp

STAGES = ("radii", "radii-comb", "harmonics", "harmonics-comb", "combined", "incumbent", "paper", "paper-complete")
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


def paper_comparisons(an, docs, registry, stages):
    """§8 planned comparisons, then the complete-model arms against S (practical) and S + P0 (angular)."""
    pdoc = docs["harmonics"].get("paper")
    if not pdoc:
        return []
    out = [an.compare(x["candidate"], x["vs"], x["question"]) for x in pdoc["comparisons"]]
    S = pdoc["complete_model"]["id"]
    for c in stages.get("paper-complete", []):
        arm = registry[c].get("arm")
        if not arm:
            continue
        out.append(an.compare(c, S, f"Practical benefit of {arm} in the complete model (vs {S})"))
        if arm != "P0":
            out.append(an.compare(c, f"{S} + P0", f"Angular benefit of {arm} beyond the new radial summaries"))
        if arm not in ("P0", "P17-paper"):
            out.append(an.compare(c, f"{S} + P17-paper", f"{arm} versus the mandatory P17-paper in the complete model"))
    return [x for x in out if x]


def pca_summary(output, registry, ids):
    """Per fitted PCA configuration: full-train components / retained variance per group, fold component ranges."""
    out = {}
    for c in ids:
        f = Path(output) / "configs" / (registry[c]["alias_of"] or c) / "pca.json"
        if f.exists():
            d = json.loads(f.read_text())
            folds = {g["name"]: [] for g in d["full_train"]}
            for fold in d["oof_folds"]:
                for g in fold:
                    folds[g["name"]].append(g["components"])
            out[c] = dict(raw_columns=d["raw_columns"], model_inputs=d["model_inputs"],
                          groups=[dict(g, fold_components=folds[g["name"]]) for g in d["full_train"]])
    return out


def write(output, docs, registry, stages, selection, defs, seeds, val, polar, analysis, fft_output=None, paper=None):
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
    references = [c for c in ("B", "G", "L", "A", "INC", "S") if c in an.sc]
    paper_comps = paper_comparisons(an, docs, registry, stages)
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
    groups = rep.forest_groups(an, ids, registry, assets,
                               standalone=lambda c: not registry[c].get("definition", {}).get("energy"),
                               complete=lambda c: bool(registry[c].get("definition", {}).get("energy")))
    flat = {}
    for c in ids:
        items = list(rep.flat_metrics(an.sc[c]["results"]).items())
        at = [k for k, _ in items].index("eC R²") + 1
        flat[c] = dict(items[:at] + [("eC RMSE, eC < 0.1", an.point[c]["lt"]), ("eC RMSE, eC > 1", an.point[c]["gt"])]
                       + items[at:])
    rep.write_csv(output, lead, comps + combo_rows + paper_comps, flat)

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
    paper_fig = Path(paper["train"]["path"]).parent / "paper_preview.png" if paper else None
    if paper_fig and paper_fig.exists():
        shutil.copy(paper_fig, assets / "paper_preview.png")
    paper_info = dict(comparisons=paper_comps, selection=selection.get("paper"),
                      pca=pca_summary(output, registry, stages.get("paper", []) + stages.get("paper-complete", [])),
                      tables={k: paper_table_info(paper[k]) for k in ("train", "val")} if paper else None,
                      figure=bool(paper_fig and paper_fig.exists()))
    scales = {json.dumps(an.sc[c]["results"][0]["scale"]) for c in ids}
    summary = dict(seeds=seeds, margin=margin, incumbent=inc, selection=selection, recommendation=rec, leaderboard=lead, forest_groups=groups,
                   comparisons=comps, combinations=combo_rows, finalists=finalists, slices=slices, omission=omit,
                   interactions=inter, energy_fft_interaction=fft_inter, energy_fft_reason=fft_reason, followups=follow,
                   all_metrics=flat, target_scales_identical=len(scales) == 1, paper=paper_info)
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
    pc = {(x["candidate"], x["comparator"]): x for x in s["paper"]["comparisons"]}

    def says(pairs):
        return "; ".join(f"{html.escape(a)} vs {html.escape(b)}: {rep.badge(pc[a, b]['answer'])}"
                         for a, b in pairs if (a, b) in pc)
    S_ = "S"
    for q, pairs in (("Paper-style versus current (whole recipes)", [("P17-raw", "H3"), ("P17-paper", "H3"),
                                                                     ("P17-raw", "AP"), ("P17-paper", "AP")]),
                     ("Compressed versus raw", [("P17-paper", "P17-raw")]),
                     ("Phase versus amplitudes (after compression)", [("P17-paper", "P17-amp")]),
                     ("Added value in the complete model", [(f"{S_} + P17-paper", S_), (f"{S_} + P17-paper", f"{S_} + P0")]
                      + [(c, S_) for c in stages.get("paper-complete", []) if c not in (S_, f"{S_} + P0", f"{S_} + P17-paper")])):
        if says(pairs):
            items.append(f"<li><b>§8 {html.escape(q)}:</b> {says(pairs)} (§7)</li>")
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
             "<h3>All configurations</h3><img src='assets/forest_vs_B.png' alt='Change vs B'>"
             "<p class='note'>The same plot split in two, on the same all22 (B) reference: polar feature sets added to "
             "all22 only, and complete models all22 + energy + radial + FFT (INC, S and their variants; S and INC are "
             "the references without the new polar features).</p>" + rep.forest_html(s.get("forest_groups", {})))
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
    P.append(paper_section(s["paper"], an, registry, stages))
    P.append("<details><summary>Exact added columns per configuration</summary><ul class='note'>" + "".join(
        f"<li><b>{html.escape(c)}</b> ({len(added(registry, c))}): {html.escape(', '.join(added(registry, c)))}</li>"
        for c in order) + "</ul></details>")
    return "".join(P)


# Amplitude and phase rules of each paper-profile feature version (scripts/features/paper_profiles.py).
PAPER_RULES = {
    1: "Normalized harmonic amplitude u = |z| / L1, where L1 is the ring's mean absolute brightness (computed before "
       "signed cancellation); an exactly zero ring has u = 0. Phase is kept when the harmonic amplitude exceeds 5% of "
       "the channel RMS: |z| &gt; 0.05 Q, with Q the channel RMS over its available bins. There is no faint-ring "
       "cutoff.",
    2: "Normalized harmonic amplitude u = |z| / L1, where L1 is the ring's mean absolute brightness (computed before "
       "signed cancellation) and Q is the channel RMS over its available bins. Rings whose mean absolute brightness is "
       "at most one millionth of the channel RMS (<b>faint</b>: L1 ≤ 10⁻⁶ Q) have their harmonic amplitudes set to zero "
       "and their phases omitted; their unnormalized mean and L1 remain in the controls (P0). In the remaining rings, "
       "phase is kept when the harmonic amplitude exceeds 5% of that ring's mean absolute brightness: u &gt; 0.05, "
       "i.e. |z| &gt; 0.05 L1. (Version 1 instead kept phase when |z| &gt; 0.05 Q and had no faint-ring cutoff.)",
}
PHASE_COLUMNS = {1: ("Phase kept (|z| &gt; 5% Q)", "Not kept (|z| ≤ 5% Q or zero ring)"),
                 2: ("Phase kept (non-faint ring, u &gt; 0.05)", "Not kept (faint ring, or u ≤ 0.05)")}
WHY_MISSING = ("A phase can be absent for three reasons: <b>geometry</b> — the bin is unavailable (incomplete ring) or "
               "the order exceeds the resolution guard, so u, cos and sin are missing values; <b>faint ring</b> "
               "(version 2 only) — u = 0 and no phase; <b>weak harmonic</b> — below the 5% cutoff, u is kept but no "
               "phase. The flag ok = 1 only when the phase is kept. Both cutoffs are chosen implementation rules, not "
               "statistically calibrated reliability tests, and neither comes from the paper.")


def phase_causes(table, info):
    """Version 2: supported phase cells per channel.order split into faint ring / weak harmonic / kept, from the loaded
    table (finite u = supported; faint = L1 <= recorded floor x Q; weak = non-faint with ok = 0; kept = ok = 1).
    None when the table columns or the recorded floor are absent. Raises if the causes do not partition the supported
    cells or do not reproduce the sidecar's kept/suppressed totals."""
    rings = (info or {}).get("faint_rings") or {}
    floors = {d.get("floor_fraction_of_Q") for d in rings.values()}
    if "X" not in table or len(floors) != 1 or None in floors:
        return None
    floor = floors.pop()
    col = {n: j for j, n in enumerate(table["names"])}
    X = table["X"]
    pick = lambda fmt: X[:, [col[fmt.format(j)] for j in range(pp.N_BINS)]]
    out = {}
    for ch in pp.CHANNELS:
        faint_ring = ~(pick(f"paper.{ch}.r{{}}.L1") > floor * X[:, [col[f"paper.{ch}.Q"]]])
        for m in range(1, pp.ORDERS + 1):
            key = f"{ch}.m{m}"
            sup = np.isfinite(pick(f"paper.{ch}.r{{}}.m{m}.u"))
            ok = pick(f"paper.{ch}.r{{}}.m{m}.ok")
            faint, kept = sup & faint_ring, sup & (ok == 1)
            weak = sup & ~faint & (ok == 0)
            n = dict(supported=int(sup.sum()), faint=int(faint.sum()), weak=int(weak.sum()), kept=int(kept.sum()))
            if (faint & kept).any() or n["faint"] + n["weak"] + n["kept"] != n["supported"]:
                raise ValueError(f"paper phase causes for {key} do not partition the supported cells: {n}")
            rec = ((info or {}).get("phase") or {}).get(key)
            if rec and (rec["supported_cells"], rec["kept"], rec["suppressed"]) != \
                    (n["supported"], n["kept"], n["faint"] + n["weak"]):
                raise ValueError(f"paper phase causes for {key} {n} disagree with the sidecar totals {rec}")
            out[key] = n
    return out


def paper_table_info(table):
    """Sidecar diagnostics for the report, with the table's own (authoritative) feature version and, for version 2,
    the faint/weak/kept breakdown of the phase cells."""
    info = dict(table.get("info") or {})
    if table.get("feature_version") is not None:
        info["feature_version"] = table["feature_version"]    # load_paper has already rejected a disagreeing sidecar
    if info.get("feature_version") == 2:
        info["phase_causes"] = phase_causes(table, table.get("info"))
    return info or None


def paper_rules(tables):
    """The amplitude/phase rules of the feature version(s) the tables were extracted with; never today's by default."""
    versions = {s: (tables.get(s) or {}).get("feature_version") for s in ("train", "val")}
    known = {s: v for s, v in versions.items() if v is not None}
    if not known:
        return ("<p class='note'>Paper-profile feature version not recorded (no table sidecar), so the amplitude and "
                "phase rules are not stated here; see docs/radial_fourier_plan.md §8.</p>")
    rule = lambda v: f"<b>Feature version {html.escape(str(v))}:</b> " + PAPER_RULES.get(v, "no description in this report.")
    if len(set(known.values())) == 1:
        v = next(iter(known.values()))
        where = " and ".join(known) + (" table" if len(known) == 1 else " tables")
        return f"<p class='note'>{rule(v)} ({where}). {WHY_MISSING}</p>"
    return ("<p class='note'><span class='worse'>Train and validation paper tables were extracted with different "
            "feature versions; they do not share one definition.</span></p><ul class='note'>"
            + "".join(f"<li>{s}: {rule(v)}</li>" for s, v in known.items()) + f"</ul><p class='note'>{WHY_MISSING}</p>")


def faint_table(tables):
    """Faint-ring counts recorded by the extraction sidecar (version 2), so faint-ring suppression is visible apart
    from the phase-amplitude cutoff."""
    rows = []
    for split in ("train", "val"):
        for ch, d in sorted(((tables.get(split) or {}).get("faint_rings") or {}).items()):
            rows.append([split, html.escape(ch), d["available"],
                         f"{d['faint']} ({100 * d['faint'] / max(d['available'], 1):.0f}%)"])
    if not rows:
        return ""
    floor = next(d.get("floor_fraction_of_Q") for s in ("train", "val")
                 for d in ((tables.get(s) or {}).get("faint_rings") or {}).values())
    return ("<p class='note'>Faint rings (L1 ≤ " + html.escape(f"{floor:g}") + " Q) among available rings, all rows × 17 "
            "bins. Every supported phase on a faint ring is omitted regardless of its harmonic amplitude; the phase "
            "table below counts these together with weak harmonics.</p>"
            + rep.table(["Split", "Channel", "Available rings", "Faint rings"], rows))


def paper_section(pi, an, registry, stages):
    """§7 of the report: paper-style 17-bin profiles and profile PCA (docs/radial_fourier_plan.md §8)."""
    P = ["<h2>7. Paper-style profiles and PCA (Fourier plan §8)</h2>"]
    if not stages.get("paper") and not pi["tables"]:
        P.append("<p class='note'>Not run: no paper-profile tables (python -m scripts.features.extract_paper_profiles).</p>")
        return "".join(P)
    tables = pi["tables"] or {}
    P.append("<p class='note'>Odewahn et al. (2002) §2.2–2.3, <b>adapted for signed radio images</b>: 17 equal-width "
             "bins over [0.5, r_full) of the beam geometry, orders 1–5 under the resolution guard, normalized harmonic "
             "amplitude u = |z| / L1, phase as cos/sin of atan2(b, a). P17-amp "
             "and P17-paper replace each amplitude profile (17 values) and each cos/sin phase profile (34 values) per "
             "channel and order by at most 3 train-only PCA scores; inside every OOF fold the basis is refitted on that "
             "fold's training rows. All four arms include P0 and are compared as <b>whole recipes</b>: a difference "
             "cannot be attributed to the 17 bins alone, because normalization, orders and phase representation also "
             "changed. No galaxy ellipses or isophotal cutoff are tested.</p>")
    P.append(paper_rules(tables))
    sel = pi["selection"]
    if isinstance(sel, dict):
        P.append(f"<p class='note'>Complete model S = {html.escape(sel['S'])}. Optional alternative on S: "
                 f"<b>{html.escape(sel['alternative'] or 'none')}</b> ({html.escape(sel['rule'])}).</p>")
    elif sel:
        P.append(f"<p class='note'>{html.escape(str(sel))}</p>")
    P.append(rep.table(rep.COMP_HEAD, rep.comparison_rows(pi["comparisons"]), left=2))
    for c, d in pi["pca"].items():
        if registry[c].get("alias_of"):
            continue
        rows = [[html.escape(g["name"]), g["n_columns"], g["dropped_all_missing"], g["rank"], g["components"],
                 "—" if g["retained_variance"] is None or g["retained_variance"] != g["retained_variance"]
                 else f"{100 * g['retained_variance']:.1f}%", ", ".join(map(str, g["fold_components"]))]
                for g in d["groups"]]
        P.append(f"<details><summary>PCA of <b>{html.escape(c)}</b>: {d['raw_columns']} raw columns → "
                 f"{d['model_inputs']} model inputs (full-train basis)</summary>"
                 + rep.table(["Group", "Columns", "All-missing (dropped)", "Rank", "Components", "Retained variance",
                              "Components per OOF fold"], rows) + "</details>")
    t = pi["tables"]
    if t:
        rows = []
        for split in ("train", "val"):
            info = t[split] or {}
            sc = info.get("sampling_check", {})
            q = info.get("bin_width_quantiles", {})
            rows.append([split, info.get("rows", "—"),
                         f"{'PASS' if sc.get('passed') else 'FAIL'} ({len(sc.get('sources', {}))} sources, worst "
                         f"{max((v['worst_fraction_of_tolerance'] for v in sc.get('sources', {}).values()), default=float('nan')):.2f} of tolerance)",
                         ", ".join(f"{k} {v:.2f}" for k, v in q.items())])
        P.append("<h3>Table checks</h3>" + rep.table(["Split", "Rows", "Sampling check (17 bins; 2× angles, half radial "
                                                      "step)", "Bin width (beam FWHM): min, p10, median, p90, max"], rows))
        P.append(faint_table(t))
        ph = (t["train"] or {}).get("phase", {})
        causes = (t["train"] or {}).get("phase_causes")
        if causes:
            pct = lambda a, b: f"{a} ({100 * a / max(b, 1):.0f}%)"
            P.append("<p class='note'>17 bins do not mean 17 independent resolved regions: compare the bin width with "
                     "the beam (1 FWHM). Supported phase cells (available bin, order under the resolution guard; "
                     "unavailable bins and unsupported orders are excluded), training rows, by cause:</p>"
                     + rep.table(["Channel.order", "Supported cells", "Omitted: faint ring", "Omitted: weak harmonic "
                                  "(non-faint ring, u ≤ 0.05)", "Phase kept", "max u"],
                                 [[k, v["supported"], pct(v["faint"], v["supported"]), pct(v["weak"], v["supported"]),
                                   pct(v["kept"], v["supported"]),
                                   "—" if (ph.get(k) or {}).get("u_max") is None else f"{ph[k]['u_max']:.3f}"]
                                  for k, v in causes.items()]))
        elif ph:
            kept, dropped = PHASE_COLUMNS.get((t["train"] or {}).get("feature_version"),
                                              ("Phase kept", "Phase not kept"))
            P.append("<p class='note'>17 bins do not mean 17 independent resolved regions: compare the bin width with "
                     "the beam (1 FWHM). Phase cells among supported cells (available bin, order under the resolution "
                     "guard), training rows" + (": the faint-ring / weak-harmonic breakdown is unavailable (table "
                                                "columns or recorded ring floor missing), so both causes are combined"
                                                if (t["train"] or {}).get("feature_version") == 2 else "") + ":</p>"
                     + rep.table(["Channel.order", "Supported cells", kept, dropped, "max u"],
                                 [[k, v["supported_cells"], f"{v['kept']} ({100 * v['kept'] / max(v['supported_cells'], 1):.0f}%)",
                                   v["suppressed"], "—" if v["u_max"] is None else f"{v['u_max']:.3f}"]
                                  for k, v in ph.items()]))
    if pi["figure"]:
        P.append("<details open><summary>Representation: one training control and its amplitude-only counterpart "
                 "(same source and slot; not validation performance)</summary>"
                 "<img src='assets/paper_preview.png' alt='Paper-style profiles'></details>")
    return "".join(P)
