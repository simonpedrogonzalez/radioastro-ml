"""Analysis and HTML report of ml.fft_ablation (docs/fft_ablation_plan.md §4–5).

Scores: per configuration and seed, validation eC RMSE (overall, eC < 0.1, eC > 1) and J (multitask.raw_losses:
scaled d + scaled eC + presence BCE + scaled p + scaled eD, 11 outputs). Displayed and ranked values are the
mean over seeds of each seed's score (never a seed ensemble). Paired comparisons: relative change
candidate/comparator − 1 of the seed-mean score, with a 95% interval from the same 1,000 resamples of validation
sources for every model. J is recomputed per row from the saved raw predictions; its mean must reproduce the saved
raw_losses J.

Verdict per metric (margin m = 1%): better = change <= −m and interval < 0; worse = change >= +m and interval > 0;
same = interval within ±m; otherwise unclear. A comparison answers "Yes" when a lead metric is better and the other
cannot worsen by more than m, "No difference" when both are the same, "Worse" when one is worse and none better.
"""
from __future__ import annotations

import csv
import html
import json
from pathlib import Path

import numpy as np

from ml import multitask as mt
from ml.compare_val_by_ec import STYLE, bootstrap_weights

METRICS = (("eC", "eC RMSE"), ("J", "J"), ("lt", "eC RMSE, eC < 0.1"), ("gt", "eC RMSE, eC > 1"))
CSS = ("<style>.badge{display:inline-block;padding:.05rem .45rem;border-radius:.6rem;font-size:85%;font-weight:600}"
       ".b-better,.b-Yes{background:#d8f0e0;color:#0a5a2e}.b-worse,.b-Worse{background:#f8dcd8;color:#8a1c12}"
       ".b-same,.b-No.difference{background:#e8ecef;color:#3a4a53}.b-unclear,.b-Inconclusive{background:#fbf1d6;color:#6b5200}"
       ".b-Trade-off{background:#efe0f5;color:#5a2a73}.answer{border:2px solid #9fb8c6;border-radius:.6rem;"
       "padding:.6rem 1.1rem;background:#f3f8fb}.answer li{margin:.35rem 0}td.l,th.l{text-align:left}"
       "details{margin:.6rem 0}summary{cursor:pointer;font-weight:600}small{color:#5a6a73}</style>")


# ---------------------------------------------------------------- loading and per-row scores

def row_J(raw, val, scale):
    """Per-row J terms whose mean is multitask.raw_losses(raw, val, scale)['J']."""
    t = mt.targets(val, scale)
    w = val["o"] / val["pi"]
    J = (np.sum(w * (raw[:, :3] - t[:, :3]) ** 2, 1) / 3 + (raw[:, 3] - t[:, 3]) ** 2
         + np.mean(np.logaddexp(0, raw[:, 4:7]) - val["b"] * raw[:, 4:7], 1))
    if raw.shape[1] == 11:
        J = J + np.mean((raw[:, 7:10] - t[:, 7:10]) ** 2, 1) + (raw[:, 10] - t[:, 10]) ** 2
    return J


def load_scores(output, registry, ids, seeds, val):
    """{id: dict(E2=(seeds, n) squared eC errors, J=(seeds, n) per-row J, results=[results.json per seed])}."""
    rows = np.asarray(val["row_ids"]).astype(str)
    out = {}
    for cid in ids:
        target = registry[cid]["alias_of"] or cid
        E2, J, res = [], [], []
        for s in seeds:
            folder = output / "configs" / target / f"seed{s}"
            with np.load(folder / "predictions_val_xgb_mlp.npz", allow_pickle=False) as z:
                if not np.array_equal(z["row_ids"].astype(str), rows):
                    raise ValueError(f"{cid}/seed{s}: validation rows differ")
                raw, dec = z["raw"], z["decoded"]
            r = json.loads((folder / "results.json").read_text())
            j = row_J(raw, val, np.asarray(r["scale"]))
            if not np.isclose(j.mean(), r["losses"]["J"], rtol=1e-9, atol=0):
                raise ValueError(f"{cid}/seed{s}: per-row J mean {j.mean()} != saved J {r['losses']['J']}")
            E2.append((dec[:, 3] - val["eC"]) ** 2); J.append(j); res.append(r)
        out[cid] = dict(E2=np.asarray(E2), J=np.asarray(J), results=res)
    return out


def scores(sc, w, sel):
    """Seed-mean eC RMSE, J and eC-slice RMSEs for row weights w ((n,) or (boots, n))."""
    w = np.atleast_2d(w)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for key, rows in (("eC", sel["all"]), ("lt", sel["lt"]), ("gt", sel["gt"])):
            ws = w[:, rows]
            out[key] = np.mean([np.sqrt(ws @ e[rows] / ws.sum(1)) for e in sc["E2"]], 0)
        out["J"] = np.mean([w @ j / w.sum(1) for j in sc["J"]], 0)
    return out


# ---------------------------------------------------------------- comparisons

def status(change, margin):
    p, lo, hi = change["point"], change["lo"], change["hi"]
    if not np.isfinite(p):
        return "unclear"
    if p <= -margin and hi < 0:
        return "better"
    if p >= margin and lo > 0:
        return "worse"
    if lo >= -margin and hi <= margin:
        return "same"
    return "unclear"


def answer(ec, J, margin):
    st = {"eC": ec["status"], "J": J["status"]}
    better = [k for k, s in st.items() if s == "better"]
    worse = [k for k, s in st.items() if s == "worse"]
    if better and worse:
        return "Trade-off"
    if better:
        other = [c for k, c in (("eC", ec), ("J", J)) if k not in better]
        return "Yes" if all(c["hi"] <= margin for c in other) else "Trade-off"
    if worse:
        return "Worse"
    if st["eC"] == st["J"] == "same":
        return "No difference"
    return "Inconclusive"


class Analysis:
    def __init__(self, sc, val, boots, margin):
        self.sc, self.margin = sc, margin
        y = val["eC"]
        self.sel = dict(all=np.ones(len(y), bool), lt=y < .1, gt=y > 1)
        self.W = bootstrap_weights(np.asarray(val["source_ids"]).astype(str), boots, 0)
        self.point = {c: {k: float(v[0]) for k, v in scores(s, np.ones(len(y)), self.sel).items()} for c, s in sc.items()}
        self.boot = {c: scores(s, self.W, self.sel) for c, s in sc.items()}
        self.seed = {c: {k: [float(scores(dict(E2=s["E2"][i:i + 1], J=s["J"][i:i + 1]), np.ones(len(y)), self.sel)[k][0])
                             for i in range(len(s["E2"]))] for k, _ in METRICS} for c, s in sc.items()}

    def change(self, cand, comp, key):
        p = self.point[cand][key] / self.point[comp][key] - 1
        b = self.boot[cand][key] / self.boot[comp][key] - 1
        c = dict(point=float(p), lo=float(np.nanpercentile(b, 2.5)), hi=float(np.nanpercentile(b, 97.5)),
                 abs=float(self.point[cand][key] - self.point[comp][key]))
        c["status"] = status(c, self.margin)
        return c

    def compare(self, cand, comp, question=""):
        if cand not in self.sc or comp not in self.sc:
            return None
        out = dict(candidate=cand, comparator=comp, question=question,
                   **{k: self.change(cand, comp, k) for k, _ in METRICS})
        out["answer"] = answer(out["eC"], out["J"], self.margin)
        out["slice_regression"] = [lab for k, lab in (("lt", "eC < 0.1"), ("gt", "eC > 1")) if out[k]["lo"] > 0]
        return out

    def interaction(self, arms, key):
        n, f1, f2, both = arms
        p = (self.point[both][key] / self.point[f2][key]) / (self.point[f1][key] / self.point[n][key]) - 1
        b = (self.boot[both][key] / self.boot[f2][key]) / (self.boot[f1][key] / self.boot[n][key]) - 1
        return dict(point=float(p), lo=float(np.nanpercentile(b, 2.5)), hi=float(np.nanpercentile(b, 97.5)))

    def omission(self, ids, val):
        """Winner by seed-mean eC / J with each validation source left out (no refitting)."""
        src = np.asarray(val["source_ids"]).astype(str)
        out = {"eC": [], "J": []}
        for s in sorted(set(src)):
            keep = src != s
            sel = {k: v & keep for k, v in self.sel.items()}
            means = {c: scores(self.sc[c], keep.astype(float), sel) for c in ids}
            for key in out:
                out[key].append(min(ids, key=lambda c: (float(means[c][key][0]), c)))
        return out

    def per_source(self, cand, comp, val):
        src = np.asarray(val["source_ids"]).astype(str)
        rows = []
        for s in sorted(set(src)):
            m = src == s
            a = np.mean([np.sqrt(e[m].mean()) for e in self.sc[cand]["E2"]])
            b = np.mean([np.sqrt(e[m].mean()) for e in self.sc[comp]["E2"]])
            rows.append(dict(source=s, rows=int(m.sum()), cand=float(a), comp=float(b), rel=float(a / b - 1)))
        return rows


# ---------------------------------------------------------------- formatting

def pct(x, digits=1):
    return "—" if x is None or not np.isfinite(x) else f"{100 * x:+.{digits}f}%"


def num(x):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.4g}"


def badge(text):
    return f"<span class='badge b-{html.escape(text.replace(' ', '.'))}'>{html.escape(text)}</span>"


def improvement_cell(c):
    """Relative improvement = −(relative change): positive is better; interval and verdict as change_cell."""
    if not c:
        return "—"
    return (f"<b>{-100 * c['point']:+.1f}%</b> <small>[{-100 * c['hi']:+.1f}%, {-100 * c['lo']:+.1f}%]</small><br>"
            f"{badge(c['status'])}")


def change_cell(c):
    return (f"<td>{pct(c['point'])} <small>[{pct(c['lo'])}, {pct(c['hi'])}]</small><br>{badge(c['status'])}</td>"
            if c else "<td>—</td>")


def table(head, rows, left=1):
    h = "".join(f"<th class='{'l' if i < left else ''}'>{x}</th>" for i, x in enumerate(head))
    b = "".join("<tr>" + "".join(f"<td class='{'l' if i < left else ''}'>{x}</td>" for i, x in enumerate(r)) + "</tr>"
                for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def comparison_rows(comps, label=lambda c: c["question"]):
    return [[html.escape(label(c)), f"<b>{html.escape(c['candidate'])}</b> vs {html.escape(c['comparator'])}",
             change_cell(c["eC"])[4:-5], change_cell(c["J"])[4:-5], badge(c["answer"])
             + (f"<br><small>slice regression: {html.escape(', '.join(c['slice_regression']))}</small>" if c["slice_regression"] else "")]
            for c in comps if c]


COMP_HEAD = ["Question", "Comparison", "Δ eC RMSE [95% CI]", "Δ J [95% CI]", "Answer"]


# ---------------------------------------------------------------- figures

def forest(an, ids, ref, path, registry, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ids = sorted([c for c in ids if c != ref], key=lambda c: an.point[c]["eC"])
    fig, axes = plt.subplots(1, 2, figsize=(12, .28 * len(ids) + 1.4 + (.3 if title else 0)), sharey=True)
    for ax, key, lab in ((axes[0], "eC", "eC RMSE"), (axes[1], "J", "J")):
        ch = [an.change(c, ref, key) for c in ids]
        y = np.arange(len(ids))[::-1]
        col = ["#0a7a3e" if c["status"] == "better" else "#b3261e" if c["status"] == "worse" else "#5a6a73" for c in ch]
        ax.hlines(y, [100 * c["lo"] for c in ch], [100 * c["hi"] for c in ch], color=col, lw=1.6)
        ax.scatter([100 * c["point"] for c in ch], y, color=col, s=18, zorder=3)
        ax.axvline(0, color="#24323a", lw=.8)
        for m in (-100 * an.margin, 100 * an.margin):
            ax.axvline(m, color="#999", lw=.7, ls=":")
        ax.set_xlabel(f"{lab}: % change vs {ref} (lower is better)")
        ax.grid(axis="x", alpha=.3)
    axes[0].set_yticks(np.arange(len(ids))[::-1], [f"{c} ({registry[c]['n_features'] - 22})" for c in ids], fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)


FOREST_GROUPS = (
    ("standalone", "forest_vs_B_standalone.png", "Feature sets by themselves (all22 + the set only)"),
    ("complete", "forest_vs_B_complete.png", "Combined with the energy and radial image blocks (all22 + energy + radial + set)"))


def forest_groups(an, ids, registry, assets, standalone, complete):
    """The forest plot split into feature sets on all22 alone and sets inside all22 + energy + radial (same B
    reference, so the two x axes are comparable). Configurations in neither group stay in the full plot only."""
    out = {}
    for (key, name, title), keep in zip(FOREST_GROUPS, (standalone, complete)):
        sel = [c for c in ids if c != "B" and keep(c)]
        if sel:
            forest(an, sel, "B", assets / name, registry, title)
            out[key] = sel
    return out


def forest_html(groups):
    """Two split leaderboard plots (forest_groups), with the configurations each leaves out named."""
    return "".join(f"<h3>{html.escape(title)} ({len(groups[key])} configurations)</h3>"
                   f"<img src='assets/{name}' alt='{html.escape(title)}'>"
                   for key, name, title in FOREST_GROUPS if key in groups)


def source_plot(rows, cand, comp, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = sorted(rows, key=lambda r: r["rel"])
    fig, ax = plt.subplots(figsize=(7, .26 * len(rows) + 1.2))
    v = [100 * r["rel"] for r in rows]
    ax.barh(range(len(rows)), v, color=["#0a7a3e" if x < 0 else "#b3261e" for x in v])
    ax.set_yticks(range(len(rows)), [f"{r['source']} ({r['rows']})" for r in rows], fontsize=8)
    ax.axvline(0, color="#24323a", lw=.8)
    ax.set_xlabel(f"eC RMSE change per validation source, {cand} vs {comp} (%)")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)


# ---------------------------------------------------------------- all-output table

def flat_metrics(results):
    """Mean over seeds of every reported per-output score (task_metrics + raw_losses)."""
    def get(r, path):
        for p in path:
            r = r.get(p) if isinstance(r, dict) else None
        return r
    rows = [("eC RMSE", ("metrics", "y_all", "rmse")), ("eC MAE", ("metrics", "y_all", "mae")),
            ("eC R²", ("metrics", "y_all", "r2"))]
    rows += [(f"J: {k}", ("losses", k)) for k in ("J", "L_d_scaled", "L_y_scaled", "L_b", "L_p_scaled", "L_eD_scaled")]
    for k in mt.KINDS:
        rows += [(f"d_{k} RMSE", ("metrics", k, "damage_rmse")), (f"d_{k} MAE", ("metrics", k, "damage_mae")),
                 (f"d_{k} R²", ("metrics", k, "damage_r2")),
                 (f"d_{k} RMSE active", ("metrics", k, "damage_active", "rmse")),
                 (f"d_{k} MAE active", ("metrics", k, "damage_active", "mae")),
                 (f"d_{k} R² active", ("metrics", k, "damage_active", "r2")),
                 (f"d_{k} RMSE absent", ("metrics", k, "damage_absent", "rmse"))]
    for k in mt.KINDS:
        rows += [(f"presence_{k} {n}", ("metrics", k, key)) for n, key in
                 (("BCE", "bce"), ("AUROC", "auroc"), ("AP", "average_precision"), ("Brier", "brier"),
                  ("precision@0.5", "precision"), ("recall@0.5", "recall"), ("F1@0.5", "f1"))]
    for k in mt.KINDS:
        rows += [(f"dirty_{k} RMSE", ("metrics", "dirty", k, "damage_rmse")),
                 (f"dirty_{k} MAE", ("metrics", "dirty", k, "damage_mae")),
                 (f"dirty_{k} R²", ("metrics", "dirty", k, "damage_r2")),
                 (f"dirty_{k} RMSE active", ("metrics", "dirty", k, "damage_active", "rmse")),
                 (f"dirty_{k} MAE active", ("metrics", "dirty", k, "damage_active", "mae")),
                 (f"dirty_{k} R² active", ("metrics", "dirty", k, "damage_active", "r2")),
                 (f"dirty_{k} RMSE absent", ("metrics", "dirty", k, "damage_absent", "rmse"))]
    rows += [("eD RMSE", ("metrics", "eD", "rmse")), ("eD MAE", ("metrics", "eD", "mae")), ("eD R²", ("metrics", "eD", "r2"))]
    out = {}
    for label, path in rows:
        v = [get(r, path) for r in results]
        v = [x for x in v if x is not None]
        out[label] = float(np.mean(v)) if v else None
    return out


# ---------------------------------------------------------------- report

def write(output, recipes, registry, stages, selection, seeds, val, boots, margin, extraction=(), backend_check=None,
          radial_check=None, phase=None):
    output = Path(output)
    assets = output / "assets"
    assets.mkdir(exist_ok=True)
    by_id = recipes["by_id"]
    ids = [c for st in ("A", "B-int", "B-comb", "C", "D", "E", "PH", "PH-full") for c in stages.get(st, [])]
    if "B" not in ids:
        (output / "report.html").write_text("<p>No configuration complete yet (B missing).</p>")
        return
    sc = load_scores(output, registry, ids, seeds, val)
    an = Analysis(sc, val, boots, margin)
    fourier = [c for c in stages["A"] + stages["B-int"] + stages["B-comb"] if c != "B"]
    nf = {c: registry[c]["n_features"] - 22 for c in ids}

    def change_text(c):
        return change_text_of(registry, by_id, c)

    # Comparisons defined in the configuration file.
    comps = {st: [] for st in ("A", "B-int")}
    for st in comps:
        for cid in stages[st]:
            for cmp in by_id[cid]["compare"]:
                comps[st].append(an.compare(cid, cmp["vs"], cmp["question"]))
    all_comps = [c for v in comps.values() for c in v if c]

    # Winners and recommendation over EVERY complete configuration (no Fourier, all Fourier sets, final
    # energy/radial sets). §4: the numerical winner is recommended only if it is convincingly better ("better")
    # than every simpler REFERENCE configuration (no Fourier B, incumbent C0+R0, the energy/radial baselines);
    # otherwise the simplest reference it does not beat is kept. A simpler configuration of any kind replaces the
    # winner only when it is equivalent on both eC and J (prefer the smaller set).
    total = {c: registry[c]["n_features"] for c in ids}

    def winner(key, pool):
        return min(pool, key=lambda c: (an.point[c][key], total[c], c)) if pool else None
    incumbent = "C0+R0" if "C0+R0" in sc else "B"
    originals = [c for c in stages["C"] if registry[c].get("reference")]   # context + original C0/R0 sets
    references = [c for c in dict.fromkeys(["B", incumbent, *recipes.get("context_sets", []), *originals]) if c in sc]
    rec = recommend(an, ids, total, references, incumbent, margin)
    for key in rec:
        rec[key]["fourier_winner"] = winner(key, fourier)

    # Stability of the winners under source omission.
    omit = an.omission(ids, val)

    # Leaderboard.
    rank = {key: {c: i + 1 for i, c in enumerate(sorted(ids, key=lambda c: (an.point[c][key], total[c], c)))}
            for key in ("eC", "J")}
    lead = []
    for c in sorted(ids, key=lambda c: (an.point[c]["eC"], total[c], c)):
        r = registry[c]
        vb = an.compare(c, "B") if c != "B" else None
        vi = an.compare(c, incumbent) if c not in ("B", incumbent) else None
        lead.append(dict(id=c, stage=r["stage"], change=change_text(c), comparator=comparator_of(by_id, c) or ", ".join(x["vs"] for x in r.get("compare", [])),
                         channels=r.get("channel", ""), n_features=nf[c], n_inputs=total[c], alias_of=r["alias_of"],
                         eC=an.point[c]["eC"], eC_min=min(an.seed[c]["eC"]), eC_max=max(an.seed[c]["eC"]),
                         eC_gt=an.point[c]["gt"], eC_gt_min=min(an.seed[c]["gt"]), eC_gt_max=max(an.seed[c]["gt"]),
                         d_gt_vs_B=vb and vb["gt"],
                         J=an.point[c]["J"], J_min=min(an.seed[c]["J"]), J_max=max(an.seed[c]["J"]),
                         rank_eC=rank["eC"][c], rank_J=rank["J"][c],
                         d_eC_vs_B=vb and vb["eC"], d_J_vs_B=vb and vb["J"],
                         d_eC_vs_incumbent=vi and vi["eC"], d_J_vs_incumbent=vi and vi["J"]))
    forest(an, ids, "B", assets / "forest_vs_B.png", registry)
    groups = forest_groups(an, ids, registry, assets,
                           standalone=lambda c: not registry[c].get("definition", {}).get("context"),
                           complete=lambda c: {"energy", "radial"} <= set(registry[c].get("definition", {}).get("context", [])))

    # Interactions.
    inter = []
    for it in recipes["interactions"]:
        if all(a in sc for a in it["arms"]):
            inter.append(dict(it, values={a: an.point[a] for a in it["arms"]},
                              effect={k: an.interaction(it["arms"], k) for k in ("eC", "J")},
                              f1=[an.compare(it["arms"][1], it["arms"][0]), an.compare(it["arms"][3], it["arms"][2])],
                              f2=[an.compare(it["arms"][2], it["arms"][0]), an.compare(it["arms"][3], it["arms"][1])]))

    # Combinations and leave-one-block-out.
    blocks = selection.get("blocks", [])
    by_set = {frozenset([b]): b for b in blocks}
    for c in stages["B-comb"]:
        by_set[frozenset(registry[c]["blocks"])] = c
    combos = [c for c in stages["B-comb"]]
    loo = []
    for key in ("eC", "J"):
        w = winner(key, combos)
        if w is None:
            continue
        for b in registry[w]["blocks"]:
            rest = frozenset(registry[w]["blocks"]) - {b}
            if rest in by_set:
                loo.append(dict(an.compare(w, by_set[rest], f"Does {b} add value inside {w}? ({key}-best combination)")))

    # §11 representation (stages D, E): comparisons stored with each configuration.
    represent = [x for st in ("D", "E") for c in stages.get(st, []) for cmp in registry[c].get("compare", [])
                 if (x := an.compare(c, cmp["vs"], cmp["question"]))]
    # §12 phase (stages PH, PH-full).
    phase_comps = {st: [x for c in stages.get(st, []) for cmp in registry[c].get("compare", [])
                        if (x := an.compare(c, cmp["vs"], cmp["question"]))] for st in ("PH", "PH-full")}
    phase_info = phase_section(phase, phase_comps, assets) if (phase or any(phase_comps.values())) else None

    # Stage C.
    ctx, vs_orig = [], []
    for c in stages["C"]:
        r = registry[c]
        x = an.compare(c, r["context"], f"Fourier set {r['fourier']} on top of all22 + {r['context']}") \
            if r.get("fourier") else None
        if x:
            ctx.append(dict(x, original=bool(r.get("reference"))))
        if r.get("fourier") and not r.get("reference"):
            for o in originals:                                   # against the original pair, same context
                if registry[o]["context"] == r["context"] and registry[o]["fourier"] == incumbent:
                    vs_orig.append(an.compare(c, o, (f"Does {r['fourier'][len(incumbent) + 3:]} add to the original "
                                                     if r.get("adds_to") else f"Redesigned {r['fourier']} instead of "
                                                     "the original ") + f"{incumbent}, on top of all22 + {r['context']}?"))

    # Finalists: slices, all outputs, per-source.
    finalists = []
    for c in (["B", incumbent] + [rec[k]["winner"] for k in rec] + [rec[k]["use"] for k in rec]
              + [rec[k]["fourier_winner"] for k in rec]):
        if c and c in sc and c not in finalists:
            finalists.append(c)
    slice_rows = [an.compare(c, ref) for c in finalists if c != "B"
                  for ref in dict.fromkeys(("B", incumbent)) if c != ref and ref in sc]
    flat = {}
    for c in ids:                                               # every configuration, all outputs
        f = flat_metrics(sc[c]["results"])
        items = list(f.items())
        at = [k for k, _ in items].index("eC R²") + 1
        flat[c] = dict(items[:at] + [("eC RMSE, eC < 0.1", an.point[c]["lt"]), ("eC RMSE, eC > 1", an.point[c]["gt"])]
                       + items[at:])
    src_imgs = []
    for k in rec:
        w = rec[k]["winner"]
        for ref in dict.fromkeys(("B", incumbent)):
            if w != ref:
                name = f"per_source_{k}_{ref}.png".replace("+", "_")
                rows = an.per_source(w, ref, val)
                source_plot(rows, w, ref, assets / name)
                src_imgs.append((f"{w} vs {ref}", f"assets/{name}"))

    # Checks.
    scales = {json.dumps(sc[c]["results"][0]["scale"]) for c in ids}
    seconds = {}
    for c in ids:
        t = registry[c]["alias_of"] or c
        f = output / "configs" / t / "config.json"
        if f.exists():
            seconds[c] = json.loads(f.read_text()).get("seconds")
    ext = [json.loads(Path(p).read_text()) for p in extraction if Path(p).exists()]
    backend = json.loads(Path(backend_check).read_text()) if backend_check and Path(backend_check).exists() else None
    radial = json.loads(Path(radial_check).read_text()) if radial_check and Path(radial_check).exists() else None
    if radial:
        import shutil
        png = Path(radial_check).with_suffix(".png")
        if png.exists():
            shutil.copy(png, assets / "radial_check.png")
    mads = json.loads((output / "control_mads.json").read_text()) if (output / "control_mads.json").exists() else {}

    summary = dict(seeds=seeds, bootstrap=boots, margin=margin, incumbent=incumbent, selection=selection,
                   recommendation={k: {x: v for x, v in r.items()} for k, r in rec.items()},
                   leaderboard=lead, forest_groups=groups, comparisons=all_comps, interactions=inter, leave_one_out=loo, context=ctx, context_vs_original=vs_orig, representation=represent,
                   phase=phase_info,
                   omission=omit, finalists=finalists, all_metrics=flat, slices=slice_rows,
                   target_scales_identical=len(scales) == 1, seconds=seconds, backend_check=backend,
                   radial_check=radial)
    (output / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    write_csv(output, lead, all_comps + loo + ctx + vs_orig + represent
              + [c for v in phase_comps.values() for c in v], flat)
    page = render(summary, recipes, registry, stages, val, an, ext, mads, src_imgs, by_id, nf)
    (output / "report.html").write_text(page)


def recommend(an, ids, total, references, incumbent, margin):
    """Per lead metric (key; the other lead metric is `other`). A configuration c may be recommended only if it passes
    the plan's joint guard against every SIMPLER reference and against the INCUMBENT (whatever its size): better on
    key (>= margin, interval below 0) and other's upper bound <= +margin. Candidates in order: every configuration by
    score (the numerical winner first), then the references by score; the first that passes is used (before
    2026-12-03 only the winner and the references were tried, so a passing runner-up was missed). If none passes, the incumbent (status quo) is kept.
    A simpler configuration equivalent to the choice on both eC and J ("same") replaces it only if it passes the guard
    too (or the choice is the status-quo fallback). Returns {key: dict(winner, use, text, ...)}."""
    refs = [c for c in dict.fromkeys([*references, incumbent]) if c in an.sc]

    def checks(c):
        return [r for r in refs if r != c and (total[r] < total[c] or r == incumbent)]

    def failures(c, key, other):
        out = []
        for r in checks(c):
            x = an.compare(c, r)
            if not (x[key]["status"] == "better" and x[other]["hi"] <= margin):
                out.append((r, x))
        return out

    def describe(c, r, x, key, other):
        return (f"against {html.escape(r)}: {key} {pct(x[key]['point'])} [{pct(x[key]['lo'])}, {pct(x[key]['hi'])}] "
                f"({x[key]['status']}), {other} {pct(x[other]['point'])} [{pct(x[other]['lo'])}, {pct(x[other]['hi'])}]")

    rec = {}
    for key, other in (("eC", "J"), ("J", "eC")):
        w = min(ids, key=lambda c: (an.point[c][key], total[c], c))
        score = lambda c: (an.point[c][key], total[c], c)
        candidates = list(dict.fromkeys([w] + sorted(ids, key=score) + sorted(refs, key=score)))
        failed, use = {}, None
        for c in candidates:
            f = failures(c, key, other)
            if not f:
                use = c
                break
            failed[c] = f
        fallback = use is None
        if fallback:
            use = incumbent if incumbent in an.sc else w
        eq = [c for c in ids if total[c] < total[use] and (fallback or not failures(c, key, other))
              and (lambda x: x["eC"]["status"] == "same" and x["J"]["status"] == "same")(an.compare(c, use))]
        chosen = use
        if eq:
            use = min(eq, key=lambda c: (total[c], an.point[c][key], c))
        r = dict(winner=w, use=use, guard_checked={c: checks(c) for c in [w, chosen]},
                 failed_guard={c: [x for x, _ in f] for c, f in failed.items()},
                 vs_B=an.compare(w, "B") if w != "B" and "B" in an.sc else None,
                 vs_incumbent=an.compare(w, incumbent) if w != incumbent and incumbent in an.sc else None)
        why = ""
        if w in failed:
            rr, x = failed[w][0]
            why = (f" The numerically best configuration, {html.escape(w)} ({total[w]} inputs), fails the guard "
                   f"{describe(w, rr, x, key, other)}.")
        if fallback:
            text = (f"Keep the incumbent <b>{html.escape(chosen)}</b>: no candidate is better on {key} than every simpler "
                    f"reference and the incumbent with {other} worsening at most {100 * margin:g}%.{why}")
        elif chosen == w:
            text = (f"Use <b>{html.escape(w)}</b> ({total[w]} inputs): better on {key} than "
                    f"{', '.join(map(html.escape, checks(w))) or 'no simpler reference (none exists)'}, with {other} "
                    f"worsening at most {100 * margin:g}% (upper bound).")
        else:
            text = (f"Use <b>{html.escape(chosen)}</b> ({total[chosen]} inputs), which passes the guard against "
                    f"{', '.join(map(html.escape, checks(chosen))) or 'every reference'}.{why}")
        if use != chosen:
            text += f" {html.escape(use)} is equivalent to it on both eC and J with fewer inputs ({total[use]})."
        x = an.compare(use, incumbent) if use != incumbent and incumbent in an.sc else None
        r["vs_incumbent_use"] = x
        r["tradeoff_vs_incumbent"] = bool(x) and any(x[m]["status"] == "worse" or x[m]["hi"] > margin
                                                     for m in ("eC", "J"))
        if x:
            text += (f" Against {html.escape(incumbent)} (incumbent): eC RMSE {pct(x['eC']['point'])} "
                     f"[{pct(x['eC']['lo'])}, {pct(x['eC']['hi'])}], J {pct(x['J']['point'])} "
                     f"[{pct(x['J']['lo'])}, {pct(x['J']['hi'])}] — {badge(x['answer'])}.")
            if r["tradeoff_vs_incumbent"]:
                worse = [m for m in ("eC", "J") if x[m]["status"] == "worse" or x[m]["hi"] > margin]
                text = (f"<span class='worse'>⚠ Trade-off against {html.escape(incumbent)}: "
                        f"{' and '.join(worse)} may worsen by more than {100 * margin:g}%.</span> " + text)
        r["text"] = text
        rec[key] = r
    return rec


def change_text_of(registry, by_id, c):
    return by_id[c]["change"] if c in by_id else registry[c].get("change", "")


def comparator_of(by_id, c):
    return ", ".join(x["vs"] for x in by_id[c]["compare"]) if c in by_id else ""


def write_csv(output, lead, comps, flat):
    with open(output / "leaderboard.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "stage", "change", "comparator", "n_fourier_features", "n_inputs", "alias_of", "eC_rmse_mean",
                    "eC_rmse_min_seed", "eC_rmse_max_seed", "eC_gt1_rmse_mean", "J_mean", "J_min_seed", "J_max_seed",
                    "rank_eC", "rank_J", "eC_rel_vs_B", "eC_rel_vs_B_lo", "eC_rel_vs_B_hi", "eC_gt1_rel_vs_B",
                    "eC_gt1_rel_vs_B_lo", "eC_gt1_rel_vs_B_hi", "J_rel_vs_B", "J_rel_vs_B_lo", "J_rel_vs_B_hi"])
        for r in lead:
            b, j, g = r["d_eC_vs_B"] or {}, r["d_J_vs_B"] or {}, r["d_gt_vs_B"] or {}
            w.writerow([r["id"], r["stage"], r["change"], r["comparator"], r["n_features"], r["n_inputs"], r["alias_of"] or "",
                        r["eC"], r["eC_min"], r["eC_max"], r["eC_gt"], r["J"], r["J_min"], r["J_max"], r["rank_eC"],
                        r["rank_J"], b.get("point"), b.get("lo"), b.get("hi"), g.get("point"), g.get("lo"), g.get("hi"),
                        j.get("point"), j.get("lo"), j.get("hi")])
    labels = list(next(iter(flat.values())))
    with open(output / "all_metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", *labels])
        for c, m in flat.items():
            w.writerow([c, *(m[l] for l in labels)])
    with open(output / "comparisons.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["candidate", "comparator", "question", "answer", *(f"{k}_{x}" for k, _ in METRICS
                                                                     for x in ("rel", "lo", "hi", "abs", "status"))])
        for c in comps:
            if c:
                w.writerow([c["candidate"], c["comparator"], c["question"], c["answer"],
                            *(c[k][x] for k, _ in METRICS for x in ("point", "lo", "hi", "abs", "status"))])


def render(s, recipes, registry, stages, val, an, ext, mads, src_imgs, by_id, nf):
    m = s["margin"]
    inc = s["incumbent"]
    P = [f"<!doctype html><meta charset='utf-8'><title>FFT feature ablations</title>{STYLE}{CSS}",
         "<h1>Which Fourier features help? (all22 + xgb_mlp)</h1>",
         f"<p class='note'>Train fit, validation selection ({len(val['eC'])} rows, "
         f"{len(set(map(str, val['source_ids'])))} sources). Seeds {', '.join(map(str, s['seeds']))}; every score is "
         f"the mean of the per-seed scores. Δ = relative change of the candidate vs its comparator with a 95% interval "
         f"from {s['bootstrap']} source resamples (identical for all models). Lower eC RMSE and J are better. "
         f"Plan: <code>docs/fft_ablation_plan.md</code>.</p>"]
    # 0. Answer
    items = []
    for key, lab in (("eC", "eC RMSE"), ("J", "joint loss J")):
        r = s["recommendation"].get(key)
        if not r:
            continue
        w, fw = r["winner"], r["fourier_winner"]

        def vs_b(c):
            if c == "B":
                return "(this is the configuration without Fourier features)"
            x = an.compare(c, "B")
            imp = lambda m: f"{-100 * x[m]['point']:+.1f}% [{-100 * x[m]['hi']:+.1f}%, {-100 * x[m]['lo']:+.1f}%]"
            return (f"{lab} {num(an.point[c][key])} vs {num(an.point['B'][key])} with all22 only. Improvement vs "
                    f"all22: eC RMSE {imp('eC')} (all rows), {imp('gt')} (eC &gt; 1); J {imp('J')}. "
                    f"{badge(x['answer'])}")
        items.append(f"<li><b>Best overall for {lab}: {html.escape(w)}</b> — "
                     f"{html.escape(change_text_of(registry, by_id, w))} ({registry[w]['n_features']} inputs). {vs_b(w)}."
                     + (f" Keeps its #1 place in {sum(x == w for x in s['omission'][key])} of "
                        f"{len(s['omission'][key])} single-source omissions." if s["omission"][key] else "")
                     + f"<br><b>Recommendation:</b> {r['text']}"
                     + (f"<br><b>Best Fourier set alone (all22 + Fourier):</b> {html.escape(fw)} — "
                        f"{html.escape(change_text_of(registry, by_id, fw))}. {vs_b(fw)}." if fw else "") + "</li>")
    ctx = [c for c in s["context"] if c]
    new = [c for c in ctx if not c.get("original")]
    if new:
        yes = [c for c in new if c["answer"] == "Yes"]
        items.append(f"<li><b>With the energy/radial blocks:</b> the Fourier winner helps in {len(yes)} of {len(new)} "
                     "image-block contexts (§5).</li>")
    vo = [c for c in s.get("context_vs_original", []) if c]
    if vo:
        yes = [c for c in vo if c["answer"] == "Yes"]
        items.append(f"<li><b>Redesign vs the original Fourier features</b> (same image blocks): better than C0+R0 "
                     f"alone in {len(yes)} of {len(vo)} comparisons, replacing it or added to it (§5).</li>")
    if items:
        P.append(f"<div class='answer'><h2>Answer</h2><ul>{''.join(items)}</ul><p class='note'>“Better” needs ≥ "
                 f"{100 * m:g}% improvement with the whole 95% interval below zero; “same” means the interval lies "
                 f"within ±{100 * m:g}%. These intervals describe this validation set after a search over many "
                 "versions, so a narrow win is weaker evidence than it looks.</p></div>")
    # 1. Questions
    P.append("<h2>1. What each single change does</h2><p class='note'>Each row is one controlled comparison from the "
             "plan: only the named change differs between the two configurations. Answer: <b>Yes</b> = better on a "
             f"lead metric and the other does not worsen by > {100 * m:g}%; <b>No difference</b> = both within "
             f"±{100 * m:g}%; <b>Worse</b>; <b>Trade-off</b>; <b>Inconclusive</b> = the interval allows both.</p>")
    A = [c for c in s["comparisons"] if c and by_id.get(c["candidate"], {}).get("stage") == "A"]
    P.append(table(COMP_HEAD, comparison_rows(A), left=2))
    # 2. Leaderboard
    P.append("<h2>2. Leaderboard</h2><p class='note'>Every configuration (all22 only, all Fourier sets, and the final "
             "energy/radial sets of §5), sorted by eC RMSE; ranks are over all of them. Inputs = all model inputs "
             "(all22 = 22; stage C rows include the energy/radial blocks). Values: mean over seeds <small>[seed min, "
             "max]</small>. <b>Improvement vs all22</b> = relative reduction of the score against the baseline without "
             "any extra features (B, all22 only): <b>positive = better</b>, e.g. +10% means 10% lower RMSE/loss; "
             f"95% interval in brackets. eC &gt; 1 = validation rows with true eC &gt; 1 (large errors). "
             f"Last column: change vs {inc}, the current fft block.</p>"
             "<h3>All configurations</h3><img src='assets/forest_vs_B.png' alt='Change vs B'>"
             "<p class='note'>The same plot split in two, on the same all22 (B) reference: feature sets added to all22 "
             "only, and feature sets inside the complete model all22 + energy + radial (with the energy+radial row "
             "itself as the no-Fourier reference). Sets with energy or radial alone appear only in the full plot.</p>"
             + forest_html(s.get("forest_groups", {})))
    rows = []
    for r in s["leaderboard"]:
        rows.append([f"<b>{html.escape(r['id'])}</b>" + (f"<br><small>= {html.escape(r['alias_of'])}</small>" if r["alias_of"] else ""),
                     html.escape(r["change"]), html.escape(r["stage"]), r["n_inputs"],
                     f"{num(r['eC'])}<br><small>[{num(r['eC_min'])}, {num(r['eC_max'])}]</small>",
                     improvement_cell(r["d_eC_vs_B"]),
                     f"{num(r['eC_gt'])}<br><small>[{num(r['eC_gt_min'])}, {num(r['eC_gt_max'])}]</small>",
                     improvement_cell(r["d_gt_vs_B"]),
                     f"{num(r['J'])}<br><small>[{num(r['J_min'])}, {num(r['J_max'])}]</small>",
                     improvement_cell(r["d_J_vs_B"]), f"{r['rank_eC']} / {r['rank_J']}",
                     improvement_cell(r["d_eC_vs_incumbent"])])
    P.append(table(["ID", "Change", "Stage", "Inputs", "eC RMSE (all)", "Improvement vs all22, eC RMSE (all)",
                    "eC RMSE (eC &gt; 1)", "Improvement vs all22, eC RMSE (eC &gt; 1)", "J",
                    "Improvement vs all22, J", "rank eC / J", f"Improvement vs {inc}, eC RMSE (all)"], rows, left=3))
    # 3. Interactions
    P.append("<h2>3. Do two changes work better together?</h2><p class='note'>Four arms per question. "
             "Interaction = how much more (negative) or less (positive) the first change helps when the second is "
             "also present, as a ratio of ratios; an interval spanning 0 means no evidence of interaction.</p>")
    for it in s["interactions"]:
        a = it["arms"]
        v = it["values"]
        f1, f2 = it["factors"]
        grid = table(["", f"without {html.escape(f2)}", f"with {html.escape(f2)}"],
                     [[f"without {html.escape(f1)}", f"<b>{a[0]}</b><br>eC {num(v[a[0]]['eC'])} · J {num(v[a[0]]['J'])}",
                       f"<b>{a[2]}</b><br>eC {num(v[a[2]]['eC'])} · J {num(v[a[2]]['J'])}"],
                      [f"with {html.escape(f1)}", f"<b>{a[1]}</b><br>eC {num(v[a[1]]['eC'])} · J {num(v[a[1]]['J'])}",
                       f"<b>{a[3]}</b><br>eC {num(v[a[3]]['eC'])} · J {num(v[a[3]]['J'])}"]])
        e = it["effect"]
        P.append(f"<h3>{html.escape(it['title'])}</h3>{grid}<p class='note'>Interaction: eC {pct(e['eC']['point'])} "
                 f"[{pct(e['eC']['lo'])}, {pct(e['eC']['hi'])}], J {pct(e['J']['point'])} [{pct(e['J']['lo'])}, "
                 f"{pct(e['J']['hi'])}].</p>")
        P.append(table(COMP_HEAD, comparison_rows(it["f1"] + it["f2"], lambda c: ""), left=2))
    # 4. Combinations
    sel = s["selection"]
    if sel.get("blocks"):
        P.append("<h2>4. Combining the best blocks</h2><p class='note'>Selected from §1–3 (lowest seed-mean score per "
                 "channel): " + ", ".join(f"{html.escape(k)} → <b>{html.escape(v)}</b>" for k, v in sel.items()
                                          if k[:1] in "CR" and k != "blocks") + ". Every combination of them was fitted.</p>")
        comb = [r for r in s["leaderboard"] if r["stage"] == "B-comb" or r["id"] in sel["blocks"]]
        P.append(table(["Set", "Features", "eC RMSE", "J", "Δ eC vs B", "Δ J vs B"],
                       [[f"<b>{html.escape(r['id'])}</b>", r["n_features"], num(r["eC"]), num(r["J"]),
                         change_cell(r["d_eC_vs_B"])[4:-5], change_cell(r["d_J_vs_B"])[4:-5]]
                        for r in sorted(comb, key=lambda r: r["eC"])]))
        if s["leave_one_out"]:
            P.append("<h3>Does each block earn its place? (best combination vs the same set without one block)</h3>")
            P.append(table(COMP_HEAD, comparison_rows(s["leave_one_out"]), left=2))
    # 5. Context
    if ctx:
        P.append("<h2>5. On top of the energy and radial image blocks</h2><p class='note'>Each Fourier set (the "
                 "winner and the original C0+R0, C0, R0) added to all22 + energy / radial / both, against the matching "
                 "set without it.</p>")
        P.append(table(COMP_HEAD, comparison_rows(ctx), left=2))
        if vo:
            P.append("<h3>Does the redesign beat the original Fourier features? (same image blocks)</h3><p class='note'>"
                     "Each winning redesigned set instead of, and added to, the original C0+R0 inside the same final model "
                     "(C0 and R0 alone are in the table above). Negative = lower error than with C0+R0.</p>")
            P.append(table(COMP_HEAD, comparison_rows(vo), left=2))
        rows = [[html.escape(r), num(an.point[r]["eC"]), num(an.point[r]["J"])]
                for r in sorted(stages["C"] + ["B"], key=lambda c: an.point[c]["eC"])]
        P.append("<details><summary>All final configurations ranked (incl. no-Fourier alternatives)</summary>"
                 + table(["Configuration", "eC RMSE", "J"], rows) + "</details>")
    if s.get("representation"):
        conf = s["selection"].get("confirmation")
        P.append("<h2>5b. Linear vs log shares, and power vs Re/Im at the peaks (plan §11)</h2><p class='note'>"
                 "<b>lin</b>: the same six top-cell shares on the linear instead of the log scale (same cells, same "
                 "training-control z). <b>P10</b>: linear normalized power |U|² of the ten strongest distinct peaks; "
                 "<b>RI10</b>: Re and Im of the same ten coefficients (phase origin at the catalogue position). Every "
                 "peak arm also has the peaks' (u, v), availability and the 2 geometry features. The phase question "
                 "is answered by RI10 / P10+RI10 vs P10, not by beating C0/R0. Stage E repeats the arms on the frozen "
                 "incumbent" + (f" energy+radial + [{html.escape(conf['fourier'])}] for {'+'.join(conf['channels'])}"
                               + ("" if conf["linear_applicable"] else " (linear arm inapplicable: no share column of "
                                  "these channels in the incumbent)") if conf else
                               " once <code>representation.confirmation.channels</code> is set in the config")
                 + ".</p>")
        P.append(table(COMP_HEAD, comparison_rows(s["representation"]), left=2))
    if s.get("phase"):
        P.append(render_phase(s["phase"], s["selection"]))
    # 6. Finalists
    P.append("<h2>6. Finalists in detail</h2><h3>eC slices (regressions flagged)</h3>")
    P.append(table(["Comparison", "Δ eC RMSE", "Δ J", "Δ eC RMSE, eC &lt; 0.1", "Δ eC RMSE, eC &gt; 1", "Flag"],
                   [[f"<b>{html.escape(c['candidate'])}</b> vs {html.escape(c['comparator'])}",
                     change_cell(c["eC"])[4:-5], change_cell(c["J"])[4:-5], change_cell(c["lt"])[4:-5],
                     change_cell(c["gt"])[4:-5],
                     "<span class='worse'>slice regression: " + html.escape(", ".join(c["slice_regression"])) + "</span>"
                     if c["slice_regression"] else "none"] for c in s["slices"] if c]))
    for title, img in src_imgs:
        P.append(f"<h3>Per validation source: {html.escape(title)}</h3><img src='{img}' alt='{html.escape(title)}'>")
    om = s["omission"]
    if om["eC"]:
        def counts(lst):
            u, c = np.unique(lst, return_counts=True)
            return ", ".join(f"{html.escape(a)} {b}×" for a, b in sorted(zip(u, c), key=lambda t: -t[1]))
        P.append(f"<h3>Winner with one validation source left out ({len(om['eC'])} omissions, no refitting)</h3>"
                 f"<p>eC: {counts(om['eC'])}<br>J: {counts(om['J'])}</p>")
    fm = s["all_metrics"]
    labels = list(next(iter(fm.values())))
    fin = [c for c in s["finalists"] if c in fm]
    P.append("<h3>All outputs, finalists (mean over seeds)</h3>"
             + table(["Score", *map(html.escape, fin)], [[html.escape(l), *(num(fm[c][l]) for c in fin)] for l in labels]))
    order = [r["id"] for r in s["leaderboard"]]
    P.append(f"<details><summary>All outputs, every configuration ({len(order)} rows; also all_metrics.csv)</summary>"
             "<div style='overflow-x:auto'>"
             + table(["Configuration", *map(html.escape, labels)], [[html.escape(c), *(num(fm[c][l]) for l in labels)]
                                                                     for c in order]) + "</div></details>")
    # 7. Checks
    P.append("<h2>7. Checks and diagnostics</h2>")
    checks = [["Target scales identical across all fits", "yes" if s["target_scales_identical"] else
               "<span class='worse'>NO</span>"],
              ["Per-row J mean reproduces saved raw_losses J", "yes (checked for every seed on load)"],
              ["Aliases (identical input matrices, not refitted)",
               html.escape(", ".join(f"{r['id']} = {r['alias_of']}" for r in s["leaderboard"] if r["alias_of"]) or "none")]]
    b = s["backend_check"]
    checks.append(["CASA ia.fft vs NumPy", "not run (scripts.check_fourier_backends)" if b is None else
                   (f"<span class='{'better' if b['passed'] else 'worse'}'>{'PASS' if b['passed'] else 'FAIL'}</span> "
                    f"({b['n_pass']}/{b['n_cases']} cases; max power rel. error {num(b['max_power_rel_error'])})")])
    rc = s.get("radial_check")
    checks.append(["Radial-reference gate (plan §9, synthetic fixtures)", "not run (scripts.check_radial_reference)"
                   if rc is None else f"<span class='{'better' if rc['passed'] else 'worse'}'>{'PASS' if rc['passed'] else 'FAIL'}"
                   f"</span> ({rc['n_pass']}/{rc['n_checks']}): " + html.escape("; ".join(
                       c["name"] + ("" if c["passed"] else " FAILED") for c in rc["checks"]))])
    tiny = {k: v for k, v in mads.items() if v is not None and v < 1e-6}
    checks.append(["Share columns with tiny control MAD (&lt; 1e-6: z undefined → NaN)",
                   html.escape(", ".join(tiny) or "none")])
    P.append(table(["Check", "Result"], checks))
    if rc is not None:
        bs = rc.get("boundary_sensitivity")
        if bs:
            P.append("<p class='note'><b>Radial boundary sensitivity</b> (reported, not a pass/fail check): how often a "
                     "x10 peak is the top excess above the no-peak maximum over 20 further noise seeds, for the local-fit "
                     "estimator vs an oracle that knows the true background. The shortest and longest baselines have the "
                     "fewest cells, so the background there is an extrapolation and detection is weaker than in the "
                     "interior; read Rbg/Tz evidence at the boundaries with that in mind.</p>"
                     + table(["Envelope", "Estimator / oracle: minimum radius", "second", "median", "maximum radius"],
                             [[html.escape(env)] + [f"{d['estimator'][p]}/{d['seeds']} vs {d['oracle'][p]}/{d['seeds']}"
                                                   for p in ("minimum", "second", "median", "maximum")]
                              for env, d in bs.items()]))
        P.append("<details><summary>Radial reference: old four-band estimator vs local fit (same inputs)</summary>"
                 "<img src='assets/radial_check.png' alt='Radial reference check'></details>")
    for e in ext:
        rows = [[html.escape(k), *(num((v.get("all") or {}).get(q)) for q in ("min", "p05", "p50", "p95", "max"))]
                for k, v in e["distributions"].items()
                if any(t in k for t in ("rad.", "n_peaks", "diag.")) and not k.startswith(("C.win", "M.", "R.half"))]
        nan = e["nan_counts"]
        miss = ", ".join(f"{k}: {v}" for k, v in nan.items() if not k.split(".", 2)[2].startswith("H.")) or "none"
        P.append(f"<details><summary>Extraction diagnostics: {html.escape(e['split'])} ({e['rows']} rows, "
                 f"{e['seconds']} s)</summary><p class='note'>rad.valid_frac = share of the PSF support scored by every "
                 "radial arm (cells valid in both the raw and the PSF-divided background profiles); rad.floor_frac = "
                 "share of those cells whose scatter was raised to 0.05 dex; rad.unsupported_anchors = local-fit anchors "
                 "(of 32) without adequate nearby data; "
                 "diag.qwin.floor_cells = support cells where the windowed PSF denominator hit the 0.001 floor. "
                 f"Missing H values (unsupported band centres): "
                 f"{html.escape(', '.join(f'{k}: {v}' for k, v in nan.items() if '.H.' in k) or 'none')}"
                 f".<br>Other missing values: {html.escape(miss)}</p>"
                 + table(["Diagnostic", "min", "5%", "median", "95%", "max"], rows) + "</details>")
    P.append(f"<p class='note'>Fit time per configuration (s): {html.escape(json.dumps(s['seconds']))}</p>")
    return "".join(P)


# ---------------------------------------------------------------- §12 phase moments

def comparison_plot(comps, path, title):
    """Matched eC / J relative changes (candidate vs its own comparator) with 95% source-bootstrap intervals."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, .38 * len(comps) + 1.5), sharey=True)
    y = np.arange(len(comps))[::-1]
    for ax, key in zip(axes, ("eC", "J")):
        ch = [c[key] for c in comps]
        col = ["#0a7a3e" if c["status"] == "better" else "#b3261e" if c["status"] == "worse" else "#5a6a73" for c in ch]
        ax.hlines(y, [100 * c["lo"] for c in ch], [100 * c["hi"] for c in ch], color=col, lw=1.6)
        ax.scatter([100 * c["point"] for c in ch], y, color=col, s=18, zorder=3)
        ax.axvline(0, color="#24323a", lw=.8)
        ax.set_xlabel(f"{'eC RMSE' if key == 'eC' else 'J'}: % change vs comparator (lower is better)")
        ax.grid(axis="x", alpha=.3)
    axes[0].set_yticks(y, [f"{c['candidate']}\nvs {c['comparator']}" for c in comps], fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110); plt.close(fig)


def phase_section(phase, comps, assets):
    """Data for report §5c: checks, ideal table, preview figure, comparison plots."""
    import shutil
    from scripts.features.extract_fourier_phase import ideal_rows
    out = dict(ideal=[dict(label=l, M2=a, M4=b) for l, a, b in ideal_rows()], comparisons=comps, plots={},
               checks=(phase or {}).get("checks"), preview=None,
               extraction=[json.loads(Path(p).read_text()) for p in (phase or {}).get("extraction", []) if Path(p).exists()])
    prev = (phase or {}).get("preview")
    if prev and Path(prev).exists():
        shutil.copy(prev, assets / "phase_preview.png")
        out["preview"] = "assets/phase_preview.png"
    for st, title in (("PH", "R0 + amplitude/phase arms, matched comparisons"),
                      ("PH-full", "Full context energy+radial + [C0+R0], matched comparisons")):
        if comps.get(st):
            name = f"phase_{st.lower().replace('-', '_')}.png"
            comparison_plot(comps[st], assets / name, title)
            out["plots"][st] = f"assets/{name}"
    return out


def render_phase(ph, selection):
    P = ["<h2>5c. Residual amplitude and phase moments (plan §12)</h2><p class='note'>R only, catalogue-centred FFT "
         "(Ω-mean removed, no taper, no PSF correction), R0's support (independent non-DC cells). "
         "<b>Ramp</b>: six log10 amplitude shares Σ<sub>top-k</sub>|F| / Σ|F| with R0's cutoffs (1, 3, 10, 30 cells, "
         "top 0.1% and 1%), turned into training-control z like R0's power shares; ranked cells, not peaks. "
         "<b>M2, M4</b>: Σ A cos(mφ) / Σ A over all supported cells, signed in [−1, 1], used directly. P = all22 + R0 "
         "is the matched reference; every arm keeps R0's power and geometry. M2/M4 are <b>not</b> monotonic "
         "corruption scores or antenna identifiers: they discard where the cells are, are invariant to an overall "
         "sign, and source structure, centring, gridding and CLEAN change the ideal signatures.</p>"]
    P.append("<h3>Ideal residual phases</h3>" + table(
        ["Phase set", "M2", "M4"], [[html.escape(r["label"]), f"{r['M2']:+.3f}", f"{r['M4']:+.3f}"] for r in ph["ideal"]])
        + "<p class='note'>The last row is the analytic centred point source with a constant antenna phase error δ = 30° "
          "after subtracting the true sky, ΔV = S(e<sup>±iδ</sup> − 1) (phase ±(90° + δ/2)); "
          "the 0°/90° mixture has the same M2 (and even/odd energy) as ±135° but the opposite M4. "
          "A fixed training observation with a phase-only antenna error and the dirty-error vs CLEAN-residual "
          "comparison (§10.2 construction) is <b>pending</b>: the §10 explainer and its paired measurement sets "
          "are not built.</p>")
    if ph.get("preview"):
        P.append(f"<h3>Amplitude-weighted phase distributions (display only)</h3><img src='{ph['preview']}' "
                 "alt='phase preview'><p class='note'>Histogram bins are for display only; no figure of training cases "
                 "establishes a gain.</p>")
    else:
        P.append("<p class='note'>Phase preview pending (python -m scripts.features.extract_fourier_phase --preview ...).</p>")
    if ph.get("checks"):
        rows = [[k, str(c["rows"]), str(c["zero_spectra"]), num(c["max_power_share_diff_vs_R0"]),
                 num(c["nyquist_amp_frac_max"])] for k, c in ph["checks"].items()]
        P.append("<h3>Table checks (before fitting)</h3>" + table(
            ["Split", "Rows", "Zero spectra", "max |amplitude-ranked power share − R0 share| (log10)",
             "max Nyquist amplitude fraction"], rows))
    pc = selection.get("phase_choices")
    if pc:
        P.append(f"<p>Phase rows carried to the full context: lowest eC <b>{html.escape(selection['phase eC'])}</b>, "
                 f"lowest J <b>{html.escape(selection['phase J'])}</b> (ties: fewer inputs, then id). These are "
                 "confirmations, run whatever the individual verdicts.</p>")
    for st, lab in (("PH", "Matched tests on P = all22 + R0"),
                    ("PH-full", "Confirmation on I = all22 + energy + radial + C0 + R0")):
        comps = ph["comparisons"].get(st) or []
        if comps:
            P.append(f"<h3>{lab}</h3>" + table(COMP_HEAD, comparison_rows(comps), left=2))
            if st in ph["plots"]:
                P.append(f"<img src='{ph['plots'][st]}' alt='{html.escape(lab)}'>")
        elif st == "PH-full":
            P.append("<p class='note'>Full-context confirmation pending (needs the three phase rows and the "
                     "energy/radial tables).</p>")
    return "".join(P)
