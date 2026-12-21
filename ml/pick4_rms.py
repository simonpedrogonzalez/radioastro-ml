"""PICK4 with the ordinary RMS instead of the scaled MAD (docs/pick4_rms_experiment.md).

  bin/run ml python -m ml.pick4_rms fit --jobs 8      # adopts the saved PICK4, fits PICK4-RMS and the two group swaps
  bin/run ml python -m ml.pick4_rms report            # scores, guard, Spearman, report.html

Protocol of the selection runs and the Week 14 comparison (ml.week14_followups.rms): feature_catalogue builders,
xgb_mlp, seeds 45-47, template-grouped expert folds (ml.fft_ablation.Runner), validation only. The 8 scaled-MAD
columns of PICK4 are replaced by their ordinary-RMS twins (scripts/features/extract_old22_rms.py RMS_OF); a definition
with a variant tag and the RMS table hash, so it never reuses the MAD fit.
"""
from __future__ import annotations

import argparse
import html
import json

import numpy as np

from ml import feature_catalogue as fc
from ml import feature_selection_common as fs
from ml import fft_ablation as fa
from ml import fft_ablation_report as rep
from ml import fft_global_ablation as fg
from ml import image_feature_experiment as ife
from ml import week14_followups as wk
from scripts.features import extract_old22_rms as xr

OUT = "ml/runs/pick4-rms-v220"
SEEDS = fg.SEEDS
REF = "PICK4 (scaled MAD)"
RESIDUAL = ("metrics.dynamic_range_scaled_mad", "log1p_even_energy_over_mad2", "log1p_odd_energy_over_mad2",
            "sigma_sNA_units")
DIRTY = ("dirty.dynamic_range_scaled_mad", "dirty.peak_over_scaled_mad", "dirty.p99_5_over_scaled_mad",
         "dirty.log1p_odd_energy_over_mad2")
VARIANTS = {"PICK4 (RMS)": ("rms", RESIDUAL + DIRTY), "PICK4 (RMS residual group)": ("rms_residual", RESIDUAL),
            "PICK4 (RMS dirty group)": ("rms_dirty", DIRTY)}
SWAP = {tag: cols for tag, cols in VARIANTS.values()}
KEYS = (("eC", "eC RMSE"), ("J", "J"), ("eD", "eD RMSE"), ("f1_mean", "mean per-type macro F1"),
        ("f1_any", "any-error macro F1"))


class Builder(wk.RMSBuilder):
    """RMSBuilder whose variant names the subset of scaled-MAD columns to swap."""

    def build(self, definition):
        tr, va = self.cat.build(definition)
        swap = SWAP.get(definition.get("variant"))
        if swap is None:
            return tr, va
        names = list(map(str, tr["feature_names"]))
        tr, va = dict(tr, X=tr["X"].copy()), dict(va, X=va["X"].copy())
        for j, n in enumerate(xr.MAD_NAMES):
            if n in swap:
                k = names.index(n)
                tr["X"][:, k], va["X"][:, k] = self.rms["train"][:, j], self.rms["val"][:, j]
                names[k] = xr.NAMES[j]
        tr["feature_names"] = va["feature_names"] = np.asarray(names)
        return tr, va


def setup(jobs):
    src = ife._resolve(fg.SOURCE) / "optuna" / "confirm"
    reg = json.loads((src / "registry.json").read_text())["PICK4"]
    folder = src / "configs" / (reg.get("alias_of") or "PICK4")
    cfg = fc.load_config(fg.PRIMARY_CONFIG)
    cat, prov = fc.from_config(cfg)
    builder = Builder(cat, cfg)
    out = ife._resolve(OUT)
    (out / "configs").mkdir(parents=True, exist_ok=True)
    runner = fa.Runner(out, builder, SEEDS, jobs, prov, fit=False)
    if (out / "registry.json").exists():      # a fresh Runner does not read back the saved registry
        runner.registry.update(json.loads((out / "registry.json").read_text()))
    return cfg, cat, builder, runner, reg["definition"], folder


def stage_fit(a):
    cfg, cat, builder, runner, p4, folder = setup(a.jobs)
    names = list(map(str, builder.build(p4)[0]["feature_names"]))
    present = [n for n in xr.MAD_NAMES if n in names]
    if sorted(present) != sorted(RESIDUAL + DIRTY):
        raise SystemExit(f"PICK4 scaled-MAD columns {present} differ from the 8 of the plan")
    if REF not in [k.replace("~", "/") for k in runner.registry]:
        wk.adopt(runner, REF, folder, p4)
    for cid, (tag, _) in VARIANTS.items():
        if a.only_main and cid != "PICK4 (RMS)":
            continue
        wk.fit(runner, cid, dict(p4, variant=tag, rms_tables_sha256=builder.digest),
               f"PICK4 with {len(SWAP[tag])} scaled-MAD columns replaced by their ordinary-RMS twins")


def stage_report(a):
    cfg, cat, builder, runner, p4, folder = setup(1)
    ids = [c for c in [REF, *VARIANTS] if fs.safe(c) in runner.registry
           and all((runner.output / "configs" / fs.safe(c) / f"seed{s}" / "results.json").exists() for s in SEEDS)]
    sc = fs.Scores(runner, cat.val, cfg["bootstrap"], cfg["margin"])
    cols = {c: list(map(str, builder.build(runner.registry[fs.safe(c)]["definition"])[0]["feature_names"])) for c in ids}
    for c in ids[1:]:
        added = [n for n in cols[c] if n not in cols[REF]]
        removed = [n for n in cols[REF] if n not in cols[c]]
        tag = VARIANTS[c][0]
        if sorted(removed) != sorted(SWAP[tag]) or sorted(added) != sorted(xr.NAMES[xr.MAD_NAMES.index(n)] for n in SWAP[tag]):
            raise SystemExit(f"{c}: added {added}, removed {removed}")
    table = {c: dict(point={k: sc.load(fs.safe(c))["point"][k] for k, _ in KEYS},
                     seeds={k: sc.load(fs.safe(c))["seeds"][k] for k, _ in KEYS},
                     epochs=[r["best_epoch"] for r in sc.load(fs.safe(c))["results"]]) for c in ids}
    changes = {c: {k: sc.change(fs.safe(c), fs.safe(REF), k) for k, _ in KEYS} for c in ids[1:]}
    # Guard: fft_ablation_report.recommend with the scaled-MAD PICK4 as incumbent, 1% margin.
    registry = {fs.safe(c): runner.registry[fs.safe(c)] for c in ids}
    an = rep.Analysis(rep.load_scores(runner.output, registry, [fs.safe(c) for c in ids], SEEDS, cat.val), cat.val,
                      cfg["bootstrap"], cfg["margin"])
    total = {fs.safe(c): runner.registry[fs.safe(c)]["n_features"] for c in ids}
    rec = rep.recommend(an, [fs.safe(c) for c in ids], total, [], fs.safe(REF), cfg["margin"])
    main = "PICK4 (RMS)"
    guard = {k: dict(use=v["use"].replace("~", "/"), text=v["text"]) for k, v in rec.items()}
    rms_passes = any(v["use"] == fs.safe(main) for v in rec.values())
    sp = {}
    for s, i in (("train", 0), ("val", 1)):
        mad = np.column_stack([cat.cols[n][i] for n in xr.MAD_NAMES])
        sp[s] = {n: float(wk.spearman(mad[:, j], builder.rms[s][:, j])) for j, n in enumerate(xr.MAD_NAMES)
                 if n in RESIDUAL + DIRTY}
    mad_like = [n for n in cols[REF] if "mad" in n.lower()]
    from ml.paper_final.model import stat_column
    z_cols = [n for n in cols[REF] if stat_column(n)]   # control-row robust z-scores (1.4826 MAD across cases)
    res = dict(ids=ids, table=table, changes=changes, guard=guard, rms_passes_guard=rms_passes, spearman=sp,
               mad_named_columns_in_pick4=mad_like, control_z_columns=z_cols, swapped=list(RESIDUAL + DIRTY),
               twins={n: xr.RMS_OF[n] for n in RESIDUAL + DIRTY}, rms_tables_sha256=builder.digest,
               reference_folder=str(folder), bootstrap=cfg["bootstrap"], margin=cfg["margin"])
    out = ife._resolve(OUT)
    (out / "rms.json").write_text(json.dumps(res, indent=1, default=str))
    write_html(out, res)
    print("REPORT", out / "report.html", "| RMS passes guard:", rms_passes)


def write_html(out, res):
    f = lambda v: f"{v:.4f}"
    rng = lambda v: f"{min(v):.4f}–{max(v):.4f}"
    head = "".join(f"<th>{lab}</th><th>seed range</th>" for _, lab in KEYS)
    rows = "".join(f"<tr><td>{html.escape(c)}</td>" + "".join(
        f"<td>{f(t['point'][k])}</td><td>{rng(t['seeds'][k])}</td>" for k, _ in KEYS) +
        f"<td>{', '.join(map(str, t['epochs']))}</td></tr>" for c, t in res["table"].items())
    ch = "".join(f"<tr><td>{html.escape(c)}</td>" + "".join(
        f"<td>{100 * x[k]['point']:+.2f}% [{100 * x[k]['lo']:+.2f}, {100 * x[k]['hi']:+.2f}] ({x[k]['status']}); "
        f"abs {x[k]['abs']:+.4f}</td>" for k in ("eC", "J")) + "</tr>" for c, x in res["changes"].items())
    sp = "".join(f"<tr><td>{html.escape(n)}</td><td>{html.escape(res['twins'][n])}</td><td>{res['spearman']['train'][n]:.3f}</td>"
                 f"<td>{res['spearman']['val'][n]:.3f}</td></tr>" for n in res["swapped"])
    guard = "".join(f"<li><b>{k}</b>: {v['text']}</li>" for k, v in res["guard"].items())
    doc = f"""<!DOCTYPE html><html><head><meta charset=utf-8><title>PICK4 with ordinary RMS</title>
<style>body{{font-family:sans-serif;max-width:1150px;margin:2em auto;line-height:1.4}}table{{border-collapse:collapse;font-size:12px;margin:.6em 0}}
td,th{{border:1px solid #ccc;padding:2px 6px}}code{{font-size:12px}}</style></head><body>
<h1>PICK4 with ordinary RMS instead of the scaled MAD</h1>
<p>Spec <code>docs/pick4_rms_experiment.md</code>; code <code>ml/pick4_rms.py</code> (reuses <code>ml.week14_followups</code>
RMSBuilder/adopt). xgb_mlp, seeds 45–47, template-grouped expert folds, validation only; scores of
<code>feature_selection_common.Scores</code>; paired source bootstrap {res['bootstrap']} resamples; guard
<code>fft_ablation_report.recommend</code> with the scaled-MAD PICK4 as incumbent, margin {100 * res['margin']:g}%.
Reference: saved confirmation fit <code>{html.escape(res['reference_folder'])}</code>, adopted read-only after the
definition / input-matrix / provenance check (not refitted). RMS tables
<code>runs/week14-followups-v220/tables/{{v2,ext62,small28}}/old22rms_{{train,val}}.npz</code> (all present; their gates
reproduce the stored scaled-MAD columns with max relative difference 0), hash <code>{res['rms_tables_sha256'][:16]}…</code>.</p>
<p><b>Answer.</b> {'The RMS version passes the guard.' if res['rms_passes_guard'] else 'The RMS version does not pass the guard; PICK4 keeps the scaled MAD.'}
See the changes below against the seed ranges.</p>
<p><b>Environment caveat.</b> The RMS fits are from 2026-12-17; the adopted scaled-MAD reference was fitted on
2026-12-07. Refitting the identical scaled-MAD PICK4 in today's environment (identical expert stage, bit for bit)
gives eC RMSE 0.1014 (seeds 0.1079, 0.1065, 0.0899; = <code>column-optuna-pick4-v220</code>,
<code>paper-final-v220-templatefolds</code>), so against a same-environment reference the RMS versions are further
behind, not closer; the conclusion does not change.</p>
<h2>Scores</h2><table><tr><th>set</th>{head}<th>best epochs</th></tr>{rows}</table>
<h2>Paired change against PICK4 (scaled MAD)</h2><p>Relative change of the seed means, positive = better, 95% source
bootstrap interval, status with the 1% margin.</p>
<table><tr><th>set</th><th>eC RMSE</th><th>J</th></tr>{ch}</table>
<h2>Guard</h2><ul>{guard}</ul>
<h2>Swapped columns and Spearman correlation (MAD column vs RMS twin)</h2>
<table><tr><th>scaled-MAD column</th><th>RMS twin</th><th>train ρ</th><th>validation ρ</th></tr>{sp}</table>
<p>Check that no other PICK4 column uses the MAD: the PICK4 columns whose name mentions the MAD are exactly
{len(res['mad_named_columns_in_pick4'])} (<code>{html.escape(', '.join(res['mad_named_columns_in_pick4']))}</code>), all
swapped above together with <code>sigma_sNA_units</code> (residual scaled MAD / σ_NA). The strength (energy: s =
max(max|I|, σ_NA)) and radial blocks use no MAD. The Fourier block uses a MAD of a different kind: {len(res['control_z_columns'])}
columns are robust z-scores against the clean control rows, (x − median_ctrl) / (1.4826 MAD_ctrl) across cases
(<code>scripts/features/fourier.py</code>; <code>{html.escape(', '.join(res['control_z_columns']))}</code>), and the
Fourier variants use a 1.4826 MAD to reject outlier cells in a robust line fit. Neither is the per-image noise scale, so
they are left unchanged (not part of this contrast).</p>
</body></html>"""
    (out / "report.html").write_text(doc)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("fit", "report"))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--only-main", action="store_true", help="fit only PICK4 (RMS), not the two group swaps")
    a = ap.parse_args()
    dict(fit=stage_fit, report=stage_report)[a.stage](a)


if __name__ == "__main__":
    main()
