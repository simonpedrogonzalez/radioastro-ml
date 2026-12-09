"""Does training on dirty-image targets help FULL? (docs/full_dirty_target_ablation.md)

  bin/submit ml-cpu python -m ml.full_dirty_target_ablation --jobs 8
  python -m ml.full_dirty_target_ablation --report-only          # rebuild the report from the saved fits

Two xgb_mlp fits on the 188 FULL inputs of config/feature_selection_reduced.json (v220 train/val, seeds 45-47,
same source folds, grid and early stopping):
  FULL11  the current FULL: seven shared outputs + dirty_amp/phase/noise + eD, 11-output J. Reused read-only (linked)
          from an existing complete fit with the same key (definition, data/table/fit-code provenance, seeds, input
          matrix hash), first of all the feature-selection confirmation fit; otherwise refitted with the unchanged
          image_feature_experiment.fit_set.
  FULL7   the same pipeline with the dirty targets removed before either XGBoost expert is tuned
          (with_dirty=False: 4 scales, 7 targets, 7 predictions per expert, MLP on 188 + 14 inputs, 7 outputs).
          Its key also records the output names, so it can never be reused as an 11-output fit.
Both are scored only on the seven shared outputs: seven-output J (first seven raw outputs, first four training
scales), eC RMSE (all, eC < 0.1, eC > 1), signed-damage RMSE (o/pi weights) and presence macro F1 at 0.5. Every score
per seed, then the mean over seeds; relative change FULL7 vs FULL11, positive = better. Intervals: 10,000 resamples of
the validation sources (identical draws for both models and all seeds), 95% for J, Bonferroni-adjusted for the
secondary rows (joint 95%). Outputs in ml/runs/full-dirty-target-ablation-v220/: report.html, summary.json and
fits/configs/{FULL11,FULL7}.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import inspect
import json
import time
from pathlib import Path

import numpy as np

from ml import feature_catalogue as fc
from ml import feature_selection_common as fs
from ml import fft_ablation as fa
from ml import fft_ablation_report as rep
from ml import fft_global_ablation as fgl
from ml import image_feature_experiment as ife
from ml import multitask as mt
from ml.compare_val_by_ec import STYLE, bootstrap_weights
from scripts.preprocessing.schema import atomic_write_json

CONFIG = "config/feature_selection_reduced.json"
OUT = "ml/runs/full-dirty-target-ablation-v220"
REUSE = ("ml/runs/feature-selection-v220-reduced/optuna/confirm", "ml/runs/feature-selection-v220-reduced",
         "ml/runs/column-optuna-v220", "ml/runs/fft-global-ablation-v220")
SEEDS = [45, 46, 47]
EXPECT = dict(train_rows=13090, val_rows=2805, val_sources=33, inputs=188)
MODELS = (("FULL11", "Current FULL (11 outputs)"), ("FULL7", "FULL with seven outputs"))
KINDS = mt.KINDS
PRIMARY = ("J7", "seven-output J", False)
# (key, label, higher is better)
SECONDARY = (("eC", "eC RMSE", False), ("lt", "eC RMSE, true eC < 0.1", False), ("gt", "eC RMSE, true eC > 1", False),
             *((f"d_{k}", f"signed damage RMSE, {k}", False) for k in KINDS),
             *((f"f1_{k}", f"presence macro F1, {k}", True) for k in KINDS),
             ("f1_mean", "presence macro F1, mean of 3", True), ("f1_any", "any-corruption macro F1", True))
METRICS = (PRIMARY, *SECONDARY)


# ---------------------------------------------------------------- fits

SEED_FILES = ("results.json", "predictions_val_xgb_mlp.npz")


def seeds_present(folder):
    return all((Path(folder) / f"seed{s}" / f).exists() for s in SEEDS for f in SEED_FILES)


def find_complete(key, roots, exclude):
    """The first fit folder with this key that is marked complete AND holds every seed's files (fgl.find_fit stops at
    the first key match, complete or not on disk)."""
    for root in roots:
        for cfgf in sorted(Path(root).glob("**/configs/*/config.json")):
            if exclude in cfgf.resolve().parents:
                continue
            try:
                c = json.loads(cfgf.read_text())
            except (OSError, ValueError):
                continue
            if c.get("key") == key and c.get("complete") and seeds_present(cfgf.parent):
                return cfgf.parent
            if c.get("key") == key:
                print(f"FULL11: skipping incomplete match {cfgf.parent}", flush=True)
    return None


def ensure_full11(cat, prov, definition, fits, jobs, fit):
    """The 11-output FULL: an existing complete fit with this key, linked read-only, or a fresh fit_set fit."""
    folder = fits / "configs" / "FULL11"
    if folder.is_symlink() and not seeds_present(folder):       # a link to a fit that lost files: only the link goes
        print(f"FULL11: dropping link to incomplete {folder.resolve()}", flush=True)
        folder.unlink()
    if not folder.exists() and not folder.is_symlink():
        src = find_complete(fgl.key_of(cat, prov, definition), [ife._resolve(r) for r in REUSE], fits.resolve())
        if src is not None:
            folder.symlink_to(Path(src).resolve())
            print(f"FULL11: reusing {Path(src).resolve()}", flush=True)
    runner = fa.Runner(fits, cat, SEEDS, jobs, prov, fit=fit and not folder.is_symlink())
    if runner.ensure("FULL11", definition, dict(units=definition["units"], what="current FULL, 11 outputs")) is None:
        raise SystemExit("FULL11 is not fitted (run without --report-only)")
    return str(folder.resolve()) if folder.is_symlink() else None


def seven(tr, va):
    """The FULL matrices with the dirty targets removed from the task (every later step reads with_dirty)."""
    if tr.get("pca_groups") or tr.get("asinh_columns"):
        raise ValueError("FULL7 expects plain input columns (no fold-local PCA or asinh)")
    return dict(tr, with_dirty=False), dict(va, with_dirty=False)


def key7(definition, prov, mh):
    return hashlib.sha256(json.dumps(dict(definition=definition, provenance=prov, seeds=SEEDS, matrix_hash=mh,
                                          outputs=list(mt.OUTPUTS), with_dirty=False,
                                          fit_code=hashlib.sha256(inspect.getsource(fit_seven).encode()).hexdigest()),
                                     sort_keys=True).encode()).hexdigest()


def fit_seven(tr, va, folder, seeds, jobs):
    """image_feature_experiment.fit_set on the seven-output task, with the shape checks of the plan."""
    n_in, n_out = tr["X"].shape[1], len(mt.OUTPUTS)
    scale = mt.scales(tr)
    if len(scale) != 4 or mt.targets(tr, scale).shape[1] != n_out:
        raise ValueError("The seven-output task was not selected before fitting")
    start = time.time()
    fitted = {}
    for name in ("xgb_independent", "xgb_shared"):
        fitted[name] = mt._fit_tree_family(tr, va, name, jobs)
        if mt.predict_xgb(fitted[name]["model"], va["X"]).shape != (len(va["X"]), n_out):
            raise ValueError(f"{name} does not return {n_out} predictions")
        print(folder.name, "selected", name, fitted[name]["params"], flush=True)
    stage_tr, stage_va, oof = mt.expert_stage(tr, va, fitted, jobs)
    if stage_tr["X"].shape[1] != n_in + 2 * n_out or stage_va["X"].shape[1] != n_in + 2 * n_out:
        raise ValueError(f"The MLP must receive {n_in} + {2 * n_out} inputs")
    np.savez_compressed(folder / "experts.npz", train_oof=oof, val_experts=stage_va["X"][:, n_in:],
                        train_row_ids=tr["row_ids"], val_row_ids=va["row_ids"])
    for seed in seeds:
        fm = mt.fit_mlp(stage_tr["X"], stage_tr, stage_va["X"], stage_va, seed=seed)
        raw = mt.predict_mlp(fm, stage_va["X"])
        if raw.shape != (len(va["X"]), n_out):
            raise ValueError(f"MLP predictions must have {n_out} columns")
        decoded = mt.decode(raw, fm["scale"])
        out = folder / f"seed{seed}"
        out.mkdir(exist_ok=True)
        np.savez_compressed(out / "predictions_val_xgb_mlp.npz", row_ids=va["row_ids"], raw=raw, decoded=decoded)
        atomic_write_json(out / "results.json", dict(
            model="xgb_mlp", seed=seed, feature_view=ife.FEATURE_VIEW, with_dirty=False, outputs=list(mt.OUTPUTS),
            train_rows=len(tr["X"]), val_rows=len(va["X"]), feature_names=tr["feature_names"].tolist(),
            mlp_inputs=int(stage_tr["X"].shape[1]), best_epoch=fm["best_epoch"],
            params={n: fitted[n]["params"] for n in fitted}, scale=fm["scale"].tolist(),
            losses=mt.raw_losses(raw, va, fm["scale"]), metrics=mt.task_metrics(decoded, va)))
        print(folder.name, f"seed {seed}: best epoch {fm['best_epoch']}, seven-output J "
              f"{mt.raw_losses(raw, va, fm['scale'])['J']:.4g}", flush=True)
    return round(time.time() - start, 1)


def ensure_full7(cat, prov, definition, fits, jobs, fit):
    tr, va = seven(*cat.build(definition))
    key = key7(definition, prov, fa.matrix_hash(tr, va))
    folder = fits / "configs" / "FULL7"
    cfg_file = folder / "config.json"
    c = json.loads(cfg_file.read_text()) if cfg_file.exists() else {}
    if c and c.get("key") != key:
        raise SystemExit(f"{folder} was fitted with a different definition, data, code or seeds; use a fresh --output")
    done = c.get("complete") and seeds_present(folder)
    if done:
        return
    if not fit:
        raise SystemExit("FULL7 is not fitted (run without --report-only)")
    folder.mkdir(parents=True, exist_ok=True)
    record = dict(definition=definition, key=key, provenance=prov, seeds=SEEDS, outputs=list(mt.OUTPUTS),
                  with_dirty=False, n_features=int(tr["X"].shape[1]))
    atomic_write_json(cfg_file, dict(record, complete=False))
    seconds = fit_seven(tr, va, folder, SEEDS, jobs)
    atomic_write_json(cfg_file, dict(record, complete=True, seconds=seconds))


# ---------------------------------------------------------------- seven-output scores

def load_raw(folder, val, dirty):
    """{seed: (raw (n, 7 or 11), scale)} aligned to val's rows. Every seed must be the expected task: xgb_mlp, its own
    seed, with_dirty == dirty, scale length 4 (seven outputs) or 8 (eleven), prediction width and any recorded output
    names matching; otherwise an 11-output fit could enter the seven-output average."""
    rows = np.asarray(val["row_ids"]).astype(str)
    names = list(mt.outputs(dirty))
    out = {}
    for s in SEEDS:
        with np.load(folder / f"seed{s}" / "predictions_val_xgb_mlp.npz", allow_pickle=False) as z:
            if not np.array_equal(z["row_ids"].astype(str), rows):
                raise ValueError(f"{folder}/seed{s}: validation rows differ")
            raw, decoded_width = z["raw"], z["decoded"].shape[1]
        r = json.loads((folder / f"seed{s}" / "results.json").read_text())
        scale = np.asarray(r["scale"], float)
        bad = [what for what, ok in (
            ("model", r.get("model") == "xgb_mlp"), ("seed", r.get("seed") == s),
            ("with_dirty", r.get("with_dirty") is dirty), ("scale", len(scale) == (8 if dirty else 4)),
            ("outputs", r.get("outputs", names) == names),
            ("prediction width", raw.ndim == 2 and raw.shape[1] == len(names) and decoded_width == len(names)))
            if not ok]
        if bad:
            raise ValueError(f"{folder}/seed{s}: not the {len(names)}-output fit expected ({', '.join(bad)})")
        if not np.isclose(
                rep.row_J(raw, val, scale).mean(), r["losses"]["J"], rtol=1e-9):
            raise ValueError(f"{folder}/seed{s}: saved predictions do not reproduce the saved J")
        out[s] = (raw, scale)
    return out


def rows7(raw, scale, val):
    """Per-row ingredients of every score, from the seven shared outputs only (raw[:, :7], scale[:4])."""
    raw, scale = np.asarray(raw, float)[:, :7], np.asarray(scale, float)[:4]
    dec = mt.decode(raw, scale)
    t = mt.targets(val, scale)
    w = val["o"] / val["pi"]
    target = np.where(val["o"], val["d"], 0.)
    b = val["b"].astype(bool)
    pos = dec[:, 4:7] >= .5
    out = dict(J7=np.sum(w * (raw[:, :3] - t[:, :3]) ** 2, 1) / 3 + (raw[:, 3] - t[:, 3]) ** 2
               + np.mean(np.logaddexp(0, raw[:, 4:7]) - b * raw[:, 4:7], 1),
               eC=(dec[:, 3] - val["eC"]) ** 2)
    for k, kind in enumerate(KINDS):
        out[f"d_{kind}"] = w[:, k] * (dec[:, k] - target[:, k]) ** 2
        out[f"cm_{kind}"] = np.stack([pos[:, k] & b[:, k], pos[:, k] & ~b[:, k], ~pos[:, k] & b[:, k],
                                      ~pos[:, k] & ~b[:, k]]).astype(float)
    pa, ba = pos.any(1), b.any(1)
    out["cm_any"] = np.stack([pa & ba, pa & ~ba, ~pa & ba, ~pa & ~ba]).astype(float)
    return out


def values7(r, w, sel):
    """Every score for row weights w (B, n); sel = dict(lt, gt) row masks."""
    sw = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = dict(J7=w @ r["J7"] / sw, eC=np.sqrt(w @ r["eC"] / sw))
        for key in ("lt", "gt"):
            ws = w[:, sel[key]]
            out[key] = np.sqrt(ws @ r["eC"][sel[key]] / ws.sum(1))
        for k in KINDS:
            out[f"d_{k}"] = np.sqrt(w @ r[f"d_{k}"] / sw)
            out[f"f1_{k}"] = fs.macro_f1(r[f"cm_{k}"], w)
    out["f1_mean"] = np.mean([out[f"f1_{k}"] for k in KINDS], 0)
    out["f1_any"] = fs.macro_f1(r["cm_any"], w)
    return out


def compare(preds, val, boots, seed=0, alpha=.05):
    """preds = {model: {seed: (raw, scale)}}. Per-model seed means (point and per resample) and the relative change
    FULL7 vs FULL11 (positive = better) with a 95% interval for J7 and Bonferroni-adjusted ones for SECONDARY."""
    W = bootstrap_weights(np.asarray(val["source_ids"]).astype(str), boots, seed)
    one = np.ones((1, len(val["eC"])))
    sel = dict(lt=val["eC"] < .1, gt=val["eC"] > 1)
    point, seeds, boot = {}, {}, {}
    for m, by_seed in preds.items():
        rows = {s: rows7(raw, scale, val) for s, (raw, scale) in by_seed.items()}
        pv = {s: values7(r, one, sel) for s, r in rows.items()}
        bv = [values7(r, W, sel) for r in rows.values()]
        seeds[m] = {k: {str(s): float(pv[s][k][0]) for s in pv} for k, _, _ in METRICS}
        point[m] = {k: float(np.mean([pv[s][k][0] for s in pv])) for k, _, _ in METRICS}
        boot[m] = {k: np.mean([b[k] for b in bv], 0) for k, _, _ in METRICS}
    a_sec = alpha / len(SECONDARY)
    change = {}
    for key, _, higher in METRICS:
        a = alpha if key == PRIMARY[0] else a_sec
        sign = 1 if higher else -1
        with np.errstate(invalid="ignore", divide="ignore"):
            p = sign * (point["FULL7"][key] / point["FULL11"][key] - 1)
            bt = sign * (boot["FULL7"][key] / boot["FULL11"][key] - 1)
        lo, hi = np.nanpercentile(bt, [100 * a / 2, 100 * (1 - a / 2)])
        change[key] = dict(point=float(p), lo=float(lo), hi=float(hi), level=1 - a,
                           excludes_zero=bool(lo > 0 or hi < 0), direction="better" if lo > 0 else "worse" if hi < 0
                           else "no clear difference")
    return dict(point=point, seeds=seeds, change=change, boots=boots, alpha=alpha,
                bonferroni_rows=len(SECONDARY), secondary_level=1 - a_sec)


def margin_status(c, m):
    """The existing 1% practical-margin rule (feature_selection_common), reported beside the plain interval."""
    if not np.isfinite(c["point"]):
        return "unclear"
    if c["point"] >= m and c["lo"] > 0:
        return "better"
    if c["point"] <= -m and c["hi"] < 0:
        return "worse"
    return "same" if c["lo"] >= -m and c["hi"] <= m else "unclear"


# ---------------------------------------------------------------- report

def lead(summary):
    c = summary["change"]["J7"]
    head = {"better": "Removing the dirty targets <b>improved</b> seven-output J",
            "worse": "Removing the dirty targets <b>worsened</b> seven-output J",
            "no clear difference": "Removing the dirty targets showed <b>no clear difference</b> in seven-output J"}
    text = (f"{head[c['direction']]}: relative change {100 * c['point']:+.2f}% (positive = better), 95% interval "
            f"[{100 * c['lo']:+.2f}, {100 * c['hi']:+.2f}]%.")
    sig = [(lab, summary["change"][k]) for k, lab, _ in SECONDARY if summary["change"][k]["excludes_zero"]]
    if sig:
        text += " Secondary metrics whose adjusted interval excludes zero: " + "; ".join(
            f"{html.escape(lab)} ({c2['direction']}, {100 * c2['point']:+.2f}%)" for lab, c2 in sig) + "."
    else:
        text += " No secondary metric's adjusted interval excludes zero."
    return text


def write_report(output, summary):
    m = summary["margin"]

    def row(key, label, primary):
        c = summary["change"][key]
        vals = [f"{summary['point'][mid][key]:.4g}<br><small>(" + ", ".join(
            f"{v:.4g}" for v in summary["seeds"][mid][key].values()) + ")</small>" for mid, _ in MODELS]
        cls = "better" if c["direction"] == "better" else "worse" if c["direction"] == "worse" else ""
        return [f"<b>{html.escape(label)}</b>" if primary else html.escape(label), *vals,
                f"<span class='{cls}'>{100 * c['point']:+.2f}%</span>",
                f"[{100 * c['lo']:+.2f}, {100 * c['hi']:+.2f}]% <small>({100 * c['level']:.2f}%)</small>",
                "yes" if c["excludes_zero"] else "no", rep.badge(margin_status(c, m))]
    rows = [row(*PRIMARY[:2], True)] + [row(k, lab, False) for k, lab, _ in SECONDARY]
    head = ["Metric (validation)", *(html.escape(lab) for _, lab in MODELS),
            "Relative change, seven outputs vs current<br><small>positive = better</small>", "Interval (level)",
            "Interval excludes 0", f"{100 * m:g}% margin rule"]
    c = summary["checks"]
    reuse = summary["full11_reused"]
    page = [f"<!doctype html><meta charset='utf-8'><title>Does training on dirty-image targets help FULL?</title>"
            f"{STYLE}{rep.CSS}",
            "<h1>Does training on dirty-image targets help FULL?</h1>",
            f"<div class='answer'><p>{lead(summary)}</p></div>",
            f"<p class='note'>xgb_mlp on the {c['inputs']} FULL inputs of <code>{html.escape(CONFIG)}</code>. Train "
            f"<code>{html.escape(summary['train'])}</code> ({c['train_rows']} rows), validation "
            f"<code>{html.escape(summary['val'])}</code> ({c['val_rows']} rows, {c['val_sources']} sources); seeds "
            f"{', '.join(map(str, SEEDS))}; same source folds, grid search and early stopping for both. "
            "<b>Current FULL</b> learns the seven shared outputs plus eD and the dirty-image changes p_amp, p_phase, "
            "p_noise (11-output J); <b>FULL with seven outputs</b> learns only eC, the three signed CLEAN damages and "
            "the three presences (seven-output J) at every stage.</p>",
            "<p class='note'>Both models are scored on the seven shared outputs only. Seven-output J = scaled damage "
            "squared error (o/π weights) + scaled eC squared error + presence cross-entropy, from the first seven raw "
            "outputs and the first four training scales of each fit (for current FULL these are its own seven "
            "outputs; its dirty outputs are ignored). Damage RMSE uses the same o/π weights, presence F1 is macro F1 "
            "at 0.5. Each score is computed per seed and averaged (seed values in parentheses). Relative change "
            "= −(seven/current − 1) for errors and losses, +(seven/current − 1) for F1. Intervals: "
            f"{summary['boots']:,} resamples of the {c['val_sources']} validation sources with replacement (cases of "
            "a source kept together; identical draws for both models and all seeds); 95% for seven-output J, "
            f"Bonferroni-adjusted ({100 * summary['secondary_level']:.2f}% each) across the {summary['bonferroni_rows']} "
            f"secondary rows for joint 95% coverage. The last column is the existing {100 * m:g}% practical-margin "
            "rule (better/worse: change beyond the margin with the interval excluding 0; same: interval within "
            f"±{100 * m:g}%; else unclear), shown only to judge the size of each change.</p>",
            rep.table(head, rows, 1),
            "<h2>Fits and checks</h2><ul class='note'>",
            f"<li>Current FULL: {'reused read-only from <code>' + html.escape(reuse) + '</code> (same definition, '
                                 'data, table and fitting code, seeds and input-matrix hash)' if reuse else 'refitted here'}.</li>",
            f"<li>FULL with seven outputs: targets selected before both XGBoost experts; experts return "
            f"{c['expert_outputs']} predictions each; MLP inputs {c['inputs']} + {c['mlp_inputs'] - c['inputs']} = "
            f"{c['mlp_inputs']}; saved predictions {c['full7_columns']} columns; with_dirty = "
            f"{c['full7_with_dirty']}; outputs {html.escape(', '.join(c['full7_outputs']))}.</li>",
            f"<li>Current FULL saved predictions: {c['full11_columns']} columns, with_dirty = {c['full11_with_dirty']}; "
            f"every saved J reproduced from the saved raw predictions.</li></ul>",
            OPTIMISM_NOTE, "<p class='note'>All numbers: summary.json.</p>"]
    (output / "report.html").write_text("\n".join(page))


OPTIMISM_NOTE = ("<p class='note'>Both fits are selected (grid search, early stopping) on this validation set, equally "
                 "for both; the test set is not used.</p>")


def checks(fits, val, n_inputs, preds):
    r7 = [json.loads((fits / "configs" / "FULL7" / f"seed{s}" / "results.json").read_text()) for s in SEEDS]
    r11 = [json.loads((fits / "configs" / "FULL11" / f"seed{s}" / "results.json").read_text()) for s in SEEDS]
    with np.load(fits / "configs" / "FULL7" / "experts.npz") as z:
        expert_cols = z["val_experts"].shape[1]
    out = dict(inputs=n_inputs, train_rows=r7[0]["train_rows"], val_rows=len(val["eC"]),
               val_sources=len(set(map(str, val["source_ids"]))), expert_columns=expert_cols,
               expert_outputs=expert_cols // 2,
               mlp_inputs=r7[0]["mlp_inputs"], full7_columns=len(r7[0]["outputs"]),
               full7_with_dirty=r7[0]["with_dirty"], full7_outputs=r7[0]["outputs"],
               full11_columns=int(preds["FULL11"][SEEDS[0]][0].shape[1]), full11_with_dirty=r11[0]["with_dirty"])
    per_seed = [(r["mlp_inputs"], len(r["feature_names"]), r["with_dirty"], r["outputs"], r["seed"]) for r in r7]
    if (expert_cols != 14 or any(x != (n_inputs + 14, n_inputs, False, list(mt.OUTPUTS), s)
                                 for x, s in zip(per_seed, SEEDS))
            or any(preds["FULL7"][s][0].shape[1] != 7 or preds["FULL11"][s][0].shape[1] != 11 for s in SEEDS)
            or any(len(r["feature_names"]) != n_inputs or not r["with_dirty"] for r in r11)):
        raise ValueError(f"Fit checks failed: {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--output", default=OUT)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--report-only", action="store_true", help="no fitting; both fits must be complete")
    a = ap.parse_args(argv)
    cfg = fc.load_config(a.config)
    if cfg["confirm_seeds"] != SEEDS:
        raise SystemExit(f"confirm_seeds must be {SEEDS}")
    cat, prov = fc.from_config(cfg)
    definition = cat.definition(cat.units())
    n_inputs = len(cat.columns(definition["units"]))
    got = dict(train_rows=len(cat.train["eC"]), val_rows=len(cat.val["eC"]),
               val_sources=len(set(map(str, cat.val["source_ids"]))), inputs=n_inputs)
    if a.config == CONFIG and got != EXPECT:
        raise SystemExit(f"Data or FULL differ from the plan: {got} (expected {EXPECT})")
    output = ife._resolve(a.output)
    fits = output / "fits"
    (fits / "configs").mkdir(parents=True, exist_ok=True)
    reused = ensure_full11(cat, prov, definition, fits, a.jobs, not a.report_only)
    ensure_full7(cat, prov, definition, fits, a.jobs, not a.report_only)
    preds = {m: load_raw(fits / "configs" / m, cat.val, dirty=m == "FULL11") for m, _ in MODELS}
    res = compare(preds, cat.val, a.bootstrap)
    summary = dict(res, train=cfg["data"]["train"], val=cfg["data"]["val"], config=a.config, seed_ids=SEEDS,
                   margin=cfg["margin"], full11_reused=reused, checks=checks(fits, cat.val, n_inputs, preds),
                   margin_status={k: margin_status(res["change"][k], cfg["margin"]) for k, _, _ in METRICS})
    atomic_write_json(output / "summary.json", summary)
    write_report(output, summary)
    print("Report:", output / "report.html", flush=True)


if __name__ == "__main__":
    main()
