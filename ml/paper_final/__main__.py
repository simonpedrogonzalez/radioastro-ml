"""Final evaluation of the paper candidate (docs/paper_final_evaluation.md): one entry point, resumable stages.

  python -m ml.paper_final dataset   # §1 Table 1, supplement, Figure 1, source keys and identity groups
  python -m ml.paper_final validate  # §2 PICK4 recovery/reconciliation, five families, Table 2, frozen spec.json
  python -m ml.paper_final fit       # §3 development fit (187 templates) -> bundle/ (reloadable)
  python -m ml.paper_final test      # §3 original test: predictions, Table 3, Figures 2-3
  python -m ml.paper_final pipeline  # §4 after self-calibration: coverage, Table 4, Figure 4, v5.1 export
  python -m ml.paper_final report    # report-only: tables and figures from saved files
  python -m ml.paper_final commands  # extraction commands for the test feature tables

Each stage writes under --output (default ml/runs/paper-final-v220) and re-renders report.html. Test scoring needs
spec.json (written by validate) and bundle/ (fit), and refuses while the identity audit lists an unresolved
cross-split overlap (pass --overlap-resolution TEXT once it is resolved; the text is recorded). Expert folds are
grouped by template (source ID) unless --grouping identity is given.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml import feature_catalogue as fc
from ml import fft_ablation as fa
from ml import image_feature_experiment as ife
from ml import multitask as mt
from ml.paper_final import dataset as ds
from ml.paper_final import model as md
from ml.paper_final import pipeline as pl
from ml.paper_final import report as rp
from ml.paper_final import scores as sc
from scripts.preprocessing.schema import atomic_write_json

CONFIG = "config/feature_selection_reduced.json"
CONFIRM = "ml/runs/feature-selection-v220-reduced/optuna/confirm"
SEARCHES = dict(v1_confirm=CONFIRM, column_optuna="ml/runs/column-optuna-v220",
                column_optuna_pick4="ml/runs/column-optuna-pick4-v220")
MANIFEST = "runs/dataset-v2-220-{split}/manifest.json"
QA_RUN = "runs/vla-pipeline-qa-v2-220-test-256-center-on-20261207"
BOOT_SEED = 20261214
TABLE3 = [("eC_rmse", "eC RMSE (primary)"), ("eC_mae", "eC MAE"), ("eC_r2", "eC R²"),
          ("eC_rmse_lt0.1", "eC RMSE, true eC<0.1"), ("eC_rmse_gt1", "eC RMSE, true eC>1"), ("J", "J (11 outputs)")]
TABLE3 += [(f"d_{k}_{s}", f"ΔC {k} RMSE, {w}") for k in mt.KINDS for s, w in
           (("rmse", "all"), ("rmse_active", "active"), ("rmse_absent", "absent"))]
TABLE3 += [("eD_rmse", "eD RMSE")] + [(f"p_{k}_{s}", f"ΔD {k} RMSE, {w}") for k in mt.KINDS
                                       for s, w in (("rmse", "all"), ("rmse_active", "active"))]
TABLE3 += [(f"{m}_{k}", f"{label} {k}") for k in mt.KINDS for m, label in
           (("precision", "precision (positive class)"), ("recall", "recall (positive class)"),
            ("f1", "F1 (positive class)"), ("ap", "average precision"), ("macro_f1", "yes/no macro F1"))]
TABLE3 += [("macro_f1_mean", "mean per-type macro F1"), ("macro_f1_any", "any-error macro F1")]


def manifest(a, split):
    return a.manifest.format(split=split)


def out_dir(a):
    return ife._resolve(a.output)


def boot(sources, a):
    return sc.source_draws(sources, a.boots, a.boot_seed)


def truth_of(data):
    return {k: data[k] for k in ("eC", "y_all", "b", "o", "pi", "d", "p", "eD", "mask", "source_ids", "X", "row_ids")}


def load_groups(a, required=True):
    """Expert-fold groups: one template (source ID) per group by default (docs/paper_final_template_folds.md, as the
    feature-selection runs); the verified field/parent groups only with the explicit --grouping identity."""
    path = out_dir(a) / "dataset" / "groups.json"
    if a.grouping == "source":
        return {}, "templates (source IDs)"
    if not path.exists():
        if required:
            raise SystemExit(f"{path} missing: run scripts/paper_final_identity.py (CASA) and the dataset stage, or "
                             "use the default template grouping (--grouping source)")
        return {}, "source IDs"
    return json.loads(path.read_text()), "verified field/parent groups"


# ---------------------------------------------------------------- §1

def stage_dataset(a):
    out = out_dir(a) / "dataset"
    out.mkdir(parents=True, exist_ok=True)
    frozen = (out_dir(a) / "spec.json").exists()
    data = {s: md.load_split(manifest(a, s), s) for s in ds.SPLITS}
    checks = {s: ds.check_split(d, s) for s, d in data.items()}
    atomic_write_json(out / "checks.json", checks)
    t1 = ds.table1(data)
    atomic_write_json(out / "table1.json", t1)
    rp.write_csv(out / "table1.csv", t1)
    rp.write_csv(out / "supplement.csv", ds.supplement(data))
    for s, d in data.items():
        np.savez_compressed(out / f"labels_{s}.npz", mask=d["mask"], b=d["b"], eC=d["eC"], eD=d["eD"], d=d["d"],
                            source_ids=np.asarray(d["source_ids"]).astype(str))
    sources = json.loads((ife._resolve(a.census) / "sources.json").read_text())
    ident_path = ife._resolve(a.identity)
    ident = {r["id"]: r for r in json.loads(ident_path.read_text())["sources"]} if ident_path.exists() else {}
    manifest_sources = {(s, str(x)) for s, d in data.items() for x in set(np.asarray(d["source_ids"]).astype(str))}
    census = {(r["split"], r["id"]) for r in sources}
    keys = []
    for r in sources:
        i = ident.get(r["id"], {})
        f = (i.get("fields") or [{}])
        keys.append(dict(id=r["id"], split=r["split"], part=r["part"], ms=r["ms"], in_manifest=(r["split"], r["id"])
                         in manifest_sources, field_names=[x.get("name") for x in f if x],
                         ra_deg=[x.get("ra_deg") for x in f if x], dec_deg=[x.get("dec_deg") for x in f if x],
                         execution_id=i.get("execution_id"), execution_key=i.get("execution_key"),
                         projects=sorted({o["project"] for o in i.get("observations") or []}),
                         identity_error=i.get("error") if i else "identity not read"))
    rp.write_csv(out / "source_keys.csv", keys)
    match = dict(census_only=sorted(census - manifest_sources), manifest_only=sorted(manifest_sources - census))
    if ident:
        records = [dict(ident[r["id"]], split=r["split"]) for r in sources if r["id"] in ident]
        groups, links = ds.identity_groups(records, a.radius)
        audit = ds.audit(records, groups, links)
        audit.update(census_manifest_match=match, links=links, radius_arcsec=a.radius,
                     folds={s: ds.fold_difference(data[s]["source_ids"], groups) for s in ("train",)})
        dev_sources = np.concatenate([data["train"]["source_ids"], data["val"]["source_ids"]])
        audit["folds"]["development"] = ds.fold_difference(dev_sources, groups)
        atomic_write_json(out / "identity_audit.json", audit)
        atomic_write_json(out / "groups.json", groups)
        if audit["cross_split_links"]:
            print("WARNING: cross-split identity links:", json.dumps(audit["cross_split_links"]), flush=True)
    else:
        atomic_write_json(out / "census_match.json", match)
        print(f"No identity file at {ident_path}: run scripts/paper_final_identity.py under CASA first", flush=True)
    render_dataset_figure(out_dir(a), include_test=frozen)


def render_dataset_figure(out, include_test):
    folder = out / "dataset"
    splits = [s for s in ds.SPLITS if (s != "test" or include_test) and (folder / f"labels_{s}.npz").exists()]
    if splits:
        data = {s: dict(np.load(folder / f"labels_{s}.npz")) for s in splits}
        ds.figure1(data, folder / "figure1")


# ---------------------------------------------------------------- §2

def stage_validate(a):
    out = out_dir(a) / "validation"
    out.mkdir(parents=True, exist_ok=True)
    groups, grouping = load_groups(a)
    ref = md.reference(a.confirm)
    cfg = fc.load_config(a.config)
    cat, prov = fc.from_config(cfg)
    tr, va = md.build(cat, ref)
    mh = fa.matrix_hash(tr, va)
    if mh != ref["config"].get("matrix_hash"):
        raise SystemExit(f"PICK4 train/validation matrix hash {mh} differs from the saved {ref['config'].get('matrix_hash')}")
    comp = md.composition(cat, ref["names"])
    atomic_write_json(out / "pick4.json", dict(names=ref["names"], definition=ref["definition"], matrix_hash=mh,
                                               saved_key=ref["config"].get("key"), folder=ref["folder"],
                                               provenance=prov, composition=comp,
                                               seeds={str(s): dict(best_epoch=r["best_epoch"], params=r["params"],
                                                              scale=r["scale"]) for s, r in ref["seeds"].items()}))
    for s, r in ref["seeds"].items():
        atomic_write_json(out / "historical" / f"seed{s}" / "results.json", r)
    atomic_write_json(out / "reconciliation.json", dict(historical_eC_rmse=md.HISTORICAL_EC,
                                                         runs=md.reconcile({k: v for k, v in a.searches.items()})))
    if not comp["matches_plan"]:
        print("WARNING: PICK4 composition differs from 16+16+35+32 with six amplitude shares:", comp, flush=True)
    state = md.validate_families(tr, va, groups, out, a.jobs)
    fams = state["families"]
    names, counts = boot(va["source_ids"], a)
    truth = truth_of(va)
    models = {}
    for f in md.FAMILIES:
        preds = md.load_predictions(out, fams[f]["files"], va["row_ids"])
        models[f] = [(raw, dec, np.asarray(fams[f]["scale"])) for raw, dec in preds]
    scale = mt.scales(tr)
    raw, dec = sc.constant_prediction(tr, len(va["X"]), scale)
    models["training_constant"] = [(raw, dec, scale)]
    res = sc.evaluate(models, truth, names, counts)
    rows = []
    for f in models:
        rows.append(dict(family=f, metrics=sc.summary(res[f], a.boots),
                         eC_rmse_vs_candidate=None if f == md.CANDIDATE else sc.paired(res[f], res[md.CANDIDATE],
                                                                                         "eC_rmse")))
    table2 = dict(rows=rows, rows_n=len(va["X"]), sources=len(names), draws=a.boots, boot_seed=a.boot_seed,
                  grouping=grouping)
    atomic_write_json(out / "table2.json", table2)
    rp.write_csv(out / "table2.csv", [dict(family=r["family"], **{f"{k}": v["value"] for k, v in r["metrics"].items()
                                                                   if k in ("eC_rmse", "eC_r2", "J", "macro_f1_mean",
                                                                            "macro_f1_any")},
                                           eC_rmse_lo=r["metrics"]["eC_rmse"]["lo"],
                                           eC_rmse_hi=r["metrics"]["eC_rmse"]["hi"],
                                           eC_rmse_seed_min=min(x for x in r["metrics"]["eC_rmse"]["seeds"]),
                                           eC_rmse_seed_max=max(x for x in r["metrics"]["eC_rmse"]["seeds"]),
                                           delta_vs_candidate=(r["eC_rmse_vs_candidate"] or {}).get("value"),
                                           delta_lo=(r["eC_rmse_vs_candidate"] or {}).get("lo"),
                                           delta_hi=(r["eC_rmse_vs_candidate"] or {}).get("hi")) for r in rows])
    rp.write_csv(out / "supplement.csv", [dict(family=r["family"], metric=k, **v) for r in rows
                                          for k, v in r["metrics"].items()])
    atomic_write_json(out / "settings.json", {f: {k: v for k, v in fams[f].items() if k != "candidates"}
                                              for f in md.FAMILIES})
    freeze(a, ref, cfg, prov, tr, va, fams, groups, grouping)


def freeze(a, ref, cfg, prov, tr, va, fams, groups, grouping):
    """spec.json, written once before test scoring (an existing different spec is never overwritten)."""
    path = out_dir(a) / "spec.json"
    dev_sources = sorted(set(map(str, tr["source_ids"])) | set(map(str, va["source_ids"])))
    from sklearn.model_selection import GroupKFold
    g = md.group_array(dev_sources, groups)
    fold = {s: f for f, (_, b) in enumerate(GroupKFold(3).split(np.zeros((len(g), 1)), groups=g))
            for s in np.asarray(dev_sources)[b]}
    dev = md.concat_data(tr, va)
    spec = dict(
        candidate="v1 PICK4 (grouped Optuna trial 282), xgb_mlp", inputs=ref["names"],
        outputs=list(mt.outputs(True)), feature_definition=ref["definition"], config=cfg["path"],
        split_columns=cfg.get("split_columns", []), table_patterns=cfg["tables"],
        hyperparameters=dict(xgb_independent=fams["xgb_mlp"]["expert_params"]["xgb_independent"],
                             xgb_shared=fams["xgb_mlp"]["expert_params"]["xgb_shared"],
                             combiner="MLP 121-64-64-11, Adam 1e-3, batch 64 (ml.multitask.fit_mlp)"),
        epochs={str(s): int(e) for s, e in fams["xgb_mlp"]["epochs"].items()},
        seeds=list(md.SEEDS), folds=dict(n_splits=3, grouping=grouping, development_source_fold=fold,
                                         note="GroupKFold on development rows; fold of a template applies to all its rows"),
        threshold=sc.THRESHOLD, severity_bins=md.severity_edges(tr["eC"]), strength_bins=md.strength_edges(dev),
        training_sources=dev_sources, development_rows=len(dev["X"]),
        bootstrap=dict(draws=a.boots, seed=a.boot_seed),
        primary_endpoint="original-test eC RMSE (mean of the three seed fits)",
        software=md.software(), code_sha256=md.code_hashes(), fit_code_sha256=fa.fit_code_hash(),
        validation_matrix_hash=fa.matrix_hash(tr, va), provenance=prov,
        transforms="control z and fft excess from development controls (feature_catalogue Builders), imputation "
                   "and input scaling from fitting rows (fit_mlp), output RMS scales from fitting rows; OOF folds use "
                   "fold-local scales, imputation and scaling, and development control statistics")
    if path.exists():
        if a.refreeze and (out_dir(a) / "test" / "predictions.npz").exists():
            raise SystemExit("test predictions exist: the specification can no longer be refrozen")
        old = json.loads(path.read_text())
        if old != json.loads(json.dumps(spec)) and not a.refreeze:
            print(f"{path} exists and differs from the recomputed specification; kept (use --refreeze only before "
                  "any test scoring)", flush=True)
            return
    atomic_write_json(path, spec)


# ---------------------------------------------------------------- §3

def dev_catalogue(a, target=None, target_tables=None, target_split="val"):
    """(cfg, ref, dev data, dev tables, catalogue dev -> target). target defaults to the development rows."""
    cfg = fc.load_config(a.config)
    ref = md.reference(a.confirm)
    _, _, need = md.needed(cfg)
    tr, va = md.load_split(manifest(a, "train"), "train"), md.load_split(manifest(a, "val"), "val")
    t_tr = md.split_tables(cfg, tr, manifest(a, "train"), "train", need)
    t_va = md.split_tables(cfg, va, manifest(a, "val"), "val", need)
    dev = md.concat_data(tr, va)
    dev_t = {k: md.concat_tables(t_tr[k], t_va[k]) for k in need}
    cat, code = md.catalogue(cfg, dev, dev_t, target if target is not None else dev,
                             target_tables if target_tables is not None else dev_t)
    return cfg, ref, dev, dev_t, cat, code, (tr, va)


def stage_fit(a):
    spec = read_spec(a)
    groups, grouping = load_groups(a)
    if grouping != spec["folds"]["grouping"]:
        raise SystemExit(f"grouping {grouping!r} differs from the frozen {spec['folds']['grouping']!r}")
    cfg, ref, dev, _, cat, code, (tr, va) = dev_catalogue(a)
    X, _ = md.build(cat, ref)
    # The training rows' columns must equal the train->validation build except training-statistic columns.
    vcat, _ = fc.from_config(cfg, tr, va)
    vtr, _ = md.build(vcat, ref)
    stat, other = md.compare_columns(ref["names"], X["X"][:len(tr["X"])], vtr["X"])
    if other:
        raise SystemExit(f"development columns differ from the validation build beyond control statistics: {other}")
    atomic_write_json(out_dir(a) / "fit_columns.json", dict(control_statistic_columns_changed=stat,
                                                            other_changed=other, tables=code))
    md.fit_final(X, spec, groups, out_dir(a) / "bundle", a.jobs)


def read_spec(a):
    path = out_dir(a) / "spec.json"
    if not path.exists():
        raise SystemExit(f"{path} missing: run the validate stage first")
    return json.loads(path.read_text())


def require_independence(a):
    audit = rp.read_json(out_dir(a) / "dataset" / "identity_audit.json")
    if audit is None:
        raise SystemExit("identity audit missing: run the identity script and the dataset stage before held-out scores")
    if audit["cross_split_links"] and not a.overlap_resolution:
        raise SystemExit(f"{len(audit['cross_split_links'])} cross-split identity links are unresolved; resolve them "
                         "and pass --overlap-resolution TEXT")
    if a.overlap_resolution:
        atomic_write_json(out_dir(a) / "dataset" / "overlap_resolution.json", dict(text=a.overlap_resolution,
                                                                                   links=audit["cross_split_links"]))


def stage_test(a):
    require_independence(a)
    spec = read_spec(a)
    bundle = md.load_bundle(out_dir(a) / "bundle")
    if bundle["manifest"]["spec_sha256"] != md.spec_sha(spec):
        raise SystemExit("bundle was fitted with a different spec.json")
    cfg = fc.load_config(a.config)
    _, _, need = md.needed(cfg)
    te = md.load_split(manifest(a, "test"), "test")
    t_te = md.split_tables(cfg, te, manifest(a, "test"), "test", need)
    _, ref, dev, _, cat, _, _ = dev_catalogue(a, te, t_te, "test")
    X_dev, X_te = md.build(cat, ref)
    if md.matrix_sha(X_dev["X"]) != bundle["manifest"]["development_matrix_sha256"]:
        raise SystemExit("development inputs differ from those the bundle was fitted on")
    out = out_dir(a) / "test"
    out.mkdir(parents=True, exist_ok=True)
    raw = md.predict(bundle, X_te["X"], X_te["feature_names"])
    dec = md.decode(bundle, raw)
    seeds = sorted(raw)
    np.savez_compressed(out / "predictions.npz", row_ids=np.asarray(te["row_ids"]).astype(str),
                        source_ids=np.asarray(te["source_ids"]).astype(str), X=X_te["X"],
                        feature_names=np.asarray(X_te["feature_names"]), seeds=np.asarray(seeds),
                        raw=np.stack([raw[s] for s in seeds]), decoded=np.stack([dec[s] for s in seeds]),
                        scales=np.stack([bundle["combiners"][s]["scale"] for s in seeds]),
                        **{f"truth_{k}": te[k] for k in ("eC", "eD", "d", "p", "b", "o", "pi", "mask", "params",
                                                          "noise_ratio")})
    score_test(a, spec, dev)


def load_test(out):
    z = dict(np.load(out / "test" / "predictions.npz", allow_pickle=False))
    truth = {k[6:]: z[k] for k in z if k.startswith("truth_")}
    truth.update(y_all=truth["eC"], source_ids=z["source_ids"], row_ids=z["row_ids"], X=z["X"])
    return z, truth


def score_test(a, spec, dev):
    out = out_dir(a)
    z, truth = load_test(out)
    names, counts = boot(truth["source_ids"], a)
    fits = [(z["raw"][i], z["decoded"][i], z["scales"][i]) for i in range(len(z["seeds"]))]
    scale = mt.scales(dev)
    raw_c, dec_c = sc.constant_prediction(dev, len(truth["eC"]), scale)
    res = sc.evaluate({"xgb_mlp": fits, "training_constant": [(raw_c, dec_c, scale)]}, truth, names, counts)
    b = truth["b"].astype(bool)
    table3 = dict(models={m: sc.summary(r, a.boots) for m, r in res.items()}, labels=TABLE3,
                  rows_n=len(truth["eC"]), sources=len(names), draws=a.boots, boot_seed=a.boot_seed,
                  active={k: int(b[:, j].sum()) for j, k in enumerate(mt.KINDS)},
                  difference_vs_constant=sc.paired(res["xgb_mlp"], res["training_constant"], "eC_rmse"))
    atomic_write_json(out / "test" / "table3.json", table3)
    rp.write_csv(out / "test" / "table3.csv", [dict(measure=label, key=key, **{
        f"{m}_{f}": table3["models"][m][key][f] for m in table3["models"] for f in ("value", "lo", "hi", "eligible")})
        for key, label in TABLE3])
    atomic_write_json(out / "test" / "confusion.json", {f"seed{s}": sc.confusion_counts(z["decoded"][i], truth)
                                                        for i, s in enumerate(z["seeds"])})
    decs = [z["decoded"][i] for i in range(len(z["seeds"]))]
    atomic_write_json(out / "test" / "severity.json", severity(spec, truth, decs, names, counts))
    atomic_write_json(out / "test" / "strength.json", strength(spec, truth, decs, names, counts))


def severity(spec, truth, decs, names, counts):
    edges = spec["severity_bins"]["deciles"]
    e = np.r_[-np.inf, edges, np.inf]
    y = truth["eC"]
    bins = [(f"{'−∞' if not np.isfinite(lo) else f'{lo:.3g}'}–{'∞' if not np.isfinite(hi) else f'{hi:.3g}'}",
             (y > lo) & (y <= hi)) for lo, hi in zip(e[:-1], e[1:])]
    bins += [("eC<0.1", y < spec["severity_bins"]["low"]), ("eC>1", y > spec["severity_bins"]["high"])]
    out = []
    for label, sel in bins:
        fn = lambda dec, W, sel=sel: sc.rmse(W, (dec[:, 3] - y) ** 2, sel)
        out.append(dict(label=label, n=int(sel.sum()), rmse=sc.brief(sc.custom(decs, truth["source_ids"], names,
                                                                                  counts, fn))))
    return dict(bins=out, edges=edges)


def strength(spec, truth, decs, names, counts):
    b = truth["b"].astype(bool)
    A, phi, r = truth["params"][:, 0], np.abs(truth["params"][:, 1]), truth["noise_ratio"]
    out = {}
    for name, k, x, extra in (("attenuation", 0, A, A < 1), ("amplification", 0, A, A > 1), ("|φ|", 1, phi, True),
                              ("a/SNR0", 2, r, True)):
        key = {"|φ|": "phase", "a/SNR0": "noise"}.get(name, name)
        e = np.r_[-np.inf, spec["strength_bins"][key][1:-1], np.inf] if spec["strength_bins"][key] else [-np.inf, np.inf]
        rows = []
        for lo, hi in zip(e[:-1], e[1:]):
            sel = b[:, k] & extra & (x > lo) & (x <= hi)
            fn = lambda dec, W, sel=sel, k=k: sc._div(W[:, sel] @ (dec[sel, 4 + k] >= sc.THRESHOLD).astype(float),
                                                      W[:, sel].sum(1))
            rows.append(dict(label=f"{lo:.3g}–{hi:.3g}", n=int(sel.sum()),
                             recall=sc.brief(sc.custom(decs, truth["source_ids"], names, counts, fn))))
        out[name] = rows
    return out


# ---------------------------------------------------------------- §4

def stage_pipeline(a):
    out = out_dir(a) / "pipeline"
    out.mkdir(parents=True, exist_ok=True)
    rows = pl.rows(ife._resolve(a.qa_run), a.recipe, ife._resolve(manifest(a, "test")))
    atomic_write_json(out / "precedence.json", pl.check_precedence(rows))
    rp.write_csv(out / "v51_accounting.csv", [dict(case=r["case"], row_id=r["row_id"], source=r["source"],
                                                   mask=r["mask"], eC_before=r["eC_before"], eC_after=r["eC_after"],
                                                   **r["accounting"]) for r in rows])
    if a.autoflag_run:
        atomic_write_json(out / "autoflag_sensitivity.json",
                          pl.autoflag_sensitivity(ife._resolve(a.qa_run), ife._resolve(a.autoflag_run), boots=a.boots))
    changed = [r for r in rows if r["status"] == "changed"]
    bundle = md.load_bundle(out_dir(a) / "bundle")
    z, truth = load_test(out_dir(a))
    after = {}
    if changed:
        cfg = fc.load_config(a.config)
        _, _, need = md.needed(cfg)
        shadow = pl.write_shadow(out / "shadow", changed, pl.prepared_of(changed, ife._resolve(a.qa_run)))
        files = pl.extract(shadow, [k for k in fc.ORDER if k in need], a.jobs)
        sd = pl.shadow_data(shadow)
        st = md.split_tables(cfg, sd, shadow, pl.SHADOW_SPLIT, need, files)
        _, ref, _, _, cat, _, _ = dev_catalogue(a, sd, st, pl.SHADOW_SPLIT)
        X_dev, X_after = md.build(cat, ref)
        if md.matrix_sha(X_dev["X"]) != bundle["manifest"]["development_matrix_sha256"]:
            raise SystemExit("development inputs differ from those the bundle was fitted on")
        dec = md.decode(bundle, md.predict(bundle, X_after["X"], X_after["feature_names"]))
        ids = [r["row_id"] for r in changed]
        if [i.split("/", 1)[1] for i in ids] != list(map(str, sd["row_ids"])):
            raise SystemExit("shadow rows are not in the order of the changed cases")
        for i, rid in enumerate(ids):
            after[rid] = np.stack([dec[s][i] for s in sorted(dec)])
    index = {r: i for i, r in enumerate(z["row_ids"])}
    for r in rows:
        if r["status"] == "reused":
            after[r["row_id"]] = z["decoded"][:, index[r["row_id"]]]       # identical inputs, identical predictions
    scored = [r for r in rows if r["row_id"] in after]
    for r in scored:
        if abs(truth["eC"][index[r["row_id"]]] - r["eC_before"]) > 1e-9:
            raise SystemExit(f"{r['row_id']}: archived before eC differs from the test label")
    pairs = dict(row_id=np.asarray([r["row_id"] for r in scored]), source=np.asarray([r["source"] for r in scored]),
                 status=np.asarray([r["status"] for r in scored]), mask=np.asarray([r["mask"] for r in scored]),
                 before_true=np.asarray([r["eC_before"] for r in scored], float),
                 after_true=np.asarray([r["eC_after"] for r in scored], float),
                 before=np.stack([z["decoded"][:, index[r["row_id"]], 3] for r in scored], 1) if scored else np.zeros((3, 0)),
                 after=np.stack([after[r["row_id"]][:, 3] for r in scored], 1) if scored else np.zeros((3, 0)))
    np.savez_compressed(out / "pairs.npz", **pairs)
    rp.write_csv(out / "coverage.csv", [{k: v for k, v in r.items() if k not in ("record", "accounting")} for r in rows])
    cov = pl.coverage(rows)
    cov["scored"] = len(scored)
    atomic_write_json(out / "coverage.json", cov)
    (out / "missing_products.txt").write_text("\n".join(cov["missing_products"]) + "\n")
    t4 = table4(a, rows, pairs)
    t4["counts"] = dict(planned=cov["planned"], measured=cov["measured"], predicted=len(scored),
                        measured_not_predicted=cov["measured"] - len(scored),
                        changed=int((pairs["status"] == "changed").sum()),
                        reused=int((pairs["status"] == "reused").sum()))
    atomic_write_json(out / "table4.json", t4)
    t4 = rp.read_json(out / "table4.json")
    rp.write_csv(out / "table4.csv", [dict(subset=k, n=v["n"], sources=v["sources"],
                                           **{f"{m}_{f}": (v.get(m) or {}).get(f) for m in ("rmse", "mae", "r2")
                                              for f in ("value", "lo", "hi")}) for k, v in t4["subsets"].items()])


def table4(a, rows, pairs):
    names, counts = boot(pairs["source"], a) if len(pairs["source"]) else (np.asarray([]), np.zeros((a.boots, 0)))
    yb, ya = pairs["before_true"], pairs["after_true"]
    out = dict(subsets={}, outcomes={})
    for label, sel in (("all scored", np.ones(len(ya), bool)), ("changed", pairs["status"] == "changed"),
                       ("reused (verified unchanged)", pairs["status"] == "reused")):
        v = dict(n=int(sel.sum()), sources=len(set(pairs["source"][sel])))
        if sel.any():
            preds = list(pairs["after"])
            v["rmse"] = sc.brief(sc.custom(preds, pairs["source"], names, counts,
                                           lambda d, W, s=sel: sc.rmse(W, (d - ya) ** 2, s)))
            v["mae"] = sc.brief(sc.custom(preds, pairs["source"], names, counts,
                                          lambda d, W, s=sel: sc.mae(W, d - ya, s)))
            v["r2"] = sc.brief(sc.custom(preds, pairs["source"], names, counts,
                                         lambda d, W, s=sel: sc.r2(W[:, s], ya[s], d[s])))
        out["subsets"][label] = v
    if len(ya):
        both = [np.stack([b, f]) for b, f in zip(pairs["before"], pairs["after"])]
        out["paired"] = dict(
            n=len(ya), sources=len(names),
            rmse_before=sc.brief(sc.custom([x[0] for x in both], pairs["source"], names, counts,
                                           lambda d, W: sc.rmse(W, (d - yb) ** 2))),
            rmse_after=sc.brief(sc.custom([x[1] for x in both], pairs["source"], names, counts,
                                          lambda d, W: sc.rmse(W, (d - ya) ** 2))),
            rmse_change=sc.brief(sc.custom(both, pairs["source"], names, counts,
                                           lambda d, W: sc.rmse(W, (d[1] - ya) ** 2) - sc.rmse(W, (d[0] - yb) ** 2))),
            observed_change=sc.brief(sc.custom([ya - yb], pairs["source"], names, counts,
                                               lambda d, W: sc._div(W @ d, W.sum(1)))))
    else:
        out["paired"] = dict(n=0, sources=0, rmse_before=None, rmse_after=None, rmse_change=None, observed_change=None)
    from collections import Counter
    out["outcomes"] = dict(planned=len(rows), application=dict(Counter(r["application"] for r in rows)),
                           recovery=dict(Counter(r["recovery"] for r in rows)),
                           result=dict(Counter(r["result"] for r in rows)))
    return out


# ---------------------------------------------------------------- report-only

def stage_report(a):
    out = out_dir(a)
    render_dataset_figure(out, include_test=(out / "spec.json").exists())
    if (out / "test" / "predictions.npz").exists():
        z, truth = load_test(out)
        pred = dict(truth=truth, decoded=z["decoded"], mask=truth["mask"], b=truth["b"], seeds=list(z["seeds"]))
        rp.figure2(pred, rp.read_json(out / "test" / "severity.json"), out / "test" / "figure2")
        rp.figure3(pred, rp.read_json(out / "test" / "strength.json"), out / "test" / "figure3")
    if (out / "pipeline" / "pairs.npz").exists():
        p = dict(np.load(out / "pipeline" / "pairs.npz"))
        if len(p["row_id"]):
            rp.figure4(dict(p, before_pred=p["before"].mean(0), after_pred=p["after"].mean(0)),
                       out / "pipeline" / "figure4")
    print("report:", rp.html_report(out))


def stage_commands(a):
    cfg = fc.load_config(a.config)
    _, _, need = md.needed(cfg)
    for k in fc.ORDER:
        if k in need:
            for tag, run, path in md.split_files(cfg, k, manifest(a, "test"), "test"):
                state = "exists" if ife._resolve(path).exists() else "missing"
                print(f"bin/submit ml-cpu python -m scripts.features.{fc.EXTRACTORS[k]} --run {run} --split test "
                      f"--output {path} --jobs 8    # {k} test {tag} ({state})")


def paper_numbers(out):
    """{(group, item, quantity): value} of every number the paper quotes from one paper_final output folder."""
    out = Path(out)
    num = {}
    t2 = out / "validation" / "table2.json"
    if t2.exists():
        for r in rp.read_json(t2)["rows"]:
            for k in ("J", "eC_rmse", "eD_rmse", "macro_f1_mean", "macro_f1_any"):
                num[("Table 1 (validation)", r["family"], k)] = r["metrics"][k]["value"]
            d = r.get("eC_rmse_vs_candidate") or {}
            for q in ("value", "lo", "hi"):
                if d.get(q) is not None:
                    num[("Table 1 (validation)", r["family"], f"eC_rmse diff vs xgb_mlp {q}")] = d[q]
    t3 = out / "test" / "table3.json"
    if t3.exists():
        t = rp.read_json(t3)
        for m, mets in t["models"].items():
            for k, v in mets.items():
                num[("test table", m, k)] = v["value"]
            for q in ("lo", "hi"):
                num[("test table", m, f"eC_rmse {q}")] = mets["eC_rmse"][q]
        for q in ("value", "lo", "hi"):
            num[("test table", "xgb_mlp - constant", f"eC_rmse {q}")] = t["difference_vs_constant"][q]
        x = t["models"]["xgb_mlp"]
        num[("abstract", "test", "eC RMSE")] = x["eC_rmse"]["value"]
        num[("abstract", "test", "eC RMSE lo")] = x["eC_rmse"]["lo"]
        num[("abstract", "test", "eC RMSE hi")] = x["eC_rmse"]["hi"]
        num[("abstract", "test", "constant eC RMSE")] = t["models"]["training_constant"]["eC_rmse"]["value"]
        for k in mt.KINDS:
            num[("abstract", "test", f"recall {k}")] = x[f"recall_{k}"]["value"]
        num[("abstract", "test", "recall any (any-error macro F1)")] = x["macro_f1_any"]["value"]
    t4 = out / "pipeline" / "table4.json"
    if t4.exists():
        t = rp.read_json(t4)
        for k in ("rmse_before", "rmse_after", "rmse_change", "observed_change"):
            for q in ("value", "lo", "hi"):
                num[("self-calibration", "paired", f"{k} {q}")] = t["paired"][k][q]
        num[("self-calibration", "paired", "n")] = t["paired"]["n"]
        for sub, v in t["subsets"].items():
            for k in ("rmse", "mae", "r2"):
                if isinstance(v.get(k), dict):
                    num[("self-calibration", sub, k)] = v[k]["value"]
        num[("abstract", "self-calibration", "RMSE before")] = t["paired"]["rmse_before"]["value"]
        num[("abstract", "self-calibration", "RMSE after")] = t["paired"]["rmse_after"]["value"]
        num[("abstract", "self-calibration", "measured eC change (model-independent)")] = t["paired"]["observed_change"]["value"]
    return num


def stage_compare(a):
    """Old run (--compare-to) against this run for every quoted number -> comparison.csv / comparison.json."""
    old, new = paper_numbers(ife._resolve(a.compare_to)), paper_numbers(out_dir(a))
    rows = []
    for key in list(dict.fromkeys([*old, *new])):
        o, n = old.get(key), new.get(key)
        rows.append(dict(group=key[0], item=key[1], quantity=key[2], old=o, new=n,
                         change=None if o is None or n is None else n - o))
    out = out_dir(a)
    rp.write_csv(out / "comparison.csv", rows)
    atomic_write_json(out / "comparison.json", dict(old=str(a.compare_to), new=str(out), rows=rows))
    ch = next((r for r in rows if r["quantity"] == "measured eC change (model-independent)"), None)
    if ch and ch["change"] is not None and abs(ch["change"]) > 1e-12:
        raise SystemExit(f"model-independent measured eC change differs: {ch}")
    print("COMPARISON", out / "comparison.csv", len(rows), "numbers", flush=True)


def stage_gate(a):
    """docs/paper_final_template_folds.md gate: the validation MLP stack must reproduce the saved PICK4 selection fit
    (seed eC RMSE, epochs and predictions); writes validation/gate.json and exits nonzero if it does not."""
    out = out_dir(a) / "validation"
    fams = json.loads((out / "families.json").read_text())["families"]["xgb_mlp"]
    ref = md.reference(a.confirm)
    va = md.load_split(manifest(a, "val"), "val")
    rows = np.asarray(va["row_ids"]).astype(str)
    seeds, ok = {}, True
    for s, p in zip(md.SEEDS, fams["files"]):
        with np.load(out / p, allow_pickle=False) as z:
            new_rows, new = z["row_ids"].astype(str), z["decoded"]
        with np.load(Path(ref["folder"]) / f"seed{s}" / "predictions_val_xgb_mlp.npz", allow_pickle=False) as z:
            old_rows, old = z["row_ids"].astype(str), z["decoded"]
        same_rows = np.array_equal(new_rows, rows) and np.array_equal(old_rows, rows)
        e = float(np.sqrt(np.mean((new[:, 3] - va["eC"]) ** 2)))
        saved = ref["seeds"][s]
        rec = dict(eC_rmse=e, saved_eC_rmse=saved["metrics"]["y_all"]["rmse"], epoch=fams["epochs"][str(s)],
                   saved_epoch=saved["best_epoch"], same_rows=bool(same_rows),
                   max_prediction_difference=float(np.max(np.abs(new - old))) if same_rows else None)
        rec["passed"] = bool(same_rows and rec["epoch"] == rec["saved_epoch"] and abs(e - rec["saved_eC_rmse"]) < 1e-9
                             and rec["max_prediction_difference"] < 1e-6)
        ok &= rec["passed"]
        seeds[str(s)] = rec
    result = dict(passed=bool(ok), eC_rmse_mean=float(np.mean([v["eC_rmse"] for v in seeds.values()])),
                  saved_eC_rmse_mean=float(np.mean([v["saved_eC_rmse"] for v in seeds.values()])), seeds=seeds,
                  reference=ref["folder"])
    atomic_write_json(out / "gate.json", result)
    print("GATE", json.dumps(result), flush=True)
    if not ok:
        raise SystemExit("gate failed: the template-fold MLP stack does not reproduce the selection fit")


STAGES = dict(dataset=stage_dataset, validate=stage_validate, fit=stage_fit, test=stage_test, pipeline=stage_pipeline, gate=stage_gate, compare=stage_compare,
              report=stage_report, commands=stage_commands)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=list(STAGES))
    ap.add_argument("--output", default="ml/runs/paper-final-v220")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--confirm", default=CONFIRM)
    ap.add_argument("--manifest", default=MANIFEST, help="pattern with {split}")
    ap.add_argument("--census", default="runs/v220-source-census")
    ap.add_argument("--identity", default="ml/runs/paper-final-v220/identity/identity.json")
    ap.add_argument("--radius", type=float, default=10., help="phase-centre match radius (arcsec)")
    ap.add_argument("--grouping", choices=("source", "identity"), default="source",
                    help="expert-fold groups: source = one template per group (default, paper); identity = verified "
                         "field/parent groups (non-default)")
    ap.add_argument("--qa-run", default=QA_RUN)
    ap.add_argument("--recipe", default=pl.RECIPE)
    ap.add_argument("--autoflag-run", help="paired autoflag-on QA run for the sensitivity check")
    ap.add_argument("--boots", type=int, default=10000)
    ap.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--overlap-resolution", help="recorded resolution of listed cross-split identity links")
    ap.add_argument("--compare-to", default="ml/runs/paper-final-v220", help="old run for the compare stage")
    ap.add_argument("--refreeze", action="store_true", help="rewrite a differing spec.json (only before test scoring)")
    a = ap.parse_args(argv)
    a.searches = dict(SEARCHES, v1_confirm=a.confirm)
    STAGES[a.stage](a)
    if a.stage in ("dataset", "validate", "fit", "test", "pipeline", "compare"):
        stage_report(a)


if __name__ == "__main__":
    main()
