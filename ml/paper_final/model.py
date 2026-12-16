"""§2–3: PICK4 inputs, the five-family validation comparison and the frozen development model.

Feature columns always come from ml.feature_catalogue (the owning family Builders), so training-control
normalization is the existing one. Its "train" slot holds the fitting rows (training split for validation, the 187
development templates for the final model) and its "val" slot the rows the transforms are applied to; nothing of the
second slot reaches a transform, a scale, a tree setting or an epoch count.
"""
from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from ml import feature_catalogue as fc
from ml import fft_ablation as fa
from ml import fft_global_ablation as fgl
from ml import image_feature_experiment as ife
from ml import multitask as mt
from scripts.preprocessing.schema import atomic_write_json

SEEDS = tuple(fgl.SEEDS)                           # 45, 46, 47
FAMILIES = ("mlp", "xgb_independent", "xgb_shared", "xgb_xgb", "xgb_mlp")
CANDIDATE = "xgb_mlp"
TREES = ("xgb_independent", "xgb_shared", "xgb_xgb")  # deterministic: fitted once
PICK4_UNITS = dict(all22=16, strength=16, radial=35, fourier=32)
STAT_SUFFIXES = (".z",)                           # control-z columns depend on the fitting rows' controls
STAT_PARTS = (".excess_z.",)
HISTORICAL_EC = .1042


# ---------------------------------------------------------------- saved reference

def reference(src):
    """PICK4 of the v1 confirmation: definition, registry entry, the alias-resolved fit folder and its seed records."""
    src = ife._resolve(src)
    pick, _ = fgl.saved_refs(src)
    reg = json.loads((src / "registry.json").read_text())["PICK4"]
    folder = src / "configs" / (reg.get("alias_of") or "PICK4")
    config = json.loads((folder / "config.json").read_text())
    seeds = {s: json.loads((folder / f"seed{s}" / "results.json").read_text()) for s in SEEDS}
    names = seeds[SEEDS[0]]["feature_names"]
    if any(r["feature_names"] != names for r in seeds.values()) or len(names) != 99:
        raise SystemExit(f"{folder}: seed records do not share the 99 PICK4 feature names")
    return dict(definition=pick, registry=reg, folder=str(folder), config=config, seeds=seeds, names=list(names))


BLOCK_OF_UNIT = (("all22", "all22"), ("energy:", "strength"), ("radii:", "radial"), ("fft:", "fourier"),
                 ("phase:", "fourier"))


def composition(cat, names):
    """Counts of the four PICK4 blocks (original image measurements / strength / radial / Fourier) from the units
    that own the columns, and the residual amplitude shares (phase:Ramp) among them."""
    out = dict(all22=0, strength=0, radial=0, fourier=0, other=[])
    owner = {n: u for u in cat.units() for n in cat.owner[u]}
    for n in names:
        u = owner.get(n, "")
        block = next((b for prefix, b in BLOCK_OF_UNIT if u.startswith(prefix)), None)
        if block:
            out[block] += 1
        else:
            out["other"].append(n)
    ramp = cat.columns([fgl.RAMP]) if fgl.RAMP in cat.owner else []
    out["amplitude_shares"] = [n for n in ramp if n in names]
    out["matches_plan"] = (all(out[k] == v for k, v in PICK4_UNITS.items()) and not out["other"]
                           and len(out["amplitude_shares"]) == 6)
    return out


def reconcile(runs):
    """Compare PICK4 across runs {label: confirm folder}: matrix hash, row IDs, seed scores, epochs, predictions."""
    rows, base = [], None
    for label, src in runs.items():
        src = ife._resolve(src)
        try:
            reg = json.loads((src / "registry.json").read_text()).get("PICK4")
        except OSError as exc:
            rows.append(dict(run=label, path=str(src), error=str(exc)))
            continue
        if reg is None:
            rows.append(dict(run=label, path=str(src), error="no PICK4 in registry"))
            continue
        folder = src / "configs" / (reg.get("alias_of") or "PICK4")
        cfg = json.loads((folder / "config.json").read_text())
        rec = dict(run=label, path=str(folder), alias_of=reg.get("alias_of"), matrix_hash=cfg.get("matrix_hash"),
                   key=cfg.get("key"), n_features=reg.get("n_features"), seeds={})
        preds = {}
        for s in SEEDS:
            r = json.loads((folder / f"seed{s}" / "results.json").read_text())
            with np.load(folder / f"seed{s}" / "predictions_val_xgb_mlp.npz", allow_pickle=False) as z:
                preds[s] = (z["row_ids"].astype(str), z["decoded"])
            rec["seeds"][str(s)] = dict(eC_rmse=r["metrics"]["y_all"]["rmse"], J=r["losses"]["J"], epoch=r["best_epoch"],
                                   params=r["params"])
        rec["eC_rmse_mean"] = float(np.mean([v["eC_rmse"] for v in rec["seeds"].values()]))
        rows_hash = hashlib.sha256("\n".join(preds[SEEDS[0]][0]).encode()).hexdigest()
        rec["row_ids_sha256"] = rows_hash
        if base is None:
            base = (label, cfg.get("matrix_hash"), rows_hash, rec["seeds"], preds)
        else:
            rec["vs"] = base[0]
            rec["same_matrix"] = cfg.get("matrix_hash") == base[1]
            rec["same_rows"] = rows_hash == base[2]
            rec["same_epochs"] = all(rec["seeds"][str(s)]["epoch"] == base[3][str(s)]["epoch"] for s in SEEDS)
            rec["same_params"] = all(rec["seeds"][str(s)]["params"] == base[3][str(s)]["params"] for s in SEEDS)
            rec["max_prediction_difference"] = float(max(np.max(np.abs(preds[s][1] - base[4][s][1]))
                                                         if rec["same_rows"] else np.inf for s in SEEDS))
        rows.append(rec)
    return rows


# ---------------------------------------------------------------- tables and catalogues

def needed(cfg):
    specs = fc.unit_specs()
    units = list(cfg["fixed"]) + list(cfg["candidates"])
    return specs, units, fc.needed_tables(units, specs)


def split_files(cfg, kind, root, split):
    """[(tag, run, table path)] of one split (any split: the caller decides whether test may be read)."""
    pattern = cfg["tables"][kind]
    return [(t, r, pattern.format(split=split, part=t or "run")) for t, r in fc.part_runs(root)]


def split_tables(cfg, data, root, split, need, files=None):
    """{kind: table} of one split joined in data's row order with the family loaders. files: {kind: [(tag, run,
    path)]} overrides the config pattern (post-pipeline shadow runs)."""
    out = {}
    for k in fc.ORDER:
        if k in need:
            f = (files or {}).get(k) or split_files(cfg, k, root, split)
            missing = [p for _, _, p in f if not ife._resolve(p).exists()]
            if missing:
                raise SystemExit(f"{k} tables missing for {split}: {missing} (see `python -m ml.paper_final "
                                 "commands`)")
            out[k] = fc.joined(fc.LOADERS[k], f, data, split)
    return out


def concat_tables(a, b):
    """Row-stack two joined tables of one kind (same columns and code)."""
    for key in ("names", "code_sha256", "feature_version"):
        if a.get(key) != b.get(key):
            raise SystemExit(f"tables differ in {key}; extract every split with the same code")
    out = dict(a, X=np.vstack([a["X"], b["X"]]))
    for key in ("path", "file_sha256"):
        if key in a:
            out[key] = (a[key] if isinstance(a[key], list) else [a[key]]) + (b[key] if isinstance(b[key], list) else [b[key]])
    if "info" in a:
        if a["info"] is None or b["info"] is None:
            out["info"] = None
        elif "sampling_check" in a["info"]:
            sa, sb = a["info"]["sampling_check"], b["info"]["sampling_check"]
            out["info"] = dict(a["info"], sampling_check=dict(
                passed=sa["passed"] and sb["passed"], sources=_as_list(sa.get("sources")) + _as_list(sb.get("sources")),
                failed={**(sa.get("failed") or {}), **(sb.get("failed") or {})}))
    return out


def _as_list(x):
    return list(x) if isinstance(x, (list, tuple)) else list((x or {}).items())


def concat_data(a, b):
    """Row-stack two split dicts (part-qualified IDs keep them distinct)."""
    na, nb = len(a["X"]), len(b["X"])
    if not np.array_equal(a["feature_names"], b["feature_names"]):
        raise ValueError("splits differ in base feature names")
    out = {}
    for k, v in a.items():
        if k == "feature_names" or getattr(v, "shape", ())[:1] != (na,):
            out[k] = v
        else:
            w = b[k]
            if getattr(w, "shape", ())[:1] != (nb,):
                raise ValueError(f"{k} is per-row in one split only")
            out[k] = np.concatenate([v, w])
    if len(set(map(str, out["row_ids"]))) != na + nb:
        raise ValueError("row IDs repeat across the concatenated splits")
    return out


def load_split(root, split):
    return mt.load_split(ife._resolve(root), split, ife.FEATURE_VIEW, dirty=True)


def catalogue(cfg, fit_data, fit_tables, target, target_tables):
    """Catalogue whose transforms come from fit_data alone (train slot) applied to target (val slot)."""
    specs, units, need = needed(cfg)
    T = {k: dict(train=fit_tables[k], val=target_tables[k]) for k in need}
    code = fc.check_tables(T, harmonics=any(u.startswith(("harmonic:", "paper:")) for u in units))
    cat = fc.Catalogue(fit_data, target, T, units, specs, cfg.get("split_columns", ()))
    return cat, code


def build(cat, ref):
    """PICK4 matrices from a catalogue, with the exact saved order; a permuted or missing column fails."""
    tr, va = cat.build(ref["definition"])
    if tr.get("pca_groups") or tr.get("asinh_columns"):
        raise SystemExit("PICK4 unexpectedly needs a fit-time PCA/asinh transform; not supported here")
    names = list(map(str, tr["feature_names"]))
    check_names(names, ref["names"])
    return tr, va


def check_names(names, expected):
    if list(names) != list(expected):
        missing = [n for n in expected if n not in names]
        extra = [n for n in names if n not in expected]
        raise ValueError(f"PICK4 columns differ from the saved reference (missing {missing[:5]}, extra {extra[:5]}, "
                         f"order {'differs' if not missing and not extra else 'n/a'})")


def stat_column(name):
    return name.endswith(STAT_SUFFIXES) or any(p in name for p in STAT_PARTS)


def compare_columns(names, X, X_ref, rtol=0., atol=0.):
    """Columns of X that differ from X_ref on common rows: (training-statistic columns, other columns)."""
    stat, other = [], []
    for j, n in enumerate(names):
        a, b = X[:, j], X_ref[:, j]
        same = np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(a[~np.isnan(a)], b[~np.isnan(b)],
                                                                        rtol=rtol, atol=atol)
        if not same:
            (stat if stat_column(n) else other).append(n)
    return stat, other


# ---------------------------------------------------------------- groups and fitting

def group_array(sources, groups):
    """Fold group of each row: verified identity group, else the source ID (recorded as such)."""
    return np.asarray([groups.get(str(s), f"source:{s}") for s in np.asarray(sources).astype(str)])


def folds(data, groups, n_splits=3):
    from sklearn.model_selection import GroupKFold
    g = group_array(data["source_ids"], groups)
    out = list(GroupKFold(n_splits=n_splits).split(data["X"], groups=g))
    for a, b in out:
        if set(g[a]) & set(g[b]):
            raise ValueError("OOF group leakage")
    return out, g


def stage(train, val, fitted, groups, jobs):
    """mt.expert_stage with the verified groups as GroupKFold labels (identical to the historical folds when every
    group is one source)."""
    g = group_array(train["source_ids"], groups)
    st, sv, oof = mt.expert_stage(dict(train, source_ids=g), val, fitted, jobs)
    st["source_ids"] = train["source_ids"]
    return st, sv, oof


def fit_hash(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def groups_hash(sources, groups):
    g = group_array(sources, groups)
    return hashlib.sha256("\n".join(f"{s}\t{x}" for s, x in sorted(set(zip(map(str, sources), g)))).encode()).hexdigest()


def save_prediction(path, row_ids, raw, decoded, **meta):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, row_ids=np.asarray(row_ids).astype(str), raw=raw, decoded=decoded,
                        meta=json.dumps(meta, default=str))


def validate_families(tr, va, groups, out, jobs, seeds=SEEDS):
    """Five families on train → validation, resumable: a family is reused only if its stored key (input matrices,
    groups, fit code, seeds, grid) matches. Returns {family: dict(params, epochs, scale, files)}."""
    key = fit_hash(fa.matrix_hash(tr, va), groups_hash(tr["source_ids"], groups), fa.fit_code_hash(), list(seeds),
                   mt.GRID)
    state_file = out / "families.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    if state.get("key") != key:
        state = dict(key=key, families={})
    fams = state["families"]

    def done(name):
        f = fams.get(name)
        return f and all((out / p).exists() for p in f["files"])

    fitted = {}
    for name in ("xgb_independent", "xgb_shared"):
        fitted[name] = mt._fit_tree_family(tr, va, name, jobs)            # needed by the stacks either way
        if not done(name):
            raw = mt.predict_xgb(fitted[name]["model"], va["X"])
            p = Path("predictions") / f"{name}.npz"
            save_prediction(out / p, va["row_ids"], raw, mt.decode(raw, fitted[name]["scale"]))
            fams[name] = dict(params=fitted[name]["params"], scale=fitted[name]["scale"].tolist(), files=[str(p)],
                              candidates=fitted[name]["candidates"])
            atomic_write_json(state_file, state)
    if not done("mlp"):
        files, epochs = [], {}
        for s in seeds:
            fm = mt.fit_mlp(tr["X"], tr, va["X"], va, seed=s)
            raw = mt.predict_mlp(fm, va["X"])
            p = Path("predictions") / f"mlp_seed{s}.npz"
            save_prediction(out / p, va["row_ids"], raw, mt.decode(raw, fm["scale"]), epoch=fm["best_epoch"])
            files.append(str(p)); epochs[str(s)] = fm["best_epoch"]
        fams["mlp"] = dict(epochs=epochs, scale=fm["scale"].tolist(), files=files)
        atomic_write_json(state_file, state)
    st, sv, oof = stage(tr, va, fitted, groups, jobs)
    np.savez_compressed(out / "experts.npz", train_oof=oof, val_experts=sv["X"][:, tr["X"].shape[1]:],
                        train_row_ids=np.asarray(tr["row_ids"]).astype(str), val_row_ids=np.asarray(va["row_ids"]).astype(str))
    if not done("xgb_xgb"):
        f = mt._fit_tree_family(st, sv, "xgb_shared", jobs)
        raw = mt.predict_xgb(f["model"], sv["X"])
        p = Path("predictions") / "xgb_xgb.npz"
        save_prediction(out / p, va["row_ids"], raw, mt.decode(raw, f["scale"]))
        fams["xgb_xgb"] = dict(params=f["params"], scale=f["scale"].tolist(), files=[str(p)])
        atomic_write_json(state_file, state)
    if not done("xgb_mlp"):
        files, epochs = [], {}
        for s in seeds:
            fm = mt.fit_mlp(st["X"], st, sv["X"], sv, seed=s)
            raw = mt.predict_mlp(fm, sv["X"])
            p = Path("predictions") / f"xgb_mlp_seed{s}.npz"
            save_prediction(out / p, va["row_ids"], raw, mt.decode(raw, fm["scale"]), epoch=fm["best_epoch"])
            files.append(str(p)); epochs[str(s)] = fm["best_epoch"]
        fams["xgb_mlp"] = dict(epochs=epochs, scale=fm["scale"].tolist(), files=files,
                               expert_params={n: fitted[n]["params"] for n in ("xgb_independent", "xgb_shared")})
        atomic_write_json(state_file, state)
    return state


def load_predictions(out, files, row_ids):
    """[(raw, decoded)] of saved prediction files, in the given row order."""
    res = []
    for p in files:
        with np.load(out / p, allow_pickle=False) as z:
            idx = _align(z["row_ids"].astype(str), row_ids)
            res.append((z["raw"][idx], z["decoded"][idx]))
    return res


def _align(saved, row_ids):
    index = {r: i for i, r in enumerate(saved)}
    row_ids = np.asarray(row_ids).astype(str)
    if len(index) != len(saved) or set(index) != set(row_ids) or len(row_ids) != len(saved):
        raise ValueError("saved predictions cover different rows")
    return np.asarray([index[r] for r in row_ids])


# ---------------------------------------------------------------- frozen specification

def strength_edges(data, bins=5):
    """Fixed development bins of injected strength among positives: attenuation A<1, amplification A>1 (by
    |log10 A|), |phi| (deg) and a/SNR0."""
    b = np.asarray(data["b"]).astype(bool)
    A, phi, r = data["params"][:, 0], np.abs(data["params"][:, 1]), data["noise_ratio"]
    q = lambda x: [float(v) for v in np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)))] if len(x) else []
    return dict(attenuation=q(A[b[:, 0] & (A < 1)]), amplification=q(A[b[:, 0] & (A > 1)]), phase=q(phi[b[:, 1]]),
                noise=q(r[b[:, 2]]))


def severity_edges(train_eC):
    """Training-split eC deciles (outer edges open) plus fixed summaries eC<0.1 and eC>1."""
    q = np.quantile(train_eC, np.linspace(0, 1, 11))
    return dict(deciles=[float(v) for v in q[1:-1]], low=.1, high=1.)


def software():
    import sklearn
    import torch
    import xgboost
    return dict(python=platform.python_version(), numpy=np.__version__, xgboost=xgboost.__version__,
                torch=torch.__version__, sklearn=sklearn.__version__)


def code_hashes():
    root = Path(__file__).resolve().parents[2]
    files = sorted((root / "ml" / "paper_final").glob("*.py")) + [root / "ml" / "multitask.py",
                                                                    root / "ml" / "feature_catalogue.py"]
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


# ---------------------------------------------------------------- final development model

def fit_final(dev, spec, groups, out, jobs, seeds=SEEDS):
    """Experts with the frozen settings on all development rows, group-held-out expert predictions for the combiner,
    one combiner per seed for its fixed epoch count. Saves a reloadable bundle in out."""
    import torch
    out.mkdir(parents=True, exist_ok=True)
    check_names(list(map(str, dev["feature_names"])), spec["inputs"])
    fitted = {}
    for name, shared in (("xgb_independent", False), ("xgb_shared", True)):
        scale = mt.scales(dev)
        params = spec["hyperparameters"][name]
        fitted[name] = dict(model=mt.fit_xgb(dev["X"], dev, params, scale, shared=shared, jobs=jobs), scale=scale,
                            params=params)
    fold_list, g = folds(dev, groups)
    st, _, oof = stage(dev, dict(dev), fitted, groups, jobs)
    if st["X"].shape[1] != len(spec["inputs"]) + 22:
        raise ValueError(f"combiner takes {st['X'].shape[1]} inputs, expected {len(spec['inputs']) + 22}")
    for name, obj in fitted.items():
        models = obj["model"] if isinstance(obj["model"], list) else [obj["model"]]
        for j, m in enumerate(models):
            m.save_model(out / f"{name}_{j}.json")
    combiners = {}
    for s in seeds:
        epochs = int(spec["epochs"][str(s)])
        fm = mt.fit_mlp(st["X"], st, st["X"], st, seed=s, fixed_epochs=epochs)
        torch.save(dict(state=fm["model"].state_dict(), mean=fm["scaler"].mean_, std=fm["scaler"].scale_,
                        fill=fm["fill"], scale=fm["scale"], epoch=epochs), out / f"combiner_seed{s}.pt")
        combiners[s] = fm
    fold = np.empty(len(dev["X"]), int)
    for f, (_, b) in enumerate(fold_list):
        fold[b] = f
    np.savez_compressed(out / "development.npz", X=dev["X"], oof=oof, row_ids=np.asarray(dev["row_ids"]).astype(str),
                        groups=g, fold=fold)
    manifest = dict(spec_sha256=spec_sha(spec),
                    inputs=spec["inputs"], outputs=list(mt.outputs(True)), seeds=list(seeds),
                    scales={n: fitted[n]["scale"].tolist() for n in fitted},
                    independent_boosters=len(fitted["xgb_independent"]["model"]),
                    development_matrix_sha256=matrix_sha(dev["X"]),
                    development_rows=len(dev["X"]), development_sources=len(set(map(str, dev["source_ids"]))),
                    combiner_scales={str(s): combiners[s]["scale"].tolist() for s in seeds},
                    combiner_inputs=int(st["X"].shape[1]))
    atomic_write_json(out / "bundle.json", manifest)
    atomic_write_json(out / "spec.json", spec)
    # Reload and reproduce the in-memory predictions on the development rows.
    bundle = load_bundle(out)
    raw = predict(bundle, dev["X"])
    for s in seeds:
        np.testing.assert_allclose(raw[s], mt.predict_mlp(combiners[s], np.column_stack(
            [dev["X"], mt._expert_matrix(fitted["xgb_independent"], fitted["xgb_shared"], dev["X"])])),
            rtol=0, atol=1e-6)
    return manifest


def spec_sha(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def matrix_sha(X):
    X = np.ascontiguousarray(X, np.float64)
    return hashlib.sha256(X.tobytes() + str(X.shape).encode()).hexdigest()


def load_bundle(folder):
    import torch
    import xgboost as xgb
    from sklearn.preprocessing import StandardScaler
    from torch import nn
    folder = Path(folder)
    manifest = json.loads((folder / "bundle.json").read_text())
    spec = json.loads((folder / "spec.json").read_text())
    experts = {}
    for name, count in (("xgb_independent", manifest["independent_boosters"]), ("xgb_shared", 1)):
        models = []
        for j in range(count):
            m = xgb.Booster()
            m.load_model(folder / f"{name}_{j}.json")
            models.append(m)
        experts[name] = dict(model=models if name == "xgb_independent" else models[0],
                             scale=np.asarray(manifest["scales"][name], float))
    combiners = {}
    for s in manifest["seeds"]:
        saved = torch.load(folder / f"combiner_seed{s}.pt", map_location="cpu", weights_only=False)
        n_in = saved["state"]["0.weight"].shape[1]
        model = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(),
                              nn.Linear(64, len(manifest["outputs"])))
        model.load_state_dict(saved["state"]); model.eval()
        scaler = StandardScaler()
        scaler.mean_, scaler.scale_ = saved["mean"], saved["std"]
        scaler.var_, scaler.n_features_in_ = scaler.scale_ ** 2, n_in
        combiners[s] = dict(model=model, scaler=scaler, fill=saved["fill"], scale=np.asarray(saved["scale"], float))
    return dict(manifest=manifest, spec=spec, experts=experts, combiners=combiners)


def predict(bundle, X, names=None):
    """Raw combiner outputs {seed: (n, 11)} for PICK4 inputs X (names, when given, must be the frozen order)."""
    if names is not None:
        check_names(list(map(str, names)), bundle["manifest"]["inputs"])
    if X.shape[1] != len(bundle["manifest"]["inputs"]):
        raise ValueError(f"expected {len(bundle['manifest']['inputs'])} inputs, got {X.shape[1]}")
    stage_x = np.column_stack([X, mt._expert_matrix(bundle["experts"]["xgb_independent"],
                                                     bundle["experts"]["xgb_shared"], X)])
    return {s: mt.predict_mlp(c, stage_x) for s, c in bundle["combiners"].items()}


def decode(bundle, raw):
    return {s: mt.decode(r, bundle["combiners"][s]["scale"]) for s, r in raw.items()}
