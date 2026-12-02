"""Train-only profile PCA inside the fit (docs/radial_fourier_plan.md §8).

A configuration whose training matrix carries "pca_groups" ([(name, [column indices])]) is fitted by fit_set here:
every group is replaced by its PCA scores, everything else (all22, nonangular controls, availability flags) passes
unchanged. Per group: drop all-missing fitting columns, impute with the fitting median, centre on the fitting mean,
keep min(3, numerical rank, n_rows - 1) components, no whitening, deterministic sign (largest |loading| positive).

Bases:
  full train   fitted on all training rows; used for the XGB grid search (validation selection, as for every other
               configuration), the final XGB experts on validation, and the MLP inputs of train and validation.
  OOF folds    the same 3-fold source GroupKFold as multitask.expert_stage; each fold's experts are trained on PCs
               from a basis fitted on that fold's training rows only, and predict its held-out rows through the same
               basis. Expert predictions are target-space values, so they stack across folds; PC coordinates from
               different fold bases are never stacked.
Everything else is ml.image_feature_experiment.fit_set itself: only multitask.expert_stage is swapped for the
fold-local version while the fit runs, so tuning, seeds and the MLP are byte-for-byte the shared code path.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import sys

import numpy as np
from sklearn.model_selection import GroupKFold

from ml import image_feature_experiment as ife
from ml import multitask as mt
from scripts.preprocessing.schema import atomic_write_json

MAX_COMPONENTS = 3


def code_hash():
    return hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()


class GroupPCA:
    def __init__(self, groups, max_components=MAX_COMPONENTS):
        self.groups = [(str(n), [int(i) for i in idx]) for n, idx in groups]
        self.k_max = max_components
        grouped = {i for _, idx in self.groups for i in idx}
        if len(grouped) != sum(len(idx) for _, idx in self.groups):
            raise ValueError("PCA groups overlap")
        self.grouped = grouped

    def fit(self, X):
        X = np.asarray(X, float)
        self.width = X.shape[1]
        self.rest = [j for j in range(self.width) if j not in self.grouped]
        self.bases = []
        for name, idx in self.groups:
            A = X[:, idx]
            keep = ~np.isnan(A).all(0)
            cols = [i for i, k in zip(idx, keep) if k]
            base = dict(name=name, n_columns=len(idx), cols=cols, dropped=len(idx) - len(cols), rank=0, k=0,
                        retained=np.nan)
            if cols:
                A = A[:, keep]
                med = np.nanmedian(A, 0)
                A = np.where(np.isnan(A), med, A)
                mean = A.mean(0)
                _, s, Vt = np.linalg.svd(A - mean, full_matrices=False)
                tol = (s.max() if s.size else 0.) * max(A.shape) * np.finfo(float).eps
                rank = int((s > tol).sum())
                k = max(0, min(self.k_max, rank, len(A) - 1))
                V = Vt[:k]
                if k:
                    V = V * np.sign(V[np.arange(k), np.abs(V).argmax(1)])[:, None]
                var = float((s ** 2).sum())
                base.update(median=med, mean=mean, V=V, rank=rank, k=k,
                            retained=float((s[:k] ** 2).sum() / var) if var > 0 else np.nan)
            self.bases.append(base)
        return self

    def scores(self, X, base):
        A = np.asarray(X, float)[:, base["cols"]]
        A = np.where(np.isnan(A), base["median"], A)
        return (A - base["mean"]) @ base["V"].T

    def transform(self, X):
        X = np.asarray(X, float)
        if X.shape[1] != self.width:
            raise ValueError(f"PCA basis fitted on {self.width} columns, got {X.shape[1]}")
        return np.column_stack([X[:, self.rest]] + [self.scores(X, b) for b in self.bases if b["k"]])

    def n_inputs(self):
        """Model inputs after compression: passed-through columns plus the components actually kept."""
        return len(self.rest) + sum(b["k"] for b in self.bases)

    def names(self, feature_names):
        f = np.asarray(feature_names).astype(str)
        return np.asarray(list(f[self.rest]) + [f"{b['name']}.pc{i + 1}" for b in self.bases for i in range(b["k"])])

    def summary(self):
        return [dict(name=b["name"], n_columns=b["n_columns"], dropped_all_missing=b["dropped"], rank=b["rank"],
                     components=b["k"], retained_variance=b["retained"]) for b in self.bases]


def fold_local_stage(raw_train, train, val, fitted, jobs, groups, record):
    """multitask.expert_stage with a PCA basis fitted inside each OOF fold (train/val: full-basis matrices)."""
    width = train["X"].shape[1]
    n_experts = 2 * len(mt.outputs(bool(train.get("with_dirty", False))))
    source = np.asarray(train["source_ids"])
    folds = list(GroupKFold(n_splits=3).split(train["X"], groups=source))
    oof = np.full((len(train["X"]), n_experts), np.nan)
    for a, b in folds:
        if set(source[a]) & set(source[b]):
            raise ValueError("OOF source leakage")
        basis = GroupPCA(groups).fit(raw_train["X"][a])
        record.append(basis.summary())
        part = dict(mt.subset(raw_train, a), X=basis.transform(raw_train["X"][a]))
        ind_scale, shared_scale = mt.scales(part), mt.scales(part)
        ind = dict(model=mt.fit_xgb(part["X"], part, fitted["xgb_independent"]["params"], ind_scale,
                                    shared=False, jobs=jobs), scale=ind_scale)
        shared = dict(model=mt.fit_xgb(part["X"], part, fitted["xgb_shared"]["params"], shared_scale,
                                       shared=True, jobs=jobs), scale=shared_scale)
        oof[b] = mt._expert_matrix(ind, shared, basis.transform(raw_train["X"][b]))
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete OOF expert matrix")
    stage_train = dict(train, X=np.column_stack((train["X"], oof)))
    stage_val = dict(val, X=np.column_stack((val["X"], mt._expert_matrix(
        fitted["xgb_independent"], fitted["xgb_shared"], val["X"]))))
    if stage_train["X"].shape[1] != width + n_experts or stage_val["X"].shape[1] != width + n_experts:
        raise ValueError(f"Binder must receive input features plus {n_experts} expert predictions")
    return stage_train, stage_val, oof


def transformed(train, val, groups):
    full = GroupPCA(groups).fit(train["X"])
    names = full.names(train["feature_names"])
    raw = {k: v for k, v in train.items() if k not in ("pca_groups", "n_model_inputs")}
    tr = dict(raw, X=full.transform(train["X"]), feature_names=names)
    va = dict({k: v for k, v in val.items() if k != "pca_groups"}, X=full.transform(val["X"]), feature_names=names)
    return full, raw, tr, va


def fit_set(train, val, out, seeds, jobs):
    groups = train["pca_groups"]
    full, raw, tr, va = transformed(train, val, groups)
    if "n_model_inputs" in train and int(train["n_model_inputs"]) != tr["X"].shape[1]:
        raise ValueError(f"Registered {train['n_model_inputs']} model inputs, the fitted basis gives {tr['X'].shape[1]}")
    folds = []
    original = mt.expert_stage
    mt.expert_stage = lambda t, v, fitted, j: fold_local_stage(raw, t, v, fitted, j, groups, folds)
    try:
        seconds = ife.fit_set(tr, va, out, seeds, jobs)
    finally:
        mt.expert_stage = original
    atomic_write_json(out / "pca.json", json.loads(json.dumps(dict(
        max_components=MAX_COMPONENTS, raw_columns=int(train["X"].shape[1]), model_inputs=int(tr["X"].shape[1]),
        full_train=full.summary(), oof_folds=folds), default=float)))
    return seconds
