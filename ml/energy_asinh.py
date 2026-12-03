"""Train-only asinh compression inside the fit (docs/energy_ablation_plan.md §2, E-asinh).

A configuration whose training matrix carries "asinh_columns" ([column indices]) is fitted by fit_set here: each
listed column x becomes asinh(x / a), a = median |x| over the finite fitting rows (a = 1 if that median is zero or
unavailable). Signs and zeros are preserved, missing stays missing, every other column passes unchanged.

Scales:
  full train  fitted on all training rows; used for the XGB grid search (validation selection, as everywhere), the
              final XGB experts on validation and the MLP's direct feature inputs of train and validation.
  OOF folds   the same 3-fold source GroupKFold as multitask.expert_stage; each fold's experts are trained on columns
              scaled with that fold's training rows only and predict its held-out rows with the same scales. Expert
              predictions are target-space values, so they stack across folds.
Everything else is ml.image_feature_experiment.fit_set itself (multitask.expert_stage is swapped for the fold-local
version while the fit runs). The scales are saved to asinh.json.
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


def code_hash():
    return hashlib.sha256(inspect.getsource(sys.modules[__name__]).encode()).hexdigest()


class Asinh:
    def __init__(self, columns):
        self.columns = [int(j) for j in columns]

    def fit(self, X):
        A = np.abs(np.asarray(X, float)[:, self.columns])
        med = np.array([np.median(a[np.isfinite(a)]) if np.isfinite(a).any() else np.nan for a in A.T])   # finite only
        self.a = np.where(np.isfinite(med) & (med > 0), med, 1.)
        return self

    def transform(self, X):
        X = np.array(X, float)
        X[:, self.columns] = np.arcsinh(X[:, self.columns] / self.a)
        return X

    def names(self, feature_names):
        f = [str(x) for x in feature_names]
        for j in self.columns:
            f[j] += ".asinh"
        return np.asarray(f)

    def summary(self, feature_names=None):
        names = (np.asarray(feature_names).astype(str)[self.columns] if feature_names is not None
                 else [str(j) for j in self.columns])
        return {str(n): float(a) for n, a in zip(names, self.a)}


def fold_local_stage(raw_train, train, val, fitted, jobs, columns, record):
    """multitask.expert_stage with asinh scales fitted inside each OOF fold (train/val: full-scale matrices)."""
    width = train["X"].shape[1]
    n_experts = 2 * len(mt.outputs(bool(train.get("with_dirty", False))))
    source = np.asarray(train["source_ids"])
    folds = list(GroupKFold(n_splits=3).split(train["X"], groups=source))
    oof = np.full((len(train["X"]), n_experts), np.nan)
    for a, b in folds:
        if set(source[a]) & set(source[b]):
            raise ValueError("OOF source leakage")
        t = Asinh(columns).fit(raw_train["X"][a])
        record.append(t.summary(raw_train["feature_names"]))
        part = dict(mt.subset(raw_train, a), X=t.transform(raw_train["X"][a]))
        ind_scale, shared_scale = mt.scales(part), mt.scales(part)
        ind = dict(model=mt.fit_xgb(part["X"], part, fitted["xgb_independent"]["params"], ind_scale,
                                    shared=False, jobs=jobs), scale=ind_scale)
        shared = dict(model=mt.fit_xgb(part["X"], part, fitted["xgb_shared"]["params"], shared_scale,
                                       shared=True, jobs=jobs), scale=shared_scale)
        oof[b] = mt._expert_matrix(ind, shared, t.transform(raw_train["X"][b]))
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete OOF expert matrix")
    stage_train = dict(train, X=np.column_stack((train["X"], oof)))
    stage_val = dict(val, X=np.column_stack((val["X"], mt._expert_matrix(
        fitted["xgb_independent"], fitted["xgb_shared"], val["X"]))))
    if stage_train["X"].shape[1] != width + n_experts or stage_val["X"].shape[1] != width + n_experts:
        raise ValueError(f"Binder must receive input features plus {n_experts} expert predictions")
    return stage_train, stage_val, oof


def transformed(train, val, columns):
    full = Asinh(columns).fit(train["X"])
    names = full.names(train["feature_names"])
    raw = {k: v for k, v in train.items() if k != "asinh_columns"}
    tr = dict(raw, X=full.transform(train["X"]), feature_names=names)
    va = dict({k: v for k, v in val.items() if k != "asinh_columns"}, X=full.transform(val["X"]), feature_names=names)
    return full, raw, tr, va


def fit_set(train, val, out, seeds, jobs):
    columns = train["asinh_columns"]
    full, raw, tr, va = transformed(train, val, columns)
    folds = []
    original = mt.expert_stage
    mt.expert_stage = lambda t, v, fitted, j: fold_local_stage(raw, t, v, fitted, j, columns, folds)
    try:
        seconds = ife.fit_set(tr, va, out, seeds, jobs)
    finally:
        mt.expert_stage = original
    atomic_write_json(out / "asinh.json", json.loads(json.dumps(dict(
        rule="asinh(x / a), a = median |x| over finite fitting rows (1 if zero or unavailable)",
        full_train=full.summary(train["feature_names"]), oof_folds=folds), default=float)))
    return seconds
