"""eC-only counterpart of the multitask xgb_mlp: same features, same stacking, a single target.

Tests whether multitask training (damage, presence and dirty outputs sharing the model) is what makes a
training set look good or bad on eC. Everything except the targets follows ml.multitask:

  expert   XGBoost regressor on eC / s (s = RMS of the training eC, as in multitask.scales), squared error,
           grid ml.regression.GRID, the setting with the lowest validation eC RMSE is kept;
  stage 2  MLP (64-64 ReLU, Adam 1e-3, batch 64, max 300 epochs, patience 20) on the input features plus the
           expert's eC prediction, out-of-fold (3-fold GroupKFold by source) for the training rows;
           early stopping on validation eC RMSE.

The expert is deterministic; the MLP is fitted once per --seed. Writes per seed
predictions_{train,val}_seed<S>.npz (row_ids, eC) and ec_only.json (selection, per-seed validation scores).

  bin/run ml python -m ml.ec_only --train runs/dataset-v2-matched-train --val runs/dataset-v2-matched-val \
      --output ml/runs/ec-only-v2-all22 --feature-view all22 --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.preprocessing import StandardScaler

from ml.multitask import FEATURE_VIEWS, load_split
from ml.regression import GRID
from scripts.preprocessing.schema import atomic_write_json


def rmse(p, y):
    return float(np.sqrt(np.mean((np.asarray(p) - y) ** 2)))


def fit_expert(x, y, params, jobs):
    import xgboost as xgb
    options = dict(tree_method="hist", objective="reg:squarederror", base_score=0, nthread=jobs, seed=42,
                   max_depth=params["max_depth"], eta=params["learning_rate"], reg_lambda=1)
    return xgb.train(options, xgb.DMatrix(x, label=y), num_boost_round=params["n_estimators"])


def predict_expert(model, x):
    import xgboost as xgb
    return np.asarray(model.predict(xgb.DMatrix(x)), float)


def select_expert(train, val, scale, jobs):
    candidates = []
    for params in ParameterGrid(GRID):
        model = fit_expert(train["X"], train["eC"] / scale, params, jobs)
        candidates.append(dict(params=params, val_rmse=rmse(scale * predict_expert(model, val["X"]), val["eC"]), model=model))
        print("expert", params, "val eC RMSE", round(candidates[-1]["val_rmse"], 5), flush=True)
    return min(candidates, key=lambda c: c["val_rmse"]), [{k: c[k] for k in ("params", "val_rmse")} for c in candidates]


def oof_expert(train, params, scale, jobs):
    groups = np.asarray(train["source_ids"])
    oof = np.full(len(train["X"]), np.nan)
    for a, b in GroupKFold(n_splits=3).split(train["X"], groups=groups):
        if set(groups[a]) & set(groups[b]):
            raise ValueError("OOF source leakage")
        oof[b] = predict_expert(fit_expert(train["X"][a], train["eC"][a] / scale, params, jobs), train["X"][b])
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete OOF expert predictions")
    return oof


def fit_mlp(x, y, val_x, val_y, scale, seed, max_epochs=300, patience=20):
    """Returns (scaled predictions for x, for val_x, best epoch); early stopping on validation eC RMSE."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    count = np.isfinite(x).sum(0)
    fill = np.divide(np.nansum(x, axis=0), count, out=np.zeros(x.shape[1]), where=count > 0)
    x, val_x = np.where(np.isnan(x), fill, x), np.where(np.isnan(val_x), fill, val_x)
    scaler = StandardScaler().fit(x)
    xx = torch.tensor(scaler.transform(x), dtype=torch.float32)
    vx = torch.tensor(scaler.transform(val_x), dtype=torch.float32)
    target = torch.tensor(y / scale, dtype=torch.float32)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    best, best_epoch, best_state, waiting = float("inf"), 0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in np.array_split(rng.permutation(len(x)), max(1, math.ceil(len(x) / 64))):
            optimizer.zero_grad()
            loss = (model(xx[batch])[:, 0] - target[batch]).square().mean()
            loss.backward(); optimizer.step()
        model.eval()
        with torch.no_grad():
            score = rmse(scale * model(vx)[:, 0].numpy(), val_y)
        if score < best - 1e-9:
            best, best_epoch, waiting = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waiting += 1
            if waiting >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return model(xx)[:, 0].numpy().astype(float), model(vx)[:, 0].numpy().astype(float), best_epoch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", type=Path, required=True, help="Run folder or v2.1 manifest (filters applied)")
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--feature-view", choices=FEATURE_VIEWS, default="all22")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        raise SystemExit(f"{a.output} exists and is not empty; use a fresh output folder")
    a.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    train, val = load_split(a.train, "train", a.feature_view), load_split(a.val, "val", a.feature_view)
    if set(train["source_ids"]) & set(val["source_ids"]):
        raise ValueError("Train/validation sources overlap")
    if not np.array_equal(train["feature_names"], val["feature_names"]):
        raise ValueError("Train/validation feature schemas differ")
    scale = max(1e-3, float(np.sqrt(np.mean(train["eC"] ** 2))))   # = multitask.scales eC entry
    best, candidates = select_expert(train, val, scale, a.jobs)
    print("Selected expert", best["params"], flush=True)
    oof = oof_expert(train, best["params"], scale, a.jobs)
    val_expert = predict_expert(best["model"], val["X"])
    stage_x, stage_val_x = np.column_stack((train["X"], oof)), np.column_stack((val["X"], val_expert))
    np.savez_compressed(a.output / "expert_predictions.npz", train_row_ids=train["row_ids"], val_row_ids=val["row_ids"],
                        train_oof_eC=scale * oof, val_eC=scale * val_expert)
    seeds = []
    for seed in a.seeds:
        tr, va, epoch = fit_mlp(stage_x, train["eC"], stage_val_x, val["eC"], scale, seed)
        for split, data, raw in (("train", train, tr), ("val", val, va)):
            np.savez_compressed(a.output / f"predictions_{split}_seed{seed}.npz", row_ids=data["row_ids"], eC=scale * raw)
        seeds.append(dict(seed=seed, best_epoch=epoch, train_rmse=rmse(scale * tr, train["eC"]),
                          val_rmse=rmse(scale * va, val["eC"]),
                          val_r2=float(1 - np.sum((scale * va - val["eC"]) ** 2) / np.sum((val["eC"] - val["eC"].mean()) ** 2))))
        print("seed", seeds[-1], flush=True)
    atomic_write_json(a.output / "ec_only.json", dict(
        model="eC-only xgb_mlp (XGB eC expert, OOF-stacked into an MLP)", train=str(a.train), val=str(a.val),
        feature_view=a.feature_view, features=list(map(str, train["feature_names"])), train_rows=len(train["eC"]),
        val_rows=len(val["eC"]), eC_scale=scale, expert=dict(params=best["params"], val_rmse=best["val_rmse"],
                                                             candidates=candidates),
        seeds=seeds, seconds=round(time.time() - started, 1)))
    print(f"Done in {time.time() - started:.0f} s: {a.output}")


if __name__ == "__main__":
    main()
