"""Ordinary-RMS twin of the 13 scaled-MAD columns of the 22 base features (all22), from the saved images of one
verified matched v2 run (Week 14 follow-up 3; proposed in the Week 12 update 2026-11-18).

Same images, regions and formulas as scripts/dataset_v2_matched_extract.py / ml.logreg, with the scale
sigma = 1.4826 MAD replaced by the ordinary RMS sqrt(mean(x^2)) of the same pixels (scripts/imaging/metrics.py
rms_jy_per_beam, no mean subtraction):
  residual  dynamic range (restored peak / scale), scale, peak|x| / scale, p99.5|x| / scale   (support residual mask)
            log1p(mean even^2 / scale^2), log1p(mean odd^2 / scale^2)                       (annulus 32 <= r < 72 px)
            sigma_sNA_units = scale / sigma_NA
  dirty     the same four QA columns (support dirty mask) and the two parity columns.
The other 9 columns (sigma_NA, model fluxes, CLEAN iterations, nonzero pixels) do not use MAD and are unchanged.
Gate: the scaled-MAD versions are recomputed from the same images and must reproduce the stored <split>.npz
columns (rtol 1e-5), so the RMS columns are known to come from the right pixels.

  python -m scripts.features.extract_old22_rms --run runs/dataset-v2-matched-train --output runs/week14-followups-v220/tables/v2/old22rms_train.npz --jobs 8
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits

from scripts.features.extract import file_sha256, save

ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = ("scripts/features/extract_old22_rms.py", "scripts/dataset_v2_matched_extract.py", "ml/logreg.py",
              "ml/nn_common.py", "scripts/imaging/metrics.py")
# stored scaled-MAD column -> its ordinary-RMS twin
RMS_OF = {"metrics.dynamic_range_scaled_mad": "metrics.dynamic_range_rms",
          "metrics.residual.scaled_mad_jy_per_beam": "metrics.residual.rms_jy_per_beam",
          "metrics.residual.peak_over_scaled_mad": "metrics.residual.peak_over_rms",
          "metrics.residual.p99_5_over_scaled_mad": "metrics.residual.p99_5_over_rms",
          "log1p_even_energy_over_mad2": "log1p_even_energy_over_rms2",
          "log1p_odd_energy_over_mad2": "log1p_odd_energy_over_rms2",
          "sigma_sNA_units": "sigma_sNA_units_rms",
          "dirty.dynamic_range_scaled_mad": "dirty.dynamic_range_rms",
          "dirty.scaled_mad_jy_per_beam": "dirty.rms_jy_per_beam",
          "dirty.peak_over_scaled_mad": "dirty.peak_over_rms",
          "dirty.p99_5_over_scaled_mad": "dirty.p99_5_over_rms",
          "dirty.log1p_even_energy_over_mad2": "dirty.log1p_even_energy_over_rms2",
          "dirty.log1p_odd_energy_over_mad2": "dirty.log1p_odd_energy_over_rms2"}
MAD_NAMES = tuple(RMS_OF)
NAMES = tuple(RMS_OF.values())


def code_sha256():
    return {f: file_sha256(ROOT / f) for f in CODE_FILES}


def rms(x):
    return float(np.sqrt(np.mean(np.square(np.asarray(x, np.float64)))))


def qa4_rms(image, valid, peak_image, peak_valid):
    """image_qa4 with scale = ordinary RMS of the selected pixels."""
    x = image[valid & np.isfinite(image)]
    scale = rms(x)
    peak = float(np.max(peak_image[peak_valid & np.isfinite(peak_image)]))
    a = np.abs(x)
    r = lambda v: v / scale if math.isfinite(scale) and scale > 0 else float("nan")
    return [r(peak), scale, r(float(np.max(a))), r(float(np.percentile(a, 99.5)))]


def parity_rms(image):
    """ml.logreg._parity_residual with the annulus scale = ordinary RMS (same float32 plane and components)."""
    import torch
    from ml.logreg import _ANNULUS
    from ml.nn_common import parity_channels
    t = torch.from_numpy(np.asarray(image, dtype=np.float32))
    scale = rms(t.numpy()[_ANNULUS])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Annulus has nonpositive/nonfinite RMS")
    comp = parity_channels(t)[:, 1:, 1:].double() / scale
    return [float(v) for v in np.log1p(comp.square().mean((-2, -1)).numpy())]


def _one(job):
    from scripts.dataset_v2_matched_extract import image_qa4, parity2
    run, case_id, sigma_na = job
    run = Path(run)
    products = json.loads((run / "cases" / case_id / "case.json").read_text())["products"]

    def plane(key):
        with fits.open(run / products[key], memmap=False) as h:
            return np.asarray(np.squeeze(h[0].data), dtype=np.float64), h[0].header.copy()

    residual, header = plane("residual")
    clean, _ = plane("clean")
    dirty, _ = plane("dirty")
    with np.load(run / products["support"], allow_pickle=False) as s:
        m = {k: np.asarray(s[f"{k}_mask"], bool) for k in ("dirty", "clean", "residual")}
    mad = (image_qa4(residual, m["residual"], clean, m["clean"], header) + parity2(residual))
    mad += [mad[1] / sigma_na] + image_qa4(dirty, m["dirty"], dirty, m["dirty"], header) + parity2(dirty)
    r = qa4_rms(residual, m["residual"], clean, m["clean"]) + parity_rms(residual)
    r += [r[1] / sigma_na] + qa4_rms(dirty, m["dirty"], dirty, m["dirty"]) + parity_rms(dirty)
    return np.asarray(r, float), np.asarray(mad, float)


def extract(run, split=None, jobs=1, shard=0, num_shards=1):
    run = Path(run)
    plan = json.loads((run / "plan.json").read_text())
    split = split or plan["split"]
    npz = run / f"{split}.npz"
    with np.load(npz, allow_pickle=False) as z:
        names = list(map(str, z["feature_names"]))
        stored = z["X"][:, [names.index(n) for n in MAD_NAMES]]
        sigma_na = z["X"][:, names.index("sigma_NA")]
        case_ids, row_ids = z["case_ids"], z["row_ids"]
    part = np.array_split(np.arange(len(case_ids)), num_shards)[shard]          # contiguous rows of this shard
    stored, sigma_na, case_ids, row_ids = stored[part], sigma_na[part], case_ids[part], row_ids[part]
    work = [(str(run), str(c), float(s)) for c, s in zip(case_ids, sigma_na)]
    start = time.time()
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(_one, work, chunksize=8))
    else:
        results = [_one(w) for w in work]
    X = np.stack([r[0] for r in results])
    M = np.stack([r[1] for r in results])
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs(M - stored) / np.abs(stored)
    worst = {n: float(np.nanmax(rel[:, j])) for j, n in enumerate(MAD_NAMES)}
    np.testing.assert_allclose(M, stored, rtol=1e-5, atol=0, err_msg="recomputed scaled-MAD columns differ from the stored ones")
    if not np.isfinite(X).all():
        raise ValueError(f"Nonfinite RMS columns in {int((~np.isfinite(X)).any(1).sum())} rows")
    code = code_sha256()
    table = dict(case_ids=case_ids, row_ids=row_ids, names=np.asarray(NAMES), replaces=np.asarray(MAD_NAMES), X=X,
                 split=np.asarray(split), split_npz_sha256=np.asarray(file_sha256(npz)),
                 plan_sha256=np.asarray(file_sha256(run / "plan.json")),
                 code_sha256=np.asarray(json.dumps(code, sort_keys=True)), run=np.asarray(str(run)))
    ratio = {n: [float(v) for v in np.quantile(X[:, j] / stored[:, j], [.05, .5, .95])] for j, n in enumerate(MAD_NAMES)
             if "scaled_mad_jy" in n}
    info = dict(run=str(run), split=split, rows=len(X), seconds=round(time.time() - start, 1), code_sha256=code,
                gate_max_rel_diff=worst, rms_over_mad_5_50_95=ratio)
    return table, info


def merge(run, split, shards, output):
    """Join the contiguous shard tables (in order) into one table; rows must equal <split>.npz."""
    run = Path(run)
    T = [dict(np.load(f, allow_pickle=False)) for f in shards]
    with np.load(run / f"{split}.npz", allow_pickle=False) as z:
        rows = z["row_ids"]
    table = dict(T[0])
    for k in ("case_ids", "row_ids", "X"):
        table[k] = np.concatenate([t[k] for t in T])
    for k in ("names", "replaces", "split", "split_npz_sha256", "plan_sha256", "code_sha256", "run"):
        if any(not np.array_equal(t[k], T[0][k]) for t in T):
            raise SystemExit(f"shards disagree on {k}")
    if not np.array_equal(table["row_ids"], rows):
        raise SystemExit("merged rows differ from the split npz")
    save(table, output)
    infos = [json.loads(Path(str(f) + ".json").read_text()) for f in shards]
    info = dict(infos[0], rows=len(table["X"]), seconds=sum(i["seconds"] for i in infos), shards=[str(f) for f in shards],
                gate_max_rel_diff={k: max(i["gate_max_rel_diff"][k] for i in infos) for k in infos[0]["gate_max_rel_diff"]})
    info.pop("rms_over_mad_5_50_95", None)
    Path(str(output) + ".json").write_text(json.dumps(info, indent=1))
    print("OLD22 RMS merged", output, len(table["X"]), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split")
    ap.add_argument("--output", required=True, help="table path (.npz); must not exist")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--merge", nargs="+", help="shard tables to join (in order) into --output")
    a = ap.parse_args(argv)
    if Path(a.output).exists():
        raise SystemExit(f"{a.output} exists; use a fresh output path")
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    if a.merge:
        return merge(a.run, a.split or json.loads((Path(a.run) / "plan.json").read_text())["split"], a.merge, a.output)
    table, info = extract(a.run, a.split, a.jobs, a.shard, a.num_shards)
    save(table, a.output)
    Path(str(a.output) + ".json").write_text(json.dumps(info, indent=1))
    print("OLD22 RMS", a.output, json.dumps({k: info[k] for k in ("rows", "seconds", "rms_over_mad_5_50_95")}), flush=True)


if __name__ == "__main__":
    main()
