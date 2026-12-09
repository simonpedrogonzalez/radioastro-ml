"""Extract the CLEAN-model (C) amplitude/phase table (scripts/features/fourier_phase_c.py) for one verified matched v2 run.

  python -m scripts.features.extract_fourier_phase_c --run runs/dataset-v2-matched-train --output runs/fft-global-ablation-v220/tables/v2/phasec_train.npz --jobs 8

A separate, separately versioned table (its own code hash), parallel to extract_fourier_phase (whose case loading it
reuses). Rows follow <split>.npz; the table stores hashes of <split>.npz, plan.json and the feature code; the loader
checks ph.C.diag.P.* against the variant table's C.base.S.* (same cells and ranking) and that zero spectra agree.
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from scripts.features import extract_fourier_phase as xph, fourier_phase_c as fpc
from scripts.features.extract import file_sha256, save

ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = ("scripts/features/fourier_phase_c.py", "scripts/features/extract_fourier_phase_c.py",
              *xph.CODE_FILES)


def code_sha256():
    return {f: file_sha256(ROOT / f) for f in CODE_FILES}


def _one(job):
    planes, centre = xph._load(*job)
    values = fpc.features(planes, centre)
    return np.asarray([values[n] for n in fpc.NAMES], float), planes["eC"]


def extract(run, split=None, jobs=1):
    run = Path(run)
    split, npz, data, work = xph._work(run, split)
    start = time.time()
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(_one, work, chunksize=8))
    else:
        results = [_one(w) for w in work]
    X = np.stack([r[0] for r in results])
    np.testing.assert_allclose([r[1] for r in results], data["eC"], rtol=1e-9, atol=0,
                               err_msg="eC recomputed from C differs from the stored eC")
    if np.isinf(X).any():
        raise ValueError("Infinite C phase-table values")
    code = code_sha256()
    table = dict(case_ids=data["case_ids"], row_ids=data["row_ids"], names=np.asarray(fpc.NAMES), X=X,
                 split=np.asarray(split), split_npz_sha256=np.asarray(file_sha256(npz)),
                 plan_sha256=np.asarray(file_sha256(run / "plan.json")),
                 code_sha256=np.asarray(json.dumps(code, sort_keys=True)), feature_version=np.asarray(fpc.FEATURE_VERSION),
                 run=np.asarray(str(run)))
    col = {n: j for j, n in enumerate(fpc.NAMES)}
    q = lambda n: [float(v) for v in np.nanquantile(X[:, col[n]], [0, .05, .5, .95, 1])] if np.isfinite(X[:, col[n]]).any() else None
    info = dict(run=str(run), split=split, rows=len(X), seconds=round(time.time() - start, 1), code_sha256=code,
                feature_version=fpc.FEATURE_VERSION, zero_spectra=int(np.nansum(X[:, col["ph.C.zero"]])),
                nan_counts={n: int(c) for n, c in zip(fpc.NAMES, np.isnan(X).sum(0)) if c},
                quantiles={n: q(n) for n in (*fpc.MOMENTS, "ph.C.diag.nyquist_amp_frac", "ph.C.A.k1", "ph.C.A.p1")})
    return table, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--split")
    ap.add_argument("--output", required=True, help="table path (.npz); must not exist")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    if Path(a.output).exists():
        raise SystemExit(f"{a.output} exists; use a fresh output path")
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    table, info = extract(a.run, a.split, a.jobs)
    save(table, a.output)
    Path(str(a.output) + ".json").write_text(json.dumps(info, indent=1))
    print("FOURIER PHASE C", a.output, json.dumps({k: info[k] for k in ("rows", "seconds", "zero_spectra")}), flush=True)


if __name__ == "__main__":
    main()
