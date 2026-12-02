"""Extract the §11.2 peak-component table (scripts/features/fourier_peaks.py) for one verified matched v2 run.

  python -m scripts.features.extract_fourier_peaks --run runs/dataset-v2-matched-train --output runs/fft-ablations-v1/peaks_train.npz --jobs 8
  python -m scripts.features.extract_fourier_peaks --run runs/dataset-v2-matched-val --output runs/fft-ablations-v1/peaks_val.npz --jobs 8

A separate table, so the completed variant tables and every fit tied to their code hash stay valid. Rows follow
<split>.npz; hashes of <split>.npz, plan.json and the feature code are stored as in extract_fourier_variants. Per case:
|U|² equals the unrephased power share at every selected peak, and eC recomputed from C equals the stored eC.
The ablation runner also checks that the selected peaks are those behind the variant table's peak.k* columns.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.wcs import FITSFixedWarning

from scripts.features import fourier_peaks as fp, polar_geometry as pg
from scripts.features.extract import file_sha256, save
from scripts.features.planes import load_case

warnings.filterwarnings("ignore", category=FITSFixedWarning)
ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = ("scripts/features/fourier_peaks.py", "scripts/features/fourier_variants.py", "scripts/features/fourier.py",
              "scripts/report_fourier_toy.py", "scripts/features/planes.py", "scripts/features/polar_geometry.py")


def code_sha256():
    return {f: file_sha256(ROOT / f) for f in CODE_FILES}


def _one(job):
    run, case_id, prepared = job
    record = json.loads((Path(run) / "cases" / case_id / "case.json").read_text())
    planes = load_case(run, record["products"], prepared, psf=False)
    ref = json.loads((Path(run) / Path(prepared["reference_masks"]).parent / "reference.json").read_text())
    centre = pg.sky_centre(planes["header"], ref["ra_rad"], ref["dec_rad"])
    values = fp.features(planes, centre)
    return np.asarray([values[n] for n in fp.NAMES], float), planes["eC"]


def extract(run, split=None, jobs=1):
    run = Path(run)
    plan = json.loads((run / "plan.json").read_text())
    split = split or plan["split"]
    npz = run / f"{split}.npz"
    with np.load(npz, allow_pickle=False) as z:
        data = {k: z[k] for k in ("case_ids", "row_ids", "source_ids", "eC")}
    prepared = {p["id"]: p for p in plan["prepared_sources"]}
    work = [(str(run), str(c), prepared[str(s)]) for c, s in zip(data["case_ids"], data["source_ids"])]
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
        raise ValueError("Infinite peak-component values")
    code = code_sha256()
    table = dict(case_ids=data["case_ids"], row_ids=data["row_ids"], names=np.asarray(fp.NAMES), X=X,
                 split=np.asarray(split), split_npz_sha256=np.asarray(file_sha256(npz)),
                 plan_sha256=np.asarray(file_sha256(run / "plan.json")),
                 code_sha256=np.asarray(json.dumps(code, sort_keys=True)), feature_version=np.asarray(fp.FEATURE_VERSION),
                 run=np.asarray(str(run)))
    col = {n: j for j, n in enumerate(fp.NAMES)}
    info = dict(run=str(run), split=split, rows=len(X), seconds=round(time.time() - start, 1), code_sha256=code,
                feature_version=fp.FEATURE_VERSION,
                nan_counts={n: int(c) for n, c in zip(fp.NAMES, np.isnan(X).sum(0)) if c},
                available_peaks={ch: np.bincount(X[:, [col[f"pk.{ch}.avail{j}"] for j in range(1, fp.N_PEAKS + 1)]]
                                                 .sum(1).astype(int), minlength=fp.N_PEAKS + 1).tolist()
                                 for ch in fp.CHANNELS})
    return table, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="verified matched v2 dataset folder (plan.json, <split>.npz, cases/)")
    ap.add_argument("--split", help="default: the plan's split")
    ap.add_argument("--output", required=True)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    if Path(a.output).exists():
        raise SystemExit(f"{a.output} exists; use a fresh output path")
    table, info = extract(a.run, a.split, a.jobs)
    save(table, a.output)
    Path(str(a.output) + ".json").write_text(json.dumps(info, indent=1))
    print("FOURIER PEAKS", a.output, json.dumps({k: info[k] for k in ("rows", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
