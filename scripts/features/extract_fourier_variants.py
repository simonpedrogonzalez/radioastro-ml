"""Extract the Fourier-variant table (docs/fft_ablation_plan.md §2) for one verified matched v2 run.

  python -m scripts.features.extract_fourier_variants --run runs/dataset-v2-matched-train \
    --output runs/fft-ablations-v1/train.npz --jobs 8

Rows follow <split>.npz (case_ids, row_ids), like scripts.features.extract. Per case the base/q columns are checked
against the legacy scripts/features/fourier.py values (exact equality) and eC recomputed from C must reproduce the
stored eC. The table stores the sha256 of <split>.npz, plan.json and the feature code; the ablation runner refuses
a table whose hashes do not match. A sidecar <output>.json holds the diagnostics (missing counts, floor use, peak
counts, PSF denominator quantiles) shown in the report.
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

from scripts.features import fourier, fourier_variants as fv
from scripts.features.extract import file_sha256, save
from scripts.features.planes import load_case

warnings.filterwarnings("ignore", category=FITSFixedWarning)
ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = ("scripts/features/fourier_variants.py", "scripts/features/fourier.py", "scripts/features/planes.py")


def code_sha256():
    return {f: file_sha256(ROOT / f) for f in CODE_FILES}


def _one(job):
    run, case_id, prepared = job
    record = json.loads((Path(run) / "cases" / case_id / "case.json").read_text())
    planes = load_case(run, record["products"], prepared, psf=True)
    values = fv.variants(planes)
    fv.legacy_check(values, fourier.fourier(planes)[0])
    return np.asarray([values[n] for n in fv.NAMES], float), planes["eC"]


def _quantiles(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return dict(zip(("min", "p05", "p50", "p95", "max"), map(float, np.quantile(x, [0, .05, .5, .95, 1]))))


def diagnostics(X, mask):
    """Missing counts per column, and the distributions of the diagnostic columns (controls vs all rows)."""
    col = {n: j for j, n in enumerate(fv.NAMES)}
    info = dict(nan_counts={n: int(c) for n, c in zip(fv.NAMES, np.isnan(X).sum(0)) if c}, distributions={})
    diag = [n for n in fv.NAMES if n.startswith("diag.") or n.split(".", 2)[2] in fv.DIAGNOSTIC_KEYS]
    for n in diag:
        info["distributions"][n] = dict(all=_quantiles(X[:, col[n]]), controls=_quantiles(X[mask == 0, col[n]]))
    return info


def extract(run, split=None, jobs=1):
    run = Path(run)
    plan = json.loads((run / "plan.json").read_text())
    split = split or plan["split"]
    npz = run / f"{split}.npz"
    with np.load(npz, allow_pickle=False) as z:
        data = {k: z[k] for k in ("case_ids", "row_ids", "source_ids", "eC", "mask")}
    prepared = {p["id"]: p for p in plan["prepared_sources"]}
    work = [(str(run), str(c), prepared[str(s)]) for c, s in zip(data["case_ids"], data["source_ids"])]
    start = time.time()
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(_one, work, chunksize=8))
    else:
        results = [_one(w) for w in work]
    X = np.stack([r[0] for r in results])
    eC = np.asarray([r[1] for r in results])
    np.testing.assert_allclose(eC, data["eC"], rtol=1e-9, atol=0, err_msg="eC recomputed from C differs from the stored eC")
    if np.isinf(X).any():
        raise ValueError("Infinite Fourier-variant values: " + ", ".join(np.asarray(fv.NAMES)[np.isinf(X).any(0)][:5]))
    code = code_sha256()
    table = dict(case_ids=data["case_ids"], row_ids=data["row_ids"], names=np.asarray(fv.NAMES), X=X,
                 split=np.asarray(split), split_npz_sha256=np.asarray(file_sha256(npz)),
                 plan_sha256=np.asarray(file_sha256(run / "plan.json")),
                 code_sha256=np.asarray(json.dumps(code, sort_keys=True)), feature_version=np.asarray(fv.FEATURE_VERSION),
                 run=np.asarray(str(run)))
    info = dict(run=str(run), split=split, rows=len(X), seconds=round(time.time() - start, 1), code_sha256=code,
                feature_version=fv.FEATURE_VERSION,
                **diagnostics(X, data["mask"].astype(int)))
    return table, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="verified matched v2 dataset folder (plan.json, <split>.npz, cases/)")
    ap.add_argument("--split", help="default: the plan's split")
    ap.add_argument("--output", required=True)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, help="first N rows only (timing smoke; the table is then incomplete)")
    a = ap.parse_args(argv)
    if Path(a.output).exists():
        raise SystemExit(f"{a.output} exists; use a fresh output path")
    if a.limit:
        start = time.time()
        run = Path(a.run)
        plan = json.loads((run / "plan.json").read_text())
        with np.load(run / f"{a.split or plan['split']}.npz", allow_pickle=False) as z:
            cases, sources = z["case_ids"][:a.limit], z["source_ids"][:a.limit]
        prepared = {p["id"]: p for p in plan["prepared_sources"]}
        for c, s in zip(cases, sources):
            _one((str(run), str(c), prepared[str(s)]))
        per = (time.time() - start) / len(cases)
        print(f"TIMING {len(cases)} cases, {per:.3f} s/case serial (legacy check passed); nothing written", flush=True)
        return
    table, info = extract(a.run, a.split, a.jobs)
    save(table, a.output)
    Path(str(a.output) + ".json").write_text(json.dumps(info, indent=1))
    print("FOURIER VARIANTS", a.output, json.dumps({k: info[k] for k in ("rows", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
