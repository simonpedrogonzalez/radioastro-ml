"""Extract the polar feature table shared by docs/radii_ablation_plan.md and docs/radial_fourier_plan.md.

  python -m scripts.features.extract_polar_features --run runs/dataset-v2-matched-train --output runs/polar-ablations-v1/train.npz --jobs 8
  python -m scripts.features.extract_polar_features --run runs/dataset-v2-matched-val --output runs/polar-ablations-v1/val.npz --jobs 8
  # real-data preflight figure (training examples chosen by mask before looking at any validation error)
  python -m scripts.features.extract_polar_features --run runs/dataset-v2-matched-train --preview runs/polar-ablations-v1/preview.png

Each case is read once (load_case: C convolved once, s, stored rho); the geometry is reproduced from the reference
beam and catalogue position and checked against the stored rho. Checks per case: legacy radial columns equal the
generalized beam/legacy profile, eC recomputed from C equals the stored eC. Work is grouped by source (bounded
geometry caches) and the original row order restored by case id. The sidecar <output>.json holds missing counts,
r_full per source and the frozen-tolerance sampling check (first case of every source); the ablation runner refuses
tables whose sampling check failed or whose hashes/code differ.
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

from scripts.features import polar_geometry as pg, radial_fourier as rf, radial_variants as rv
from scripts.features.extract import file_sha256, save
from scripts.features.planes import load_case

warnings.filterwarnings("ignore", category=FITSFixedWarning)
ROOT = Path(__file__).resolve().parents[2]
FEATURE_VERSION = 1
NAMES = (*rv.NAMES, *rf.NAMES)
CODE_FILES = ("scripts/features/extract_polar_features.py", "scripts/features/polar_geometry.py",
              "scripts/features/radial_variants.py", "scripts/features/radial_fourier.py", "scripts/features/radial.py",
              "scripts/features/planes.py", "scripts/clean_recovery_noise_sweep.py")   # convolve_model


def code_sha256():
    return {f: file_sha256(ROOT / f) for f in CODE_FILES}


def case_inputs(run, case_id, prepared):
    run = Path(run)
    record = json.loads((run / "cases" / case_id / "case.json").read_text())
    planes = load_case(run, record["products"], prepared, psf=True)
    ref = json.loads((run / Path(prepared["reference_masks"]).parent / "reference.json").read_text())
    geos = pg.case_geometries(planes, (ref["ra_rad"], ref["dec_rad"]), prepared["reference_beam"])
    return planes, geos


def _one(job):
    run, case_id, prepared, check = job
    planes, geos = case_inputs(run, case_id, prepared)
    values = rv.features(planes, geos)
    rv.legacy_check(values)
    harmonics = rf.features(planes, geos)
    values.update(harmonics)
    sampling = rf.sampling_check(planes, geos, harmonics) if check else None
    return np.asarray([values[n] for n in NAMES], float), planes["eC"], sampling


def extract(run, split=None, jobs=1):
    run = Path(run)
    plan = json.loads((run / "plan.json").read_text())
    split = split or plan["split"]
    npz = run / f"{split}.npz"
    with np.load(npz, allow_pickle=False) as z:
        data = {k: z[k] for k in ("case_ids", "row_ids", "source_ids", "eC", "mask")}
    prepared = {p["id"]: p for p in plan["prepared_sources"]}
    sources = data["source_ids"].astype(str)
    order = np.argsort(sources, kind="stable")                     # grouped by source
    first = {s: i for i, s in reversed(list(enumerate(sources)))}
    work = [(str(run), str(data["case_ids"][i]), prepared[sources[i]], first[sources[i]] == i) for i in order]
    start = time.time()
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(_one, work, chunksize=8))
    else:
        results = [_one(w) for w in work]
    back = np.empty(len(order), int)
    back[order] = np.arange(len(order))
    results = [results[k] for k in back]                           # original row order
    X = np.stack([r[0] for r in results])
    eC = np.asarray([r[1] for r in results])
    np.testing.assert_allclose(eC, data["eC"], rtol=1e-9, atol=0, err_msg="eC recomputed from C differs from the stored eC")
    if np.isinf(X).any():
        raise ValueError("Infinite polar feature values: " + ", ".join(np.asarray(NAMES)[np.isinf(X).any(0)][:5]))
    col = {n: j for j, n in enumerate(NAMES)}
    sampling = {sources[i]: results[i][2] for i in first.values()}
    code = code_sha256()
    table = dict(case_ids=data["case_ids"], row_ids=data["row_ids"], names=np.asarray(NAMES), X=X,
                 split=np.asarray(split), split_npz_sha256=np.asarray(file_sha256(npz)),
                 plan_sha256=np.asarray(file_sha256(run / "plan.json")),
                 code_sha256=np.asarray(json.dumps(code, sort_keys=True)), feature_version=np.asarray(FEATURE_VERSION),
                 run=np.asarray(str(run)))
    info = dict(run=str(run), split=split, rows=len(X), seconds=round(time.time() - start, 1), code_sha256=code,
                feature_version=FEATURE_VERSION,
                nan_counts={n: int(c) for n, c in zip(NAMES, np.isnan(X).sum(0)) if c},
                r_full={s: {g: float(X[i, col[f"polar.{g}.r_full"]]) for g in pg.GEOMETRIES} for s, i in first.items()},
                sampling_check=dict(passed=all(v["passed"] for v in sampling.values()), sources=sampling))
    return table, info


# ---------------------------------------------------------------- real-data preflight figure

EXAMPLE_MASKS = ((0, "control"), (3, "gain only"), (4, "noise only"), (7, "gain + noise"))


def reconstruct(values, geo, ch, g):
    """mu_j + sum over kept orders of a cos + b sin at every pixel of an available ring (NaN elsewhere)."""
    out = np.full(geo["r"].shape, np.nan)
    for j, (lo, hi) in enumerate(zip(rf.EDGES[ch][:-1], rf.EDGES[ch][1:])):
        base = f"radial_fourier.{g}.{ch}.r{j}"
        if not values[base + ".valid"]:
            continue
        hi = geo["r_full"] if hi is None else min(hi, geo["r_full"])
        m = (geo["r"] >= lo) & (geo["r"] < hi)
        f = np.full(m.sum(), values[base + ".mu"])
        for k in range(1, rf.MAX_ORDER + 1):
            a, b = values[f"radial_fourier.{g}.{ch}.r{j}.m{k}.a"], values[f"radial_fourier.{g}.{ch}.r{j}.m{k}.b"]
            if np.isfinite(a):
                f = f + a * np.cos(k * geo["theta"][m]) + b * np.sin(k * geo["theta"][m])
        out[m] = f
    return out


def preview(run, output, n_sources=3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run = Path(run)
    plan = json.loads((run / "plan.json").read_text())
    with np.load(run / f"{plan['split']}.npz", allow_pickle=False) as z:
        cases, sources, masks = z["case_ids"].astype(str), z["source_ids"].astype(str), z["mask"].astype(int)
    prepared = {p["id"]: p for p in plan["prepared_sources"]}
    picks = [(s, lab, next(c for c, ss, mm in zip(cases, sources, masks) if ss == s and mm == m))
             for s in sorted(set(sources))[:n_sources] for m, lab in EXAMPLE_MASKS if np.any((sources == s) & (masks == m))]
    fig, axes = plt.subplots(len(picks), 5, figsize=(17, 3.4 * len(picks)), squeeze=False)
    for row, (s, lab, case) in enumerate(picks):
        planes, geos = case_inputs(run, case, prepared[s])
        values = {**rv.features(planes, geos), **rf.features(planes, geos)}
        geo, pgeo = geos["beam"], geos["psf.beam"]
        cell = np.full(geo["r"].shape, np.nan)                       # R K=8 cell energy map (contrast scale)
        for j, (lo, hi) in enumerate(rv.ANGULAR["R"]):
            hi = geo["r_full"] if hi is None else hi
            m = geo["valid"] & (geo["r"] >= lo) & (geo["r"] < hi)
            sec = np.minimum((geo["theta"][m] // (np.pi / 4)).astype(int), 7)
            e = [sum(values[f"polar_cell.beam.R.a{j}.k8.{i}.{x}"] for x in ("pos_ms", "neg_ms")) for i in range(8)]
            cell[m] = np.asarray(e)[sec] / values["radial.R.field_ms"]
        rec = reconstruct(values, geo, "R", "beam")
        panels = ((planes["C"], "C / s", geo, rv.EDGES["C"]["legacy"]), (planes["R"], "R / s", geo, rv.EDGES["R"]["legacy"]),
                  (cell, "R K=8 cell energy / field", geo, None), (rec, "R harmonic reconstruction (rings)", geo, None),
                  (rf.psf_plane(planes["psf"]), "PSF / max", pgeo, rv.EDGES["R"]["legacy"]))
        for col, (img, title, gg, edges) in enumerate(panels):
            ax = axes[row, col]
            lim = np.nanpercentile(np.abs(img), 99.5) or 1
            ax.imshow(img, origin="lower", cmap="RdBu_r" if col != 2 else "viridis", vmin=-lim if col != 2 else 0, vmax=lim)
            for r in [e for e in (edges or ()) if 0 < e < np.inf] + [gg["r_full"]]:
                ax.contour(gg["r"], levels=[r], colors="k" if r != gg["r_full"] else "m", linewidths=.6)
            c = gg["centre"]
            half = min(64, img.shape[0] // 2)
            ax.set(xlim=(c[0] - half, c[0] + half), ylim=(c[1] - half, c[1] + half), xticks=[], yticks=[])
            ax.set_title(f"{s} · {lab}\n{title}" if col == 0 else title, fontsize=9)
    fig.suptitle("Polar features, training examples (beam geometry). Black: radial edges; magenta: r_full", fontsize=11)
    fig.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=90)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="verified matched v2 dataset folder (plan.json, <split>.npz, cases/)")
    ap.add_argument("--split", help="default: the plan's split")
    ap.add_argument("--output", help="table .npz (fresh path)")
    ap.add_argument("--preview", help="write the preflight figure (PNG) instead of a table")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    if a.preview:
        preview(a.run, a.preview)
        print("POLAR PREVIEW", a.preview, flush=True)
        return
    if not a.output or Path(a.output).exists():
        raise SystemExit("--output is required and must not exist")
    table, info = extract(a.run, a.split, a.jobs)
    save(table, a.output)
    Path(str(a.output) + ".json").write_text(json.dumps(info, indent=1))
    print("POLAR FEATURES", a.output, json.dumps({k: info[k] for k in ("rows", "seconds")}),
          "sampling check", "PASS" if info["sampling_check"]["passed"] else "FAIL", flush=True)
    if not info["sampling_check"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
