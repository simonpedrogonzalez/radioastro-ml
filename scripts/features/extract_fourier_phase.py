"""Extract the §12 residual amplitude/phase table (scripts/features/fourier_phase.py) for one verified matched v2 run.

  python -m scripts.features.extract_fourier_phase --run runs/dataset-v2-matched-train --output runs/fft-ablations-v1/phase_train.npz --jobs 8
  python -m scripts.features.extract_fourier_phase --run runs/dataset-v2-matched-val --output runs/fft-ablations-v1/phase_val.npz --jobs 8
  python -m scripts.features.extract_fourier_phase --run runs/dataset-v2-matched-train --preview runs/fft-ablations-v1/phase_preview.png

A separate, separately versioned table, so the variant/peak tables and every fit tied to their code hashes stay
valid. Rows follow <split>.npz; hashes of <split>.npz, plan.json and the feature code are stored as in
extract_fourier_peaks. The ablation runner checks that ph.R.diag.P.* equals the variant table's R.base.S.* (same
cells and ranking as R0) and that zero spectra agree. The preview is display only (ideal phase table, the analytic
δ = 30° point-source example, amplitude-weighted phase histograms of a few training cases); it establishes no gain.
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

from scripts.features import fourier_phase as fph, polar_geometry as pg
from scripts.features.extract import file_sha256, save
from scripts.features.planes import load_case

warnings.filterwarnings("ignore", category=FITSFixedWarning)
ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = ("scripts/features/fourier_phase.py", "scripts/features/fourier_peaks.py", "scripts/features/fourier.py",
              "scripts/report_fourier_toy.py", "scripts/features/planes.py", "scripts/features/polar_geometry.py")
# Ideal residual phases (plan §12.1 table) and the analytic constant-phase-error example ΔV = S(e^{±iδ} − 1).
IDEAL = (("0° or 180°: real", (0., np.pi)), ("near ±90°: small phase error", (np.pi / 2, -np.pi / 2)),
         ("±135°: 90° antenna error", (3 * np.pi / 4, -3 * np.pi / 4)), ("0° and 90° mixed", (0., np.pi, np.pi / 2, -np.pi / 2)))
DELTA = np.radians(30.)


def code_sha256():
    return {f: file_sha256(ROOT / f) for f in CODE_FILES}


def _load(run, case_id, prepared):
    record = json.loads((Path(run) / "cases" / case_id / "case.json").read_text())
    planes = load_case(run, record["products"], prepared, psf=False)
    ref = json.loads((Path(run) / Path(prepared["reference_masks"]).parent / "reference.json").read_text())
    return planes, pg.sky_centre(planes["header"], ref["ra_rad"], ref["dec_rad"])


def _one(job):
    planes, centre = _load(*job)
    values = fph.features(planes, centre)
    return np.asarray([values[n] for n in fph.NAMES], float), planes["eC"]


def _work(run, split):
    run = Path(run)
    plan = json.loads((run / "plan.json").read_text())
    split = split or plan["split"]
    npz = run / f"{split}.npz"
    with np.load(npz, allow_pickle=False) as z:
        data = {k: z[k] for k in ("case_ids", "row_ids", "source_ids", "eC")}
    prepared = {p["id"]: p for p in plan["prepared_sources"]}
    return split, npz, data, [(str(run), str(c), prepared[str(s)]) for c, s in zip(data["case_ids"], data["source_ids"])]


def extract(run, split=None, jobs=1):
    run = Path(run)
    split, npz, data, work = _work(run, split)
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
        raise ValueError("Infinite phase-table values")
    code = code_sha256()
    table = dict(case_ids=data["case_ids"], row_ids=data["row_ids"], names=np.asarray(fph.NAMES), X=X,
                 split=np.asarray(split), split_npz_sha256=np.asarray(file_sha256(npz)),
                 plan_sha256=np.asarray(file_sha256(run / "plan.json")),
                 code_sha256=np.asarray(json.dumps(code, sort_keys=True)), feature_version=np.asarray(fph.FEATURE_VERSION),
                 run=np.asarray(str(run)))
    col = {n: j for j, n in enumerate(fph.NAMES)}
    q = lambda n: [float(v) for v in np.nanquantile(X[:, col[n]], [0, .05, .5, .95, 1])] if np.isfinite(X[:, col[n]]).any() else None
    info = dict(run=str(run), split=split, rows=len(X), seconds=round(time.time() - start, 1), code_sha256=code,
                feature_version=fph.FEATURE_VERSION, zero_spectra=int(np.nansum(X[:, col["ph.R.zero"]])),
                nan_counts={n: int(c) for n, c in zip(fph.NAMES, np.isnan(X).sum(0)) if c},
                quantiles={n: q(n) for n in (*fph.MOMENTS, "ph.R.diag.nyquist_amp_frac", "ph.R.A.k1", "ph.R.A.p1")},
                convention=dict(origin="catalogue position (reference.json via polar_geometry.sky_centre), fractional pixels",
                                nyquist="NumPy f = -0.5; Nyquist phases are convention-dependent",
                                support="independent non-DC cells (R0), canonical Hermitian representative"))
    return table, info


def ideal_rows():
    """(label, M2, M4) for the ideal phase sets of the plan's table, plus the analytic δ = 30° example."""
    rows = [(label, *(round(v, 12) + 0. for v in fph.moments(np.exp(1j * np.asarray(ph))).values())) for label, ph in IDEAL]
    dv = np.exp(1j * np.array([DELTA, -DELTA])) - 1          # baselines to the bad antenna, both orientations
    rows.append((f"analytic δ = {np.degrees(DELTA):.0f}°: S(e^{{±iδ}} − 1)", *fph.moments(dv).values()))
    return rows


def preview(run, output, split=None, sample=120):
    """Display-only figure: phase circle with the ideal sets, and amplitude-weighted phase histograms (bins for
    display only) of the training cases with the lowest/highest M2 and M4 among the first `sample` cases."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _, _, data, work = _work(run, split)
    work = work[:sample]
    vals = [fph.features(*_load(*w)) for w in work]
    M2, M4 = np.array([v["ph.R.M2"] for v in vals]), np.array([v["ph.R.M4"] for v in vals])
    picks = []
    for arr, lab in ((M2, "M2"), (M4, "M4")):
        if np.isfinite(arr).any():
            for i, which in ((int(np.nanargmin(arr)), "lowest"), (int(np.nanargmax(arr)), "highest")):
                if i not in [p[0] for p in picks]:
                    picks.append((i, f"{which} {lab}"))
    fig = plt.figure(figsize=(4 * (1 + max(1, len(picks))), 4.2))
    ax = fig.add_subplot(1, 1 + max(1, len(picks)), 1, projection="polar")
    colours = ("C0", "C1", "C2", "C3", "C4")
    rows = ideal_rows()
    for k, ((label, ph), c) in enumerate(zip(IDEAL, colours)):      # one ring per set (radius = display only)
        ax.plot(ph, np.full(len(ph), 1 - .17 * k), "o", ms=8, color=c, alpha=.85,
                label=f"{label}  (M2 {rows[k][1]:+.2f}, M4 {rows[k][2]:+.2f})")
    dv = np.exp(1j * np.array([DELTA, -DELTA])) - 1
    ax.plot(np.angle(dv), np.full(2, .3), "*", ms=12, color=colours[4],
            label=f"analytic δ = 30°, S(e^±iδ − 1)  (M2 {rows[-1][1]:+.2f}, M4 {rows[-1][2]:+.2f})")
    ax.set_ylim(0, 1.05); ax.set_yticks([]); ax.set_title("Ideal residual phases", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.1), fontsize=7, frameon=False)
    for k, (i, why) in enumerate(picks, 2):
        planes, centre = _load(*work[i])
        phi, A = fph.phase_samples(planes, centre)
        a = fig.add_subplot(1, 1 + len(picks), k, projection="polar")
        h, edges = np.histogram(phi, bins=36, range=(-np.pi, np.pi), weights=A)
        a.bar(edges[:-1], h / max(h.sum(), 1e-300), width=np.diff(edges), align="edge", alpha=.7)
        a.set_yticks([])
        a.set_title(f"{why}: {work[i][1]}\nM2={M2[i]:+.3f}  M4={M4[i]:+.3f}  eC={float(data['eC'][i]):.3g}", fontsize=8)
    fig.suptitle("Residual FFT: amplitude-weighted phase (catalogue origin); display only, not evidence of a gain",
                 fontsize=10)
    fig.tight_layout(rect=(0, .1, 1, .94))
    fig.savefig(output, dpi=120)
    plt.close(fig)
    Path(str(output) + ".json").write_text(json.dumps(dict(
        ideal=[dict(label=l, M2=a, M4=b) for l, a, b in ideal_rows()],
        cases=[dict(case=work[i][1], reason=why, M2=float(M2[i]), M4=float(M4[i])) for i, why in picks],
        sample=len(work)), indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="verified matched v2 dataset folder (plan.json, <split>.npz, cases/)")
    ap.add_argument("--split", help="default: the plan's split")
    ap.add_argument("--output", help="table path (.npz); must not exist")
    ap.add_argument("--preview", help="write the display-only phase figure (PNG) instead of a table")
    ap.add_argument("--sample", type=int, default=120, help="preview: cases scanned for the extreme M2/M4 examples")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    if a.preview:
        preview(a.run, a.preview, a.split, a.sample)
        print("FOURIER PHASE PREVIEW", a.preview, flush=True)
        return
    if not a.output:
        raise SystemExit("--output or --preview is required")
    if Path(a.output).exists():
        raise SystemExit(f"{a.output} exists; use a fresh output path")
    table, info = extract(a.run, a.split, a.jobs)
    save(table, a.output)
    Path(str(a.output) + ".json").write_text(json.dumps(info, indent=1))
    print("FOURIER PHASE", a.output, json.dumps({k: info[k] for k in ("rows", "seconds", "zero_spectra")}), flush=True)


if __name__ == "__main__":
    main()
