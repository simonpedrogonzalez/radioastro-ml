"""Energy-variant table for one verified matched v2 split (docs/energy_ablation_plan.md §2), separate from the legacy
image-feature table (whose code and hashes are unchanged).

  python -m scripts.features.extract_energy_variants --run runs/dataset-v2-matched-train --output runs/energy-ablations-v1/train.npz --jobs 8
  python -m scripts.features.extract_energy_variants --run runs/dataset-v2-matched-val --output runs/energy-ablations-v1/val.npz --jobs 8
  python -m scripts.features.extract_energy_variants --run runs/dataset-v2-matched-train --preview runs/energy-ablations-v1/preview.png

One pass over the archived residual and restored images (no CASA, no FFT). Rows follow <split>.npz; the table stores
the sha256 of <split>.npz and plan.json, the code hashes and the feature version; a .json sidecar repeats them with
summary diagnostics. The NPZ is authoritative.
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

from scripts.features import energy_variants as ev
from scripts.features.extract import file_sha256, save
from scripts.features.planes import read_masks, read_plane
from scripts.preprocessing.schema import atomic_write_json

warnings.filterwarnings("ignore", category=FITSFixedWarning)

ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = ("scripts/features/extract_energy_variants.py", "scripts/features/energy_variants.py",
              "scripts/features/energy.py", "scripts/features/planes.py")


def code_sha256():
    return {f: file_sha256(ROOT / f) for f in CODE_FILES}


def _one(job):
    run, case_id, prepared = job
    run = Path(run)
    products = json.loads((run / "cases" / case_id / "case.json").read_text())["products"]
    omega = read_masks(str(run / prepared["reference_masks"]))["omega"].astype(bool)
    R, _ = read_plane(run / products["residual"])
    I, _ = read_plane(run / products["clean"])
    if R.shape != omega.shape or I.shape != omega.shape or not omega.any():
        raise ValueError(f"{case_id}: plane shapes differ from the reference masks")
    v = ev.features(R, I, omega, prepared.get("nominal_rms", np.nan))
    return np.asarray([v[n] for n in ev.NAMES], float), int(omega.sum())


def extract(run, split=None, jobs=1):
    run = Path(run)
    plan = json.loads((run / "plan.json").read_text())
    split = split or plan["split"]
    npz = run / f"{split}.npz"
    with np.load(npz, allow_pickle=False) as z:
        data = {k: z[k] for k in ("case_ids", "row_ids", "source_ids")}
    prepared = {p["id"]: p for p in plan["prepared_sources"]}
    work = [(str(run), str(c), prepared[str(s)]) for c, s in zip(data["case_ids"], data["source_ids"])]
    start = time.time()
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            results = list(pool.map(_one, work, chunksize=8))
    else:
        results = [_one(w) for w in work]
    X = np.stack([r[0] for r in results])
    if np.isinf(X).any():
        raise ValueError("Infinite energy-variant values")
    col = {n: j for j, n in enumerate(ev.NAMES)}
    code = code_sha256()
    table = dict(case_ids=data["case_ids"], row_ids=data["row_ids"], names=np.asarray(ev.NAMES), X=X,
                 n_valid_pixels=np.asarray([r[1] for r in results]), split=np.asarray(split),
                 split_npz_sha256=np.asarray(file_sha256(npz)), plan_sha256=np.asarray(file_sha256(run / "plan.json")),
                 code_sha256=np.asarray(json.dumps(code, sort_keys=True)),
                 feature_version=np.asarray(ev.FEATURE_VERSION), run=np.asarray(str(run)))
    n = X[:, col["energy_v.nominal_rms"]]
    q = lambda x: dict(zip(("min", "p10", "median", "p90", "max"),
                           map(float, np.nanpercentile(x, [0, 10, 50, 90, 100])))) if np.isfinite(x).any() else None
    info = dict(run=str(run), split=split, rows=len(X), seconds=round(time.time() - start, 1), code_sha256=code,
                feature_version=ev.FEATURE_VERSION, tail_fraction=ev.TAIL_FRACTION,
                nan_counts={k: int(c) for k, c in zip(ev.NAMES, np.isnan(X).sum(0)) if c},
                invalid_nominal_rms=int((~(np.isfinite(n) & (n > 0))).sum()),
                tail_ok=int(np.nansum(X[:, col["energy_v.R.tail1_ok"]])),
                tail1_frac=q(X[:, col["energy_v.R.tail1_frac"]]), mean_over_s=q(X[:, col["energy_v.R.mean_over_s"]]),
                valid_pixels=q(table["n_valid_pixels"].astype(float)))
    return table, info


# ---------------------------------------------------------------- illustration

def top_pixels(R, omega):
    """(mask, k): exactly the k = max(1, ceil(1% n)) valid pixels of largest |R| that energy_variants.tail sums
    (ties at the threshold never add pixels beyond k)."""
    a = np.abs(R[omega])
    k = max(1, int(np.ceil(ev.TAIL_FRACTION * a.size)))
    top = np.zeros(omega.shape, bool)
    top[tuple(ix[np.argpartition(a, a.size - k)[a.size - k:]] for ix in np.nonzero(omega))] = True
    return top, k


def preview(run, output):
    """One training control and its amplitude-only counterpart (same source and slot): C/s and R/s, the peak (s)
    versus nominal-noise scale, the selected top-1% residual pixels and the signed residual mean."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.features import energy
    from scripts.features.extract_paper_profiles import matched_pair
    from scripts.features.planes import load_case
    source, c0, c1, plan = matched_pair(run)
    prepared = {p["id"]: p for p in plan["prepared_sources"]}[source]
    fig, axes = plt.subplots(2, 4, figsize=(19, 9))
    out = {}
    for r, (label, case) in enumerate((("control", c0), ("amplitude-corrupted", c1))):
        products = json.loads((Path(run) / "cases" / case / "case.json").read_text())["products"]
        p = load_case(Path(run), products, prepared)
        om, s, n = p["omega"], p["s"], float(prepared["nominal_rms"])
        v = ev.features(p["R"] * s, p["I"], om, n)
        rows, cols = np.nonzero(om)
        cy, cx = rows.mean(), cols.mean()
        half = min(96, om.shape[0] // 2)
        for c, ch in enumerate("CR"):
            ax = axes[r, c]
            img = np.where(om, p[ch], np.nan)
            lim = np.nanpercentile(np.abs(img), 99.5) or 1
            ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set(xlim=(cx - half, cx + half), ylim=(cy - half, cy + half), xticks=[], yticks=[],
                   title=f"{label} · {ch}/s (s = {s:.3g} Jy/beam)")
        top, k = top_pixels(p["R"], om)
        ax = axes[r, 2]
        ax.imshow(np.where(om, np.abs(p["R"]), np.nan), origin="lower", cmap="Greys")
        yy, xx = np.nonzero(top)
        ax.scatter(xx, yy, s=2, color="#d62728")
        ax.set(xlim=(cx - half, cx + half), ylim=(cy - half, cy + half), xticks=[], yticks=[],
               title=f"top 1% |R| pixels (red, k = {k}): {100 * v['energy_v.R.tail1_frac']:.1f}% of residual energy")
        ax = axes[r, 3]
        x = p["R"][om]
        ax.hist(x, bins=120, color="#5a6a73")
        ax.axvline(0, color="k", lw=.6)
        ax.axvline(v["energy_v.R.mean_over_s"], color="#d62728", lw=1.4, label=f"signed mean {v['energy_v.R.mean_over_s']:.3g}")
        for sgn in (-1, 1):
            ax.axvline(sgn * n / s, color="#1f77b4", ls="--", lw=1, label="± nominal RMS / s" if sgn > 0 else None)
        ax.set(yscale="log", xlabel="R / s", title=f"R / s: peak scale s = {s / n:.1f} × nominal RMS\n"
               f"R RMS = {energy.stats(x)[0]:.3g} s = {energy.stats(x)[0] * s / n:.3g} nominal RMS")
        ax.legend(fontsize=8)
        out[label] = dict(case=case, s=s, nominal_rms=n, **{k_: v[k_] for k_ in ev.NAMES[2:5]})
    fig.suptitle(f"Energy variants, training source {source}: control vs amplitude-only corruption (same slot). "
                 "Illustration of the representation, not validation performance.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .96))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=80)
    plt.close(fig)
    atomic_write_json(Path(str(output) + ".json"), dict(source=source, **out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="verified matched v2 dataset folder (plan.json, <split>.npz, cases/)")
    ap.add_argument("--split", help="default: the plan's split")
    ap.add_argument("--output", help="table .npz (must not exist)")
    ap.add_argument("--preview", help="write the illustration figure instead of a table")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    if a.preview:
        preview(a.run, a.preview)
        print("ENERGY VARIANT PREVIEW", a.preview, flush=True)
        return
    if not a.output or Path(a.output).exists():
        raise SystemExit("--output is required and must not exist")
    table, info = extract(a.run, a.split, a.jobs)
    save(table, a.output)
    atomic_write_json(Path(a.output + ".json"), info)
    print("ENERGY VARIANTS", a.output, json.dumps({k: info[k] for k in ("rows", "seconds", "invalid_nominal_rms",
                                                                         "tail_ok")}), flush=True)


if __name__ == "__main__":
    main()
