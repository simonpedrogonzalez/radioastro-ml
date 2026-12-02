"""Extract the §8 paper-style profile table (scripts/features/paper_profiles.py) for one verified matched v2 run.

  python -m scripts.features.extract_paper_profiles --run runs/dataset-v2-matched-train --output runs/polar-ablations-v1/paper_train.npz --jobs 8
  python -m scripts.features.extract_paper_profiles --run runs/dataset-v2-matched-val --output runs/polar-ablations-v1/paper_val.npz --jobs 8
  # representation figure: one training control and its amplitude-only counterpart (same source and slot)
  python -m scripts.features.extract_paper_profiles --run runs/dataset-v2-matched-train --preview runs/polar-ablations-v1/paper_preview.png --table runs/polar-ablations-v1/paper_train.npz

A separate table: the completed polar tables and every fit tied to their code hash stay valid. Rows follow
<split>.npz; hashes of <split>.npz, plan.json and the feature code are stored as in extract_polar_features. Per case:
beam geometry reproduces the stored rho, eC recomputed from C equals the stored eC, 0 <= u <= 2. The sidecar holds
the frozen sampling check on the 17-bin grid (first case of every source), missing counts, bin widths in beam units
and phase-suppression rates; the ablation runner refuses a failed check or stale code.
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

from scripts.features import paper_profiles as pp, polar_geometry as pg, radial_fourier as rf
from scripts.features.extract import file_sha256, save
from scripts.features.planes import load_case

warnings.filterwarnings("ignore", category=FITSFixedWarning)
ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = ("scripts/features/extract_paper_profiles.py", "scripts/features/paper_profiles.py",
              "scripts/features/radial_fourier.py", "scripts/features/polar_geometry.py", "scripts/features/planes.py",
              "scripts/clean_recovery_noise_sweep.py")


def code_sha256():
    return {f: file_sha256(ROOT / f) for f in CODE_FILES}


def case_inputs(run, case_id, prepared):
    run = Path(run)
    record = json.loads((run / "cases" / case_id / "case.json").read_text())
    planes = load_case(run, record["products"], prepared, psf=False)
    ref = json.loads((run / Path(prepared["reference_masks"]).parent / "reference.json").read_text())
    geos = pg.case_geometries(planes, (ref["ra_rad"], ref["dec_rad"]), prepared["reference_beam"])
    return planes, geos[pp.GEOMETRY]


def _one(job):
    run, case_id, prepared, check = job
    planes, geo = case_inputs(run, case_id, prepared)
    values = pp.features(planes, geo)
    return (np.asarray([values[n] for n in pp.NAMES], float), planes["eC"],
            pp.sampling_check(planes, geo) if check else None)


def extract(run, split=None, jobs=1):
    run = Path(run)
    plan = json.loads((run / "plan.json").read_text())
    split = split or plan["split"]
    npz = run / f"{split}.npz"
    with np.load(npz, allow_pickle=False) as z:
        data = {k: z[k] for k in ("case_ids", "row_ids", "source_ids", "eC")}
    prepared = {p["id"]: p for p in plan["prepared_sources"]}
    sources = data["source_ids"].astype(str)
    order = np.argsort(sources, kind="stable")                     # grouped by source (geometry cache)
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
    results = [results[k] for k in back]
    X = np.stack([r[0] for r in results])
    np.testing.assert_allclose([r[1] for r in results], data["eC"], rtol=1e-9, atol=0,
                               err_msg="eC recomputed from C differs from the stored eC")
    if np.isinf(X).any():
        raise ValueError("Infinite paper-profile values")
    col = {n: j for j, n in enumerate(pp.NAMES)}
    sampling = {sources[i]: results[i][2] for i in first.values()}
    code = code_sha256()
    table = dict(case_ids=data["case_ids"], row_ids=data["row_ids"], names=np.asarray(pp.NAMES), X=X,
                 split=np.asarray(split), split_npz_sha256=np.asarray(file_sha256(npz)),
                 plan_sha256=np.asarray(file_sha256(run / "plan.json")),
                 code_sha256=np.asarray(json.dumps(code, sort_keys=True)), feature_version=np.asarray(pp.FEATURE_VERSION),
                 run=np.asarray(str(run)))
    width = X[:, col["paper.width"]]
    phase = {}
    for ch in pp.CHANNELS:
        for m in range(1, pp.ORDERS + 1):
            ok = X[:, [col[f"paper.{ch}.r{j}.m{m}.ok"] for j in range(pp.N_BINS)]]
            u = X[:, [col[f"paper.{ch}.r{j}.m{m}.u"] for j in range(pp.N_BINS)]]
            phase[f"{ch}.m{m}"] = dict(supported_cells=int(np.isfinite(u).sum()), kept=int(np.nansum(ok == 1)),
                                       suppressed=int(np.isfinite(u).sum() - np.nansum(ok == 1)),
                                       u_max=float(np.nanmax(u)) if np.isfinite(u).any() else None)
    info = dict(run=str(run), split=split, rows=len(X), seconds=round(time.time() - start, 1), code_sha256=code,
                feature_version=pp.FEATURE_VERSION,
                nan_counts={n: int(c) for n, c in zip(pp.NAMES, np.isnan(X).sum(0)) if c},
                bin_width_beam={s: float(width[i]) for s, i in first.items()},
                bin_width_quantiles=dict(zip(("min", "p10", "median", "p90", "max"),
                                             map(float, np.nanpercentile(width, [0, 10, 50, 90, 100])))),
                faint_rings={ch: dict(
                    available=int(np.nansum(X[:, [col[f"paper.{ch}.r{j}.valid"] for j in range(pp.N_BINS)]])),
                    faint=int(sum(np.sum((X[:, col[f"paper.{ch}.r{j}.valid"]] == 1)
                                         & ~(X[:, col[f"paper.{ch}.r{j}.L1"]] > pp.RING_FLOOR * X[:, col[f"paper.{ch}.Q"]]))
                                  for j in range(pp.N_BINS))), floor_fraction_of_Q=pp.RING_FLOOR) for ch in pp.CHANNELS},
                phase=phase, sampling_check=dict(passed=all(v["passed"] for v in sampling.values()), sources=sampling))
    return table, info


# ---------------------------------------------------------------- representation figure

def ring_levels(coarse, r_full):
    """Coarse ring boundaries clipped to the aperture plus r_full, increasing and unique (contour requires it; a
    small aperture puts r_full below the outer coarse boundaries)."""
    return sorted({float(x) for x in list(coarse) + [r_full] if x is not None and 0 < x <= r_full})


def matched_pair(run):
    """First source (sorted) with a control and an amplitude-only (mask 1) row in the same slot."""
    plan = json.loads((Path(run) / "plan.json").read_text())
    with np.load(Path(run) / f"{plan['split']}.npz", allow_pickle=False) as z:
        cases, src, mask, slot = z["case_ids"].astype(str), z["source_ids"].astype(str), z["mask"].astype(int), z["slot"]
    for s in sorted(set(src)):
        for k in sorted(set(slot[src == s].tolist())):
            sel = (src == s) & (slot == k)
            if (mask[sel] == 0).any() and (mask[sel] == 1).any():
                return s, cases[sel & (mask == 0)][0], cases[sel & (mask == 1)][0], plan
    raise ValueError(f"{run}: no source has a control and an amplitude-only row in the same slot")


def table_pca(table):
    """Full-train PCA bases (ml.profile_pca, the same rule the fits use) of every amplitude and phase group."""
    from ml.profile_pca import GroupPCA
    with np.load(table, allow_pickle=False) as z:
        names, X = [str(n) for n in z["names"]], z["X"]
    col = {n: j for j, n in enumerate(names)}
    groups = [(f"{ch}.m{m}.{kind}", [col[n] for n in f(ch, m)]) for ch in pp.CHANNELS for m in range(1, pp.ORDERS + 1)
              for kind, f in (("amp", pp.amplitude_group), ("phase", pp.phase_group))]
    return GroupPCA(groups).fit(X), col


def pca_reconstruct(basis, col, values):
    """Profile reconstructed from the kept PCs of one row (all columns of the group, NaN outside the fitted ones)."""
    x = np.asarray([[values.get(n, np.nan) for n in sorted(col, key=col.get)]])
    out = {}
    for b in basis.bases:
        if not b["k"]:
            continue
        s = basis.scores(x, b)
        out[b["name"]] = dict(cols=b["cols"], values=(b["mean"] + s @ b["V"])[0], k=b["k"], retained=b["retained"])
    return out


def preview(run, output, table=None, orders=(1, 2, 3)):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    source, c0, c1, plan = matched_pair(run)
    prepared = {p["id"]: p for p in plan["prepared_sources"]}[source]
    basis, col = table_pca(table) if table else (None, None)
    names_by_col = {j: n for n, j in (col or {}).items()}
    rows = []
    for label, case in (("control", c0), ("amplitude-corrupted", c1)):
        planes, geo = case_inputs(run, case, prepared)
        rows.append((label, planes, geo, pp.features(planes, geo)))
    fig, axes = plt.subplots(4, 4, figsize=(19, 17))
    for r, (label, planes, geo, v) in enumerate(rows):
        e = pp.edges(v["paper.r_full"])
        centres = (e[:-1] + e[1:]) / 2
        for c, ch in enumerate(pp.CHANNELS):
            ax = axes[2 * r + c, 0]
            img = planes[ch]
            lim = np.nanpercentile(np.abs(img), 99.5) or 1
            ax.imshow(img, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.contour(geo["r"], levels=sorted(set(e.tolist())), colors="0.3", linewidths=.4)
            ax.contour(geo["r"], levels=ring_levels(rf.EDGES[ch], v["paper.r_full"]), colors="m", linewidths=1)
            cx, cy = geo["centre"]
            half = min(64, img.shape[0] // 2)
            ax.set(xlim=(cx - half, cx + half), ylim=(cy - half, cy + half), xticks=[], yticks=[],
                   title=f"{label} · {ch}/s\ngrey: 17 bins; magenta: coarse rings + r_full")
            ax = axes[2 * r + c, 1]
            rec = pp.reconstruct(v, geo, ch)
            lim = np.nanpercentile(np.abs(rec), 99.5) or 1
            ax.imshow(rec, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set(xlim=(cx - half, cx + half), ylim=(cy - half, cy + half), xticks=[], yticks=[],
                   title="signed reconstruction from the stored columns\n(mu + kept orders with kept phases)")
            ax_u, ax_p = axes[2 * r + c, 2], axes[2 * r + c, 3]
            for m in orders:
                u = np.asarray([v[f"paper.{ch}.r{j}.m{m}.u"] for j in range(pp.N_BINS)])
                ok = np.asarray([v[f"paper.{ch}.r{j}.m{m}.ok"] for j in range(pp.N_BINS)])
                psi = np.arctan2([v[f"paper.{ch}.r{j}.m{m}.sin"] for j in range(pp.N_BINS)],
                                 [v[f"paper.{ch}.r{j}.m{m}.cos"] for j in range(pp.N_BINS)])
                line, = ax_u.plot(centres, u, "o-", ms=3, label=f"m={m}")
                weak = np.isfinite(u) & (ok == 0)
                ax_u.plot(centres[weak], u[weak], "x", color=line.get_color(), ms=7)
                ax_p.plot(centres, psi, "o", ms=4, color=line.get_color(), label=f"m={m}")
                if basis is not None:
                    pcs = pca_reconstruct(basis, col, v)
                    amp = pcs.get(f"{ch}.m{m}.amp")
                    if amp:
                        j = [int(names_by_col[k].split(".r")[1].split(".")[0]) for k in amp["cols"]]
                        ax_u.plot(centres[j], amp["values"], "--", color=line.get_color(), lw=1,
                                  label=f"m={m} PCA ({amp['k']} PCs, {100 * amp['retained']:.0f}% var)")
                    ph = pcs.get(f"{ch}.m{m}.phase")
                    if ph:
                        d = {names_by_col[k]: x for k, x in zip(ph["cols"], ph["values"])}
                        pr = np.asarray([np.arctan2(d.get(f"paper.{ch}.r{j}.m{m}.sin", np.nan),
                                                    d.get(f"paper.{ch}.r{j}.m{m}.cos", np.nan)) for j in range(pp.N_BINS)])
                        ax_p.plot(centres, np.where(ok == 1, pr, np.nan), "--", color=line.get_color(), lw=1)
            unsupported = [m for m in range(1, pp.ORDERS + 1)
                           if all(np.isnan(v[f"paper.{ch}.r{j}.m{m}.u"]) for j in range(pp.N_BINS))]
            ax_u.set(xlabel="radius (beam FWHM units)", ylabel="u = |z| / L1", ylim=(0, None),
                     title=f"{ch} amplitude profile (x: no phase, u <= .05 or faint)"
                     + (f"\norders never resolved: {unsupported}" if unsupported else ""))
            ax_p.set(xlabel="radius (beam FWHM units)", ylabel="psi = atan2(b, a)", ylim=(-np.pi, np.pi),
                     title=f"{ch} phase profile (kept phases; dashed: PCA reconstruction at kept bins)")
            for ax in (ax_u, ax_p):
                for x in ring_levels(rf.EDGES[ch], v["paper.r_full"]):
                    ax.axvline(x, color="m", lw=.6)
            ax_u.legend(fontsize=7)
    fig.suptitle(f"Paper-style 17-bin profiles, training source {source}: control vs amplitude-only corruption (same "
                 f"slot). Bin width {rows[0][3]['paper.width']:.3g} beam FWHM. Illustration of the representation, "
                 "not validation performance.", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .975))
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=80)
    plt.close(fig)
    if basis is not None:
        Path(str(output) + ".json").write_text(json.dumps(dict(source=source, control=c0, corrupted=c1,
                                                               full_train_pca=basis.summary()), indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="verified matched v2 dataset folder (plan.json, <split>.npz, cases/)")
    ap.add_argument("--split", help="default: the plan's split")
    ap.add_argument("--output", help="table .npz (fresh path)")
    ap.add_argument("--preview", help="write the representation figure (PNG) instead of a table")
    ap.add_argument("--table", help="training paper table for the figure's PCA reconstructions")
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args(argv)
    if a.preview:
        preview(a.run, a.preview, a.table)
        print("PAPER PREVIEW", a.preview, flush=True)
        return
    if not a.output or Path(a.output).exists():
        raise SystemExit("--output is required and must not exist")
    table, info = extract(a.run, a.split, a.jobs)
    save(table, a.output)
    Path(str(a.output) + ".json").write_text(json.dumps(info, indent=1))
    print("PAPER PROFILES", a.output, json.dumps({k: info[k] for k in ("rows", "seconds")}),
          "sampling check", "PASS" if info["sampling_check"]["passed"] else "FAIL", flush=True)
    if not info["sampling_check"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
