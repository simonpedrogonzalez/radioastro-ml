"""CASA ia.fft versus NumPy (phase_centered_fft) on identical inputs, before the FFT ablations (docs/fft_ablation_plan.md §6).

Runs under CASA (needs casatools), locally or on CHPC:
  bin/run casa scripts/check_fourier_backends.py --run runs/dataset-v2-matched-train --sources 3 \
      --output runs/fft-ablations-v1/backend_check.json

Inputs: six synthetic fixtures (centred point; displaced point on a rotated WCS; on-grid fringe on a non-square
grid; off-grid fringe, windowed; Gaussian noise, windowed; zero plane) and, from --sources training sources, the
C, R and PSF planes of the control and one corrupted case (3 x 2 x 3 = 18 real planes). Each plane is preprocessed
exactly as the features use it (Ω-mean-subtracted C and R, optionally the Tukey window; PSF as is), stored as a
double-precision CASA image with the plane's celestial coordinates, and transformed by both backends.

Fixed adapter (determined on synthetic fixtures; CASA 6.7): ia.fft(complex=...) returns
fftshift(fft2(ifftshift(x))), i.e. unnormalized with the phase origin at pixel n//2 per axis, on UU/VV linear
axes in wavelengths with reference pixel n//2 and increment 1/(n·Δ). NumPy here is unitary with the origin at
CRPIX. Adapted CASA = CASA · exp(2πi (f_x (p0_x − n_x//2) + f_y (p0_y − n_y//2))) / sqrt(n_x n_y).

Compared, with tolerances fixed before looking at real-plane results (both backends are float64):
  complex transform  max |Δz| / max |z|, only cells with |z| >= 1e-6 max |z| (phase is meaningless below)  <= 1e-10
  power              max |ΔP| / max P                                                                       <= 1e-10
  uv coordinates     max |Δ(u, v)| / max |(u, v)| from the CASA axes (diagonal WCS only; a rotated WCS is
                     reported, since CASA's linear UV axes cannot carry the rotation)                    <= 1e-9
  features           max |Δ| over the model-input keys of fourier_variants.variant_features on independent
                     cells, numpy (u, v) for both, so only the power differs                               <= 1e-9
                     (diagnostic keys such as n_peaks count tied maxima and are reported, not tested; when
                     the 31 strongest cells contain exact ties (relative 1e-9), keys that depend on WHICH cell
                     or peak ranks first, and the distinct-peak shares peak.k* (POSITION_KEYS), are also
                     reported, not tested)
CASA's ia.fft works from single-precision pixels even for a double image (float32-representable inputs agree
to 1e-14, others only to 1e-8), so both backends receive the same float32-rounded pixels; the real planes come
from float32 FITS anyway.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from scripts.features import fourier, fourier_variants as fv
from scripts.features.planes import load_case
from scripts.report_fourier_toy import phase_centered_fft, toy_header

TOL = dict(complex=1e-10, power=1e-10, uv=1e-9, features=1e-9)
# Tie-dependent keys: which cell/peak ranks first, and the distinct-peak list itself (round-off can split a tied
# crest into two peaks, changing the peak.k* height shares).
POSITION_KEYS = {"peak_cpb", "peak_angconc10", *(f"peak.k{k}" for k in fv.CUTS), *(f"patch.k{k}" for k in fv.CUTS)}


def casa_fft(y, header, work):
    """CASA ia.fft of the double-precision plane y with header's celestial coordinates; returns (z, u, v) adapted."""
    import casatools
    ia = casatools.image()
    fits_path, img, out = work / "in.fits", work / "in.im", work / "fft.im"
    for p in (img, out):
        shutil.rmtree(p, ignore_errors=True)
    fits.PrimaryHDU(np.zeros((2, 2)), WCS(header, fix=False).celestial.to_header()).writeto(fits_path, overwrite=True)
    ia.open(str(fits_path))
    csys = ia.coordsys().torecord()
    ia.close()
    ia.fromarray(str(img), pixels=np.ascontiguousarray(y.T), csys=csys, type="d", overwrite=True)
    if ia.pixeltype() != "double":
        raise RuntimeError("CASA image is not double precision")
    ia.fft(complex=str(out), axes=[0, 1])
    ia.close()
    ia.open(str(out))
    z = ia.getchunk().T.astype(complex)
    cs = ia.coordsys()
    inc, ref, val = (np.asarray(cs.increment()["numeric"]), np.asarray(cs.referencepixel()["numeric"]),
                     np.asarray(cs.referencevalue()["numeric"]))
    names = cs.names()
    ia.close()
    ny, nx = y.shape
    if names[:2] != ["UU", "VV"]:
        raise RuntimeError(f"Unexpected CASA FFT axes {names}")
    u = np.broadcast_to((np.arange(nx) - ref[0]) * inc[0] + val[0], (ny, nx))
    v = np.broadcast_to(((np.arange(ny) - ref[1]) * inc[1] + val[1])[:, None], (ny, nx))
    p0 = np.asarray(WCS(header, fix=False).celestial.wcs.crpix) - 1
    fy, fx = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(ny)), np.fft.fftshift(np.fft.fftfreq(nx)), indexing="ij")
    z = z * np.exp(2j * np.pi * (fx * (p0[0] - nx // 2) + fy * (p0[1] - ny // 2))) / math.sqrt(nx * ny)
    return z, u, v


def compare(name, y, header, work, rotated=False):
    # CASA's ia.fft works from single-precision pixels even for a double image (measured: float32-representable
    # inputs agree to 1e-14, others to 1e-8), so both backends receive the same float32-rounded pixels.
    y = np.asarray(y, np.float32).astype(np.float64)
    zn, un, vn = phase_centered_fft(y, header)
    zc, uc, vc = casa_fft(y, header, work)
    amp = np.abs(zn)
    top = amp.max()
    big = amp >= 1e-6 * top if top > 0 else np.zeros_like(amp, bool)
    err = dict(complex=float(np.max(np.abs(zn - zc)[big]) / top) if big.any() else float(np.max(np.abs(zc))),
               power=float(np.max(np.abs(amp ** 2 - np.abs(zc) ** 2)) / top ** 2) if top > 0 else float(np.max(np.abs(zc) ** 2)),
               uv=float(max(np.max(np.abs(un - uc)), np.max(np.abs(vn - vc))) / np.max(np.hypot(un, vn))))
    keep = fourier.independent_cells(y.shape)
    beam = math.radians(math.sqrt(header.get("BMAJ", 3 / 3600) * header.get("BMIN", 2 / 3600)))
    fa = fv.variant_features(np.abs(zn) ** 2, un, vn, beam, keep)
    fb = fv.variant_features(np.abs(zc) ** 2, un, vn, beam, keep)
    # Model-input keys only: the diagnostics (peak counts, valid bands) count tied maxima, which round-off may
    # legitimately split or merge on exactly flat synthetic spectra; their differences are reported, not tested.
    # Exact ties among the strongest cells make "which cell ranks first" a round-off decision, so keys that
    # depend on the position of top cells/peaks are reported, not tested, when such ties exist.
    top = np.sort((amp ** 2)[keep])[::-1][:31]
    tied = bool(len(top) > 1 and np.any(np.abs(np.diff(top)) <= 1e-9 * top[0]))
    # Radial features (plan §9) of the same power from both backends, on all independent cells.
    fa.update({f"radial.{k}": x for k, x in fv.radial_pair({"x": np.abs(zn) ** 2}, un, vn, beam, keep)["x"].items()})
    fb.update({f"radial.{k}": x for k, x in fv.radial_pair({"x": np.abs(zc) ** 2}, un, vn, beam, keep)["x"].items()})
    diagnostic = {k for k in fa if k.removeprefix("radial.") in fv.DIAGNOSTIC_KEYS}
    position = (POSITION_KEYS | {"radial.Ta.peak_cpb", "radial.Tz.peak_cpb"}) if tied else set()
    both_nan = lambda k: np.isnan(fa[k]) and np.isnan(fb[k])
    diffs = {k: abs(fa[k] - fb[k]) for k in fa if k not in diagnostic | position and not both_nan(k)}
    diag = {k: [fa[k], fb[k]] for k in diagnostic if fa[k] != fb[k] and not both_nan(k)}
    tie_diffs = {k: [fa[k], fb[k]] for k in position if fa[k] != fb[k] and not both_nan(k)}
    nan_mismatch = [k for k in fa if k not in diagnostic and np.isnan(fa[k]) != np.isnan(fb[k])]
    err["features"] = float(max(diffs.values())) if diffs else 0.
    worst = max(diffs, key=diffs.get) if diffs else None
    checks = {k: err[k] <= TOL[k] for k in TOL}
    if rotated:
        checks.pop("uv")
    ok = all(checks.values()) and not nan_mismatch
    return dict(name=name, shape=list(y.shape), rotated=rotated, errors=err, nan_mismatch=nan_mismatch,
                diagnostic_differences=diag, tied_top_cells=tied, tie_position_differences=tie_diffs, worst_feature=worst, worst_values=None if worst is None else [fa[worst], fb[worst]],
                passed=bool(ok), uv_checked=not rotated)


def synthetic(header_for):
    rng = np.random.default_rng(7)
    out = []
    n = 64
    x = np.zeros((n, n)); x[n // 2, n // 2] = 1
    out.append(("centred point", x, header_for((n, n)), False))
    x = np.zeros((n, n)); x[20, 41] = 1; x[33, 9] = -.4
    out.append(("displaced points, rotated WCS", x, header_for((n, n), angle=25.), True))
    ny, nx = 48, 64
    yy, xx = np.indices((ny, nx))
    out.append(("on-grid fringe, non-square", np.cos(2 * np.pi * (5 * xx / nx + 3 * yy / ny)), header_for((ny, nx)), False))
    W = fv.window((n, n))
    yy, xx = np.indices((n, n))
    f = np.cos(2 * np.pi * (4.37 * xx / n - 2.81 * yy / n))
    out.append(("off-grid fringe, windowed", fv.windowed_plane(f, np.ones((n, n), bool), W), header_for((n, n)), False))
    g = rng.normal(size=(n, n))
    out.append(("noise, windowed", fv.windowed_plane(g, np.ones((n, n), bool), W), header_for((n, n)), False))
    out.append(("zero plane", np.zeros((n, n)), header_for((n, n)), False))
    return out


def header_for(shape, angle=0.):
    ny, nx = shape
    h = toy_header(p0=(nx / 2 - .5, ny / 2 + 1.), angle=angle)   # CRPIX off the n//2 pixel: exercises the adapter
    h["NAXIS1"], h["NAXIS2"] = nx, ny
    h["BMAJ"], h["BMIN"] = 3 / 3600, 2 / 3600
    return h


def real_planes(run, n_sources):
    run = Path(run)
    plan = json.loads((run / "plan.json").read_text())
    with np.load(run / f"{plan['split']}.npz", allow_pickle=False) as z:
        cases, sources, mask = z["case_ids"], z["source_ids"].astype(str), z["mask"].astype(int)
    prepared = {p["id"]: p for p in plan["prepared_sources"]}
    out = []
    for s in sorted(set(sources))[:n_sources]:
        sel = sources == s
        picks = [cases[sel & (mask == 0)][0], cases[sel & (mask == 7)][0] if np.any(sel & (mask == 7)) else cases[sel & (mask > 0)][0]]
        for c in picks:
            rec = json.loads((run / "cases" / str(c) / "case.json").read_text())
            p = load_case(run, rec["products"], prepared[s], psf=True)
            om = p["omega"]
            for ch in ("C", "R"):
                out.append((f"{s} {c} {ch}", np.where(om, p[ch] - p[ch][om].mean(), 0.), p["header"], False))
            out.append((f"{s} {c} PSF", p["psf"], p["psf_header"], False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="matched v2 training run (real planes); omit for synthetic fixtures only")
    ap.add_argument("--sources", type=int, default=3)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    import casatools
    work = Path(tempfile.mkdtemp(prefix="fftcheck_"))
    try:
        cases = [compare(n, y, h, work, rot) for n, y, h, rot in synthetic(header_for)]
        real = real_planes(a.run, a.sources) if a.run else []
        cases += [compare(n, y, h, work, rot) for n, y, h, rot in real]
    finally:
        shutil.rmtree(work, ignore_errors=True)
    rot = [c for c in cases if c["rotated"]]
    result = dict(passed=all(c["passed"] for c in cases), n_cases=len(cases), n_pass=sum(c["passed"] for c in cases),
                  max_power_rel_error=max(c["errors"]["power"] for c in cases),
                  max_feature_abs_error=max(c["errors"]["features"] for c in cases),
                  rotated_uv_error=[c["errors"]["uv"] for c in rot], tolerances=TOL,
                  versions=dict(casatools=casatools.version_string(), numpy=np.__version__),
                  adapter="CASA · exp(2πi(f_x(p0_x − n_x//2) + f_y(p0_y − n_y//2))) / sqrt(n_x n_y); CASA = fftshift(fft2(ifftshift(x)))",
                  run=a.run, sources=sorted({n.split()[0] for n, *_ in real}), n_real_planes=len(real), cases=cases,
                  decision=("equivalent: keep NumPy, no separate backend models" if all(c["passed"] for c in cases)
                            else "DISCREPANCY: resolve before the ML ablations"))
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(result, indent=1))
    print("BACKEND CHECK", "PASS" if result["passed"] else "FAIL", f"{result['n_pass']}/{result['n_cases']}",
          f"max power rel {result['max_power_rel_error']:.2e}, features {result['max_feature_abs_error']:.2e}", flush=True)
    if not result["passed"]:
        sys.exit(1)   # non-zero so Slurm afterok dependencies stop on a failed gate


if __name__ == "__main__":
    main()
