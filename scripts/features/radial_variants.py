"""Radii and polar-cell features (docs/radii_ablation_plan.md §2–3), native pixels, no interpolation.

Stored values are on the shared scale x = C/s or R/s. Mean squares use all valid pixels of a region in the
denominator (empty region -> NaN). The R contrast of the legacy block (÷ whole-field mean square) and the R
whole-field RMS normalization of cell means are applied by the ablation builder from radial.R.field_ms, so one
stored table serves both the contrast and the shared-scale recipes. Beam-geometry ordinary profiles use the stored
reference rho, so the legacy columns are reproduced exactly (checked against scripts/features/radial.py).

Columns
  radial.{C,R}.r{k}.*                         legacy 25 (radial.radial, unchanged)
  radial.{g}.{C,R}.{legacy,linear}.r{k}.{pos_ms,neg_ms,peak}   (+ .frac for C)
  radial.{g}.PSF.r{k}.{pos_ms,neg_ms}          PSF / max|PSF|, legacy R edges, PSF-centred
  polar_cell.{g}.{C,R}.a{j}.{all,k4.{i},k8.{i}}.{pos_ms,neg_ms,pos_mean,neg_mean}, .a{j}.{valid,area}
  radial.R.field_ms, energy.log10_s, energy.R.rms, polar.{g}.r_full
"""
from __future__ import annotations

import math

import numpy as np

from scripts.features import radial
from scripts.features.polar_geometry import GEOMETRIES

INF = np.inf
EDGES = {"C": {"legacy": (0, .5, 1, 2, 4, INF), "linear": (0, 1, 2, 3, 4, INF)},
         "R": {"legacy": (0, 2, 4, 8, 16, INF), "linear": (0, 4, 8, 12, 16, INF)}}
ANGULAR = {"C": ((1, 2), (2, 4)), "R": ((2, 4), (4, 8), (8, 16), (16, None))}   # None: r_full
KS = (4, 8)
MIN_SECTOR_PIXELS = 4
CELL_STATS = ("pos_ms", "neg_ms", "pos_mean", "neg_mean")


def cell_names(K):
    return ("all",) if K == 1 else tuple(f"k{K}.{i}" for i in range(K))


def names():
    out = list(radial.NAMES)
    for g in GEOMETRIES:
        for ch in "CR":
            for e in EDGES[ch]:
                out += [f"radial.{g}.{ch}.{e}.r{k}.{s}" for k in range(5)
                        for s in ("pos_ms", "neg_ms", "peak", *(("frac",) if ch == "C" else ()))]
        out += [f"radial.{g}.PSF.r{k}.{s}" for k in range(5) for s in ("pos_ms", "neg_ms")]
        for ch in "CR":
            for j in range(len(ANGULAR[ch])):
                out += [f"polar_cell.{g}.{ch}.a{j}.{c}.{s}" for K in (1, *KS) for c in cell_names(K) for s in CELL_STATS]
                out += [f"polar_cell.{g}.{ch}.a{j}.{s}" for s in ("valid", "area")]
        out.append(f"polar.{g}.r_full")
    return tuple(out + ["radial.R.field_ms", "energy.log10_s", "energy.R.rms"])


NAMES = names()


def profile(x, valid, r, edges):
    """pos_ms, neg_ms, peak |x|, sum x² per region [lo, hi); the arithmetic of radial.py."""
    x2 = x * x
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = valid & (r >= lo) & (r < hi)
        out.append((float((x2 * (x > 0))[m].mean()), float((x2 * (x < 0))[m].mean()), float(np.abs(x[m]).max()),
                    float(x2[m].sum())) if m.any() else (np.nan,) * 4)
    return out


def ring_cells(x, geo, lo, hi):
    """{cell: (pos_ms, neg_ms, pos_mean, neg_mean)} over K = 1, 4, 8 equal sectors of [lo, hi), plus validity and
    area (beam areas). A ring is valid only if complete (hi <= r_full) and every K=8 sector has >= 4 pixels and >=
    one restoring-beam area; invalid rings give NaN statistics."""
    hi = geo["r_full"] if hi is None else hi
    m = geo["valid"] & (geo["r"] >= lo) & (geo["r"] < hi)
    th = geo["theta"][m]
    v = x[m]
    stats = np.stack([v * v * (v > 0), v * v * (v < 0), np.maximum(v, 0), np.maximum(-v, 0)])
    sec8 = np.minimum((th // (2 * np.pi / 8)).astype(int), 7)
    n8 = np.bincount(sec8, minlength=8)
    ok = hi <= geo["r_full"] and lo < hi and n8.min() >= max(MIN_SECTOR_PIXELS, geo["beam_px"])
    out = {"valid": float(ok), "area": float(m.sum()) / geo["beam_px"]}
    for K in (1, *KS):
        sec = np.minimum((th // (2 * np.pi / K)).astype(int), K - 1)
        n = np.bincount(sec, minlength=K)
        sums = np.stack([np.bincount(sec, weights=s, minlength=K) for s in stats])
        with np.errstate(invalid="ignore", divide="ignore"):
            means = sums / n
        for i, c in enumerate(cell_names(K)):
            out[c] = tuple(map(float, means[:, i])) if ok else (np.nan,) * 4
    return out


def features(planes, geos):
    """All NAMES for one case. planes: load_case(..., psf=True); geos: polar_geometry.case_geometries."""
    C, R, omega = planes["C"], planes["R"], planes["omega"]
    psf = planes["psf"]
    finite = np.isfinite(psf)
    peak = float(np.abs(psf[finite]).max()) if finite.any() else 0.
    P = np.where(finite, psf, 0.) / peak if peak > 0 else np.full(psf.shape, np.nan)
    out = dict(radial.radial(planes))
    for g in GEOMETRIES:
        geo = geos[g]
        r = planes["rho"] if g == "beam" else geo["r"]
        for ch, x in (("C", C), ("R", R)):
            total = float((x * x)[omega].sum())
            for e, edges in EDGES[ch].items():
                for k, (pos, neg, pk, s2) in enumerate(profile(x, omega, r, edges)):
                    base = f"radial.{g}.{ch}.{e}.r{k}"
                    out.update({f"{base}.pos_ms": pos, f"{base}.neg_ms": neg, f"{base}.peak": pk})
                    if ch == "C":
                        out[f"{base}.frac"] = s2 / total if total > 0 else np.nan
        pg = geos[f"psf.{g}"]
        for k, (pos, neg, _, _) in enumerate(profile(P, pg["valid"], pg["r"], EDGES["R"]["legacy"])):
            out.update({f"radial.{g}.PSF.r{k}.pos_ms": pos, f"radial.{g}.PSF.r{k}.neg_ms": neg})
        for ch, x in (("C", C), ("R", R)):
            for j, (lo, hi) in enumerate(ANGULAR[ch]):
                cells = ring_cells(x, geo, lo, hi)
                base = f"polar_cell.{g}.{ch}.a{j}"
                out.update({f"{base}.valid": cells.pop("valid"), f"{base}.area": cells.pop("area")})
                out.update({f"{base}.{c}.{s}": v for c, vals in cells.items() for s, v in zip(CELL_STATS, vals)})
        out[f"polar.{g}.r_full"] = geo["r_full"]
    r2 = R * R
    out["radial.R.field_ms"] = float(r2[omega].mean())
    out["energy.log10_s"] = math.log10(planes["s"])
    out["energy.R.rms"] = math.sqrt(float((R[omega] * R[omega]).mean()))
    return out


def legacy_check(values):
    """The beam/legacy generalized profile must reproduce radial.py's 25 columns exactly."""
    field = values["radial.R.field_ms"]
    for k in range(5):
        for s in ("pos_ms", "neg_ms", "frac"):
            a, b = values[f"radial.C.r{k}.{s}"], values[f"radial.beam.C.legacy.r{k}.{s}"]
            if not (a == b or (np.isnan(a) and np.isnan(b))):
                raise ValueError(f"radial.C.r{k}.{s}: legacy {a!r} != generalized {b!r}")
        for s in ("pos", "neg"):
            a = values[f"radial.R.r{k}.{s}_contrast"]
            b = values[f"radial.beam.R.legacy.r{k}.{s}_ms"] / field if field > 0 else np.nan
            if not (a == b or (np.isnan(a) and np.isnan(b))):
                raise ValueError(f"radial.R.r{k}.{s}_contrast: legacy {a!r} != generalized {b!r}")
