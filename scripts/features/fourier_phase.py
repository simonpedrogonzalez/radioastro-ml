"""Accumulated amplitude and amplitude-weighted phase moments of the residual FFT (docs/fft_ablation_plan.md §12).

R only. The plane is §11's catalogue-centred FFT (fourier_peaks.rephased_fft): Ω-mean removed, zero outside Ω, no
taper, no PSF correction, phase origin moved from FITS CRPIX to the catalogue position (unit modulus). Support =
R0's: the independent non-DC cells (fourier.independent_cells, canonical Hermitian representative; Nyquist cells keep
NumPy's f = −0.5 convention, so their phases are convention-dependent). F_j = A_j exp(i φ_j), rescaled by the maximum
supported |F| before any sum.

  ph.R.A.<cut>     log10 of the amplitude share Σ_top-k A / Σ A, cuts k1 k3 k10 k30 p0.1 p1 with R0's rounding
                   (top min(k, n); top min(ceil(f n), n)). Ranked cells, not distinct peaks. The experiment turns
                   them into training-control z exactly as R0's power shares.
  ph.R.M2, ph.R.M4 M_m = Σ A_j cos(m φ_j) / Σ A_j over ALL supported cells; signed, in [−1, 1], used directly.
                   cos(m φ) with even m is the same for both members of a conjugate pair, so the representative
                   choice does not matter; both are invariant to an overall positive scale and to a sign reversal.
  ph.R.zero        1 if the supported spectrum is zero (then every value is missing); diagnostic, not a model input
  ph.R.diag.P.<cut>   log10 POWER share of the same amplitude-ranked cells; the runner checks it equals R.base.S.<cut>
                   of the variant table (same cells, same ranking as R0)
  ph.R.diag.nyquist_amp_frac   amplitude fraction on Nyquist cells (their phase depends on the convention)

Zero coefficients have zero weight and need no phase; nothing divides by an individual coefficient, PSF value or
phase resultant. Non-finite input is an extraction error.
"""
from __future__ import annotations

import math

import numpy as np

from scripts.features import fourier, fourier_peaks as fp

FEATURE_VERSION = 1
CUTS = (("k1", 1, None), ("k3", 3, None), ("k10", 10, None), ("k30", 30, None), ("p0.1", None, .001), ("p1", None, .01))
ORDERS = (2, 4)
AMP = tuple(f"ph.R.A.{c}" for c, _, _ in CUTS)
MOMENTS = tuple(f"ph.R.M{m}" for m in ORDERS)
DIAG = (*(f"ph.R.diag.P.{c}" for c, _, _ in CUTS), "ph.R.diag.nyquist_amp_frac")
NAMES = (*AMP, *MOMENTS, "ph.R.zero", *DIAG)
BLOCKS = dict(Ramp=AMP, M2=("ph.R.M2",), M4=("ph.R.M4",))


def is_share(name):
    """Amplitude-share columns get the training-control z transform; the moments are used directly."""
    return name.startswith("ph.R.A.")


def cut_index(cut, n):
    _, k, f = cut
    return min(k, n) - 1 if k else min(math.ceil(f * n), n) - 1


def moments(z, orders=ORDERS):
    """Amplitude-weighted phase moments Σ |z| cos(m arg z) / Σ |z| of the coefficients z (any shape); NaN if all
    zero. cos(m φ) = Re((z/|z|)^m), computed only where |z| > 0 after max-magnitude rescaling."""
    z = np.asarray(z, complex).ravel()
    m = float(np.abs(z).max()) if z.size else 0.
    if not (np.isfinite(m) and m > 0):
        return {k: np.nan for k in orders}
    z = z / m
    a = np.abs(z)
    nz = a > 0
    phi = np.angle(z[nz])
    return {k: float(np.sum(a[nz] * np.cos(k * phi)) / a.sum()) for k in orders}


def nyquist_cells(shape):
    """Display-order mask of cells at NumPy's f = −0.5 on either axis (even axes only)."""
    fy = np.fft.fftshift(np.fft.fftfreq(shape[0]))
    fx = np.fft.fftshift(np.fft.fftfreq(shape[1]))
    return (fy[:, None] == -.5) | (fx[None, :] == -.5)


def from_coefficients(z, keep):
    """All NAMES from a display-order complex plane z and its supported cells keep (independent, non-DC)."""
    out = dict.fromkeys(NAMES, np.nan)
    if not np.all(np.isfinite(z[keep])):
        raise ValueError("Non-finite Fourier coefficients")
    zz = z[keep]
    m = float(np.abs(zz).max()) if zz.size else 0.
    if not m > 0:
        out["ph.R.zero"] = 1.
        return out
    out["ph.R.zero"] = 0.
    zz = zz / m
    A = np.abs(zz)
    P = A ** 2
    n = len(A)
    order = np.argsort(-A, kind="stable")
    cumA, cumP = np.cumsum(A[order]) / A.sum(), np.cumsum(P[order]) / P.sum()
    for cut in CUTS:
        i = cut_index(cut, n)
        out[f"ph.R.A.{cut[0]}"] = math.log10(cumA[i])
        out[f"ph.R.diag.P.{cut[0]}"] = math.log10(cumP[i])
    out.update({f"ph.R.M{k}": v for k, v in moments(zz).items()})
    out["ph.R.diag.nyquist_amp_frac"] = float(A[nyquist_cells(z.shape)[keep]].sum() / A.sum())
    return out


def features(planes, centre):
    """All NAMES for one case: R plane of scripts.features.planes.load_case; centre = 0-based catalogue pixel (x, y)."""
    x = planes["R"]
    if not np.all(np.isfinite(x[planes["omega"]])):
        raise ValueError("Non-finite residual pixels inside Ω")
    z, _, _ = fp.rephased_fft(x, planes["omega"], planes["header"], centre)
    return from_coefficients(z, fourier.independent_cells(z.shape))


def phase_samples(planes, centre):
    """(φ, A) of the supported residual cells, for the display-only amplitude-weighted phase histograms."""
    z, _, _ = fp.rephased_fft(planes["R"], planes["omega"], planes["header"], centre)
    zz = z[fourier.independent_cells(z.shape)]
    return np.angle(zz), np.abs(zz)
