"""Complex FFT components at the top-ten distinct peaks (docs/fft_ablation_plan.md §11.2).

Per channel X in (C, R), unwindowed, no PSF correction, same plane as the base variant (Ω-mean removed, zero outside
Ω). Peaks: fourier_variants.distinct_peaks on the base power over the independent cells (the cells and rank order
behind peak.k*), canonical Hermitian representative. The complex coefficient is rephased from the FITS-CRPIX origin
to the catalogue position c (pixels, may be fractional): z_c = z_crpix · exp(2πi f·(c − crpix)), unit modulus,
so power is unchanged. Nyquist cells keep NumPy's f = −0.5 convention (unit modulus; their phase is convention-
dependent). U_j = z_j / sqrt(Σ_indep |z|²), computed after max-magnitude rescaling.

  pk.X.p{j}   |U_j|² (linear normalized power)    pk.X.re{j} / pk.X.im{j}   Re / Im of U_j
  pk.X.u{j} / pk.X.v{j}   signed (u, v) of the peak cell in cycles per beam
  pk.X.avail{j}           1 if rank j exists, else 0 (then p/re/im/u/v are NaN)
  pk.X.zero               1 if the channel has zero / non-finite total power (then every rank is unavailable)
j = 1..10. p_j = re_j² + im_j² is checked per case against the unrephased power.
"""
from __future__ import annotations

import math

import numpy as np

from scripts.features import fourier, fourier_variants as fv

FEATURE_VERSION = 1
N_PEAKS = 10
CHANNELS = ("C", "R")
SIGNAL = ("p", "re", "im")
CONTROL = ("u", "v", "avail")
NAMES = tuple(f"pk.{ch}.{k}{j}" for ch in CHANNELS for k in (*SIGNAL, *CONTROL) for j in range(1, N_PEAKS + 1)) + \
    tuple(f"pk.{ch}.zero" for ch in CHANNELS)


def columns(ch, kind):
    """Model columns of one arm part: kind 'p' (P10), 'ri' (RI10) or 'controls' (coordinates, availability, zero)."""
    keys = dict(p=("p",), ri=("re", "im"), controls=CONTROL)[kind]
    out = [f"pk.{ch}.{k}{j}" for k in keys for j in range(1, N_PEAKS + 1)]
    return out + ([f"pk.{ch}.zero"] if kind == "controls" else [])


def rephased_fft(x, omega, header, centre):
    """(z with its phase origin at pixel `centre` (x, y; 0-based), u, v), display order; |z| as fourier.power."""
    y = np.where(omega, x - x[omega].mean(), 0.)
    z, u, v = fourier.phase_centered_fft(y, header)
    p0 = np.asarray([float(header["CRPIX1"]), float(header["CRPIX2"])]) - 1
    fy, fx = np.meshgrid(np.fft.fftfreq(y.shape[0]), np.fft.fftfreq(y.shape[1]), indexing="ij")
    d = np.asarray(centre, float) - p0
    return z * np.fft.fftshift(np.exp(2j * np.pi * (fx * d[0] + fy * d[1]))), u, v


def channel_features(ch, x, omega, header, centre):
    out = {n: np.nan for n in NAMES if n.startswith(f"pk.{ch}.")}
    out.update({f"pk.{ch}.avail{j}": 0. for j in range(1, N_PEAKS + 1)})
    z, u, v = rephased_fft(x, omega, header, centre)
    shape = z.shape
    indep = fourier.independent_cells(shape)
    P = np.abs(z) ** 2
    m = float(np.abs(z[indep]).max()) if indep.any() else 0.
    if not (np.isfinite(m) and m > 0):
        out[f"pk.{ch}.zero"] = 1.
        return out
    out[f"pk.{ch}.zero"] = 0.
    zz = z / m
    U = zz / math.sqrt(float(np.sum(np.abs(zz[indep]) ** 2)))
    canon = fv.canonical_index(shape)
    flat_p = np.where(indep.ravel(), P.ravel(), 0.)
    peaks = fv.distinct_peaks(flat_p[canon].reshape(shape), indep.ravel()[canon].reshape(shape))[:N_PEAKS]
    beam = math.radians(math.sqrt(header["BMAJ"] * header["BMIN"]))
    total = float(P[indep].sum())
    for j, c in enumerate(peaks, 1):
        w = U.ravel()[c]
        p = float(abs(w) ** 2)
        if not math.isclose(p, flat_p[c] / total, rel_tol=1e-9, abs_tol=1e-15):
            raise ValueError(f"{ch} peak {j}: |U|² {p!r} differs from the unrephased power share {flat_p[c] / total!r}")
        out.update({f"pk.{ch}.p{j}": p, f"pk.{ch}.re{j}": float(w.real), f"pk.{ch}.im{j}": float(w.imag),
                    f"pk.{ch}.u{j}": float(u.ravel()[c] * beam), f"pk.{ch}.v{j}": float(v.ravel()[c] * beam),
                    f"pk.{ch}.avail{j}": 1.})
    return out


def features(planes, centre):
    """All NAMES for one case; centre = 0-based pixel (x, y) of the catalogue position."""
    out = {}
    for ch in CHANNELS:
        out.update(channel_features(ch, planes[ch], planes["omega"], planes["header"], centre))
    return {n: out[n] for n in NAMES}
