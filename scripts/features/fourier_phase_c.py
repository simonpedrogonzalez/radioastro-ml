"""Accumulated amplitude shares and amplitude-weighted phase moments of the CLEAN-model (C) FFT (Week 14 TODO 1,
C-channel extension of docs/fft_ablation_plan.md §12).

The C plane is scripts.features.planes C = convolve_model(model, clean header) / s, the plane of eC and of the
variant table's C.base.* columns. Everything else is fourier_phase.py's arithmetic, reused unchanged (that module is
not edited, so the residual phase tables and every fit tied to their code hash stay valid): the same catalogue-
centred FFT (fourier_peaks.rephased_fft: Ω-mean removed, zero outside Ω, no taper, phase origin at the catalogue
position), the same support (independent non-DC cells), the same cuts and moments. Only the prefix changes:

  ph.C.A.<cut>     log10 amplitude share of the top-ranked cells (cuts k1 k3 k10 k30 p0.1 p1); control z in the model
  ph.C.M2, ph.C.M4 Σ A cos(m φ) / Σ A over ALL supported cells; used directly
  ph.C.zero        1 if the supported C spectrum is zero (empty CLEAN model): every value missing; diagnostic only
  ph.C.diag.P.<cut>   log10 power share of the same amplitude-ranked cells; must equal the variant table's C.base.S.<cut>
  ph.C.diag.nyquist_amp_frac

Ideal case: a real image that is point-symmetric about the phase origin has a real spectrum (φ = 0 or π), so
M2 = M4 = 1; a CLEAN model that is asymmetric or offset from the catalogue position lowers them.
"""
from __future__ import annotations

import numpy as np

from scripts.features import fourier, fourier_peaks as fp, fourier_phase as fph

FEATURE_VERSION = 1
PREFIX_R, PREFIX = "ph.R.", "ph.C."
rename = lambda n: PREFIX + n[len(PREFIX_R):]
NAMES = tuple(rename(n) for n in fph.NAMES)
AMP = tuple(rename(n) for n in fph.AMP)
MOMENTS = tuple(rename(n) for n in fph.MOMENTS)
INPUTS = (*AMP, *MOMENTS)
CUTS = fph.CUTS


def is_share(name):
    return name.startswith(PREFIX + "A.")


def from_coefficients(z, keep):
    return {rename(k): v for k, v in fph.from_coefficients(z, keep).items()}


def features(planes, centre):
    """All NAMES for one case: C plane of scripts.features.planes.load_case; centre = 0-based catalogue pixel (x, y)."""
    x = planes["C"]
    if not np.all(np.isfinite(x[planes["omega"]])):
        raise ValueError("Non-finite C pixels inside Ω")
    z, _, _ = fp.rephased_fft(x, planes["omega"], planes["header"], centre)
    return from_coefficients(z, fourier.independent_cells(z.shape))
