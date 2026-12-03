"""Energy-variant statistics (docs/energy_ablation_plan.md §2): the two new residual summaries and the check values
of the nominal-RMS conversion. The legacy energy block (scripts/features/energy.py, E0) is not changed.

Over the same valid pixels Omega and the same s = max(max_Omega |restored|, nominal RMS) as E0:
  R.tail1_frac   k = max(1, ceil(0.01 N)) largest |R| of the N valid residual pixels: their squared-energy sum over
                 the whole field's, after dividing every value by max |R| (no underflow/overflow). In [k/N, 1].
                 All-zero residual: missing, tail1_ok = 0; otherwise tail1_ok = 1. A concentration statistic, not a
                 significance estimate; one fixed 1% cutoff.
  R.mean_over_s  signed mean(R) / s (the images used by any other feature are not changed).
  nominal_rms    the plan's nominal RMS of the source (the value already in s), never corruption strength or truth.
  check.R_over_nrms.*  energy.stats of R / nominal_rms computed directly from the pixels; the ablation uses the
                 conversion of the cached E0 R/s statistics (x s / nominal_rms, squared for the mean squares) and
                 checks it against these values.
"""
from __future__ import annotations

import math

import numpy as np

from scripts.features import energy

FEATURE_VERSION = 1
TAIL_FRACTION = .01
CHECK = tuple(f"check.R_over_nrms.{s}" for s in energy.STATS)
NAMES = ("energy_v.nominal_rms", "energy_v.log10_s", "energy_v.R.tail1_frac", "energy_v.R.tail1_ok",
         "energy_v.R.mean_over_s", *CHECK)
POWER = dict(rms=1, mean_abs=1, pos_ms=2, neg_ms=2, max_abs=1)       # moment of each energy.STATS entry


def tail(x):
    """(fraction, ok) of the top-1% |x| energy among the 1-D valid pixels x."""
    a = np.abs(np.asarray(x, float))
    M = float(a.max()) if a.size else 0.
    if not M > 0:
        return np.nan, 0.
    a = a / M
    k = max(1, math.ceil(TAIL_FRACTION * a.size))
    top = np.partition(a, a.size - k)[a.size - k:]
    return float((top * top).sum() / (a * a).sum()), 1.


def scale(I, omega, nominal_rms):
    """s exactly as scripts.features.planes.load_case."""
    return max(float(np.max(np.abs(I[omega]))), float(nominal_rms))


def features(R, I, omega, nominal_rms):
    r = np.asarray(R, float)[omega]
    s = scale(I, omega, nominal_rms)
    frac, ok = tail(r)
    n = float(nominal_rms)
    check = energy.stats(r / n) if np.isfinite(n) and n > 0 else [np.nan] * len(CHECK)
    return dict(zip(NAMES, [n, math.log10(s), frac, ok, float(r.mean()) / s, *check]))


def to_noise(stats_over_s, s, nominal_rms):
    """E0's R/s statistics -> R/nominal_rms (first moments x s/n, mean squares x (s/n)^2); missing unless n is finite
    and positive. stats_over_s: {stat: array}."""
    n = np.asarray(nominal_rms, float)
    good = np.isfinite(n) & (n > 0)
    ratio = np.where(good, np.asarray(s, float) / np.where(good, n, 1), np.nan)
    return {k: v * ratio ** POWER[k] for k, v in stats_over_s.items()}
