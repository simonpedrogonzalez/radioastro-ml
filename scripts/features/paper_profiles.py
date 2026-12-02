"""Paper-style radial harmonic profiles, adapted for signed radio images (docs/radial_fourier_plan.md §8).

Odewahn et al. (2002) §2.2–2.3 adaptation, frozen before any fit:
  rings      17 equal-width bins, edges linspace(0.5, r_full, 18) of the beam geometry (catalogue centre, beam axes,
             rho = 1 at one FWHM), identical for C and R; r_full is the complete-aperture radius of that case.
  sampling   radial_fourier.ring_profiles: bilinear, valid donors only, adaptive angles, radial step <= 0.25 px,
             radial weights proportional to r. A ring with an invalid donor is unavailable.
  orders     m = 1..5, kept only below the radial_fourier resolution guard (max_order); other orders are missing.
  amplitude  u_jm = |z_jm| / L1_j, z from the profile rescaled by its maximum absolute value (no underflow);
             L1 = r-weighted mean |x| before signed cancellation (= the paper's mean for nonnegative images).
             0 <= u <= 2 is an analytic identity and is asserted, never clipped.
  faint ring L1_j <= 1e-6 Q (Q = channel RMS over its available bins) is below the minimum reliable ring brightness:
             u = 0 and no phase, exactly like a zero ring. C = model (x) restoring beam is computed by FFT, so rings
             outside a compact model hold only round-off (~1e-16 Q) or negligible beam tails; their ratio |z|/L1 is
             bounded but meaningless (a 2e-18 ring gave u = 0.708, and 0.035 after a negligible perturbation). The
             ring's mu and L1 stay in the controls, so faintness itself remains visible.
  phase      psi = atan2(b, a) = m theta0, stored as cos psi, sin psi; kept only on a reliable ring with u > 0.05
             (|z| > 5% of that ring's own L1). v1 used |z| > 0.05 Q, which compares an outer ring with the channel
             RMS and, for C (Q dominated by the core), suppressed 2/3 of the phases of reliable rings. ok = 1 if the
             phase is kept, 0 if supported but suppressed/faint/unavailable ring, missing if the order is unsupported.
  controls   per bin valid, unnormalized mean mu and L1; per channel Q and zero flag; r_full and bin width (beam units).
PSF harmonics are excluded. Columns: paper.{C,R}.r{j}.{valid,mu,L1}, paper.{C,R}.r{j}.m{m}.{u,cos,sin,ok},
paper.{C,R}.{Q,zero}, paper.{r_full,width}; j = 0..16, m = 1..5.
"""
from __future__ import annotations

import math

import numpy as np

from scripts.features import radial_fourier as rf

FEATURE_VERSION = 2
N_BINS = 17
ORDERS = 5
PHASE_FLOOR = .05          # of the ring's own L1 (u > PHASE_FLOOR)
RING_FLOOR = 1e-6          # of the channel Q: minimum reliable ring brightness
GEOMETRY = "beam"
CHANNELS = ("C", "R")
U_MAX = 2 * (1 + 1e-9)


def names():
    out = []
    for ch in CHANNELS:
        for j in range(N_BINS):
            out += [f"paper.{ch}.r{j}.{s}" for s in ("valid", "mu", "L1")]
            out += [f"paper.{ch}.r{j}.m{m}.{s}" for m in range(1, ORDERS + 1) for s in ("u", "cos", "sin", "ok")]
        out += [f"paper.{ch}.{s}" for s in ("Q", "zero")]
    return tuple(out + ["paper.r_full", "paper.width"])


NAMES = names()


def amplitude_group(ch, m):
    return [f"paper.{ch}.r{j}.m{m}.u" for j in range(N_BINS)]


def phase_group(ch, m):
    return [f"paper.{ch}.r{j}.m{m}.{s}" for s in ("cos", "sin") for j in range(N_BINS)]


def controls():
    """P0: nonangular controls of the new bins (log10 s is added by the builder from the polar table)."""
    return [f"paper.{ch}.r{j}.{s}" for ch in CHANNELS for j in range(N_BINS) for s in ("valid", "mu", "L1")] + \
        [f"paper.{ch}.{s}" for ch in CHANNELS for s in ("Q", "zero")]


def phase_flags():
    return [f"paper.{ch}.r{j}.m{m}.ok" for ch in CHANNELS for m in range(1, ORDERS + 1) for j in range(N_BINS)]


def edges(r_full):
    return np.linspace(.5, r_full, N_BINS + 1)


def raw(planes, geo, angle_factor=1, radial_factor=1):
    """Per channel and bin: None (unavailable) or dict(mu, L1, ms, area, z (ORDERS complex, nan where unsupported),
    scaled_u (ORDERS, nan where unsupported)); plus the bins' order limits."""
    r_full = geo["r_full"]
    out = {ch: [None] * N_BINS for ch in CHANNELS}
    keep = [0] * N_BINS
    if not r_full > .5:
        return out, keep
    e = edges(r_full)
    for j, (lo, hi) in enumerate(zip(e[:-1], e[1:])):
        keep[j] = min(ORDERS, rf.max_order(geo, lo))
        prof = rf.ring_profiles([planes["C"], planes["R"]], geo, float(lo), float(hi), angle_factor, radial_factor)
        if prof is None:
            continue
        f, l1, ms, area = prof
        for i, ch in enumerate(CHANNELS):
            mu, z = rf.coefficients(f[i, 0])
            z = np.where(np.arange(1, ORDERS + 1) <= keep[j], z[:ORDERS], complex(np.nan, np.nan))
            L1 = float(l1[i])
            if L1 > 0:
                M = max(float(np.abs(f[i, 0]).max()), L1)        # rescale this ring's samples by their max |value|
                _, zs = rf.coefficients(f[i, 0] / M)
                u = np.abs(zs[:ORDERS]) / (L1 / M)
            else:
                u = np.zeros(ORDERS)                             # exactly zero ring: zero amplitudes
            u = np.where(np.arange(1, ORDERS + 1) <= keep[j], u, np.nan)
            if np.nanmax(u, initial=0) > U_MAX:
                raise ValueError(f"paper {ch} bin {j}: u = {np.nanmax(u)!r} > 2 violates |z| <= 2 L1")
            out[ch][j] = dict(mu=float(mu), L1=L1, ms=float(ms[i]), area=area, z=z, u=u)
    return out, keep


def channel_Q(rings):
    got = [r for r in rings if r is not None]
    if not got:
        return np.nan
    return math.sqrt(sum(r["area"] * r["ms"] for r in got) / sum(r["area"] for r in got))


def features(planes, geo, angle_factor=1, radial_factor=1):
    """All NAMES for one case (beam geometry of the catalogue position)."""
    rings, keep = raw(planes, geo, angle_factor, radial_factor)
    out = {n: np.nan for n in NAMES}
    r_full = geo["r_full"]
    out["paper.r_full"] = r_full
    out["paper.width"] = (r_full - .5) / N_BINS if r_full > .5 else np.nan
    for ch in CHANNELS:
        Q = channel_Q(rings[ch])
        out[f"paper.{ch}.Q"] = Q
        out[f"paper.{ch}.zero"] = float(Q == 0) if np.isfinite(Q) else np.nan
        for j, r in enumerate(rings[ch]):
            b = f"paper.{ch}.r{j}"
            out[f"{b}.valid"] = float(r is not None)
            for m in range(1, keep[j] + 1):
                out[f"{b}.m{m}.ok"] = 0.
            if r is None:
                continue
            out[f"{b}.mu"], out[f"{b}.L1"] = r["mu"], r["L1"]
            faint = not r["L1"] > RING_FLOOR * Q                # also an exactly zero ring / zero channel
            for m in range(1, keep[j] + 1):
                z = r["z"][m - 1]
                out[f"{b}.m{m}.u"] = 0. if faint else float(r["u"][m - 1])
                if not faint and r["u"][m - 1] > PHASE_FLOOR:
                    out[f"{b}.m{m}.cos"], out[f"{b}.m{m}.sin"] = float(z.real / abs(z)), float(z.imag / abs(z))
                    out[f"{b}.m{m}.ok"] = 1.
    return out


def sampling_check(planes, geo):
    """radial_fourier's frozen rule on the 17-bin grid: |dz| (amplitude and phase) and |dmu| <= 0.01 max(|z|, Q) for
    2x angles and for half the radial step; an empty aperture or a value finite at one sampling and missing at the
    other fails."""
    base, _ = raw(planes, geo)
    worst, n, fails = 0., 0, []
    for label, kw in (("2x angles", dict(angle_factor=2)), ("half radial step", dict(radial_factor=2))):
        alt, _ = raw(planes, geo, **kw)
        for ch in CHANNELS:
            Q = channel_Q(base[ch])
            if not np.isfinite(Q):
                fails.append(f"{label}: {ch} has an empty aperture (no available bin)")
                continue
            if Q == 0:
                continue
            for j, (x, y) in enumerate(zip(base[ch], alt[ch])):
                if (x is None) != (y is None):
                    fails.append(f"{label}: {ch}.r{j} availability differs")
                    worst = np.inf
                    continue
                if x is None:
                    continue
                for name, p, q in [("mu", x["mu"], y["mu"])] + [(f"m{m}", x["z"][m - 1], y["z"][m - 1])
                                                                for m in range(1, ORDERS + 1)]:
                    if np.isnan(p) and np.isnan(q):
                        continue
                    n += 1
                    if np.isnan(p) != np.isnan(q):
                        fails.append(f"{label}: {ch}.r{j}.{name} availability differs")
                        worst = np.inf
                        continue
                    excess = abs(p - q) / (rf.SAMPLING_TOL * max(abs(p), Q))
                    worst = max(worst, excess)
                    if excess > 1:
                        fails.append(f"{label}: {ch}.r{j}.{name} {p:.4g} vs {q:.4g} (Q {Q:.3g})")
    return dict(n_modes=n, worst_fraction_of_tolerance=worst, failures=fails[:20], n_failures=len(fails),
                passed=not fails)


def reconstruct(values, geo, ch):
    """Signed image of mu_j + L1_j sum_m u_jm (cos psi cos m theta + sin psi sin m theta) on available bins (kept
    phases only); NaN outside. Shows exactly what the stored paper columns encode."""
    out = np.full(geo["r"].shape, np.nan)
    e = edges(values["paper.r_full"]) if values["paper.r_full"] > .5 else []
    for j, (lo, hi) in enumerate(zip(e[:-1], e[1:])):
        b = f"paper.{ch}.r{j}"
        if not values[f"{b}.valid"]:
            continue
        m_ = (geo["r"] >= lo) & (geo["r"] < hi)
        f = np.full(m_.sum(), values[f"{b}.mu"])
        for m in range(1, ORDERS + 1):
            if values.get(f"{b}.m{m}.ok") == 1:
                A = values[f"{b}.m{m}.u"] * values[f"{b}.L1"]
                f = f + A * (values[f"{b}.m{m}.cos"] * np.cos(m * geo["theta"][m_])
                             + values[f"{b}.m{m}.sin"] * np.sin(m * geo["theta"][m_]))
        out[m_] = f
    return out
