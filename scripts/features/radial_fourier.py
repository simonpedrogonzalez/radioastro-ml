"""Image-space angular harmonics per radial ring (docs/radial_fourier_plan.md §2).

Per geometry (beam, circ) and channel (C, R on the catalogue-centred image grid; PSF/max|PSF| on its own centre),
rings [lo, min(hi, r_full)) with lo >= 0.5: C 0.5,1,2,4,r_full; R and PSF 0.5,2,4,8,16,r_full. A ring is sampled
on n_theta equally spaced angles (power of two >= 64, tangential step <= 0.5 native pixel at the outer edge) and
radial midpoints spaced <= 0.25 native pixel, by bilinear interpolation from valid pixels only (a ring with any
invalid donor is unavailable, never zero-filled). Samples are averaged over radius with weights proportional to r,
giving f_j(theta), and streamed in chunks of <= 1e6 samples. The sign-split profiles rectify the same samples.

  mu_j = mean f_j;  z_jm = a + ib, a = 2 mean(f_j cos m theta), b = 2 mean(f_j sin m theta);  m = 1..6
  L1_j = r-weighted mean |x|;  Q = sqrt(area-weighted mean x² over the channel's available rings)
Orders are kept only where 2 pi r_lo / m >= 2 beam FWHM (worst tangent width) and >= 4 native pixels; other
orders are NaN. Ratios, magnitudes, pooling and products are formed by the ablation builder from these columns.
"""
from __future__ import annotations

import math

import numpy as np

from scripts.features.polar_geometry import GEOMETRIES

EDGES = {"C": (.5, 1, 2, 4, None), "R": (.5, 2, 4, 8, 16, None), "PSF": (.5, 2, 4, 8, 16, None)}
MAX_ORDER = 6
MIN_ANGLES = 64
CHUNK = 1_000_000
SIGNS = {"C": ("", "_pos", "_neg"), "R": ("", "_pos", "_neg"), "PSF": ("",)}
SAMPLING_TOL = .01           # frozen: |dA| <= 0.01 max(A, Q) for 2x angles and half radial step


def n_rings(ch):
    return len(EDGES[ch]) - 1


def names():
    out = []
    for g in GEOMETRIES:
        for ch in EDGES:
            for j in range(n_rings(ch)):
                out += [f"radial_fourier.{g}.{ch}.r{j}.{s}" for s in ("valid", "area", "mu", "L1")]
                out += [f"radial_fourier.{g}.{ch}{v}.r{j}.m{m}.{p}" for v in SIGNS[ch]
                        for m in range(1, MAX_ORDER + 1) for p in "ab"]
            out += [f"radial_fourier.{g}.{ch}.{s}" for s in ("Q", "zero")]
    return tuple(out)


NAMES = names()


def max_order(geo, lo):
    """Largest m with 2 pi lo / m >= 2 wmax (beam resolution) and 2 pi lo smin / m >= 4 (native pixels)."""
    return min(MAX_ORDER, int(math.floor(min(math.pi * lo / geo["wmax"], math.pi * lo * geo["smin"] / 2) + 1e-12)))


def ring_plan(geo, lo, hi, angle_factor=1, radial_factor=1):
    hi = geo["r_full"] if hi is None else min(hi, geo["r_full"])
    if not hi > lo:
        return None
    up = lambda v: math.ceil(v - 1e-9)                     # robust to round-off in the geometry
    n_theta = max(MIN_ANGLES, 2 ** up(math.log2(2 * math.pi * hi * geo["smax"] / .5))) * angle_factor
    n_r = up((hi - lo) * geo["smax"] / .25) * radial_factor        # 0.5 px failed the frozen check (C core)
    return lo + (np.arange(n_r) + .5) * (hi - lo) / n_r, n_theta, hi


def sample(images, geo, radii, n_theta):
    """Bilinear samples (n_images, len(radii), n_theta) and whether every donor pixel is valid."""
    th = 2 * np.pi * np.arange(n_theta) / n_theta
    u, v = radii[:, None] * np.cos(th), radii[:, None] * np.sin(th)
    Si = geo["Sinv"]
    x = geo["centre"][0] + Si[0, 0] * u + Si[0, 1] * v
    y = geo["centre"][1] + Si[1, 0] * u + Si[1, 1] * v
    ny, nx = geo["valid"].shape
    i0, j0 = np.floor(x).astype(int), np.floor(y).astype(int)
    inside = (i0 >= 0) & (j0 >= 0) & (i0 + 1 < nx) & (j0 + 1 < ny)
    i0, j0 = np.clip(i0, 0, nx - 2), np.clip(j0, 0, ny - 2)
    fx, fy = x - i0, y - j0
    ok = inside & geo["valid"][j0, i0] & geo["valid"][j0, i0 + 1] & geo["valid"][j0 + 1, i0] & geo["valid"][j0 + 1, i0 + 1]
    vals = np.stack([img[j0, i0] * (1 - fx) * (1 - fy) + img[j0, i0 + 1] * fx * (1 - fy)
                     + img[j0 + 1, i0] * (1 - fx) * fy + img[j0 + 1, i0 + 1] * fx * fy for img in images])
    return vals, bool(ok.all())


def ring_profiles(images, geo, lo, hi, angle_factor=1, radial_factor=1):
    """(profiles (n_images, 3 signs, n_theta), L1, mean square, area) of one ring, or None if unavailable."""
    plan = ring_plan(geo, lo, hi, angle_factor, radial_factor)
    if plan is None:
        return None
    radii, n_theta, hi = plan
    acc = np.zeros((len(images), 3, n_theta))
    l1 = ms = 0.
    step = max(1, CHUNK // n_theta)
    for s in range(0, len(radii), step):
        r = radii[s:s + step]
        vals, ok = sample(images, geo, r, n_theta)
        if not ok:
            return None
        w = r[None, :, None]
        acc += np.stack([(w * vals).sum(1), (w * np.maximum(vals, 0)).sum(1), (w * np.maximum(-vals, 0)).sum(1)], 1)
        l1 = l1 + (w * np.abs(vals)).sum((1, 2)) / n_theta
        ms = ms + (w * vals * vals).sum((1, 2)) / n_theta
    wsum = radii.sum()
    return acc / wsum, l1 / wsum, ms / wsum, math.pi * (hi * hi - lo * lo)


def coefficients(f):
    """mu and z_m = a_m + i b_m (m = 1..MAX_ORDER) of equally spaced samples f (..., n_theta)."""
    F = np.fft.rfft(f, axis=-1) / f.shape[-1]
    return F[..., 0].real, 2 * np.conj(F[..., 1:MAX_ORDER + 1])


def channel_features(prefix, ch, img, geo, angle_factor=1, radial_factor=1):
    """All columns of one channel plane in one geometry."""
    out, areas, mss = {}, [], []
    for j, (lo, hi) in enumerate(zip(EDGES[ch][:-1], EDGES[ch][1:])):
        prof = ring_profiles([img], geo, lo, hi, angle_factor, radial_factor)
        base = f"{prefix}.{ch}.r{j}"
        if prof is None:
            out.update({f"{base}.valid": 0., f"{base}.area": np.nan, f"{base}.mu": np.nan, f"{base}.L1": np.nan})
            out.update({f"{prefix}.{ch}{v}.r{j}.m{m}.{p}": np.nan for v in SIGNS[ch]
                        for m in range(1, MAX_ORDER + 1) for p in "ab"})
            continue
        f, l1, ms, area = prof
        mu, z = coefficients(f[0])                                       # (3 signs,), (3 signs, MAX_ORDER)
        keep = max_order(geo, lo)
        out.update({f"{base}.valid": 1., f"{base}.area": area, f"{base}.mu": float(mu[0]), f"{base}.L1": float(l1[0])})
        for i, v in enumerate(SIGNS[ch]):
            for m in range(1, MAX_ORDER + 1):
                zz = z[i, m - 1] if m <= keep else complex(np.nan, np.nan)
                out[f"{prefix}.{ch}{v}.r{j}.m{m}.a"], out[f"{prefix}.{ch}{v}.r{j}.m{m}.b"] = float(zz.real), float(zz.imag)
        areas.append(area); mss.append(float(ms[0]))
    Q = math.sqrt(np.dot(areas, mss) / sum(areas)) if areas else np.nan
    out.update({f"{prefix}.{ch}.Q": Q, f"{prefix}.{ch}.zero": float(Q == 0) if areas else np.nan})
    return out


def psf_plane(psf):
    finite = np.isfinite(psf)
    peak = float(np.abs(psf[finite]).max()) if finite.any() else 0.
    return np.where(finite, psf, 0.) / peak if peak > 0 else np.zeros_like(psf)


def features(planes, geos, angle_factor=1, radial_factor=1):
    out = {}
    P = psf_plane(planes["psf"])
    for g in GEOMETRIES:
        prefix = f"radial_fourier.{g}"
        for ch, img, geo in (("C", planes["C"], geos[g]), ("R", planes["R"], geos[g]), ("PSF", P, geos[f"psf.{g}"])):
            out.update(channel_features(prefix, ch, img, geo, angle_factor, radial_factor))
    return out


def sampling_check(planes, geos, base=None):
    """Frozen-tolerance comparison against 2x angles and half radial step: |dz| (amplitude AND phase) and |dmu|
    <= 0.01 max(|z|, Q). Fails on an empty aperture (no available ring) or a value that is finite at one sampling
    and missing at the other."""
    base = base or features(planes, geos)
    worst, n, fails = 0., 0, []
    for label, kw in (("2x angles", dict(angle_factor=2)), ("half radial step", dict(radial_factor=2))):
        alt = features(planes, geos, **kw)
        for g in GEOMETRIES:
            for ch in EDGES:
                Q = base[f"radial_fourier.{g}.{ch}.Q"]
                if not np.isfinite(Q):
                    fails.append(f"{label}: {g}.{ch} has an empty aperture (no available ring)")
                    continue
                if Q == 0:
                    continue
                for j in range(n_rings(ch)):
                    pairs = [(f"r{j}.mu", base[f"radial_fourier.{g}.{ch}.r{j}.mu"], alt[f"radial_fourier.{g}.{ch}.r{j}.mu"])]
                    for v in SIGNS[ch]:
                        for m in range(1, MAX_ORDER + 1):
                            k = f"radial_fourier.{g}.{ch}{v}.r{j}.m{m}"
                            pairs.append((f"{v}r{j}.m{m}", complex(base[k + ".a"], base[k + ".b"]),
                                          complex(alt[k + ".a"], alt[k + ".b"])))
                    for name, x, y in pairs:
                        if np.isnan(x) and np.isnan(y):
                            continue
                        n += 1
                        if np.isnan(x) != np.isnan(y):
                            fails.append(f"{label}: {g}.{ch}.{name} availability differs ({x:.4g} vs {y:.4g})")
                            worst = np.inf
                            continue
                        excess = abs(x - y) / (SAMPLING_TOL * max(abs(x), Q))
                        worst = max(worst, excess)
                        if excess > 1:
                            fails.append(f"{label}: {g}.{ch}.{name} {x:.4g} vs {y:.4g} (Q {Q:.3g})")
    return dict(n_modes=n, worst_fraction_of_tolerance=worst, failures=fails[:20], n_failures=len(fails),
                passed=not fails)
