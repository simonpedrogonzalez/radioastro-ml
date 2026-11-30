"""Fourier-feature variants for the FFT ablations (docs/fft_ablation_plan.md §2).

Every column is named <channel>.<variant>.<key>. Channels: C = convolved CLEAN model / s, R = residual / s,
M = raw CLEAN components / s (M0). Variants (all on independent non-DC cells, as scripts/features/fourier.py):

  base     no window, all cells (C, R, M)                      win      Tukey(0.25) window (C, R)
  mask     R, PSF support D >= 0.001, rank P_R                 half     R, same support, rank P_R / D^0.5
  q        R, same support, rank P_R / D (legacy fft.Rq)       maskwin  windowed R, the unwindowed support
  qwin     windowed R / windowed-PSF D (floored at 0.001), on the unwindowed support

D = P_PSF / max over independent cells. Ranking weights are normalized to sum one, so the constant max P_PSF
does not matter (weights use P_PSF itself; D only defines the support and the floor).

Keys of every variant (shares are log10 of a power share; the experiment turns them into training-control z):
  S.k1 S.k3 S.k10 S.k30          top 1/3/10/30 cells           S.p0.1 S.p0.3 S.p1 S.p3   top 0.1/0.3/1/3 % of cells
  peak_cpb, angconc              legacy geometry (top-cell radius in cycles/beam; |Σ p e^{2iθ}|)
  peak.k1..k30                   heights of the 1/3/10/30 strongest distinct peaks / total
  patch.k1..k30                  power in radius-1 disks around those peaks (union, conjugates once) / total
  peak_angconc10, harm4          |Σ h e^{2iθ}| / Σ h over the top 10 peaks; |Σ p e^{4iθ}| over all cells
  n_peaks                        diagnostic (never a model input)
Radial keys, only for R.mask and R.q (docs/fft_ablation_plan.md §9; computed jointly by radial_pair):
  Ta.* / Tz.*                    T(v) of a = log10 p and of the local radial-background excess z, both on the
                                 cells valid in BOTH profiles (one common mask for every radial arm)
  H.med0..3, H.sc0..3            fitted background / detrended scatter at the four original log-band centres
  rad.valid_frac, rad.floor_frac, rad.unsupported_anchors   diagnostics
R.ctx.* are the five coverage descriptors; diag.* are extraction diagnostics.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.signal.windows import tukey

from scripts.features import fourier

TUKEY_ALPHA = .25
SUPPORT = 1e-3            # D >= SUPPORT keeps a cell; also the windowed-denominator floor
PEAK_SEPARATION = 3.      # Fourier pixels, distance modulo conjugacy and periodicity
CUTS = (1, 3, 10, 30)
PCTS = (("p0.1", .001), ("p0.3", .003), ("p1", .01), ("p3", .03))
FEATURE_VERSION = 2       # 2: local-linear radial reference (plan §9) replaces the four-band estimator
# Radial reference (plan §9). Frozen on the synthetic gate (scripts/check_radial_reference.py) before any ML.
H_BANDS = 4               # H is sampled at the centres of the four original equal-width log-radius bands
ANCHORS = 32              # equally spaced in t = log10(radius), both endpoints included
NEIGHBOURS = 64           # nearest cells in t (distance ties included), doubled as needed ...
MAX_NEIGHBOURS = 256      # ... up to this; beyond it the anchor is unsupported
MIN_RETAINED = 32         # retained cells after rejection, at >= MIN_RADII distinct radii
MIN_RADII = 3
REJECT_ROUNDS = 2         # reject leave-one-out residual > median + REJECT_K * max(1.4826 MAD, Z_FLOOR), refit
REJECT_K = 3.
Z_FLOOR = .05             # dex: scatter floor in rejection and in z
SHARE_KEYS = (*(f"S.k{k}" for k in CUTS), *(f"S.{n}" for n, _ in PCTS))
T_KEYS = ("k1", "k3", "k10", "k30", "p1", "peak_cpb")
KEYS = (*SHARE_KEYS, "peak_cpb", "angconc", *(f"peak.k{k}" for k in CUTS), *(f"patch.k{k}" for k in CUTS),
        "peak_angconc10", "harm4", "n_peaks")
RADIAL_KEYS = (*(f"Ta.{k}" for k in T_KEYS), *(f"Tz.{k}" for k in T_KEYS),
               *(f"H.med{b}" for b in range(H_BANDS)), *(f"H.sc{b}" for b in range(H_BANDS)),
               "rad.valid_frac", "rad.floor_frac", "rad.unsupported_anchors")
RADIAL_VARIANTS = ("mask", "q")
DIAGNOSTIC_KEYS = ("n_peaks", "rad.valid_frac", "rad.floor_frac", "rad.unsupported_anchors")
VARIANTS = (("C", "base"), ("C", "win"), ("M", "base"), ("R", "base"), ("R", "win"), ("R", "mask"), ("R", "half"),
            ("R", "q"), ("R", "maskwin"), ("R", "qwin"))
CTX_KEYS = ("retained_frac", "discarded_power_frac", "psf_eff_frac", "psf_angconc", "psf_mean_radius")
DIAG = ("diag.qwin.floor_cells", "diag.mask.n_cells", "diag.psf.D_p01", "diag.psf.D_p50")
NAMES = (*(f"{ch}.{v}.{k}" for ch, v in VARIANTS for k in KEYS),
         *(f"R.{v}.{k}" for v in RADIAL_VARIANTS for k in RADIAL_KEYS), *(f"R.ctx.{k}" for k in CTX_KEYS), *DIAG)
# Legacy check: these columns must equal scripts/features/fourier.py exactly.
LEGACY_KEYS = dict(zip(fourier.SPECTRUM_KEYS, ("S.k1", "S.k3", "S.k10", "S.k30", "S.p0.1", "S.p1", "peak_cpb", "angconc")))
LEGACY_MAP = {"C": "C.base", "R": "R.base", "Rq": "R.q"}


def is_share(name):
    """Log-share columns get the training-control z transform; everything else is used directly."""
    key = name.split(".", 2)[2]
    return key.startswith(("S.", "peak.k", "patch.k"))


# ---------------------------------------------------------------- geometry of the shifted Fourier plane

def partner_index(shape):
    """Flat index of the Hermitian partner of every cell, in fftshift (display) order."""
    ny, nx = shape
    iy, ix = np.indices(shape)
    return ((2 * (ny // 2) - iy) % ny) * nx + (2 * (nx // 2) - ix) % nx


def canonical_index(shape):
    """Flat index of each cell's representative among fourier.independent_cells (DC maps to itself)."""
    indep = fourier.independent_cells(shape).ravel()
    flat = np.arange(indep.size)
    return np.where(indep, flat, partner_index(shape).ravel())


def window(shape):
    return np.outer(tukey(shape[0], TUKEY_ALPHA), tukey(shape[1], TUKEY_ALPHA))


def windowed_plane(x, omega, w):
    """W·(x − Σ W x / Σ W) over Ω (zero outside Ω)."""
    w = np.where(omega, w, 0.)
    return w * (np.where(omega, x, 0.) - np.sum(w * np.where(omega, x, 0.)) / w.sum())


def plane_power(y, header):
    z, u, v = fourier.phase_centered_fft(y, header)
    return np.abs(z) ** 2, u, v


# ---------------------------------------------------------------- peaks

def _merge_periodic(labels, n):
    """Merge 8-connected components that touch across the periodic plane edges (union-find on label ids)."""
    parent = np.arange(n + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    pairs = []
    for d in (-1, 0, 1):   # bottom row <-> top row, last column <-> first column, including diagonals (corners)
        pairs.append((labels[-1, :], np.roll(labels[0, :], d)))
        pairs.append((labels[:, -1], np.roll(labels[:, 0], d)))
    for a, b in pairs:
        for x, y in zip(a[(a > 0) & (b > 0)], b[(a > 0) & (b > 0)]):
            rx, ry = find(x), find(y)
            if rx != ry:
                parent[max(rx, ry)] = min(rx, ry)
    root = np.asarray([find(i) for i in range(n + 1)])
    return root[labels]


def distinct_peaks(F, keep_full):
    """Distinct peaks of a Hermitian-symmetric, support-clipped plane F (2-D, display order).

    3×3 local maxima (periodic), plateaus labelled with periodic 8-connectivity and collapsed to one representative
    shared with their conjugate image (smallest canonical index), conjugate partners merged,
    then greedy suppression of peaks within PEAK_SEPARATION pixels of a stronger one (distance modulo conjugacy and
    periodicity). Returns canonical flat indices sorted by decreasing height (ties: smaller index first)."""
    shape = F.shape
    cand = (F > 0) & keep_full & (F >= ndimage.maximum_filter(F, size=3, mode="wrap"))
    if not cand.any():
        return np.zeros(0, int)
    labels, n = ndimage.label(cand, structure=np.ones((3, 3)))
    labels = _merge_periodic(labels, n)
    # Representative of a plateau = the smallest canonical (Hermitian-representative) index among its cells, so a
    # plateau and its conjugate image (separate components) collapse to the same peak.
    ids = np.unique(labels[labels > 0])
    canon = np.unique(ndimage.minimum(canonical_index(shape).reshape(shape), labels, index=ids).astype(int))
    canon = canon[np.lexsort((canon, -F.ravel()[canon]))]
    # Greedy suppression: stamp a disk of radius PEAK_SEPARATION around each accepted peak and its conjugate
    # (periodic); a later (weaker) peak is accepted only if its cell is unstamped. Equivalent to testing the
    # distance to every stronger accepted peak modulo conjugacy and periodicity.
    ny, nx = shape
    r = int(PEAK_SEPARATION)
    oy, ox = np.mgrid[-r:r + 1, -r:r + 1]
    disk = np.hypot(oy, ox) <= PEAK_SEPARATION
    oy, ox = oy[disk], ox[disk]
    partner = partner_index(shape).ravel()
    blocked = np.zeros(F.size, bool)
    accepted = []
    for c in canon:
        if blocked[c]:
            continue
        accepted.append(c)
        for cell in (c, partner[c]):
            y, x = divmod(int(cell), nx)
            blocked[((y + oy) % ny) * nx + (x + ox) % nx] = True
    return np.asarray(accepted, int)


def patch_cells(peaks, shape, keep_flat):
    """Canonical cells of the union of radius-1 disks (centre + 4 neighbours, periodic) around `peaks`."""
    ny, nx = shape
    canon = canonical_index(shape)
    y, x = np.divmod(np.asarray(peaks), nx)
    cells = [((y + a) % ny) * nx + (x + b) % nx for a, b in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]
    c = np.unique(canon[np.concatenate(cells)])
    return c[keep_flat[c]]


# ---------------------------------------------------------------- radial reference

def summary_T(v, radius):
    """Mean of the largest 1/3/10/30 values, mean of the top 1 %, and the radius of the largest value."""
    order = np.argsort(-v, kind="stable")
    s = v[order]
    n = len(s)
    out = [float(s[:min(k, n)].mean()) for k in CUTS]
    out.append(float(s[:max(1, math.ceil(.01 * n))].mean()))
    out.append(float(radius[order[0]]))
    return out


def _weighted_line(tt, aa, w):
    """Weighted least-squares line aa ≈ b0 + b1·tt; returns (b0, b1, hat values h_i of the fitted points)."""
    X = np.column_stack((np.ones(len(tt)), tt))
    G = np.linalg.inv(X.T @ (w[:, None] * X))
    b0, b1 = G @ (X.T @ (w * aa))
    h = w * np.einsum("ij,jk,ik->i", X, G, X)
    return b0, b1, h


def _robust_local_fit(a, t, t0):
    """Robust, tricube-weighted local-linear fit a ≈ b0 + b1 (t − t0) around anchor t0 (§9 steps 1–2).

    Neighbourhood: the NEIGHBOURS nearest cells in |t − t0| (all distance ties), doubled up to MAX_NEIGHBOURS
    until, after REJECT_ROUNDS rounds of rejection and refitting, at least MIN_RETAINED cells at MIN_RADII
    distinct radii remain. Near an end of the t range the neighbourhood is one-sided by construction.
    Rejection compares each fitted cell's LEAVE-ONE-OUT residual e_i / (1 − h_i) (exact for weighted least
    squares; h_i = the cell's weighted hat value) with median + REJECT_K·max(1.4826·MAD, Z_FLOOR) of the ordinary
    residuals, so a high-leverage excess at the one-sided boundary (shortest/longest baseline) cannot hide by
    pulling the line towards itself. Returns (b0, detrended 1.4826·MAD) or (nan, nan) if unsupported."""
    d = np.abs(t - t0)
    k = NEIGHBOURS
    while True:
        kk = min(k, len(t))
        sel = d <= np.partition(d, kk - 1)[kk - 1]
        tt, aa = t[sel] - t0, a[sel]
        # Tricube weights on the distance to the anchor (LOESS): the nearest cells dominate, so a wide
        # neighbourhood (sparse low radii) does not bias the fit on a curved envelope.
        span = np.abs(tt).max() * 1.0001 if np.abs(tt).max() > 0 else 1.
        kern = (1 - (np.abs(tt) / span) ** 3) ** 3
        keep = np.ones(len(tt), bool)
        ok = len(np.unique(tt)) >= MIN_RADII
        for _ in range(REJECT_ROUNDS + 1):
            if not ok:
                break
            b0, b1, h = _weighted_line(tt[keep], aa[keep], kern[keep])
            res = aa - (b0 + b1 * tt)
            r = res[keep]
            med = np.median(r)
            sc = 1.4826 * np.median(np.abs(r - med))
            if _ == REJECT_ROUNDS:
                break
            loo = res.copy()                  # cells outside the fit: their residual already excludes them
            loo[keep] = r / np.maximum(1 - h, 1e-6)
            keep = loo <= med + REJECT_K * max(sc, Z_FLOOR)
            ok = keep.sum() >= MIN_RETAINED and len(np.unique(tt[keep])) >= MIN_RADII
        if ok and keep.sum() >= MIN_RETAINED:
            return float(b0), float(sc)
        if kk >= len(t) or k >= MAX_NEIGHBOURS:
            return np.nan, np.nan
        k *= 2


def radial_profile(a, t):
    """Fitted background and detrended scatter at ANCHORS anchors spanning [min t, max t] (plan §9).

    An anchor is unsupported if no cell lies within one anchor spacing of it (a hole) or its local fit fails.
    Cells are interpolated linearly in t between two ADJACENT SUPPORTED anchors only; a cell next to an
    unsupported anchor is unsupported (never bridged, never extended as a constant). Returns per-cell
    (background, scatter) with NaN where unsupported, the anchor grid and the anchor support flags."""
    lo, hi = float(t.min()), float(t.max())
    if not hi > lo:
        return np.full(len(t), np.nan), np.full(len(t), np.nan), None
    T = np.linspace(lo, hi, ANCHORS)
    step = T[1] - T[0]
    st = np.sort(t)
    bg_a, sc_a = np.full(ANCHORS, np.nan), np.full(ANCHORS, np.nan)
    for j, t0 in enumerate(T):
        i = np.searchsorted(st, t0)
        near = min(abs(st[min(i, len(st) - 1)] - t0), abs(st[max(i - 1, 0)] - t0))
        if near <= step:
            bg_a[j], sc_a[j] = _robust_local_fit(a, t, t0)
    sup = np.isfinite(bg_a)
    bg, sc = interpolate_profile(t, (T, bg_a, sc_a, sup))
    return bg, sc, (T, bg_a, sc_a, sup)


def interpolate_profile(t, profile):
    """Background and scatter at positions t from an anchor profile; NaN unless both bracketing anchors (or the
    anchor the position sits exactly on) are supported."""
    T, bg_a, sc_a, sup = profile
    j = np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 2)
    w = (t - T[j]) / (T[j + 1] - T[j])
    valid = (sup[j] & sup[j + 1]) | ((w <= 0) & sup[j]) | ((w >= 1) & sup[j + 1])
    with np.errstate(invalid="ignore"):
        bg = np.where(valid, np.where(w <= 0, bg_a[j], np.where(w >= 1, bg_a[j + 1], (1 - w) * bg_a[j] + w * bg_a[j + 1])), np.nan)
        sc = np.where(valid, np.where(w <= 0, sc_a[j], np.where(w >= 1, sc_a[j + 1], (1 - w) * sc_a[j] + w * sc_a[j + 1])), np.nan)
    return bg, sc


def log_share(weights, keep_full):
    """a = log10 max(p, 1e-12) of the normalized weights on keep cells; None for zero / non-finite total."""
    p = weights[keep_full]
    total = float(p.sum())
    if not (len(p) and np.isfinite(total) and total > 0):
        return None
    return np.log10(np.maximum(p / total, 1e-12))


def radial_pair(weights, u, v, beam, keep_full):
    """Matched radial features of several profiles on the same cells (plan §9 step 4).

    weights: {variant: ranking-weight plane} on the common support keep_full (here R.mask and R.q). Each profile
    gets its own local background; T(a) and T(z) of EVERY profile are computed on one common mask: cells valid in
    all profiles. H = background/scatter sampled at the four original log-band centres. A wholly unsupported
    common mask gives missing features (not zero excess)."""
    out = {var: dict.fromkeys(RADIAL_KEYS, np.nan) for var in weights}
    radius = np.hypot(u[keep_full], v[keep_full]) * beam
    if not len(radius):
        return out
    t = np.log10(radius)
    a, prof, z = {}, {}, {}
    for var, w in weights.items():
        a[var] = log_share(w, keep_full)
        if a[var] is None:
            return out
        bg, sc, prof[var] = radial_profile(a[var], t)
        z[var] = (a[var] - bg) / np.maximum(sc, Z_FLOOR)
    common = np.logical_and.reduce([np.isfinite(z[var]) for var in weights])
    edges = np.linspace(t.min(), t.max(), H_BANDS + 1)
    centres = (edges[:-1] + edges[1:]) / 2
    for var in weights:
        o = out[var]
        p = prof[var]
        if p is not None:
            hb, hs = interpolate_profile(centres, p)
            o.update(zip((*(f"H.med{b}" for b in range(H_BANDS)), *(f"H.sc{b}" for b in range(H_BANDS))), (*hb, *hs)))
            o["rad.unsupported_anchors"] = float((~p[3]).sum())
        o["rad.valid_frac"] = float(common.mean())
        if common.any():
            _, sc = interpolate_profile(t[common], p)
            o["rad.floor_frac"] = float(np.mean(sc < Z_FLOOR))
            o.update(zip((f"Ta.{k}" for k in T_KEYS), summary_T(a[var][common], radius[common])))
            o.update(zip((f"Tz.{k}" for k in T_KEYS), summary_T(z[var][common], radius[common])))
    return out


# ---------------------------------------------------------------- one variant

def variant_features(weights, u, v, beam, keep_full):
    """All KEYS (no radial keys; see radial_pair) for ranking weights on the cells keep_full (display order,
    independent cells only).

    Shares, geometry and ranking follow fourier.spectrum exactly (same arithmetic), so base and q equal the
    legacy columns bit for bit. Zero or non-finite total weight gives NaN for every key."""
    out = dict.fromkeys(KEYS, np.nan)
    p, uu, vv = weights[keep_full], u[keep_full], v[keep_full]
    n = len(p)
    total = float(p.sum())
    if not (n and np.isfinite(total) and total > 0):
        return out
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(p[order]) / total
    for k in CUTS:
        out[f"S.k{k}"] = math.log10(cum[min(k, n) - 1])
    for name, f in PCTS:
        out[f"S.{name}"] = math.log10(cum[min(math.ceil(f * n), n) - 1])
    top = order[0]
    theta = np.arctan2(vv, uu)
    out["peak_cpb"] = float(math.hypot(uu[top], vv[top]) * beam)
    out["angconc"] = float(abs(np.sum(p * np.exp(2j * theta))) / total)
    out["harm4"] = float(abs(np.sum(p * np.exp(4j * theta))) / total)
    # Peaks on the support-clipped plane, made exactly Hermitian by reading every cell from its representative.
    shape = weights.shape
    keep_flat = keep_full.ravel()
    canon = canonical_index(shape)
    flat_w = np.where(keep_flat, weights.ravel(), 0.)
    F = flat_w[canon].reshape(shape)
    peaks = distinct_peaks(F, keep_full.ravel()[canon].reshape(shape))
    out["n_peaks"] = float(len(peaks))
    if len(peaks):
        h = flat_w[peaks]
        for k in CUTS:
            out[f"peak.k{k}"] = math.log10(h[:k].sum() / total)
            out[f"patch.k{k}"] = math.log10(flat_w[patch_cells(peaks[:k], shape, keep_flat)].sum() / total)
        top10 = peaks[:10]
        th = np.arctan2(v.ravel()[top10], u.ravel()[top10])
        out["peak_angconc10"] = float(abs(np.sum(flat_w[top10] * np.exp(2j * th))) / flat_w[top10].sum())
    return out


# ---------------------------------------------------------------- all variants of one case

def variants(planes):
    """All NAMES for one case. planes: scripts.features.planes.load_case(..., psf=True)."""
    header, omega = planes["header"], planes["omega"]
    shape = omega.shape
    if planes["psf"].shape != shape:
        raise ValueError("PSF and image grids differ")
    indep = fourier.independent_cells(shape)
    beam = math.radians(math.sqrt(header["BMAJ"] * header["BMIN"]))
    W = window(shape)
    out = {}
    P = {}
    for ch, x in (("C", planes["C"]), ("R", planes["R"]), ("M", planes["model"] / planes["s"])):
        P[ch, "base"], u, v = fourier.power(x, header, omega)
        if ch != "M":
            P[ch, "win"], _, _ = plane_power(windowed_plane(x, omega, W), header)
    for ch, var in (("C", "base"), ("C", "win"), ("M", "base"), ("R", "base"), ("R", "win")):
        out.update({f"{ch}.{var}.{k}": x for k, x in variant_features(P[ch, var], u, v, beam, indep).items()})
    # PSF variants (unwindowed PSF FT, no mean subtraction, as fourier.psf_power).
    P_psf = fourier.psf_power(planes["psf"], planes["psf_header"])
    P_psfw = fourier.psf_power(W * planes["psf"], planes["psf_header"])
    peak = float(P_psf[indep].max()) if indep.any() else np.nan
    peak_w = float(P_psfw[indep].max()) if indep.any() else np.nan
    psf_ok = np.isfinite(peak) and peak > 0 and np.isfinite(peak_w) and peak_w > 0
    nan_vars = ("mask", "half", "q", "maskwin", "qwin")
    if not psf_ok:
        out.update({f"R.{var}.{k}": np.nan for var in nan_vars for k in KEYS})
        out.update({f"R.{var}.{k}": np.nan for var in RADIAL_VARIANTS for k in RADIAL_KEYS})
        out.update({f"R.ctx.{k}": np.nan for k in CTX_KEYS})
        out.update(dict.fromkeys(DIAG, np.nan))
        return {n: out[n] for n in NAMES}
    # Same support test as fourier.whitened: P_PSF >= SUPPORT · max over independent cells.
    support = indep & (P_psf >= SUPPORT * peak)
    D = P_psf / peak
    Dw = np.maximum(P_psfw / peak_w, SUPPORT)
    floor_cells = int(np.sum(support & (P_psfw / peak_w < SUPPORT)))
    with np.errstate(divide="ignore", invalid="ignore"):
        weights = dict(mask=P["R", "base"], half=np.where(support, P["R", "base"] / np.sqrt(P_psf), 0.),
                       q=np.where(support, P["R", "base"] / P_psf, 0.), maskwin=P["R", "win"],
                       qwin=np.where(support, P["R", "win"] / Dw, 0.))
    for var in nan_vars:
        out.update({f"R.{var}.{k}": x for k, x in variant_features(weights[var], u, v, beam, support).items()})
    for var, vals in radial_pair({var: weights[var] for var in RADIAL_VARIANTS}, u, v, beam, support).items():
        out.update({f"R.{var}.{k}": x for k, x in vals.items()})
    # Coverage descriptors (unwindowed residual and PSF, independent cells).
    pr = P["R", "base"][indep]
    ps = P_psf[indep]
    pp = ps / ps.sum()
    theta = np.arctan2(v[indep], u[indep])
    radius = np.hypot(u[indep], v[indep]) * beam
    tot_r = float(pr.sum())
    out.update({"R.ctx.retained_frac": float(support.sum() / indep.sum()),
                "R.ctx.discarded_power_frac": float(P["R", "base"][indep & ~support].sum() / tot_r) if tot_r > 0 else np.nan,
                "R.ctx.psf_eff_frac": float(1 / (len(pp) * np.sum(pp ** 2))),
                "R.ctx.psf_angconc": float(abs(np.sum(pp * np.exp(2j * theta)))),
                "R.ctx.psf_mean_radius": float(np.sum(pp * radius)),
                "diag.qwin.floor_cells": float(floor_cells), "diag.mask.n_cells": float(support.sum()),
                "diag.psf.D_p01": float(np.quantile(D[indep], .01)), "diag.psf.D_p50": float(np.quantile(D[indep], .5))})
    return {n: out[n] for n in NAMES}


def legacy_check(values, legacy):
    """Raise unless the base/q columns equal scripts/features/fourier.py's (NaN equals NaN)."""
    for ch, prefix in LEGACY_MAP.items():
        for old, new in LEGACY_KEYS.items():
            a, b = legacy[f"fft.{ch}.{old}"], values[f"{prefix}.{new}"]
            if not (a == b or (np.isnan(a) and np.isnan(b))):
                raise ValueError(f"fft.{ch}.{old}={a!r} differs from {prefix}.{new}={b!r}")
