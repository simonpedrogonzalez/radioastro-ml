"""Correctness gate of the radial reference (docs/fft_ablation_plan.md §9) — synthetic fixtures, no model training.

  python -m scripts.check_radial_reference --output runs/fft-ablations-v1/radial_check.json

Fixtures and thresholds are FIXED (plan §9 table); do not loosen them to make the estimator pass:
  1. power laws P ∝ r^0, r^-2, r^-4      max |z| < 1e-3 over the supported cells, every cell supported
                                         (including the lowest and highest radii)
  2. smooth curved (quadratic in log-log) and knee (slope -1 -> -3) envelopes, without and with fixed-seed scatter
                                         |median z| < 1 in every populated diagnostic annulus (8 log annuli)
  3. Hermitian peak pairs at the minimum radius (shortest baseline), low, middle, high and the maximum radius,
     10x and 100x the local background, on the curved envelope with scatter
                                         the injected cell has the largest z, above the no-peak maximum
  4. sparse / holed support, constant and zero input, matched masks
                                         unsupported stays missing (no anchor farther than one anchor spacing
                                         from data is supported, no interpolation spans the hole; < MIN_RETAINED
                                         cells -> all missing), finite denominators,
                                         constant -> z = 0, zero power -> missing, both profiles scored on the
                                         same cells
All fixtures use the 256 x 256 Fourier grid of the dataset images (independent non-DC cells). Writes the JSON
verdict (with the sha256 of scripts/features/fourier_variants.py; ml.fft_ablation refuses to fit unless it passed
for the current feature code) and a diagnostic plot of the old four-band estimator against the replacement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.features import fourier, fourier_variants as fv
from scripts.features.extract import file_sha256
from scripts.report_fourier_toy import toy_header

ROOT = Path(__file__).resolve().parents[1]
N = 256
SCATTER_DEX = .2
SEED = 20261130


def grid(n=N):
    h = toy_header(p0=(n / 2, n / 2))
    _, u, v = fourier.phase_centered_fft(np.zeros((n, n)), h)
    keep = fourier.independent_cells((n, n))
    r = np.hypot(u, v)
    return keep, u, v, r / r[keep].min()          # radius in units of the smallest cell radius


def symmetric(P):
    """Exact Hermitian symmetry in display order (what a real image's power has)."""
    flat = P.ravel()
    return np.maximum(flat, flat[fv.partner_index(P.shape).ravel()]).reshape(P.shape)


def curved(r, scatter, seed=SEED):
    t = np.log10(np.maximum(r, 1e-12))
    a = -2 * t - .7 * (t - 1) ** 2
    if scatter:
        a = a + np.random.default_rng(seed).normal(0, SCATTER_DEX, r.shape)
    return symmetric(10 ** a)


def knee(r, scatter, seed=SEED):
    """Non-polynomial smooth envelope: log-log slope bending from -1 to -3 around r = 30."""
    t = np.log10(np.maximum(r, 1e-12))
    a = -t - np.log10(1 + (np.maximum(r, 1e-12) / 30) ** 2)
    if scatter:
        a = a + np.random.default_rng(seed).normal(0, SCATTER_DEX, r.shape)
    return symmetric(10 ** a)


ENVELOPES = (("curved", curved), ("knee", knee))


def z_of(P, keep, u, v):
    """(a, z, background, scatter, t) of one profile on keep cells."""
    a = fv.log_share(P, keep)
    t = np.log10(np.hypot(u[keep], v[keep]))
    bg, sc, prof = fv.radial_profile(a, t)
    return a, (a - bg) / np.maximum(sc, fv.Z_FLOOR), bg, sc, t, prof


def legacy_four_band(a, radius):
    """The superseded estimator (four equal log bands, constant endpoints), kept only for the comparison plot."""
    lr = np.log10(radius)
    edges = np.linspace(lr.min(), lr.max(), 5)
    band = np.clip(np.digitize(lr, edges[1:-1]), 0, 3)
    stats = []
    for b in range(4):
        x = a[band == b]
        for _ in range(2):
            med = np.median(x)
            x = x[x <= med + 3 * 1.4826 * np.median(np.abs(x - med))]
        stats.append((np.median(x), 1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) >= 32 else (np.nan, np.nan))
    stats = np.asarray(stats)
    ok = np.isfinite(stats[:, 0])
    c = (edges[:-1] + edges[1:]) / 2
    bg = np.interp(lr, c[ok], stats[ok, 0])
    return (a - bg) / np.maximum(np.interp(lr, c[ok], stats[ok, 1]), .05), bg


def check_power_laws(keep, u, v, r):
    out = []
    for k in (0, -2, -4):
        P = symmetric(np.where(r > 0, r, 1.) ** float(k))
        _, z, *_ = z_of(P, keep, u, v)
        out.append(dict(name=f"power law r^{k}", max_abs_z=float(np.nanmax(np.abs(z))),
                        supported_frac=float(np.isfinite(z).mean()),
                        passed=bool(np.isfinite(z).all() and np.nanmax(np.abs(z)) < 1e-3)))
    return out


def check_curved(keep, u, v, r):
    out = []
    for (env, make), scatter in ((e, s_) for e in ENVELOPES for s_ in (False, True)):
        _, z, _, _, t, _ = z_of(make(r, scatter), keep, u, v)
        edges = np.linspace(t.min(), t.max(), 9)
        idx = np.clip(np.digitize(t, edges[1:-1]), 0, 7)
        med = [float(np.nanmedian(z[idx == i])) for i in range(8) if np.isfinite(z[idx == i]).any()]
        out.append(dict(name=f"{env} envelope{' + scatter' if scatter else ''}", annulus_median_z=med,
                        supported_frac=float(np.isfinite(z).mean()),
                        passed=bool(len(med) == 8 and max(map(abs, med)) < 1)))
    return out


def check_peaks(keep, u, v, r):
    base = curved(r, True)
    _, z0, *_ = z_of(base, keep, u, v)
    rk = r[keep]
    cells = np.flatnonzero(keep.ravel())
    out = []
    partner = fv.partner_index(base.shape).ravel()
    # "minimum"/"maximum" are the actual shortest/longest-baseline cells (the one-sided fit boundaries).
    for label, q in (("minimum", 0.), ("low", .002), ("middle", .5), ("high", .98), ("maximum", 1.)):
        target = np.quantile(rk, q)
        cell = cells[np.argmin(np.abs(rk - target))]
        for factor in (10., 100.):
            P = base.copy().ravel()
            P[cell] *= factor
            P[partner[cell]] = P[cell]
            _, z, *_ = z_of(P.reshape(base.shape), keep, u, v)
            pos = int(np.flatnonzero(cells == cell)[0])
            top = int(np.nanargmax(z))
            out.append(dict(name=f"{label}-radius peak x{factor:g}", radius=float(rk[pos]), z_peak=float(z[pos]),
                            no_peak_max_z=float(np.nanmax(z0)), argmax_is_peak=top == pos,
                            passed=bool(top == pos and z[pos] > np.nanmax(z0))))
    return out


def check_support(keep, u, v, r):
    out = []
    P = curved(r, True)
    t_all = np.log10(np.where(keep, np.hypot(u, v), np.nan))
    lo, hi = np.nanquantile(t_all, [.45, .6])
    hole = keep & ~((t_all > lo) & (t_all < hi))
    a, z, bg, sc, t, prof = z_of(P, hole, u, v)
    T, _, _, sup = prof
    step = T[1] - T[0]
    st = np.sort(t)
    gap = np.asarray([np.min(np.abs(st - x)) for x in T])       # distance of each anchor to the nearest cell
    bridged = [j for j in range(len(T) - 1) if sup[j] and sup[j + 1] and T[j] < lo and T[j + 1] > hi]
    far = (t < lo - 2 * step) | (t > hi + 2 * step)
    out.append(dict(name="holed support", anchors_without_data_supported=int(np.sum(sup & (gap > step))),
                    intervals_bridging_hole=len(bridged), far_cells_supported_frac=float(np.isfinite(z[far]).mean()),
                    finite_denominators=bool(np.all(np.isfinite(sc[np.isfinite(sc)]))),
                    passed=bool(not np.any(sup & (gap > step)) and not bridged and np.isfinite(z[far]).mean() > .99)))
    sparse = np.zeros_like(keep)
    sparse.ravel()[np.flatnonzero(keep.ravel())[::997][:20]] = True
    res = fv.radial_pair({"mask": P, "q": P}, u, v, 1., sparse)
    out.append(dict(name="sparse support (20 cells)", passed=bool(all(np.isnan(res["mask"][f"Tz.{k}"]) for k in fv.T_KEYS))))
    const = np.where(keep, 1., 0.)
    _, zc, *_ = z_of(const, keep, u, v)
    out.append(dict(name="constant input", max_abs_z=float(np.nanmax(np.abs(zc))),
                    passed=bool(np.isfinite(zc).all() and np.nanmax(np.abs(zc)) < 1e-9)))
    zero = fv.radial_pair({"mask": np.zeros_like(P), "q": np.zeros_like(P)}, u, v, 1., keep)
    out.append(dict(name="zero input", passed=bool(all(np.isnan(x) for x in zero["mask"].values()))))
    # Matched masks: the divided profile loses a radial interval (its fit is unsupported there) while the raw one
    # does not, and the raw profile's strongest cell lies in that interval. Both arms must be scored on the same
    # (reduced) cells: equal valid fractions, and raw Ta.k1 from the common cells only.
    raw = P.copy()
    inside = keep & (t_all > lo) & (t_all < hi)
    raw.ravel()[np.flatnonzero(inside.ravel())[0]] = 10 * P[keep].max()
    raw = symmetric(raw)
    original = fv.radial_profile
    calls = []

    def holed_profile(a_, t_):
        bg, sc, prof = original(a_, t_)
        calls.append(1)
        if len(calls) == 2:          # second profile = "q"
            cut = (t_ > lo) & (t_ < hi)
            bg, sc = np.where(cut, np.nan, bg), np.where(cut, np.nan, sc)
        return bg, sc, prof
    fv.radial_profile = holed_profile
    try:
        pair = fv.radial_pair({"mask": raw, "q": P}, u, v, 1., keep)
    finally:
        fv.radial_profile = original
    a_raw = fv.log_share(raw, keep)
    t_k = np.log10(np.hypot(u[keep], v[keep]))
    common = ~((t_k > lo) & (t_k < hi))
    out.append(dict(name="matched masks", valid_frac=[pair["mask"]["rad.valid_frac"], pair["q"]["rad.valid_frac"]],
                    raw_Ta_k1=pair["mask"]["Ta.k1"], expected=float(np.max(a_raw[common])),
                    overall_max=float(np.max(a_raw)),
                    passed=bool(pair["mask"]["rad.valid_frac"] == pair["q"]["rad.valid_frac"] == float(common.mean())
                                and common.mean() < 1 and np.isclose(pair["mask"]["Ta.k1"], np.max(a_raw[common]))
                                and np.max(a_raw) > np.max(a_raw[common]))))
    return out


def boundary_sensitivity(keep, u, v, r, seeds=range(1, 21)):
    """Reported diagnostic, NOT a pass/fail check: over 20 further noise seeds, how often a x10 peak at the
    minimum, second-smallest, median and maximum radius is the top excess above the no-peak maximum, for both
    envelopes, next to an oracle that knows the true envelope and scatter (the best any estimator could do)."""
    rk = r[keep]
    cells = np.flatnonzero(keep.ravel())
    order = np.argsort(rk)
    positions = (("minimum", order[0]), ("second", order[1]), ("median", int(np.argmin(np.abs(rk - np.median(rk))))),
                 ("maximum", order[-1]))
    out = {}
    for env, make in ENVELOPES:
        clean = make(r, False)
        est = dict.fromkeys(dict(positions), 0)
        orc = dict.fromkeys(dict(positions), 0)
        for seed in seeds:
            base = make(r, True, seed)
            partner = fv.partner_index(base.shape).ravel()
            _, z0, *_ = z_of(base, keep, u, v)
            noise = np.log10(base[keep]) - np.log10(clean[keep])
            sig = noise.std()
            for name, pos in positions:
                P = base.copy().ravel()
                P[cells[pos]] *= 10
                P[partner[cells[pos]]] = P[cells[pos]]
                _, z, *_ = z_of(P.reshape(base.shape), keep, u, v)
                est[name] += int(np.nanargmax(z) == pos and z[pos] > np.nanmax(z0))
                orc[name] += int((noise[pos] + 1) / sig > (noise / sig).max())
        out[env] = dict(estimator=est, oracle=orc, seeds=len(seeds))
    return out


def plot(keep, u, v, r, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    P = symmetric(np.where(r > 0, r, 1.) ** -2.)
    a, z, *_ = z_of(P, keep, u, v)
    radius = np.hypot(u[keep], v[keep])
    z_old, _ = legacy_four_band(a, radius)
    o = np.argsort(radius)
    ax = axes[0]
    ax.plot(radius[o], z_old[o], ".", ms=2, color="#b3261e", label=f"old four-band (max z {np.max(z_old):.2f})")
    ax.plot(radius[o], z[o], ".", ms=2, color="#0a7a3e", label=f"local fit (max |z| {np.nanmax(np.abs(z)):.1e})")
    ax.set(xscale="log", xlabel="|uv| (λ)", ylabel="excess z", title="smooth P ∝ r⁻² (no peak anywhere)")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    P = curved(r, True)
    a, z, bg, sc, t, _ = z_of(P, keep, u, v)
    _, bg_old = legacy_four_band(a, radius)
    ax.plot(radius[o], a[o], ".", ms=1, color="#999", alpha=.4, label="log power share a")
    ax.plot(radius[o], bg_old[o], color="#b3261e", lw=1.4, label="old background")
    ax.plot(radius[o], bg[o], color="#0a7a3e", lw=1.4, label="local-fit background")
    ax.fill_between(radius[o], (bg - sc)[o], (bg + sc)[o], color="#0a7a3e", alpha=.2, label="± detrended scatter")
    ax.set(xscale="log", xlabel="|uv| (λ)", ylabel="a = log10 p", title="curved envelope + 0.2 dex scatter")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_checks():
    keep, u, v, r = grid()
    checks = check_power_laws(keep, u, v, r) + check_curved(keep, u, v, r) + check_peaks(keep, u, v, r) + \
        check_support(keep, u, v, r)
    return checks, (keep, u, v, r)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True)
    ap.add_argument("--no-sensitivity", action="store_true", help="skip the 20-seed boundary diagnostic (~1 min)")
    a = ap.parse_args(argv)
    checks, g = run_checks()
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    png = out.with_suffix(".png")
    plot(*g, png)
    settings = {k: getattr(fv, k) for k in ("ANCHORS", "NEIGHBOURS", "MAX_NEIGHBOURS", "MIN_RETAINED", "MIN_RADII",
                                            "REJECT_ROUNDS", "REJECT_K", "Z_FLOOR", "FEATURE_VERSION")}
    result = dict(passed=all(c["passed"] for c in checks), n_pass=sum(c["passed"] for c in checks), n_checks=len(checks),
                  fourier_variants_sha256=file_sha256(ROOT / "scripts/features/fourier_variants.py"),
                  settings=settings, plot=png.name, checks=checks,
                  boundary_sensitivity=None if a.no_sensitivity else boundary_sensitivity(*g))
    out.write_text(json.dumps(result, indent=1, default=float))
    for c in checks:
        print("PASS" if c["passed"] else "FAIL", c["name"], {k: v for k, v in c.items() if k not in ("name", "passed")})
    if result["boundary_sensitivity"]:
        for env, d in result["boundary_sensitivity"].items():
            print(f"x10 detection over {d['seeds']} seeds, {env}: estimator {d['estimator']}, oracle {d['oracle']}")
    print("RADIAL CHECK", "PASS" if result["passed"] else "FAIL", f"{result['n_pass']}/{result['n_checks']}", flush=True)
    if not result["passed"]:
        raise SystemExit(1)   # non-zero so Slurm afterok dependencies stop on a failed gate


if __name__ == "__main__":
    main()
