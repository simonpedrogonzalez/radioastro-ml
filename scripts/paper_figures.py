"""Paper figures for Sections 1 and 2 (docs/paper_figures_sections_1_2.md, revised 2026-12-17).

    bin/run ml python scripts/paper_figures.py --output runs/paper-figures-<date> [--plot-only]

Step 1 (extract) writes the small data each figure needs into <output>/data/ (CSV, npz, JSON), reading existing
runs read-only; a figure whose data already exists is not extracted again, and a figure whose source run is not
finished is skipped. Step 2 (plot) draws every figure from <output>/data/ only (--plot-only skips step 1).
Style: scripts/paper_style.py; image panels: the standard image style of scripts/imaging/plot_utils.py.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path

import numpy as np

from scripts.paper_style import (DPI, TEXT_WIDTH_IN, TYPE_COLOR, TYPE_MARKER, TYPE_NAME, check_png, log_ticks,
                                 panel_letter as letter, plain_log)
from scripts.paper_style import pyplot as style
from scripts.paper_style import save as _save

ROOT = Path(__file__).resolve().parents[1]
BACKUP = Path("/uufs/chpc.utah.edu/common/home/astro/tanmoy/sgonzalez/radioastroml/backup-mac/Documents/radioastro-ml")
PARAM_RUN = "runs/simulation-parametrization-v2-20261104"
SNRCORR_RUN = "runs/snrcorr-example-20261217"
NEG_RUN = "runs/negative-damage-realizations-20261217"
DATASET_PART = "runs/dataset-v2-matched-train"
CENSUS = "runs/v220-source-census/sources.csv"
MANIFEST = "runs/dataset-v2-220-{split}/manifest.json"
SPLITS = ("train", "val", "test")
FIG_W = TEXT_WIDTH_IN
SIZES = {"fig-snrcorr": (4.4, 2.2), "fig-census": (FIG_W, 4.4), "fig-interactions": (FIG_W, 2.3),
         "fig-ranges": (FIG_W, 2.4), "fig-targets": (FIG_W, 4.4)}

# Combination order of the doc (mask bits amp=1, phase=2, noise=4).
NEUTRAL = TYPE_COLOR["none"]
COMBOS = [(0, "control"), (1, "amp"), (2, "phase"), (4, "noise"), (3, "amp+phase"), (5, "amp+noise"),
          (6, "phase+noise"), (7, "amp+phase+noise")]
SHORT = {"control": "control", "amp": "amp", "phase": "phase", "noise": "noise", "amp+phase": "amp+ph",
         "amp+noise": "amp+noise", "phase+noise": "ph+noise", "amp+phase+noise": "amp+ph\n+noise", "all": "all"}
SPLIT_SHADE = dict(train="#3d3d3d", val="#8c8c8c", test="#cfcfcf")
BAND_GRAY = "#9e9e9e"
TIME_EDGES = (0, 3, 6, 9, 12, 15, 20)            # minutes; last bin open (> 20)
FLUX_EDGES = (0.05, 0.2, 0.5, 1, 2, 5, 11)       # Jy, roughly even in log


# ----------------------------------------------------------------------------------------------- helpers
def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, out, name):
    _save(fig, out / f"{name}.png")


def tint(color, fraction):
    """color mixed with white: a pale, opaque tint (so a band drawn on top stays visible)."""
    from matplotlib.colors import to_rgb
    return tuple(1 - fraction * (1 - c) for c in to_rgb(color))


def param_root(arg):
    """The parametrization run: the CHPC copy holds only plan.json, the full run is in the Mac backup."""
    for p in ([Path(arg)] if arg else []) + [ROOT / PARAM_RUN, BACKUP / PARAM_RUN]:
        if (p / "metrics.csv").exists():
            return p
    raise SystemExit("metrics.csv of the parametrization run not found; pass --param-run")


# ------------------------------------------------------------------------------------------------ extract
def extract_param(root, data, notes):
    """Single-error sweeps of the parametrization run (valid cases; noise without the noiseless a=0 case)."""
    from astropy.io import fits

    from scripts.clean_recovery_noise_sweep import convolve_model

    plan = json.loads((root / "plan.json").read_text())
    meta = {}
    for s in plan["sources"]:
        q = {int(a): s["norms"][str(a)]["V_Ak_over_sigma_L2"] for a in s["selected_antennas"]}
        meta[s["id"]] = dict(snr0=s["nominal_source_snr"], large=max(q, key=q.get), small=min(q, key=q.get))
    for k, role in zip(sorted(meta, key=lambda k: meta[k]["snr0"]), ("low", "middle", "high")):
        meta[k]["role"] = role
    rows = []
    for r in read_csv(root / "metrics.csv"):
        if r["validity"] != "valid" or (r["kind"] == "noise" and float(r["a"]) == 0):
            continue
        m, br = meta[r["source"]], json.loads(r["branches"])
        noise = r["kind"] == "noise"
        rows.append(dict(source=r["source"], kind=r["kind"], branch=br[0] if len(br) == 1 else "phase_both",
                         value=float(r["a"]) / m["snr0"] if noise else float(r["value"]),
                         antenna="" if noise else int(r["antenna"]), seed=int(r["seed"]),
                         eC=float(r["e_TM_2"]), eC_control=float(r["y0"]), case=r["id"], record=r["record"]))
    write_csv(data / "param_cases.csv", rows)
    (data / "param_templates.json").write_text(json.dumps(meta, indent=1))
    # e_TM_2 is e_C: recompute it for one case of each kind from the stored model, truth and support.
    checks = []
    for kind in ("amp", "phase", "noise"):
        r = next(x for x in rows if x["kind"] == kind and x["seed"] == 0 and x["source"] == "1119-030")
        folder = root / Path(r["record"]).parent
        with fits.open(folder / "imaging" / "clean.fits.gz") as h:
            header = h[0].header.copy()
        with fits.open(folder / "imaging" / "model.fits.gz") as h:
            model = np.squeeze(h[0].data).astype(float)
        with np.load(folder.parents[1] / "reference_masks.npz") as z:
            truth, omega = z["truth"], z["omega"]
        C = convolve_model(model, header)
        eC = float(np.sqrt(np.square((C - truth)[omega]).sum() / np.square(truth[omega]).sum()))
        if abs(eC - r["eC"]) > 1e-6 * max(1, r["eC"]):
            raise SystemExit(f"recomputed e_C {eC} differs from e_TM_2 {r['eC']} for {r['case']}")
        checks.append(dict(case=r["case"], kind=kind, e_TM_2=r["eC"], recomputed=eC))
    notes["eTM2_check"] = checks


def extract_snrcorr(data, notes):
    """Restored images of the equal-||dV/sigma|| pair, in the standard display units, with the shared limits."""
    from astropy.io import fits

    from scripts.imaging.plot_utils import shared_fits_display_limits, standard_display

    run = ROOT / SNRCORR_RUN
    v = json.loads((run / "verify.json").read_text())
    m = json.loads((run / "measure.json").read_text())
    setup = json.loads((run / "setup.json").read_text())
    paths = {k: run / v["products"][k]["clean"] for k in ("noise", "phase")}
    vmin, vmax = shared_fits_display_limits(list(paths.values()))
    arrays, info = {}, {}
    for k, path in paths.items():
        with fits.open(path) as h:
            values = np.squeeze(np.asarray(h[0].data, float))
            header = h[0].header
            while values.ndim > 2:
                values = values[0]
            display, unit, _ = standard_display(values, header)
            arrays[k] = display
            info[k] = {key: float(header[key]) for key in ("CDELT1", "CDELT2", "CRPIX1", "CRPIX2", "BMAJ", "BMIN", "BPA")}
            info[k]["BUNIT"] = str(header.get("BUNIT", ""))
    np.savez_compressed(data / "snrcorr_images.npz", **arrays)
    (data / "snrcorr.json").write_text(json.dumps(dict(
        run=SNRCORR_RUN, dataset_part=setup["dataset"], verify=v, measure=m, vmin=vmin, vmax=vmax, unit=unit,
        header=info), indent=1, default=str))


def extract_negative(data, notes):
    run = ROOT / NEG_RUN
    plan = json.loads((run / "plan.json").read_text())
    res = json.loads((run / "results_realizations.json").read_text())
    setup = json.loads((run / "setup.json").read_text())
    if res["missing_cases"]:
        raise SystemExit(f"{NEG_RUN}: {len(res['missing_cases'])} cases not committed yet")
    exps = {e["id"]: e for e in plan["experiment"]["experiments"]}
    expected = dict(rescue=(3, "amp", ["noise", .5]), hide=(6, "amp", ["phase", 180.]),
                    noise_helps=(3, "noise", ["amp", 14.5]))
    for eid, (ant, dimmer, target) in expected.items():
        e = exps[eid]
        if e["antenna"] != ant or e["dimmer"] != dimmer or e["target"] != target:
            raise SystemExit(f"{NEG_RUN}: experiment {eid} differs from the requested sweep")
    units = sorted((run / "units").glob("*.json"))
    seconds = [json.loads(u.read_text())["seconds"] for u in units if not u.name.endswith(".seal.json")]
    rows = [dict(experiment=r["experiment"], swept=exps[r["experiment"]]["dimmer"], realization=r["realization"],
                 noise_seed=r["noise_seed"], value=r["value"], eC=r["eC"], eC_fixed=r["eC_fixed"],
                 eC_control=r["eC_control"], damage=r["damage"], case=r["case"])
            for r in res["rows"] if r["role"] == "sweep"]
    write_csv(data / "interactions.csv", rows)
    (data / "interactions_meta.json").write_text(json.dumps(dict(
        source=res["source"], run=NEG_RUN, dataset_part=setup["dataset"], realizations=res["realizations"],
        seeds=plan["source_plans"][0]["noise_seeds"], cases=plan["counts"]["cases"],
        unit_seconds=seconds, experiments=res["experiments"]), indent=1))


def extract_census(data, notes):
    rows = read_csv(ROOT / CENSUS)
    if len(rows) != 220:
        raise SystemExit(f"census has {len(rows)} templates, expected 220")
    write_csv(data / "census.csv", [dict(id=r["id"], split=r["split"], band=r["band"], config=r["config"],
                                         on_source_min=float(r["on_source_s"]) / 60, flux_jy=float(r["flux_jy"]))
                                    for r in rows])


def extract_ranges(data, notes):
    from scripts.dataset_v2 import RANGES
    from scripts.dataset_v2_matched import DEFAULT, WEAK_RANGES
    for split in SPLITS:                         # the archived dataset plans must use the same ranges
        c = json.loads((ROOT / f"runs/dataset-v2-matched-{split}/plan.json").read_text())["configuration"]
        if c["ranges"] != {k: list(v) for k, v in RANGES.items()} or \
                c["weak_ranges"] != {k: list(v) for k, v in WEAK_RANGES.items()}:
            raise SystemExit(f"ranges in runs/dataset-v2-matched-{split}/plan.json differ from the code")
    out = dict(strong={k: list(v) for k, v in RANGES.items()}, weak={k: list(v) for k, v in WEAK_RANGES.items()},
               weak_fraction=DEFAULT["weak_fraction"],
               sampling=dict(phase="linear", amp_attenuation="linear", amp_amplification="log", noise_r="log"))
    (data / "ranges.json").write_text(json.dumps(out, indent=1))


def extract_targets(data, notes):
    from ml.paper_final import model as md
    rows = []
    for split in SPLITS:
        d = md.load_split(MANIFEST.format(split=split), split)
        for eC, eD, m in zip(d["eC"], d["eD"], np.asarray(d["mask"]).astype(int)):
            rows.append(dict(split=split, mask=int(m), eC=float(eC), eD=float(eD)))
    if len(rows) != 18700:
        raise SystemExit(f"{len(rows)} target rows, expected 18700")
    write_csv(data / "targets.csv", rows)


# ----------------------------------------------------------------------------------------------- figures
def fig_snrcorr(data, out, caption):
    from scripts.imaging.plot_utils import draw_beam_ellipse, draw_standard_image
    plt = style()
    meta = json.loads((data / "snrcorr.json").read_text())
    ims = np.load(data / "snrcorr_images.npz")
    v = meta["verify"]
    fig = plt.figure(figsize=SIZES["fig-snrcorr"])
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, .06])
    dv = v["dV_over_sigma"]
    texts = dict(noise=f"noise $r={v['r']:.5f}$", phase=f"phase $\\phi={v['phi_deg']:g}^\\circ$")
    for i, (k, s) in enumerate((("noise", "a"), ("phase", "b"))):
        ax = fig.add_subplot(gs[i])
        h = meta["header"][k]
        img = ims[k]
        art = draw_standard_image(ax, img, meta["vmin"], meta["vmax"])
        draw_beam_ellipse(ax, h, img.shape, h["BMAJ"], h["BMIN"], h["BPA"], linewidth=1.0)
        # Full field; ticks in beam units (geometric-mean FWHM) from the reference pixel, RA increasing left.
        beam = math.sqrt(h["BMAJ"] * h["BMIN"])
        cx, cy = h["CRPIX1"] - 1, h["CRPIX2"] - 1
        px, py = beam / abs(h["CDELT1"]), beam / abs(h["CDELT2"])
        ticks = [-20, 0, 20]
        ax.set_xticks([cx - t * px * np.sign(-h["CDELT1"]) for t in ticks], [f"${t}$" for t in ticks])
        ax.set_yticks([cy + t * py for t in ticks], [f"${t}$" for t in ticks])
        ax.set_xlabel(r"$\Delta\alpha$ (beams)")
        if i == 0:
            ax.set_ylabel(r"$\Delta\delta$ (beams)")
        else:
            ax.set_yticklabels([])
        ax.text(.03, .97, f"{texts[k]}\n$\\Vert\\Delta V/\\sigma\\Vert_2={dv[k]:.1f}$\n$e_C={v['eC'][k]:.3f}$",
                transform=ax.transAxes, va="top", ha="left", color="white", fontsize=7)
        letter(ax, s)
    cb = fig.colorbar(art, cax=fig.add_subplot(gs[2]))
    cb.set_label(meta["unit"])
    save(fig, out, "fig-snrcorr")
    caption["fig-snrcorr"] = dict(run=meta["run"], dataset_part=meta["dataset_part"], verify=v, measure=meta["measure"],
                                  vmin=meta["vmin"], vmax=meta["vmax"], unit=meta["unit"],
                                  field_beams=float(ims["noise"].shape[1] * abs(meta["header"]["noise"]["CDELT1"])
                                                    / math.sqrt(meta["header"]["noise"]["BMAJ"] * meta["header"]["noise"]["BMIN"])))


def fig_census(data, out, caption):
    plt = style()
    rows = read_csv(data / "census.csv")
    by = {s: [r for r in rows if r["split"] == s] for s in SPLITS}
    fig, axes = plt.subplots(2, 2, figsize=SIZES["fig-census"])
    time_labels = [f"{a}-{b}" for a, b in zip(TIME_EDGES[:-1], TIME_EDGES[1:])] + [f"$>{TIME_EDGES[-1]}$"]
    flux_labels = [f"{a:g}-{b:g}" for a, b in zip(FLUX_EDGES[:-1], FLUX_EDGES[1:])]

    def time_bin(x):
        return next((i for i, b in enumerate(TIME_EDGES[1:]) if x < b), len(TIME_EDGES) - 1)

    def flux_bin(x):
        if not FLUX_EDGES[0] <= x < FLUX_EDGES[-1]:
            raise SystemExit(f"flux {x} outside the bins")
        return next(i for i, b in enumerate(FLUX_EDGES[1:]) if x < b)

    panels = [(axes[0, 0], time_labels, lambda r: time_bin(float(r["on_source_min"])), "time on source (min)"),
              (axes[0, 1], list("ABCD"), lambda r: "ABCD".index(r["config"]), "array configuration"),
              (axes[1, 0], ["L", "S", "C", "X", "Ku"], lambda r: ["L", "S", "C", "X", "Ku"].index(r["band"]),
               "observing band"),
              (axes[1, 1], flux_labels, lambda r: flux_bin(float(r["flux_jy"])), r"simulated flux density $F$ (Jy)")]
    counts = {}
    width = .27
    for (ax, labels, key, xl), s in zip(panels, "abcd"):
        counts[xl] = {}
        for j, split in enumerate(SPLITS):
            n = np.bincount([key(r) for r in by[split]], minlength=len(labels))
            counts[xl][split] = dict(zip(labels, map(int, n)))
            ax.bar(np.arange(len(labels)) + (j - 1) * width, n / len(by[split]), width=width, color=SPLIT_SHADE[split],
                   edgecolor="k", linewidth=.3, label=split)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_xlabel(xl)
        ax.set_ylabel("fraction of templates")
        letter(ax, s)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=3)
    save(fig, out, "fig-census")
    t = [float(r["on_source_min"]) for r in rows]
    f = [float(r["flux_jy"]) for r in rows]
    caption["fig-census"] = dict(
        templates=len(rows), per_split={s: len(by[s]) for s in SPLITS}, counts=counts,
        on_source_min=dict(median=float(np.median(t)), min=min(t), max=max(t), total_h=sum(t) / 60),
        config={c: sum(r["config"] == c for r in rows) for c in "ABCD"},
        band={b: sum(r["band"] == b for r in rows) for b in ("L", "S", "C", "X", "Ku")},
        flux_jy=dict(min=min(f), median=float(np.median(f)), max=max(f)))


def fig_interactions(data, out, caption):
    plt = style()
    rows = read_csv(data / "interactions.csv")
    meta = json.loads((data / "interactions_meta.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=SIZES["fig-interactions"])
    panels = [("rescue", "a", r"$A$", (1, 2, 5, 10, 20), "noise $r=0.5$"),
              ("hide", "b", r"$A$", (.01, .1, 1), r"phase $\phi=180^\circ$"),
              ("noise_helps", "c", r"$r$", None, "amplitude $A=14.5$")]
    out_cap = {}
    for ax, (eid, s, xl, ticks, fixed_txt) in zip(axes, panels):
        sel = [r for r in rows if r["experiment"] == eid]
        kind = sel[0]["swept"]
        xs = sorted({float(r["value"]) for r in sel})
        reals = sorted({int(r["realization"]) for r in sel})
        D = np.array([[next(float(r["damage"]) for r in sel if int(r["realization"]) == i and float(r["value"]) == x)
                       for x in xs] for i in reals])          # realization x sweep value
        fixed = np.array([next(float(r["eC_fixed"]) for r in sel if int(r["realization"]) == i) for i in reals])
        med, lo, hi = np.median(D, 0), np.percentile(D, 16, 0), np.percentile(D, 84, 0)
        color = TYPE_COLOR[kind]
        ax.axhline(0, color="k", lw=.5)
        for d in D:
            ax.plot(xs, d, color=color, lw=.3, alpha=.25)
        ax.fill_between(xs, lo, hi, color=tint(color, .3), lw=0)
        ax.plot(xs, med, "-", marker=TYPE_MARKER[kind], color=color, ms=3, lw=1)
        ax.set_xscale("log")
        plain_log(ax.xaxis, ticks or log_ticks(min(xs) * .9, max(xs) * 1.1, (1,)))
        if ticks:
            ax.set_xlim(min(min(ticks), min(xs)) / 1.12, max(max(ticks), max(xs)) * 1.12)
        ylo, yhi = min(D.min(), 0), max(D.max(), 0)
        pad = .08 * (yhi - ylo)
        ax.set_ylim(ylo - pad, yhi + 3.2 * pad)
        ax.axhspan(ax.get_ylim()[0], 0, color="#efefef", zorder=0, lw=0)
        ax.set_xlabel(xl)
        ax.set_ylabel(f"{TYPE_NAME[kind]} damage " + r"$\Delta e_{C,k}$")
        ax.text(.97, .95, f"{fixed_txt} fixed, $e_C={np.median(fixed):.2f}$", transform=ax.transAxes, ha="right",
                va="top", fontsize=7)
        letter(ax, s)
        j = int(np.argmin(med))
        out_cap[eid] = dict(panel=s, antenna=meta["experiments"][eid]["antenna"], fixed=meta["experiments"][eid]["target"],
                            swept=kind, realizations=len(reals), eC_fixed_median=float(np.median(fixed)),
                            eC_fixed_min=float(fixed.min()), eC_fixed_max=float(fixed.max()),
                            most_negative_median=float(med[j]), at_value=xs[j],
                            per_value=[dict(value=x, median=float(m), p16=float(a), p84=float(b),
                                            fraction_negative=float(np.mean(D[:, k] < 0)))
                                       for k, (x, m, a, b) in enumerate(zip(xs, med, lo, hi))])
    save(fig, out, "fig-interactions")
    caption["fig-interactions"] = dict(meta=meta, panels=out_cap)


def interp_curves(curves, grid, log):
    """Each (x, y) curve on the common grid (log-x interpolation if log), NaN outside its own sampled range."""
    out = []
    for x, y in curves:
        x, y = np.asarray(x, float), np.asarray(y, float)
        o = np.argsort(x)
        x, y = x[o], y[o]
        gx, cx = (np.log(grid), np.log(x)) if log else (grid, x)
        yi = np.interp(gx, cx, y)
        yi[(grid < x[0] * (1 - 1e-12)) | (grid > x[-1] * (1 + 1e-12))] = np.nan
        out.append(yi)
    return np.array(out)


def fig_ranges(data, out, caption):
    plt = style()
    rows = read_csv(data / "param_cases.csv")
    meta = json.loads((data / "param_templates.json").read_text())
    rng = json.loads((data / "ranges.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=SIZES["fig-ranges"])
    strong_t, weak_t = .17, .07

    def control(src, seed):
        return float(next(r["eC_control"] for r in rows if r["source"] == src and int(r["seed"]) == seed))

    def gather(kind, branches, xform, control_x):
        """One curve per (template, antenna, seed); control_x adds the same-seed control point."""
        curves = []
        for src in meta:
            for seed in (0, 1, 2):
                for ant in sorted({r["antenna"] for r in rows if r["source"] == src and r["kind"] == kind}):
                    sel = [r for r in rows if r["source"] == src and r["kind"] == kind and r["antenna"] == ant
                           and int(r["seed"]) == seed and r["branch"] in branches]
                    if not sel:
                        continue
                    pts = {xform(float(r["value"])): float(r["eC"]) for r in sel}
                    if control_x is not None:
                        pts[control_x] = control(src, seed)
                    xs = sorted(pts)
                    curves.append((xs, [pts[x] for x in xs]))
        return curves

    notes = {}

    def draw(ax, curves, grid, log, color, name):
        Y = interp_curves(curves, grid, log)
        ok = np.all(np.isfinite(Y), 0)
        g, Yc = grid[ok], Y[:, ok]
        ax.fill_between(g, Yc.min(0), Yc.max(0), color=BAND_GRAY, alpha=.55, lw=0, zorder=2)
        ax.plot(g, Yc.mean(0), color=color, lw=1.0, zorder=3)
        notes[name] = dict(curves=len(curves), tested=[float(grid[0]), float(grid[-1])],
                           common=[float(g[0]), float(g[-1])], max_eC=float(np.nanmax(Y)))

    # (a) amplitude: attenuation and amplification curves, each including the A=1 control point.
    ax = axes[0]
    c = TYPE_COLOR["amp"]
    for b in ("amp_attenuation", "amp_amplification"):
        ax.axvspan(*rng["strong"][b], color=tint(c, strong_t), lw=0, zorder=0)
        ax.axvspan(*rng["weak"][b], color=tint(c, weak_t), lw=0, zorder=0)
    for b, name in (("amp_attenuation", "attenuation"), ("amp_amplification", "amplification")):
        curves = gather("amp", (b,), float, 1.0)
        lo, hi = min(min(x) for x, _ in curves), max(max(x) for x, _ in curves)
        draw(ax, curves, np.geomspace(lo, hi, 400), True, c, name)
    ax.axvline(1, color="k", lw=.5, zorder=4)
    ax.set_xscale("log")
    plain_log(ax.xaxis, (.01, .1, 1, 10))
    ax.set_xlabel(r"$A$")
    if notes["amplification"]["max_eC"] > 2:
        ax.set_ylim(0, 1.5)
        notes["amp_y_cut"] = 1.5
    # (b) phase: positive branch, the shared 180 deg point and the phi=0 control; negative gives the same curves.
    ax = axes[1]
    c = TYPE_COLOR["phase"]
    ax.axvspan(*rng["strong"]["phase_positive"], color=tint(c, strong_t), lw=0, zorder=0)
    ax.axvspan(*rng["weak"]["phase_positive"], color=tint(c, weak_t), lw=0, zorder=0)
    pos = gather("phase", ("phase_positive", "phase_both"), float, 0.0)
    neg = gather("phase", ("phase_negative", "phase_both"), abs, 0.0)
    grid = np.linspace(0, 180, 361)
    notes["phase_sign_max_abs_diff"] = float(np.nanmax(np.abs(interp_curves(pos, grid, False)
                                                              - interp_curves(neg, grid, False))))
    draw(ax, pos, grid, False, c, "phase")
    ax.set_xlim(0, 180)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_xlabel(r"$|\phi|$ (deg)")
    # (c) noise: r = a/SNR0, one curve per (template, seed), from the ordinary a=1 (r = 1/SNR0) upward.
    ax = axes[2]
    c = TYPE_COLOR["noise"]
    ax.axvspan(*rng["strong"]["noise_r"], color=tint(c, strong_t), lw=0, zorder=0)
    curves = gather("noise", ("noise",), float, None)
    lo, hi = min(min(x) for x, _ in curves), max(max(x) for x, _ in curves)
    draw(ax, curves, np.geomspace(lo, hi, 400), True, c, "noise")
    ax.set_xscale("log")
    NOISE_X0 = 1e-3          # spec rev 1ad4b40: start at 1e-3, the decades below are empty
    ax.set_xlim(NOISE_X0, hi * 1.5)
    plain_log(ax.xaxis, (.001, .01, .1, 1))
    notes["noise_axis_from"] = NOISE_X0
    ax.set_xlabel(r"$r=a/\mathrm{SNR}_0$")
    for ax, s in zip(axes, "abc"):
        ax.axhline(.05, color="k", ls="--", lw=.5, zorder=4)
        ax.axhline(.9, color="k", ls="--", lw=.5, zorder=4)
        ax.set_ylim(bottom=0)
        letter(ax, s)
    axes[0].set_ylabel(r"$e_C$")
    save(fig, out, "fig-ranges")
    caption["fig-ranges"] = dict(
        templates={src: dict(role=m["role"], snr0=m["snr0"], large_antenna=m["large"], small_antenna=m["small"])
                   for src, m in meta.items()}, ranges=rng, notes=notes)


def fig_targets(data, out, caption):
    plt = style()
    rows = read_csv(data / "targets.csv")
    cols = [("all", None)] + [(lab, m) for m, lab in COMBOS]
    fig, axes = plt.subplots(2, 1, figsize=SIZES["fig-targets"], sharex=True)
    single = {1: "amp", 2: "phase", 4: "noise"}
    stats = {}
    for ax, key in zip(axes, ("eC", "eD")):
        allv = np.array([float(r[key]) for r in rows])
        pos = allv[allv > 0]
        lo = 10 ** math.floor(math.log10(np.percentile(pos, .1)))
        hi = 10 ** math.ceil(math.log10(pos.max()))
        edges = np.logspace(math.log10(lo), math.log10(hi), 61)
        stats[key] = {}
        for i, (lab, m) in enumerate(cols):
            v = allv if m is None else np.array([float(r[key]) for r in rows if int(r["mask"]) == m])
            h, _ = np.histogram(np.clip(v, lo, hi), bins=edges)
            w = .42 * h / h.max()
            color = TYPE_COLOR[single[m]] if m in single else NEUTRAL
            ax.fill_betweenx(np.repeat(edges, 2)[1:-1], i - np.repeat(w, 2), i + np.repeat(w, 2), color=color,
                             alpha=.75, lw=0)
            med = float(np.median(v))
            ax.plot([i - .2, i + .2], [med, med], color="k", lw=1)
            stats[key][lab] = dict(n=int(v.size), median=med, q05=float(np.percentile(v, 5)),
                                   q95=float(np.percentile(v, 95)), nonpositive=int((v <= 0).sum()),
                                   below_axis=int((v < lo).sum()))
        ax.set_yscale("log")
        ax.set_ylim(lo, hi)
        plain_log(ax.yaxis, [t for t in (1e-5, 1e-4, 1e-3, .01, .1, 1, 10) if lo <= t <= hi])
        ax.set_ylabel(r"$e_C$" if key == "eC" else r"$e_D$")
        if key == "eC":
            ax.axhline(.05, color="k", ls="--", lw=.5)
            ax.axhline(.9, color="k", ls="--", lw=.5)
        ax.set_xlim(-.6, len(cols) - .4)
        stats[key]["_axis"] = dict(lo=lo, hi=hi, scale="log")
    axes[1].set_xticks(range(len(cols)), [SHORT[c] for c, _ in cols])
    for ax, s in zip(axes, "ab"):
        letter(ax, s, x=.006, y=.97, va="top")
    save(fig, out, "fig-targets")
    caption["fig-targets"] = dict(cases=len(rows), per_split={s: sum(r["split"] == s for r in rows) for s in SPLITS},
                                  stats=stats)


# ------------------------------------------------------------------------------------------------- report
def fmt(x, d=3):
    return f"{x:.{d}g}" if isinstance(x, float) else html.escape(str(x))


def table(head, rows):
    h = "".join(f"<th>{html.escape(str(c))}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{fmt(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{h}</tr>{b}</table>"


def section_snrcorr(c):
    v, m = c["verify"], c["measure"]
    dv = v["dV_over_sigma"]
    return f"""
<p>Template {v['source']} (low SNR, SNR₀ = {m['snr0']:.0f}), set up from <code>{html.escape(c['dataset_part'])}</code>
(v220 training part v2: dataset imaging, original-CLEAN flux, reference and slot-0 noise seed {v['noise_seed']}).
Run <code>{c['run']}</code> (<code>scripts/snrcorr_example.py</code>). Both cases use the same thermal-noise realization
$n$; $\\Delta V$ is measured against $V+n$ (the uncorrupted visibilities with the same noise) on the valid
parallel-hand samples: phase $\\Delta V=(g-1)V$ (gain only), noise $\\Delta V=(a-1)n$.</p>
<p>Before the run: phase $\\Vert\\Delta V/\\sigma\\Vert_2$ = {m['dV_phase_over_sigma']:.4f}, $\\Vert n/\\sigma\\Vert_2$ =
{m['n_over_sigma']:.4f} ({m['valid_complex_samples']} samples), so $a = 1 + {m['dV_phase_over_sigma']:.4f}/{m['n_over_sigma']:.4f}$
= {v['a']:.6f}, $r=a/\\mathrm{{SNR}}_0$ = {v['r']:.6f}. After the run both observed visibility sets were rebuilt exactly as the
dataset executor builds them (V and noise hashes equal to the committed cases) and re-measured:</p>""" + table(
        ["panel", "case", "parameter", "‖ΔV/σ‖₂ (measured after the run)", "e_C"],
        [["a", "noise alone", f"a = {v['a']:.5f}, r = {v['r']:.6f}", f"{dv['noise']:.4f}", v["eC"]["noise"]],
         ["b", f"phase alone, antenna {v['antenna']} (ea09)", f"φ = {v['phi_deg']:g}°", f"{dv['phase']:.4f}",
          v["eC"]["phase"]]]) + f"""
<p>Relative difference of the two $\\Vert\\Delta V/\\sigma\\Vert_2$: {100 * v['relative_difference']:.4f}% (tolerance 0.1%).
Control $e_C$ (no error, same noise) = {v['eC']['control']:.5f}.</p>
<p>Images: restored image $I$ in the standard image style (<code>scripts/imaging/plot_utils.py</code>: inferno, linear
symmetric range at the 99.5th percentile of |values| from <code>shared_fits_display_limits</code> over both images =
±{c['vmax']:.3f} {c['unit']}, full field ({c['field_beams']:.0f} beams across, no crop), beam ellipse). Only the paper style is
adapted (size, fonts, line widths, no titles, panel letters, one shared colorbar); axes in beam units (geometric-mean
FWHM) from the phase centre.</p>"""


def section_census(c):
    xl = list(c["counts"])
    tabs = "".join(f"<p><b>{html.escape(k)}</b></p>" + table(["split", *c["counts"][k]["train"]],
                                                              [[s, *c["counts"][k][s].values()] for s in SPLITS])
                   for k in xl)
    return f"""
<p>All {c['templates']} templates; grouped bars per split (train {c['per_split']['train']}, val
{c['per_split']['val']}, test {c['per_split']['test']}), y = fraction of the templates of the split. Band, configuration
and time on the calibrator from the extracted measurement sets; flux = simulated flux. Time bins
{', '.join(map(str, TIME_EDGES))} min with the last one open; flux bins {', '.join(f'{x:g}' for x in FLUX_EDGES)} Jy.</p>
<p>Time on source: median {c['on_source_min']['median']:.1f} min, range {c['on_source_min']['min']:.2f}–{c['on_source_min']['max']:.1f} min
(total {c['on_source_min']['total_h']:.1f} h). Flux density: {c['flux_jy']['min']:.3f}–{c['flux_jy']['max']:.2f} Jy
(median {c['flux_jy']['median']:.2f} Jy). All templates: configuration {', '.join(f'{k} {v}' for k, v in c['config'].items())};
band {', '.join(f'{k} {v}' for k, v in c['band'].items())}.</p><p>Counts per split:</p>{tabs}"""


def section_interactions(c):
    meta = c["meta"]
    secs = meta["unit_seconds"]
    rows = []
    for eid, p in c["panels"].items():
        rows.append([p["panel"], eid, p["antenna"], f"{p['fixed'][0]} {p['fixed'][1]:g}",
                     f"{p['eC_fixed_median']:.3f} [{p['eC_fixed_min']:.3f}, {p['eC_fixed_max']:.3f}]",
                     TYPE_NAME[p["swept"]], p["most_negative_median"], p["at_value"]])
    per = "".join(f"<p><b>({p['panel']}) {eid}</b>: " + ", ".join(
        f"{q['value']:g}: {q['median']:+.3f} ({100 * q['fraction_negative']:.0f}% neg.)" for q in p["per_value"]) + "</p>"
        for eid, p in c["panels"].items())
    return f"""
<p>New run <code>{meta['run']}</code> on template {meta['source']}, set up from
<code>{html.escape(meta['dataset_part'])}</code> (the v220 training part containing it: dataset imaging, flux and
reference). <code>scripts/negative_damage_examples.py --plan --realizations {meta['realizations']}</code>: the same three
experiments, antennas, fixed values and sweep grids as before, over {meta['realizations']} noise realizations (seeds
<code>stream_seed(config_seed, source, "noise:i")</code>, i = 0..{meta['realizations'] - 1}); every case of one realization
(control, fixed error alone, each sweep value) uses that realization, so each damage
$\\Delta e_{{C,k}}=e_C(\\text{{fixed}}+\\text{{swept}})-e_C(\\text{{fixed alone}})$ is a matched difference.
{meta['cases']} cases. CASA cost: one realization (smoke, unit 0) took {secs[0] if secs else float('nan'):.0f} s; all
{len(secs)} units {sum(secs) / 3600:.2f} CPU-h serial, run 5 in parallel. Line + markers = median over realizations, band =
16th–84th percentile, thin lines = single realizations; grey region = damage &lt; 0.</p>""" + table(
        ["panel", "experiment", "antenna", "fixed", "e_C fixed alone: median [min, max]", "swept",
         "most negative median Δe_C,k", "at value"], rows) + "<p>Median damage and fraction of realizations with " \
        "negative damage per sweep value:</p>" + per


def section_ranges(r, notes):
    rg, nt = r["ranges"], r["notes"]
    st, wk = rg["strong"], rg["weak"]
    rows = [["phase φ (deg)", f"[{st['phase_negative'][0]:g}, {st['phase_negative'][1]:g}] ∪ [{st['phase_positive'][0]:g}, {st['phase_positive'][1]:g}]",
             f"[{wk['phase_negative'][0]:g}, {wk['phase_negative'][1]:g}] ∪ [{wk['phase_positive'][0]:g}, {wk['phase_positive'][1]:g}]", "linear"],
            ["attenuation A", f"[{st['amp_attenuation'][0]:g}, {st['amp_attenuation'][1]:g}]",
             f"[{wk['amp_attenuation'][0]:g}, {wk['amp_attenuation'][1]:g}]", "linear"],
            ["amplification A", f"[{st['amp_amplification'][0]:g}, {st['amp_amplification'][1]:g}]",
             f"[{wk['amp_amplification'][0]:g}, {wk['amp_amplification'][1]:g}]", "log"],
            ["noise r = a/SNR₀", f"[max({st['noise_r'][0]:g}, 1/SNR₀), {st['noise_r'][1]:g}]", "none", "log"]]
    band = table(["curve set", "curves", "tested x range", "mean and band drawn over"],
                 [[k, nt[k]["curves"], f"{nt[k]['tested'][0]:.3g}–{nt[k]['tested'][1]:.3g}",
                   f"{nt[k]['common'][0]:.3g}–{nt[k]['common'][1]:.3g}"]
                  for k in ("attenuation", "amplification", "phase", "noise")])
    cut = (f"Amplification reaches $e_C$ = {nt['amplification']['max_eC']:.2f}; the y axis of (a) is cut at {nt['amp_y_cut']}."
           if "amp_y_cut" in nt else "No y cut needed.")
    checks = "; ".join(f"{c['kind']} {c['case']}: {c['e_TM_2']:.6f} vs {c['recomputed']:.6f}" for c in notes.get("eTM2_check", []))
    return f"""
<p>Parametrization run <code>{PARAM_RUN}</code> (full data from the Mac backup on scratch). y = <code>e_TM_2</code>, which is
the paper's $e_C=\\lVert C-T\\rVert_2/\\lVert T\\rVert_2$ (same formula as the dataset labels; recomputed from the stored
model, truth and support: {checks}). In each panel: one curve per template, antenna and seed (control point $A=1$ /
$\\phi=0$ of the same seed included; noise from the ordinary $a=1$, i.e. $r=1/\\mathrm{{SNR}}_0$, without the noiseless case),
each interpolated onto one common grid (log in $A$ and $r$, linear in $\\phi$); line = mean, grey band = lowest to highest
curve, both only where all curves of the panel are defined:</p>{band}
<p>The x axes of (a) and (b) cover the full tested ranges; (c) starts at r = {nt['noise_axis_from']:g} (spec revision 1ad4b40: nothing is drawn below it, since the mean and band start where every curve is defined). The band is cut where the first curve ends (noise below r =
{nt['noise']['common'][0]:.3g}, the low-SNR template's $1/\\mathrm{{SNR}}_0$). Phase: positive branch drawn; positive and negative
φ give the same curves (max |Δe_C| = {nt['phase_sign_max_abs_diff']:.2g}). {cut}</p>
<p>Ranges from the code (<code>RANGES</code> in <code>scripts/dataset_v2.py</code>, <code>WEAK_RANGES</code> in
<code>scripts/dataset_v2_matched.py</code>), checked equal to the archived train/val/test plans; darker span = strong range,
lighter = weak band (a fraction {rg['weak_fraction']} of the amplitude and phase draws). The dataset noise range ends at
the earliest 0.9 crossing r = {st['noise_r'][1]:g}, not the report's outermost 0.518.</p>""" + table(
        ["error", "strong range", "weak band", "sampling"], rows)


def section_targets(t):
    labs = [k for k in t["stats"]["eC"] if not k.startswith("_")]
    ax = t["stats"]["eC"]["_axis"], t["stats"]["eD"]["_axis"]
    return f"""
<p>All {t['cases']} cases of dataset v2-220 (train {t['per_split']['train']}, val {t['per_split']['val']},
test {t['per_split']['test']}), loaded with <code>ml.paper_final.model.load_split</code> as in
<code>ml/paper_final/dataset.py</code>. Sideways histograms (60 log bins), each normalized to the same maximum width;
black tick = median. <b>y axis: log</b> (controls sit at $e_C\\sim10^{{-4}}$); $e_C$ axis {ax[0]['lo']:g}–{ax[0]['hi']:g},
$e_D$ axis {ax[1]['lo']:g}–{ax[1]['hi']:g}.</p>""" + table(
        ["column", "n", "median e_C", "e_C 5–95%", "median e_D", "e_D 5–95%"],
        [[k, t["stats"]["eC"][k]["n"], t["stats"]["eC"][k]["median"],
          f"{t['stats']['eC'][k]['q05']:.3g}–{t['stats']['eC'][k]['q95']:.3g}",
          t["stats"]["eD"][k]["median"], f"{t['stats']['eD'][k]['q05']:.3g}–{t['stats']['eD'][k]['q95']:.3g}"]
         for k in labs])


TITLES = {"fig-snrcorr": "Same visibility change, different damage", "fig-census": "The templates",
          "fig-interactions": "How errors interact", "fig-ranges": "Choosing the error strengths",
          "fig-targets": "Target distributions"}


def report(out, cap, notes, sizes):
    builders = {"fig-snrcorr": lambda: section_snrcorr(cap["fig-snrcorr"]),
                "fig-census": lambda: section_census(cap["fig-census"]),
                "fig-interactions": lambda: section_interactions(cap["fig-interactions"]),
                "fig-ranges": lambda: section_ranges(cap["fig-ranges"], notes),
                "fig-targets": lambda: section_targets(cap["fig-targets"])}
    body = []
    for name in SIZES:
        if name not in cap:
            body.append(f"<h2>{name}: {TITLES[name]}</h2><p><b>Not made yet</b> (its source run is not finished).</p>")
            continue
        z = sizes[name]
        body.append(f"<h2>{html.escape(name)}: {html.escape(TITLES[name])}</h2>"
                    f"<p class=meta>{z['px'][0]}×{z['px'][1]} px = {z['inches'][0]:.2f}×{z['inches'][1]:.2f} in at "
                    f"{z['dpi']} dpi ({'size OK' if z['ok'] else 'SIZE MISMATCH'}). LaTeX: "
                    f"<code>{html.escape(z['includegraphics'])}</code></p>"
                    f"<img src='{name}.png' style='width:{z['inches'][0]}in;height:{z['inches'][1]}in'>{builders[name]()}")
    src = "".join(f"<li>{html.escape(k)}: <code>{html.escape(str(v))}</code></li>" for k, v in notes["sources"].items())
    doc = f"""<!DOCTYPE html><html><head><meta charset=utf-8><title>Paper figures, Sections 1-2</title>
<script>window.MathJax={{tex:{{inlineMath:[['$','$']]}}}};</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<style>body{{font-family:sans-serif;max-width:7.4in;margin:2em auto;line-height:1.4}}
img{{display:block;border:1px solid #ddd;margin:.5em 0}}table{{border-collapse:collapse;font-size:12px;margin:.6em 0}}
td,th{{border:1px solid #ccc;padding:2px 6px}}.meta{{color:#666;font-size:12px}}code{{font-size:12px}}</style></head>
<body><h1>Paper figures for Sections 1 and 2</h1>
<p>Spec: <code>docs/paper_figures_sections_1_2.md</code> (revised 2026-12-17). Made by <code>scripts/paper_figures.py</code>;
figure data in <code>data/</code> (re-plot with <code>--plot-only</code>). Images are shown at their real print size.</p>
<p>Style: "Paper-ready figures" rules of <code>AGENTS.md</code> through <code>scripts/paper_style.py</code>: drawn at final
size (LaTeX scale 1.0), Computer Modern (<code>cmr10</code>), 8 pt labels, 7 pt ticks/legends, 9 pt bold panel letters,
constrained layout, PNG 300 dpi, plain tick numbers,
Okabe-Ito error colours amplitude <span style='color:{TYPE_COLOR['amp']}'>■</span>, phase
<span style='color:{TYPE_COLOR['phase']}'>■</span>, noise <span style='color:{TYPE_COLOR['noise']}'>■</span>, none/mixtures
<span style='color:{TYPE_COLOR['none']}'>■</span>, markers o / □ / △ per type. Image panels: the standard image style of
<code>scripts/imaging/plot_utils.py</code> (helpers <code>standard_display</code>, <code>draw_standard_image</code>,
<code>draw_beam_ellipse</code> factored out of <code>casa_image_to_png</code>, which renders pixel-identically).
mathtext has no <code>\\\\lVert</code>, so the labels use <code>\\\\Vert</code> (same glyph).</p>
<p>Inputs (read-only):</p><ul>{src}</ul>{''.join(body)}</body></html>"""
    (out / "report.html").write_text(doc)


# --------------------------------------------------------------------------------------------------- main
EXTRACT = [  # (figure, data file that marks it extracted, extractor, ready check)
    ("fig-snrcorr", "snrcorr.json", lambda d, n, a: extract_snrcorr(d, n),
     lambda: (ROOT / SNRCORR_RUN / "verify.json").exists()),
    ("fig-census", "census.csv", lambda d, n, a: extract_census(d, n), lambda: True),
    ("fig-interactions", "interactions.csv", lambda d, n, a: extract_negative(d, n),
     lambda: (ROOT / NEG_RUN / "results_realizations.json").exists() and not json.loads(
         (ROOT / NEG_RUN / "results_realizations.json").read_text())["missing_cases"]),
    ("fig-ranges", "ranges.json", lambda d, n, a: (extract_param(param_root(a.param_run), d, n), extract_ranges(d, n)),
     lambda: True),
    ("fig-targets", "targets.csv", lambda d, n, a: extract_targets(d, n), lambda: True),
]
PLOT = {"fig-snrcorr": fig_snrcorr, "fig-census": fig_census, "fig-interactions": fig_interactions,
        "fig-ranges": fig_ranges, "fig-targets": fig_targets}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True)
    ap.add_argument("--param-run", default=None, help="parametrization run with metrics.csv (default: CHPC copy, "
                                                     "else the Mac backup on scratch)")
    ap.add_argument("--plot-only", action="store_true", help="re-plot from <output>/data without extracting")
    a = ap.parse_args()
    out = Path(a.output)
    out = out if out.is_absolute() else ROOT / out
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    notes_path = data / "notes.json"
    notes = json.loads(notes_path.read_text()) if notes_path.exists() else {}
    notes["sources"] = {"parametrization": str(param_root(a.param_run)), "fig-snrcorr run": str(ROOT / SNRCORR_RUN),
                        "fig-interactions run": str(ROOT / NEG_RUN), "census": str(ROOT / CENSUS),
                        "dataset": MANIFEST.format(split="{train,val,test}")}
    if not a.plot_only:
        for name, marker, extract, ready in EXTRACT:
            if (data / marker).exists():
                continue
            if not ready():
                print("SKIP", name, "(source run not finished)")
                continue
            extract(data, notes, a)
            print("EXTRACTED", name)
        notes_path.write_text(json.dumps(notes, indent=1))
    caption, sizes = {}, {}
    for name, marker, _, _ in EXTRACT:
        if (data / marker).exists():
            PLOT[name](data, out, caption)
            sizes[name] = check_png(out / f"{name}.png", *SIZES[name])
    (out / "caption_numbers.json").write_text(json.dumps(dict(caption=caption, sizes=sizes), indent=1, default=str))
    report(out, caption, notes, sizes)
    bad = [k for k, v in sizes.items() if not v["ok"]]
    print("figures:", ", ".join(sizes), "| missing:", [k for k in SIZES if k not in sizes],
          "| size check:", "OK" if not bad else f"FAILED {bad}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
