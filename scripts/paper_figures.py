"""Paper figures for Sections 1 and 2 (docs/paper_figures_sections_1_2.md).

    bin/run ml python scripts/paper_figures.py --output runs/paper-figures-<date> [--plot-only]

Step 1 (extract) writes the small data each figure needs into <output>/data/ (CSV, npz, JSON), reading
existing runs read-only. Step 2 (plot) draws every figure from <output>/data/ only, so a figure can be
restyled with --plot-only without touching the source runs. Figures are named after their LaTeX labels.
"""
from __future__ import annotations

import argparse
import csv
import html
import itertools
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
NEG_RUN = "runs/negative-damage-examples-20261109-1654"
CENSUS = "runs/v220-source-census/sources.csv"
MANIFEST = "runs/dataset-v2-220-{split}/manifest.json"
SPLITS = ("train", "val", "test")

# Style, colours and symbols from the shared paper style ("Paper-ready figures" in AGENTS.md). Combination order
# of the doc (mask bits amp=1, phase=2, noise=4).
NEUTRAL = TYPE_COLOR["none"]
COMBOS = [(0, "control"), (1, "amp"), (2, "phase"), (4, "noise"), (3, "amp+phase"), (5, "amp+noise"),
          (6, "phase+noise"), (7, "amp+phase+noise")]
SHORT = {"control": "control", "amp": "amp", "phase": "phase", "noise": "noise", "amp+phase": "amp+ph",
         "amp+noise": "amp+noise", "phase+noise": "ph+noise", "amp+phase+noise": "amp+ph\n+noise", "all": "all"}
SNR_COLOR = dict(low="#b3b3b3", middle="#6b6b6b", high="#111111")      # neutral, not error-type colours
SPLIT_SHADE = dict(train="#4a4a4a", val="#9a9a9a", test="#d4d4d4")
FIG_W = TEXT_WIDTH_IN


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


def fnum(x):
    return None if x in ("", None) else float(x)


def param_root(arg):
    """The parametrization run: the CHPC copy holds only plan.json, the full run is in the Mac backup."""
    for p in ([Path(arg)] if arg else []) + [ROOT / PARAM_RUN, BACKUP / PARAM_RUN]:
        if (p / "metrics.csv").exists():
            return p
    raise SystemExit("metrics.csv of the parametrization run not found; pass --param-run")


# ------------------------------------------------------------------------------------------------ extract
def extract_param(root, data, notes):
    """Single-error sweeps: per-case table with the visibility change, and per-template metadata."""
    from astropy.io import fits

    from scripts.clean_recovery_noise_sweep import convolve_model

    plan = json.loads((root / "plan.json").read_text())
    meta = {}
    for s in plan["sources"]:
        q = {int(a): s["norms"][str(a)]["V_Ak_over_sigma_L2"] for a in s["selected_antennas"]}
        meta[s["id"]] = dict(snr0=s["nominal_source_snr"], flux_jy=s["flux_jy"],
                             large=max(q, key=q.get), small=min(q, key=q.get))
    order = sorted(meta, key=lambda k: meta[k]["snr0"])
    for k, role in zip(order, ("low", "middle", "high")):
        meta[k]["role"] = role
    rows = []
    for r in read_csv(root / "metrics.csv"):
        if r["validity"] != "valid":
            continue
        src, kind, a = r["source"], r["kind"], float(r["a"])
        m = meta[src]
        if kind == "noise":
            if a in (0.0, 1.0):          # noiseless and ordinary controls are not errors
                continue
            # SNR_corr_actual of a noise case is ||a n / sigma||; the change caused by the error relative to
            # the ordinary observation (a=1) is (a-1) n, as for gains where Delta V excludes the thermal noise.
            dv = abs(a - 1) * float(r["SNR_corr_actual"]) / a
            ant, size, value = "", "", a / m["snr0"]
        else:
            # For gains SNR_corr_actual was measured after the paired noise was added; standalone_SNR_actual is
            # ||Delta V / sigma|| of the gain alone (scripts/injection_bounds_pilot.py).
            dv = float(r["standalone_SNR_actual"])
            ant = int(r["antenna"])
            size = "large" if ant == m["large"] else "small"
            value = float(r["value"])
        rows.append(dict(source=src, snr_role=m["role"], kind=kind, branch=json.loads(r["branches"])[0]
                         if len(json.loads(r["branches"])) == 1 else "phase_both", value=value, a=a,
                         antenna=ant, antenna_size=size, seed=int(r["seed"]), dV_over_sigma=dv,
                         eC=float(r["e_TM_2"]), eC_control=float(r["y0"]), case=r["id"], record=r["record"]))
    write_csv(data / "param_cases.csv", rows)
    (data / "param_templates.json").write_text(json.dumps(meta, indent=1))

    # Panels (b), (c): same template, different error types, ||dV/sigma|| within 20 %, largest e_C ratio with
    # the damaged case above the 0.05 line and e_C <= 1 (so its image still shows the source); seed 0.
    best = None
    for src in order:
        cand = [r for r in rows if r["source"] == src and r["seed"] == 0]
        for x, y in itertools.combinations(cand, 2):
            if x["kind"] == y["kind"] or max(x["dV_over_sigma"], y["dV_over_sigma"]) > 1.2 * min(
                    x["dV_over_sigma"], y["dV_over_sigma"]):
                continue
            lo, hi = sorted((x, y), key=lambda r: r["eC"])
            if not .05 <= hi["eC"] <= 1:
                continue
            key = hi["eC"] / lo["eC"]
            if best is None or key > best[0]:
                best = (key, lo, hi)
    pair = []
    for letter, r in zip("bc", best[1:]):
        folder = root / Path(r["record"]).parent
        with fits.open(folder / "imaging" / "clean.fits.gz") as h:
            image, header = np.squeeze(h[0].data).astype(float), h[0].header.copy()
        with fits.open(folder / "imaging" / "model.fits.gz") as h:
            model = np.squeeze(h[0].data).astype(float)
        with np.load(folder.parents[1] / "reference_masks.npz") as z:
            truth, omega = z["truth"], z["omega"]
        C = convolve_model(model, header)
        eC = float(np.sqrt(np.square((C - truth)[omega]).sum() / np.square(truth[omega]).sum()))
        if abs(eC - r["eC"]) > 1e-6 * max(1, r["eC"]):
            raise SystemExit(f"recomputed e_C {eC} differs from e_TM_2 {r['eC']} for {r['case']}")
        notes["eTM2_check"] = notes.get("eTM2_check", []) + [dict(case=r["case"], e_TM_2=r["eC"], recomputed=eC)]
        cy, cx = np.unravel_index(np.argmax(truth), truth.shape)
        beam = math.sqrt(header["BMAJ"] * header["BMIN"])            # deg, geometric-mean FWHM
        dx, dy = header["CDELT1"] / beam, header["CDELT2"] / beam     # beams per pixel (RA axis negative)
        half = int(math.ceil(8 / abs(dy)))
        crop = image[cy - half:cy + half + 1, cx - half:cx + half + 1]
        np.savez_compressed(data / f"snrcorr_image_{letter}.npz", image=crop / meta[r["source"]]["flux_jy"],
                            extent=np.array([(-half - .5) * dx, (half + .5) * dx, (-half - .5) * dy, (half + .5) * dy]))
        pair.append(dict(panel=letter, **{k: r[k] for k in ("source", "snr_role", "kind", "value", "antenna",
                                                             "antenna_size", "seed", "dV_over_sigma", "eC", "case")},
                         flux_jy=meta[r["source"]]["flux_jy"], bmaj_arcsec=header["BMAJ"] * 3600,
                         bmin_arcsec=header["BMIN"] * 3600))
    (data / "snrcorr_pair.json").write_text(json.dumps(pair, indent=1))


def extract_negative(data, notes):
    run = ROOT / NEG_RUN
    plan = json.loads((run / "plan.json").read_text())
    res = json.loads((run / "results.json").read_text())
    source = plan["prepared_sources"][0]["id"]
    exps = {e["id"]: e for e in plan["experiment"]["experiments"]}
    expected = dict(rescue=(3, "amp", dict(r=0.5)), hide=(6, "amp", dict(phi=180.0)),
                    noise_helps=(3, "noise", dict(A=14.5)))
    if source != "0449+113" or set(exps) != set(expected):
        raise SystemExit(f"{NEG_RUN} is not the 0449+113 dimming run with the three requested sweeps")
    rows, fixed = [], {}
    for eid, (ant, dimmer, fix) in expected.items():
        e = exps[eid]
        target = next(i for i in e["items"] if i["role"] == "target")
        if e["antenna"] != ant or e["dimmer"] != dimmer or any(target[k] != v for k, v in fix.items()):
            raise SystemExit(f"{NEG_RUN}: experiment {eid} differs from the requested sweep")
        base = json.loads((run / "cases" / target["case"] / "case.json").read_text())["eC"]
        if abs(base - res[eid]["eC_target"]) > 1e-12:
            raise SystemExit(f"{eid}: target e_C mismatch")
        for s in res[eid]["sweep"]:
            eC = json.loads((run / "cases" / s["case"] / "case.json").read_text())["eC"]
            if abs(eC - s["eC"]) > 1e-12:
                raise SystemExit(f"{eid}: sweep e_C mismatch for {s['case']}")
            rows.append(dict(experiment=eid, swept=dimmer, value=s["value"], eC=eC, damage=eC - base, case=s["case"]))
        fixed[eid] = dict(antenna=ant, swept=dimmer, fixed=fix, eC_fixed=base, eC_control=res[eid]["eC_control"],
                          target_case=target["case"])
    write_csv(data / "interactions.csv", rows)
    (data / "interactions_fixed.json").write_text(json.dumps(dict(source=source, run=NEG_RUN, fixed=fixed), indent=1))


def extract_census(data):
    rows = read_csv(ROOT / CENSUS)
    if len(rows) != 220:
        raise SystemExit(f"census has {len(rows)} templates, expected 220")
    write_csv(data / "census.csv", [dict(id=r["id"], split=r["split"], band=r["band"], config=r["config"],
                                         on_source_min=float(r["on_source_s"]) / 60, flux_jy=float(r["flux_jy"]))
                                    for r in rows])


def extract_ranges(data):
    from scripts.dataset_v2 import RANGES
    from scripts.dataset_v2_matched import DEFAULT, WEAK_RANGES
    for split in SPLITS:                         # the archived dataset plans must use the same ranges
        c = json.loads((ROOT / f"runs/dataset-v2-matched-{split}/plan.json").read_text())["configuration"]
        if c["ranges"] != {k: list(v) for k, v in RANGES.items()} or \
                c["weak_ranges"] != {k: list(v) for k, v in WEAK_RANGES.items()}:
            raise SystemExit(f"ranges in runs/dataset-v2-matched-{split}/plan.json differ from the code")
    out = dict(strong={k: list(v) for k, v in RANGES.items()}, weak={k: list(v) for k, v in WEAK_RANGES.items()},
               weak_fraction=DEFAULT["weak_fraction"],
               sampling=dict(phase="linear", amp_attenuation="linear", amp_amplification="log", noise_r="log"),
               noise_note="lower r bound per template is max(r_lo, 1/SNR0)")
    (data / "ranges.json").write_text(json.dumps(out, indent=1))


def extract_targets(data):
    from ml.paper_final import model as md
    rows = []
    for split in SPLITS:
        d = md.load_split(MANIFEST.format(split=split), split)
        for eC, eD, m in zip(d["eC"], d["eD"], np.asarray(d["mask"]).astype(int)):
            rows.append(dict(split=split, mask=int(m), eC=float(eC), eD=float(eD)))
    if len(rows) != 18700:
        raise SystemExit(f"{len(rows)} target rows, expected 18700")
    write_csv(data / "targets.csv", rows)


# -------------------------------------------------------------------------------------------------- style
def save(fig, out, name):
    _save(fig, out / f"{name}.png")


# ----------------------------------------------------------------------------------------------- figures
def fig_snrcorr(data, out, caption):
    plt = style()
    rows = read_csv(data / "param_cases.csv")
    pair = json.loads((data / "snrcorr_pair.json").read_text())
    fig = plt.figure(figsize=(FIG_W, 2.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.35, 1, 1, .05])
    ax = fig.add_subplot(gs[0])
    for kind in ("amp", "phase", "noise"):
        sel = [r for r in rows if r["kind"] == kind]
        ax.scatter([float(r["dV_over_sigma"]) for r in sel], [float(r["eC"]) for r in sel], s=5, lw=0,
                   alpha=.7, color=TYPE_COLOR[kind], marker=TYPE_MARKER[kind], label=TYPE_NAME[kind])
    ax.axhline(.05, color="k", ls="--", lw=.6)
    ax.set_xscale("log")
    ax.set_yscale("log")
    xs = [float(r["dV_over_sigma"]) for r in rows]
    ys = [float(r["eC"]) for r in rows]
    # x spans ~9 decades: label every second decade, 1 and 100 plain, larger ones as powers of ten.
    plain_log(ax.xaxis, [10.0 ** e for e in range(0, 10, 2) if min(xs) / 3 <= 10.0 ** e <= max(xs) * 3])
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}" if v < 1e3 else
                                                   f"$10^{{{int(round(math.log10(v)))}}}$"))
    from matplotlib.ticker import LogLocator
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(1.0,), numticks=20))
    plain_log(ax.yaxis, [t for t in (1e-4, 1e-3, .01, .1, 1, 10) if min(ys) / 2 <= t <= max(ys) * 2])
    ax.set_xlabel(r"$\Vert\Delta V/\sigma\Vert_2$")
    ax.set_ylabel(r"$e_C$")
    for p in pair:
        ax.scatter([p["dV_over_sigma"]], [p["eC"]], s=40, facecolor="none", edgecolor="k", lw=.8, zorder=5)
        ax.annotate(rf"$\mathbf{{{p['panel']}}}$", (p["dV_over_sigma"], p["eC"]), xytext=(-7, 3),
                    textcoords="offset points", fontsize=8, ha="right")
    ax.legend(loc="upper left", handletextpad=.1, borderaxespad=.2, markerscale=2)
    letter(ax, "a")
    ims = [np.load(data / f"snrcorr_image_{p['panel']}.npz") for p in pair]
    # Signed image (negative sidelobes): RdBu_r with one symmetric limit shared by both panels, robust 99.5th
    # percentile of |I/F| over both cut-outs.
    lim = float(np.percentile(np.abs(np.concatenate([z["image"].ravel() for z in ims])), 99.5))
    for i, (p, z) in enumerate(zip(pair, ims)):
        a = fig.add_subplot(gs[i + 1])
        art = a.imshow(z["image"], origin="lower", extent=z["extent"], vmin=-lim, vmax=lim, cmap="RdBu_r",
                       interpolation="nearest")
        a.set_xlim(8, -8)
        a.set_ylim(-8, 8)
        a.set_xticks([-8, -4, 0, 4, 8])
        a.set_yticks([-8, -4, 0, 4, 8])
        a.set_xlabel(r"$\Delta\alpha$ (beams)")
        if i == 0:
            a.set_ylabel(r"$\Delta\delta$ (beams)")
        else:
            a.set_yticklabels([])
        what = (f"noise $r={p['value']:.3g}$" if p["kind"] == "noise" else f"phase $\\phi={p['value']:g}^\\circ$"
                if p["kind"] == "phase" else f"amplitude $A={p['value']:.3g}$")
        a.text(.04, .96, f"{what}\n$e_C={p['eC']:.3f}$", transform=a.transAxes, va="top", ha="left",
               fontsize=7)
        letter(a, p["panel"])
    cb = fig.colorbar(art, cax=fig.add_subplot(gs[3]), extend="both")
    cb.set_label(r"$I/F$")
    save(fig, out, "fig-snrcorr")
    noise_n = sum(r["kind"] == "noise" for r in rows)
    caption["fig-snrcorr"] = dict(
        cases=len(rows), per_kind={k: sum(r["kind"] == k for r in rows) for k in ("amp", "phase", "noise")},
        noise_cases=noise_n, colour_limit_I_over_F=lim, pair=pair)


def fig_census(data, out, caption):
    plt = style()
    rows = read_csv(data / "census.csv")
    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, 4.4))
    by = {s: [r for r in rows if r["split"] == s] for s in SPLITS}

    def hist(ax, key, bins, log=False):
        ax.hist([[float(r[key]) for r in by[s]] for s in SPLITS], bins=bins, stacked=True,
                color=[SPLIT_SHADE[s] for s in SPLITS], edgecolor="k", linewidth=.3, label=list(SPLITS))
        if log:
            ax.set_xscale("log")

    t = [float(r["on_source_min"]) for r in rows]
    hist(axes[0, 0], "on_source_min", np.arange(0, math.ceil(max(t) / 2.5) * 2.5 + 2.5, 2.5))
    axes[0, 0].set_xlabel("time on source (min)")
    f = [float(r["flux_jy"]) for r in rows]
    hist(axes[1, 1], "flux_jy", np.logspace(math.log10(min(f) * .95), math.log10(max(f) * 1.05), 21), log=True)
    plain_log(axes[1, 1].xaxis, log_ticks(min(f) * .9, max(f) * 1.1))
    axes[1, 1].set_xlabel(r"simulated flux density $F$ (Jy)")
    for ax, key, cats, lab in ((axes[0, 1], "config", "ABCD", "array configuration"),
                               (axes[1, 0], "band", ("L", "S", "C", "X", "Ku"), "observing band")):
        bottom = np.zeros(len(cats))
        for s in SPLITS:
            n = np.array([sum(r[key] == c for r in by[s]) for c in cats])
            ax.bar(range(len(cats)), n, bottom=bottom, color=SPLIT_SHADE[s], edgecolor="k", linewidth=.3, width=.7)
            bottom += n
        for i, n in enumerate(bottom):
            ax.text(i, n, f"{int(n)}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks(range(len(cats)), cats)
        ax.set_xlabel(lab)
        ax.set_ylim(0, bottom.max() * 1.15)
    for ax, s in zip(axes.flat, "abcd"):
        ax.set_ylabel("templates")
        letter(ax, s)
    axes[0, 0].legend(loc="upper right")
    save(fig, out, "fig-census")
    caption["fig-census"] = dict(
        templates=len(rows), per_split={s: len(by[s]) for s in SPLITS},
        on_source_min=dict(median=float(np.median(t)), min=min(t), max=max(t), total_h=sum(t) / 60),
        config={c: sum(r["config"] == c for r in rows) for c in "ABCD"},
        band={b: sum(r["band"] == b for r in rows) for b in ("L", "S", "C", "X", "Ku")},
        flux_jy=dict(min=min(f), median=float(np.median(f)), max=max(f)))


def fig_interactions(data, out, caption):
    plt = style()
    rows = read_csv(data / "interactions.csv")
    meta = json.loads((data / "interactions_fixed.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.3))
    panels = [("rescue", "a", r"$A$", (1, 2, 5, 10, 20), "noise $r=0.5$"),
              ("hide", "b", r"$A$", (.01, .1, 1), r"phase $\phi=180^\circ$"),
              ("noise_helps", "c", r"$r$", None, "amplitude $A=14.5$")]
    out_cap = {}
    for ax, (eid, s, xl, ticks, fixed_txt) in zip(axes, panels):
        sel = sorted((r for r in rows if r["experiment"] == eid), key=lambda r: float(r["value"]))
        x = [float(r["value"]) for r in sel]
        y = [float(r["damage"]) for r in sel]
        kind = sel[0]["swept"]
        ax.axhline(0, color="k", lw=.5)
        ax.plot(x, y, "-", marker=TYPE_MARKER[kind], color=TYPE_COLOR[kind], ms=3, lw=1)
        ax.set_xscale("log")
        plain_log(ax.xaxis, ticks or log_ticks(min(x) * .9, max(x) * 1.1, (1,)))
        lo, hi = min(y + [0]), max(y + [0])
        pad = .08 * (hi - lo)
        ax.set_ylim(lo - pad, hi + 3.2 * pad)
        ax.axhspan(ax.get_ylim()[0], 0, color="#eeeeee", zorder=0, lw=0)
        ax.set_xlabel(xl)
        ax.set_ylabel(f"{TYPE_NAME[kind]} damage " + r"$\Delta e_{C,k}$")
        f = meta["fixed"][eid]
        ax.text(.97, .95, f"{fixed_txt} fixed, $e_C={f['eC_fixed']:.2f}$", transform=ax.transAxes, ha="right",
                va="top", fontsize=7)
        if s == "a":
            ax.text(.03, .04, "recovery improved", transform=ax.transAxes, fontsize=6.5, color="#555555")
        letter(ax, s)
        j = int(np.argmin(y))
        out_cap[eid] = dict(panel=s, antenna=f["antenna"], fixed=f["fixed"], eC_fixed=f["eC_fixed"],
                            swept=kind, most_negative_damage=y[j], at_value=x[j], eC_there=float(sel[j]["eC"]),
                            sweep_min=min(x), sweep_max=max(x))
    save(fig, out, "fig-interactions")
    caption["fig-interactions"] = dict(source=meta["source"], run=meta["run"], panels=out_cap)


def fig_ranges(data, out, caption):
    plt = style()
    rows = read_csv(data / "param_cases.csv")
    meta = json.loads((data / "param_templates.json").read_text())
    rng = json.loads((data / "ranges.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(FIG_W, 2.4))
    strong_c, weak_c = .16, .06

    def curves(kind, branches, xform):
        """Seed-mean e_C per (template, antenna) against the transformed parameter, plus the control point."""
        out = {}
        for src, m in meta.items():
            for size in (("",) if kind == "noise" else ("large", "small")):
                sel = [r for r in rows if r["source"] == src and r["kind"] == kind and r["antenna_size"] == size
                       and r["branch"] in branches]
                vals = sorted({float(r["value"]) for r in sel})
                ys = [np.mean([float(r["eC"]) for r in sel if float(r["value"]) == v]) for v in vals]
                out[(src, size)] = ([xform(v) for v in vals], ys)
        return out

    def draw(ax, cs, control_x=None):
        for (src, size), (x, y) in cs.items():
            if control_x is not None:
                c0 = np.mean([float(r["eC_control"]) for r in rows if r["source"] == src])
                x, y = [control_x] + x, [c0] + y
                order = np.argsort(x)
                x, y = list(np.array(x)[order]), list(np.array(y)[order])
            ax.plot(x, y, color=SNR_COLOR[meta[src]["role"]], ls="--" if size == "small" else "-", lw=.9)

    notes = {}
    # (a) amplitude: both branches together, A=1 is the control point.
    ax = axes[0]
    tint = TYPE_COLOR["amp"]
    for b in ("amp_attenuation", "amp_amplification"):
        ax.axvspan(*rng["strong"][b], color=tint, alpha=strong_c, lw=0)
        ax.axvspan(*rng["weak"][b], color=tint, alpha=weak_c, lw=0)
    cs = curves("amp", ("amp_attenuation", "amp_amplification"), float)
    draw(ax, cs, control_x=1.0)
    ax.axvline(1, color="k", lw=.5)
    ax.set_xscale("log")
    plain_log(ax.xaxis, (.01, .1, 1, 10))
    ax.set_xlabel(r"$A$")
    ymax = max(max(y) for _, y in cs.values())
    notes["amp_ymax"] = ymax
    if ymax > 2:
        ax.set_ylim(0, 1.5)
        notes["amp_y_cut"] = 1.5
    # (b) phase: positive branch (and the shared 180 deg point); negative branch gives the same curves.
    ax = axes[1]
    tint = TYPE_COLOR["phase"]
    ax.axvspan(*rng["strong"]["phase_positive"], color=tint, alpha=strong_c, lw=0)
    ax.axvspan(*rng["weak"]["phase_positive"], color=tint, alpha=weak_c, lw=0)
    pos = curves("phase", ("phase_positive", "phase_both"), float)
    neg = curves("phase", ("phase_negative", "phase_both"), abs)
    diffs = [abs(a - b) for k in pos for xa, a in zip(*pos[k]) for xb, b in zip(*neg[k]) if abs(xa - xb) < 1e-9]
    notes["phase_sign_max_abs_diff"] = max(diffs)
    notes["phase_sign_pairs"] = len(diffs)
    draw(ax, pos, control_x=0.0)
    ax.set_xlim(0, 180)
    ax.set_xticks([0, 45, 90, 135, 180])
    ax.set_xlabel(r"$|\phi|$ (deg)")
    # (c) noise: r = a/SNR0, seed means per template.
    ax = axes[2]
    tint = TYPE_COLOR["noise"]
    ax.axvspan(*rng["strong"]["noise_r"], color=tint, alpha=strong_c, lw=0)
    cs = curves("noise", ("noise",), float)
    draw(ax, cs)
    ax.set_xscale("log")
    xs = [v for x, _ in cs.values() for v in x]
    plain_log(ax.xaxis, log_ticks(min(xs) * .9, max(xs) * 1.1, (1,)))
    ax.set_xlabel(r"$r=a/\mathrm{SNR}_0$")
    for ax, s in zip(axes, "abc"):
        ax.axhline(.05, color="k", ls="--", lw=.5)
        ax.axhline(.9, color="k", ls="--", lw=.5)
        if ax.get_ylim()[0] < 0 or s != "a":
            ax.set_ylim(bottom=0)
        letter(ax, s)
    axes[0].set_ylabel(r"$e_C$")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=SNR_COLOR[k], lw=1.2, label=f"{k} SNR") for k in ("low", "middle", "high")]
    handles += [Line2D([], [], color="k", lw=.9, label="large antenna"),
                Line2D([], [], color="k", lw=.9, ls="--", label="small antenna")]
    axes[1].legend(handles=handles, loc="upper left", bbox_to_anchor=(0, .87), handlelength=1.8, labelspacing=.25,
                   borderaxespad=.3)
    save(fig, out, "fig-ranges")
    caption["fig-ranges"] = dict(
        templates={src: dict(role=m["role"], snr0=m["snr0"], large_antenna=m["large"], small_antenna=m["small"])
                   for src, m in meta.items()},
        ranges=rng, notes=notes)


def fig_targets(data, out, caption):
    plt = style()
    rows = read_csv(data / "targets.csv")
    cols = [("all", None)] + [(lab, m) for m, lab in COMBOS]
    fig, axes = plt.subplots(2, 1, figsize=(FIG_W, 4.4), sharex=True)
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
            n_nonpos = int((v <= 0).sum())
            h, _ = np.histogram(np.clip(v, lo, hi), bins=edges)
            w = .42 * h / h.max()
            color = TYPE_COLOR[single[m]] if m in single else NEUTRAL
            ax.fill_betweenx(np.repeat(edges, 2)[1:-1], i - np.repeat(w, 2), i + np.repeat(w, 2), color=color,
                             alpha=.75, lw=0, step=None)
            med = float(np.median(v))
            ax.plot([i - .2, i + .2], [med, med], color="k", lw=1)
            stats[key][lab] = dict(n=int(v.size), median=med, q05=float(np.percentile(v, 5)),
                                   q95=float(np.percentile(v, 95)), nonpositive=n_nonpos,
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


def report(out, cap, notes, sizes, sources):
    parts = []
    s = cap["fig-snrcorr"]
    ck = notes.get("eTM2_check", [])
    parts.append(("fig-snrcorr", "Visibility change versus image damage", f"""
<p>Single-error sweeps of the parametrization run on 3 templates (low, middle, high SNR), 2 antennas each,
3 seeds: {s['cases']} valid cases (amplitude {s['per_kind']['amp']}, phase {s['per_kind']['phase']},
noise {s['per_kind']['noise']}). The noiseless ($a=0$) and ordinary ($a=1$) noise controls are excluded.</p>
<p><b>Is <code>e_TM_2</code> the paper's $e_C$?</b> Yes. The pilot defines <code>e_TM,2</code>
$=\\lVert C-T\\rVert_2/\\lVert T\\rVert_2$ with $C$ the raw CLEAN model convolved with the restoring beam and $T$ the
true sky, on the fixed valid support (<code>scripts/clean_recovery_noise_sweep.py</code> <code>measure</code>,
<code>convolve_model</code>), which is the formula used for the dataset labels. Recomputed for the two shown cases from
<code>model.fits.gz</code>, <code>reference_masks.npz</code> truth and support:
{'; '.join(f"{c['case']}: e_TM_2 {c['e_TM_2']:.6f}, recomputed {c['recomputed']:.6f}" for c in ck)}.</p>
<p><b>Deviation from the spec: x is not <code>SNR_corr_actual</code>.</b> In <code>metrics.csv</code>, the gain
cases' <code>SNR_corr_actual</code> was measured after the paired thermal noise was added (a 1° phase error on 0735+331
gives 1723, the same as the pure-noise norm 1721). The gain-only $\\Vert\\Delta V/\\sigma\\Vert_2$ is
<code>standalone_SNR_actual</code> (measured before the noise, <code>scripts/injection_bounds_pilot.py</code>), used here.
For noise, <code>SNR_corr_actual</code> $=\\lVert a\\,n/\\sigma\\rVert_2$; the change caused by the error relative to the
ordinary observation ($a=1$) is $(a-1)\\,n$, so x $=|a-1|\\,\\lVert n/\\sigma\\rVert_2$.</p>
<p>(b), (c) were chosen automatically: same template, different error types, seed 0, x within 20%, largest $e_C$
ratio with the damaged case in $0.05\\le e_C\\le 1$. Images are the restored image $I$ divided by the source flux $F$, ±8 beams around the true
source position (beam = geometric-mean FWHM), shared symmetric colour scale ±{s['colour_limit_I_over_F']:.3f}
(robust 99.5th percentile of |I/F| over both cut-outs; <code>RdBu_r</code> because the restored image is signed).</p>
""" + table(["panel", "template", "SNR", "error", "parameter", "antenna", "‖ΔV/σ‖₂", "e_C", "case"],
            [[p["panel"], p["source"], p["snr_role"], TYPE_NAME[p["kind"]],
              f"r={p['value']:.4g}" if p["kind"] == "noise" else (f"φ={p['value']:g}°" if p["kind"] == "phase"
                                                                    else f"A={p['value']:.4g}"),
              f"{p['antenna']} ({p['antenna_size']})" if p["antenna"] != "" else "–", p["dV_over_sigma"], p["eC"],
              p["case"]] for p in s["pair"]])))
    c = cap["fig-census"]
    parts.append(("fig-census", "The templates", f"""
<p>All {c['templates']} templates (train {c['per_split']['train']}, val {c['per_split']['val']},
test {c['per_split']['test']}; bars and histograms stacked by split, dark to light). Band, configuration and time on
the calibrator from the extracted measurement sets; flux = simulated flux.</p>
<p>Time on source: median {c['on_source_min']['median']:.1f} min, range {c['on_source_min']['min']:.2f}–{c['on_source_min']['max']:.1f} min
(total {c['on_source_min']['total_h']:.1f} h). Flux density: {c['flux_jy']['min']:.3f}–{c['flux_jy']['max']:.2f} Jy
(median {c['flux_jy']['median']:.2f} Jy).</p>""" + table(["", *c["config"]], [["configuration", *c["config"].values()]])
                  + table(["", *c["band"]], [["band", *c["band"].values()]])))
    g = cap["fig-interactions"]
    rows = []
    for eid, p in g["panels"].items():
        rows.append([p["panel"], eid, p["antenna"], ", ".join(f"{k}={v}" for k, v in p["fixed"].items()),
                     p["eC_fixed"], TYPE_NAME[p["swept"]], f"{p['sweep_min']:g}–{p['sweep_max']:g}",
                     p["most_negative_damage"], p["at_value"], p["eC_there"]])
    parts.append(("fig-interactions", "How errors interact", f"""
<p>Template {g['source']}, run <code>{g['run']}</code> (the only one of the three 2026-11-09 runs with exactly the three
requested sweeps: $r=0.5$ fixed / $A$ swept on antenna 3, $\\phi=180°$ fixed / $A$ swept on antenna 6, $A=14.5$ fixed /
$r$ swept on antenna 3; checked in code). Damage $\\Delta e_{{C,k}}=e_C-e_C^{{(-k)}}$, $e_C^{{(-k)}}$ = the fixed error
alone; every $e_C$ re-read from its <code>case.json</code>. Grey region: damage &lt; 0 (adding the error improved the
recovery).</p>""" + table(["panel", "experiment", "antenna", "fixed", "e_C fixed alone", "swept", "sweep range",
                            "most negative Δe_C,k", "at value", "e_C there"], rows)))
    r = cap["fig-ranges"]
    rg, nt = r["ranges"], r["notes"]
    st, wk = rg["strong"], rg["weak"]
    rows = [["phase φ (deg)", f"[{st['phase_negative'][0]:g}, {st['phase_negative'][1]:g}] ∪ [{st['phase_positive'][0]:g}, {st['phase_positive'][1]:g}]",
             f"[{wk['phase_negative'][0]:g}, {wk['phase_negative'][1]:g}] ∪ [{wk['phase_positive'][0]:g}, {wk['phase_positive'][1]:g}]", "linear"],
            ["attenuation A", f"[{st['amp_attenuation'][0]:g}, {st['amp_attenuation'][1]:g}]",
             f"[{wk['amp_attenuation'][0]:g}, {wk['amp_attenuation'][1]:g}]", "linear"],
            ["amplification A", f"[{st['amp_amplification'][0]:g}, {st['amp_amplification'][1]:g}]",
             f"[{wk['amp_amplification'][0]:g}, {wk['amp_amplification'][1]:g}]", "log"],
            ["noise r = a/SNR₀", f"[max({st['noise_r'][0]:g}, 1/SNR₀), {st['noise_r'][1]:g}]", "none", "log"]]
    cut = (f"Amplification reaches $e_C$ = {nt['amp_ymax']:.2f}; the y axis of (a) is cut at {nt['amp_y_cut']}."
           if "amp_y_cut" in nt else f"No y cut needed (max $e_C$ in (a) {nt['amp_ymax']:.2f}).")
    parts.append(("fig-ranges", "Choosing the error strengths", f"""
<p>Ranges from the code (<code>RANGES</code> in <code>scripts/dataset_v2.py</code>, <code>WEAK_RANGES</code> in
<code>scripts/dataset_v2_matched.py</code>), checked equal to the archived train/val/test dataset plans. The weak band
takes a fraction {rg['weak_fraction']} of the amplitude and phase draws. Darker span = strong range, lighter = weak band.
Curves are seed means (3 seeds); the control ($A=1$, $\\phi=0$) point is the seed-mean ordinary $e_C$. Colours = template
SNR (neutral greys), solid = large antenna, dashed = small antenna.</p>
<p>Phase: only the positive branch is drawn; positive and negative φ give the same curves (max |Δe_C| over
{nt['phase_sign_pairs']} matched points = {nt['phase_sign_max_abs_diff']:.2g}). Noise: one line per template (seed mean);
the lower r bound is max({st['noise_r'][0]:g}, 1/SNR₀) per template, the span shows {st['noise_r'][0]:g}–{st['noise_r'][1]:g}.
The dataset uses the earliest 0.9 crossing r = {st['noise_r'][1]:g}, not the report's outermost 0.518. {cut}</p>
""" + table(["error", "strong range", "weak band", "sampling"], rows)
                  + table(["template", "SNR role", "SNR₀", "large antenna", "small antenna"],
                          [[k, v["role"], v["snr0"], v["large_antenna"], v["small_antenna"]]
                           for k, v in sorted(r["templates"].items(), key=lambda kv: kv[1]["snr0"])])))
    t = cap["fig-targets"]
    labs = [k for k in t["stats"]["eC"] if not k.startswith("_")]
    ax = t["stats"]["eC"]["_axis"], t["stats"]["eD"]["_axis"]
    parts.append(("fig-targets", "Target distributions", f"""
<p>All {t['cases']} cases of dataset v2-220 (train {t['per_split']['train']}, val {t['per_split']['val']},
test {t['per_split']['test']}), loaded with <code>ml.paper_final.model.load_split</code> as in
<code>ml/paper_final/dataset.py</code>. Sideways histograms (60 log bins), each normalized to the same maximum width;
black tick = median. <b>y axis: log</b> (controls and weak errors sit at $e_C\\sim10^{{-3}}$ and would be squeezed on a
linear axis); $e_C$ axis {ax[0]['lo']:g}–{ax[0]['hi']:g}, $e_D$ axis {ax[1]['lo']:g}–{ax[1]['hi']:g}, values outside are
counted in the edge bins (counts below the axis listed).</p>""" + table(
        ["column", "n", "median e_C", "e_C 5–95%", "below axis", "median e_D", "e_D 5–95%", "below axis"],
        [[k, t["stats"]["eC"][k]["n"], t["stats"]["eC"][k]["median"],
          f"{t['stats']['eC'][k]['q05']:.3g}–{t['stats']['eC'][k]['q95']:.3g}", t["stats"]["eC"][k]["below_axis"],
          t["stats"]["eD"][k]["median"], f"{t['stats']['eD'][k]['q05']:.3g}–{t['stats']['eD'][k]['q95']:.3g}",
          t["stats"]["eD"][k]["below_axis"]] for k in labs])))
    body = []
    for name, title, text in parts:
        z = sizes[name]
        body.append(f"<h2>{html.escape(name)}: {html.escape(title)}</h2>"
                    f"<p class=meta>{z['px'][0]}×{z['px'][1]} px = {z['inches'][0]:.2f}×{z['inches'][1]:.2f} in at "
                    f"{z['dpi']} dpi ({'size OK' if z['ok'] else 'SIZE MISMATCH'}). LaTeX: <code>{html.escape(z['includegraphics'])}</code></p>"
                    f"<img src='{name}.png' style='width:{z['inches'][0]}in;height:{z['inches'][1]}in'>{text}")
    src = "".join(f"<li>{html.escape(k)}: <code>{html.escape(str(v))}</code></li>" for k, v in sources.items())
    doc = f"""<!DOCTYPE html><html><head><meta charset=utf-8><title>Paper figures, Sections 1-2</title>
<script>window.MathJax={{tex:{{inlineMath:[['$','$']]}}}};</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
<style>body{{font-family:sans-serif;max-width:7.4in;margin:2em auto;line-height:1.4}}
img{{display:block;border:1px solid #ddd;margin:.5em 0}}table{{border-collapse:collapse;font-size:12px;margin:.6em 0}}
td,th{{border:1px solid #ccc;padding:2px 6px}}.meta{{color:#666;font-size:12px}}code{{font-size:12px}}</style></head>
<body><h1>Paper figures for Sections 1 and 2</h1>
<p>Spec: <code>docs/paper_figures_sections_1_2.md</code>. Made by <code>scripts/paper_figures.py</code>; figure data in
<code>data/</code> (re-plot with <code>--plot-only</code>). Images are shown at their real print size (CSS inches).</p>
<p>Style: "Paper-ready figures" rules of <code>AGENTS.md</code> through the shared module
<code>scripts/paper_style.py</code>: drawn at final size (LaTeX scale 1.0), Computer Modern (<code>cmr10</code>, mathtext cm),
8 pt labels, 7 pt ticks/legends, 9 pt bold panel letters, constrained layout, PNG 300 dpi, plain tick numbers (powers of ten
only on the 9-decade x axis of fig-snrcorr), Okabe-Ito error colours amplitude
<span style='color:{TYPE_COLOR['amp']}'>■</span>, phase <span style='color:{TYPE_COLOR['phase']}'>■</span>, noise
<span style='color:{TYPE_COLOR['noise']}'>■</span>, none/mixtures <span style='color:{TYPE_COLOR['none']}'>■</span>, with
markers o / □ / △ per type for grayscale. mathtext has no <code>\\lVert</code>, so the axis uses <code>\\Vert</code>
(same glyph).</p>
<p>Inputs (read-only):</p><ul>{src}</ul>{''.join(body)}</body></html>"""
    (out / "report.html").write_text(doc)


# --------------------------------------------------------------------------------------------------- main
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
    notes_path = data / "notes.json"
    if not a.plot_only:
        if data.exists() and any(data.iterdir()):
            raise SystemExit(f"{data} already has data; use a fresh --output or --plot-only")
        data.mkdir(parents=True, exist_ok=True)
        proot = param_root(a.param_run)
        notes = dict(sources={"parametrization": str(proot), "negative damage": str(ROOT / NEG_RUN),
                              "census": str(ROOT / CENSUS), "dataset": MANIFEST.format(split="{train,val,test}")})
        extract_param(proot, data, notes)
        extract_negative(data, notes)
        extract_census(data)
        extract_ranges(data)
        extract_targets(data)
        notes_path.write_text(json.dumps(notes, indent=1))
    notes = json.loads(notes_path.read_text())
    caption = {}
    fig_snrcorr(data, out, caption)
    fig_census(data, out, caption)
    fig_interactions(data, out, caption)
    fig_ranges(data, out, caption)
    fig_targets(data, out, caption)
    want = {"fig-snrcorr": (FIG_W, 2.4), "fig-census": (FIG_W, 4.4), "fig-interactions": (FIG_W, 2.3),
            "fig-ranges": (FIG_W, 2.4), "fig-targets": (FIG_W, 4.4)}
    sizes = {k: check_png(out / f"{k}.png", *v) for k, v in want.items()}
    (out / "caption_numbers.json").write_text(json.dumps(dict(caption=caption, sizes=sizes), indent=1, default=str))
    report(out, caption, notes, sizes, notes["sources"])
    bad = [k for k, v in sizes.items() if not v["ok"]]
    print("figures:", ", ".join(want), "| size check:", "OK" if not bad else f"FAILED {bad}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
