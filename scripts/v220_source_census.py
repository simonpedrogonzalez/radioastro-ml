"""Census of the v220 dataset sources against the VLA calibrator catalogue.

Two steps, because only CASA can read the measurement sets:

  bin/run casa scripts/v220_source_census.py extract --output runs/v220-source-census
  bin/run ml python scripts/v220_source_census.py report --output runs/v220-source-census \
      --catalog <vla-calibrator-catalog checkout>

extract reads, for every source of runs/dataset-v2-220-{train,val,test}, the extracted calibrator
measurement set the dataset was simulated from (parent_original_ms): spectral window, the baselines
present in the data, and the integration time. Observation time is the sum over distinct
integrations of their INTERVAL, so slews, other targets and pauses between scans do not count.
report matches the sources to the catalogue and writes report.html with the plots.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import html
import json
from pathlib import Path

SPLITS = ("train", "val", "test")
# VLA receiver bands (GHz), as in the NRAO observing guide.
BANDS = [("4", 0.058, 0.084), ("P", 0.23, 0.47), ("L", 1, 2), ("S", 2, 4), ("C", 4, 8), ("X", 8, 12),
         ("Ku", 12, 18), ("K", 18, 26.5), ("Ka", 26.5, 40), ("Q", 40, 50)]
# Catalogue receiver codes -> band names.
RECEIVER = {"P": "P", "L": "L", "S": "S", "C": "C", "X": "X", "U": "Ku", "K": "K", "A": "Ka", "Q": "Q", "4": "4"}
# Maximum baselines of the four configurations: A 36.4, B 11.1, C 3.4, D 1.03 km.
CONFIG_EDGES_KM = [("A", 20.0), ("B", 6.0), ("C", 1.9), ("D", 0.0)]


def sources(root: Path):
    rows = []
    for split in SPLITS:
        manifest = json.loads((root / f"runs/dataset-v2-220-{split}/manifest.json").read_text())
        for part in manifest["parts"]:
            for f in sorted(glob.glob(str(root / part["run"] / "prepared" / "*.json"))):
                p = json.loads(Path(f).read_text())
                rows.append(dict(id=p["id"], split=split, part=part["tag"], ms=p["parent_original_ms"],
                                 flux_jy=p["flux_spec"]["flux_jy"]))
        if sum(r["split"] == split for r in rows) != manifest["sources"]:
            raise SystemExit(f"{split}: prepared sources do not match the manifest count")
    return rows


def band_of(ghz):
    return next((b for b, lo, hi in BANDS if lo <= ghz < hi), "?")


def config_of(km):
    return next(c for c, edge in CONFIG_EDGES_KM if km >= edge)


def extract(a, root):
    import numpy as np
    from casatools import table

    tb = table()
    out = []
    for s in sources(root):
        ms = s["ms"]
        tb.open(ms)
        t, interval = tb.getcol("TIME"), tb.getcol("INTERVAL")
        a1, a2 = tb.getcol("ANTENNA1"), tb.getcol("ANTENNA2")
        scans, ddid = tb.getcol("SCAN_NUMBER"), np.unique(tb.getcol("DATA_DESC_ID"))
        tb.close()
        cross = a1 != a2
        tb.open(ms + "/ANTENNA")
        pos, names, stations = tb.getcol("POSITION").T, tb.getcol("NAME"), tb.getcol("STATION")
        tb.close()
        used = np.unique(np.concatenate([a1[cross], a2[cross]]))
        p = pos[used]
        max_bl = float(np.max(np.linalg.norm(p[:, None] - p[None], axis=-1))) / 1e3
        tb.open(ms + "/DATA_DESCRIPTION")
        spw_ids = tb.getcol("SPECTRAL_WINDOW_ID")[ddid]
        tb.close()
        tb.open(ms + "/SPECTRAL_WINDOW")
        ref, bw, spw_names = tb.getcol("REF_FREQUENCY"), tb.getcol("TOTAL_BANDWIDTH"), tb.getcol("NAME")
        chan = [tb.getcell("CHAN_FREQ", int(i)) for i in spw_ids]
        tb.close()
        centre = float(np.mean([np.mean(c) for c in chan])) / 1e9
        # One integration per distinct (scan, time): its INTERVAL is time on source.
        _, first = np.unique(np.stack([scans, np.round(t, 3)]), axis=1, return_index=True)
        on_source = float(interval[first].sum())
        out.append(dict(s, spw_names=[str(spw_names[i]) for i in spw_ids], centre_ghz=centre,
                        bandwidth_mhz=float(sum(bw[i] for i in spw_ids)) / 1e6, band=band_of(centre),
                        n_antennas=int(len(used)), max_baseline_km=max_bl, config=config_of(max_bl),
                        stations=sorted(str(stations[i]) for i in used),
                        on_source_s=on_source, elapsed_s=float(t.max() - t.min() + interval[t.argmax()]),
                        n_scans=int(len(np.unique(scans))), start_mjd_s=float(t.min())))
        print(s["id"], s["split"], out[-1]["band"], out[-1]["config"], f"{on_source / 60:.1f} min", flush=True)
    path = a.output / "sources.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path} ({len(out)} sources)")


# ---------------------------------------------------------------- report (ML env, matplotlib)

COLORS = {"All": "#5b5b5b", "train": "#257de0", "val": "#f47230", "test": "#00b894"}


def grouped_bars(ax, categories, counts, groups, ylabel):
    import numpy as np
    width = 0.8 / len(groups)
    x = np.arange(len(categories))
    for i, g in enumerate(groups):
        vals = [counts[g].get(c, 0) for c in categories]
        bars = ax.bar(x + (i - (len(groups) - 1) / 2) * width, vals, width * 0.92, color=COLORS[g], label=g)
        ax.bar_label(bars, [str(v) if v else "" for v in vals], fontsize=7, padding=1)
    ax.set_xticks(x, categories)
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False, fontsize=8)
    style(ax)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.set_axisbelow(True)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / "assets" / f"{name}.png", dpi=130)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return f"assets/{name}.png"


def table_html(header, rows):
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def report(a, root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out = a.output
    (out / "assets").mkdir(parents=True, exist_ok=True)
    src = json.loads((out / "sources.json").read_text())
    catalog = json.loads((a.catalog / "calibrators.json").read_text())
    names = {c["name"] for c in catalog}
    missing = [s["id"] for s in src if s["id"] not in names]
    groups = ["All", *SPLITS]
    by = {g: [s for s in src if g == "All" or s["split"] == g] for g in groups}

    # Catalogue bands per calibrator (receiver codes of its band rows).
    cat_bands = collections.Counter()
    for c in catalog:
        for b in {RECEIVER.get(r["receiver"], r["receiver"]) for r in c["bands"]}:
            cat_bands[b] += 1

    # Archive configuration (NRAO archive search, where the selection table has it), as a cross-check.
    archive = {}
    sel = root / "collect/small_subset/small_selection.csv"
    if sel.exists():
        for r in csv.DictReader(sel.open()):
            if r.get("gain_array_config"):
                archive[r["name"]] = r["gain_array_config"].strip()
    checked = [s for s in src if s["id"] in archive]
    agree = sum(archive[s["id"]] == s["config"] for s in checked)

    figs, sections = {}, []

    # 1. Catalogue coverage.
    fig, ax = plt.subplots(figsize=(7, 3.2))
    labels = ["catalogue (unique names)", "in v220", "train", "val", "test"]
    vals = [len(names), len(src), *(len(by[g]) for g in SPLITS)]
    colors = ["#b0b0b0", COLORS["All"], *(COLORS[g] for g in SPLITS)]
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1])
    ax.bar_label(bars, [f"{v} ({100 * v / len(names):.1f}%)" for v in vals[::-1]], fontsize=8, padding=2)
    ax.set_xlabel("calibrators")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(0, len(names) * 1.2)
    figs["coverage"] = save(fig, out, "coverage")

    # Catalogue sources per band vs v220 sources observed in that band.
    order = [b for b, _, _ in BANDS if cat_bands.get(b) or any(s["band"] == b for s in src)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    ax = axes[0]
    x = np.arange(len(order))
    bars = ax.bar(x, [cat_bands.get(b, 0) for b in order], 0.7, color="#b0b0b0", label="catalogue: has a flux entry")
    ax.bar_label(bars, fontsize=7, padding=1)
    bars = ax.bar(x, [sum(s["band"] == b for s in src) for b in order], 0.45, color="#5b5b5b",
                  label="v220: observed in this band")
    ax.bar_label(bars, [str(v) if v else "" for v in bars.datavalues], fontsize=7, padding=1)
    ax.set_xticks(x, order)
    ax.set_ylabel("calibrators")
    ax.set_title("Catalogue vs v220, per band", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    ax = axes[1]
    frac = [100 * sum(s["band"] == b for s in src) / cat_bands[b] if cat_bands.get(b) else 0 for b in order]
    bars = ax.bar(x, frac, 0.6, color="#5b5b5b")
    ax.bar_label(bars, [f"{v:.1f}%" if v else "" for v in frac], fontsize=7, padding=1)
    for i, b in enumerate(order):
        if not cat_bands.get(b):
            ax.text(i, max(frac) * 0.05, "no catalogue\nentries", ha="center", fontsize=7, color="#5b5b5b")
    ax.set_xticks(x, order)
    ax.set_ylabel("% of catalogue band entries in v220")
    ax.set_title("Fraction of the catalogue used, per band", fontsize=10)
    style(ax)
    figs["catalogue_bands"] = save(fig, out, "catalogue_bands")

    # Declination: catalogue vs dataset.
    def dec_deg(d):
        d = d.replace("d", " ").replace("'", " ").replace('"', " ").split()
        sign = -1 if d[0].startswith("-") else 1
        return sign * (abs(float(d[0])) + float(d[1]) / 60 + float(d[2]) / 3600)
    cat_dec = {c["name"]: dec_deg(c["dec"]) for c in catalog}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    edges = np.arange(-50, 91, 10)
    axes[0].hist(list(cat_dec.values()), edges, color="#b0b0b0", label="catalogue", rwidth=0.92)
    axes[0].hist([cat_dec[s["id"]] for s in src], edges, color="#5b5b5b", label="v220", rwidth=0.6)
    axes[0].set_title("Declination: catalogue vs v220", fontsize=10)
    axes[1].hist([[cat_dec[s["id"]] for s in by[g]] for g in SPLITS], edges, color=[COLORS[g] for g in SPLITS],
                 label=list(SPLITS), rwidth=0.9)
    axes[1].set_title("Declination by partition", fontsize=10)
    for ax in axes:
        ax.set_xlabel("declination (deg)")
        ax.set_ylabel("calibrators")
        ax.legend(frameon=False, fontsize=8)
        style(ax)
    figs["declination"] = save(fig, out, "declination")

    # 2. Bands and configurations.
    def counts(key):
        return {g: collections.Counter(s[key] for s in by[g]) for g in groups}
    band_order = [b for b, _, _ in BANDS if any(s["band"] == b for s in src)]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    grouped_bars(ax, band_order, counts("band"), groups, "sources")
    ax.set_title("Band of the extracted spectral window", fontsize=10)
    figs["bands"] = save(fig, out, "bands")

    fig, ax = plt.subplots(figsize=(8, 3.4))
    grouped_bars(ax, ["A", "B", "C", "D"], counts("config"), groups, "sources")
    ax.set_title("Array configuration (from the longest baseline in the data)", fontsize=10)
    figs["configs"] = save(fig, out, "configs")

    # Band x configuration heat table.
    combo = collections.Counter((s["band"], s["config"]) for s in src)
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    m = np.array([[combo.get((b, c), 0) for c in "ABCD"] for b in band_order])
    ax.imshow(m, cmap="Blues", aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if m[i, j] > m.max() / 2 else "#1a1a1a")
    ax.set_xticks(range(4), list("ABCD"))
    ax.set_yticks(range(len(band_order)), band_order)
    ax.set_xlabel("configuration")
    ax.set_ylabel("band")
    ax.set_title("Sources per band and configuration (all)", fontsize=10)
    figs["band_config"] = save(fig, out, "band_config")

    # Bandwidth of the extracted window and longest baseline.
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    bws = sorted({round(s["bandwidth_mhz"], 3) for s in src})
    bw_counts = {g: collections.Counter(round(s["bandwidth_mhz"], 3) for s in by[g]) for g in groups}
    grouped_bars(axes[0], [f"{b:g}" for b in bws], {g: {f"{k:g}": v for k, v in c.items()} for g, c in bw_counts.items()},
                 groups, "sources")
    axes[0].set_xlabel("bandwidth of the extracted spectral window (MHz)")
    edges = np.logspace(np.log10(0.5), np.log10(40), 25)
    axes[1].hist([[s["max_baseline_km"] for s in by[g]] for g in SPLITS], edges, stacked=True,
                 color=[COLORS[g] for g in SPLITS], label=list(SPLITS), rwidth=0.92)
    axes[1].set_xscale("log")
    for c, edge in CONFIG_EDGES_KM[:-1]:
        axes[1].axvline(edge, color="#9c9c9c", lw=0.8, ls="--")
    for c, km in (("D", 1.03), ("C", 3.4), ("B", 11.1), ("A", 36.4)):
        axes[1].text(km, axes[1].get_ylim()[1] * 0.95, c, ha="center", fontsize=8, color="#5b5b5b")
    axes[1].set_xlabel("longest baseline in the data (km, log)")
    axes[1].set_ylabel("sources")
    axes[1].legend(frameon=False, fontsize=8)
    style(axes[1])
    figs["bandwidth_baseline"] = save(fig, out, "bandwidth_baseline")

    # 3. Observation time.
    on = {g: np.array([s["on_source_s"] / 60 for s in by[g]]) for g in groups}
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    top = max(on["All"].max(), 1)
    edges = np.linspace(0, np.ceil(top / 5) * 5, 25)
    axes[0].hist(on["All"], edges, color=COLORS["All"], rwidth=0.92)
    axes[0].set_title(f"All {len(src)} sources", fontsize=10)
    axes[1].hist([on[g] for g in SPLITS], edges, stacked=True, color=[COLORS[g] for g in SPLITS],
                 label=list(SPLITS), rwidth=0.92)
    axes[1].set_title("By partition (stacked)", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xlabel("time on the calibrator (min, sum of integrations)")
        ax.set_ylabel("sources")
        style(ax)
    figs["time_hist"] = save(fig, out, "time_hist")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for g in groups:
        v = np.sort(on[g])
        axes[0].step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=COLORS[g], lw=2, label=g)
    axes[0].set_xlabel("time on the calibrator (min)")
    axes[0].set_ylabel("fraction of sources")
    axes[0].set_title("Cumulative distribution", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    style(axes[0])
    totals = [on[g].sum() / 60 for g in groups]
    bars = axes[1].bar(groups, totals, 0.6, color=[COLORS[g] for g in groups])
    axes[1].bar_label(bars, [f"{v:.1f} h" for v in totals], fontsize=8, padding=1)
    axes[1].set_ylabel("accumulated time (h)")
    axes[1].set_title("Accumulated time on the calibrators", fontsize=10)
    style(axes[1])
    figs["time_total"] = save(fig, out, "time_total")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, title in ((axes[0], "band", "by band"), (axes[1], "config", "by configuration")):
        cats = band_order if key == "band" else list("ABCD")
        x = np.arange(len(cats))
        width = 0.8 / len(groups)
        for i, g in enumerate(groups):
            vals = [sum(s["on_source_s"] for s in by[g] if s[key] == c) / 3600 for c in cats]
            bars = ax.bar(x + (i - (len(groups) - 1) / 2) * width, vals, width * 0.92, color=COLORS[g], label=g)
            ax.bar_label(bars, [f"{v:.1f}" if v else "" for v in vals], fontsize=6, padding=1)
        ax.set_xticks(x, cats)
        ax.set_ylabel("accumulated time (h)")
        ax.set_title(f"Accumulated time {title}", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        style(ax)
    figs["time_by"] = save(fig, out, "time_by")

    fig, ax = plt.subplots(figsize=(6, 3.6))
    ratio = np.array([s["on_source_s"] / s["elapsed_s"] for s in src])
    ax.hist(ratio * 100, np.linspace(0, 100, 21), color=COLORS["All"], rwidth=0.92)
    ax.set_xlabel("time on the calibrator / first-to-last span (%)")
    ax.set_ylabel("sources")
    ax.set_title("How much of the span is integration", fontsize=10)
    style(ax)
    figs["duty"] = save(fig, out, "duty")

    # 4. Flux. Dataset flux = the CLEAN-model flux each source is simulated with (prepared flux_spec).
    flux = {(s["id"]): s["flux_jy"] for s in sources(root)}
    cat_by_name = {}
    for c in catalog:
        cat_by_name.setdefault(c["name"], c)
    def catalog_flux(s):
        vals = [r["flux_jy"] for r in cat_by_name[s["id"]]["bands"]
                if RECEIVER.get(r["receiver"], r["receiver"]) == s["band"] and r["flux_jy"] is not None]
        return vals[0] if vals else None
    for s in src:
        s["flux_jy"] = flux[s["id"]]
        s["catalog_flux_jy"] = catalog_flux(s)
    fx = {g: np.array([s["flux_jy"] for s in by[g]]) for g in groups}
    lo, hi = min(v.min() for v in fx.values()), max(v.max() for v in fx.values())
    edges = np.logspace(np.floor(np.log10(lo) * 4) / 4, np.ceil(np.log10(hi) * 4) / 4, 25)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].hist(fx["All"], edges, color=COLORS["All"], rwidth=0.92)
    axes[0].set_title(f"All {len(src)} sources", fontsize=10)
    axes[1].hist([fx[g] for g in SPLITS], edges, stacked=True, color=[COLORS[g] for g in SPLITS],
                 label=list(SPLITS), rwidth=0.92)
    axes[1].set_title("By partition (stacked)", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xlabel("simulated source flux (Jy, log)")
        ax.set_ylabel("sources")
        style(ax)
    figs["flux_hist"] = save(fig, out, "flux_hist")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for g in groups:
        v = np.sort(fx[g])
        axes[0].step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=COLORS[g], lw=2, label=g)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("simulated source flux (Jy, log)")
    axes[0].set_ylabel("fraction of sources")
    axes[0].set_title("Cumulative distribution", fontsize=10)
    axes[0].legend(frameon=False, fontsize=8)
    style(axes[0])
    pairs = [(s["catalog_flux_jy"], s["flux_jy"], s["split"]) for s in src if s["catalog_flux_jy"]]
    for g in SPLITS:
        pts = np.array([(c, d) for c, d, sp in pairs if sp == g])
        if len(pts):
            axes[1].scatter(pts[:, 0], pts[:, 1], s=16, color=COLORS[g], label=g, edgecolor="white", lw=0.5)
    line = [edges[0], edges[-1]]
    axes[1].plot(line, line, color="#9c9c9c", lw=0.8, ls="--", label="equal")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("catalogue flux in the observed band (Jy)")
    axes[1].set_ylabel("simulated source flux (Jy)")
    axes[1].set_title(f"Catalogue vs simulated ({len(pairs)} with a catalogue flux)", fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    style(axes[1])
    figs["flux_cdf"] = save(fig, out, "flux_cdf")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    data = [[s["flux_jy"] for s in src if s["band"] == b] for b in band_order]
    ax.boxplot(data, tick_labels=band_order, showfliers=False, widths=0.5,
               medianprops=dict(color="#1a1a1a"), boxprops=dict(color="#5b5b5b"),
               whiskerprops=dict(color="#5b5b5b"), capprops=dict(color="#5b5b5b"))
    rng = np.random.default_rng(0)
    for i, b in enumerate(band_order):
        for g in SPLITS:
            v = [s["flux_jy"] for s in src if s["band"] == b and s["split"] == g]
            ax.scatter(i + 1 + rng.uniform(-0.18, 0.18, len(v)), v, s=12, color=COLORS[g],
                       label=g if i == 0 else None, edgecolor="white", lw=0.4, zorder=3)
    ax.set_yscale("log")
    ax.set_ylabel("simulated source flux (Jy, log)")
    ax.set_title("Flux by band (every source shown)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    style(ax)
    figs["flux_band"] = save(fig, out, "flux_band")

    def flux_row(g):
        v = fx[g]
        return [g, len(v), f"{np.median(v):.3g}", f"{np.percentile(v, 10):.3g}", f"{np.percentile(v, 90):.3g}",
                f"{v.min():.3g}", f"{v.max():.3g}"]
    flux_table = table_html(["Partition", "Sources", "Median (Jy)", "10% (Jy)", "90% (Jy)", "Min (Jy)", "Max (Jy)"],
                            [flux_row(g) for g in groups])

    # Tables.
    def stat_row(g):
        v = on[g]
        return [g, len(by[g]), f"{v.sum() / 60:.2f}", f"{np.median(v):.1f}", f"{np.percentile(v, 10):.1f}",
                f"{np.percentile(v, 90):.1f}", f"{v.min():.1f}", f"{v.max():.1f}"]
    time_table = table_html(["Partition", "Sources", "Total (h)", "Median (min)", "10% (min)", "90% (min)",
                             "Min (min)", "Max (min)"], [stat_row(g) for g in groups])
    count_table = lambda key, cats: table_html(
        ["Partition", *cats, "Total"], [[g, *(collections.Counter(s[key] for s in by[g]).get(c, 0) for c in cats),
                                         len(by[g])] for g in groups])
    part_table = table_html(["Partition", "v2", "ext62", "small28", "Total"],
                            [[g, *(sum(s["part"] == p for s in by[g]) for p in ("v2", "ext62", "small28")),
                              len(by[g])] for g in groups])
    per_source = table_html(
        ["Source", "Partition", "Part", "Band", "Centre (GHz)", "Bandwidth (MHz)", "Config", "Longest baseline (km)",
         "Antennas", "Scans", "On source (min)", "Span (min)", "Flux (Jy)", "Catalogue flux (Jy)", "Archive config"],
        [[s["id"], s["split"], s["part"], s["band"], f"{s['centre_ghz']:.3f}", f"{s['bandwidth_mhz']:g}", s["config"],
          f"{s['max_baseline_km']:.2f}", s["n_antennas"], s["n_scans"], f"{s['on_source_s'] / 60:.1f}",
          f"{s['elapsed_s'] / 60:.1f}", f"{s['flux_jy']:.3g}", s["catalog_flux_jy"] or "-", archive.get(s["id"], "-")]
         for s in sorted(src, key=lambda s: (SPLITS.index(s["split"]), s["id"]))])
    mismatch = [s for s in checked if archive[s["id"]] != s["config"]]
    with (out / "sources.csv").open("w", newline="") as f:
        w = csv.writer(f)
        keys = ["id", "split", "part", "band", "centre_ghz", "bandwidth_mhz", "config", "max_baseline_km",
                "n_antennas", "n_scans", "on_source_s", "elapsed_s", "flux_jy", "catalog_flux_jy"]
        w.writerow(keys + ["archive_config"])
        for s in src:
            w.writerow([s[k] for k in keys] + [archive.get(s["id"], "")])

    img = lambda k, alt: f"<img src='{figs[k]}' alt='{html.escape(alt)}'>"
    body = f"""
<h1>v220 sources: catalogue coverage, bands, configurations, observation time and flux</h1>
<p class='note'>Catalogue: <a href='https://github.com/simonpedrogonzalez/vla-calibrator-catalog'>vla-calibrator-catalog</a>
(parsed NRAO VLA calibrator list; {len(catalog)} entries, {len(names)} unique names). Dataset: v220
(runs/dataset-v2-220-{{train,val,test}}, parts v2 + ext62 + small28). Every number below is read from the extracted
calibrator measurement set each source was simulated from: one spectral window, the calibrator scans only.
Band comes from the window's centre frequency. Configuration comes from the longest baseline between antennas
present in the data (A &ge; 20 km, B 6&ndash;20, C 1.9&ndash;6, D &lt; 1.9; nominal 36.4 / 11.1 / 3.4 / 1.03 km).
Time on the calibrator is the sum over distinct integrations of their length, so pauses, slews and other
targets between scans are not counted.</p>
<h2>1. How many catalogue calibrators are in v220</h2>
<p><b>{len(src)} of {len(names)}</b> unique catalogue calibrators ({100 * len(src) / len(names):.1f}%) are in v220:
train {len(by['train'])}, val {len(by['val'])}, test {len(by['test'])}. Each source is in exactly one partition.
{"All v220 source names are in the catalogue." if not missing else "Not in the catalogue: " + ", ".join(missing)}</p>
{img("coverage", "catalogue coverage")}
{part_table}
<p>The catalogue lists fluxes at 90, 20, 6, 3.7 (and a few 4/3.6), 2, 1.3 and 0.7 cm only: it has
<b>no S-band (13 cm) entries</b>, so the {sum(s["band"] == "S" for s in src)} S-band sources have no catalogue
flux below. Catalogue band counts include every band a calibrator has a flux entry for; a v220 source counts once, in the band
of its extracted window.</p>
{img("catalogue_bands", "catalogue vs v220 per band")}
{img("declination", "declination distributions")}
<h2>2. Bands and configurations</h2>
{img("bands", "bands by partition")}
{count_table("band", band_order)}
{img("configs", "configurations by partition")}
{count_table("config", list("ABCD"))}
<p>Cross-check: {len(checked)} sources have the configuration from the NRAO archive search
(collect/small_subset/small_selection.csv); the baseline-derived configuration agrees for {agree}.
{("Disagreements: " + ", ".join(f"{s['id']} (archive {archive[s['id']]}, data {s['config']}, {s['max_baseline_km']:.1f} km)" for s in mismatch)) if mismatch else ""}</p>
{img("band_config", "band by configuration")}
{img("bandwidth_baseline", "bandwidth and longest baseline")}
<h2>3. Observation time</h2>
{img("time_hist", "observation time histograms")}
{time_table}
{img("time_total", "cumulative distribution and totals")}
{img("time_by", "accumulated time by band and configuration")}
{img("duty", "integration over span")}
<h2>4. Flux</h2>
<p class='note'>Simulated flux: the CLEAN-model flux of the original image that each source is simulated with
(flux_spec.flux_jy, policy original_clean_model_sum_v2_adjusted). Catalogue flux: the catalogue's listed flux
for that calibrator in the band of its extracted window (first entry when several).</p>
{img("flux_hist", "flux histograms")}
{flux_table}
{img("flux_cdf", "flux cumulative and catalogue comparison")}
{img("flux_band", "flux by band")}
<h2>Per source</h2>
<details><summary>All {len(src)} sources (also sources.csv)</summary>{per_source}</details>
"""
    css = ("body{font-family:system-ui,sans-serif;max-width:1150px;margin:24px auto;padding:0 16px;color:#1a1a1a}"
           "img{max-width:100%;display:block;margin:10px 0}table{border-collapse:collapse;font-size:13px;margin:8px 0}"
           "td,th{border:1px solid #ddd;padding:3px 8px;text-align:right}th{background:#f4f4f4}"
           "td:first-child,th:first-child{text-align:left}.note{color:#555;font-size:14px}")
    (out / "report.html").write_text(f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
                                     f"<title>v220 source census</title><style>{css}</style></head><body>{body}</body></html>")
    print(f"Report: {out / 'report.html'}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("extract", "report"))
    ap.add_argument("--output", type=Path, default=Path("runs/v220-source-census"))
    ap.add_argument("--catalog", type=Path, help="checkout of vla-calibrator-catalog (report step)")
    a = ap.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    a.output = a.output if a.output.is_absolute() else root / a.output
    a.output.mkdir(parents=True, exist_ok=True)
    if a.step == "extract":
        extract(a, root)
    else:
        if a.catalog is None:
            ap.error("report needs --catalog")
        report(a, root)


if __name__ == "__main__":
    main()
