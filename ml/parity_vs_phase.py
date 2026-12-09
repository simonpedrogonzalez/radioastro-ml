"""Week 14 TODO 3: how do the measured even and odd image energies vary with the injected phase error?

Descriptive, zero model fits, TRAINING rows only (v220 train manifest, split checked; the test split is never opened).
The four stored parity columns (dataset_v2_matched_extract.parity2 = ml.logreg._parity_residual: point reflection
about pixel (128, 128), q = log1p(mean square of the even/odd part / annulus MAD²)):
  residual  log1p_even_energy_over_mad2 (qE), log1p_odd_energy_over_mad2 (qO)
  dirty     dirty.log1p_even_energy_over_mad2, dirty.log1p_odd_energy_over_mad2
fO = expm1(qO) / (expm1(qE) + expm1(qO)) per image (zero denominator -> missing, counted). A paired ΔfO is the
case fraction minus the reference fraction, not the odd fraction of a difference image.

Matched contrasts (mask bits 1 = amp, 2 = phase, 4 = noise): 2−0 phase alone, 3−1 with amplitude, 6−4 with noise,
7−5 with both; pairs match on part, source, slot and recipe (the mask-0 control has no recipe and is shared by all
recipes of its source/slot, so 2−0 matches on part, source, slot). Signed phase = params[:, 1] of the phase-present
member. 1−0 against |ln A| is the amplitude-only comparison. 15° bins of |φ| with the upper endpoint included.
Uncertainty (summary.csv): 95% interval of each median from resampling whole sources (all their rows together).

  bin/run ml python -m ml.parity_vs_phase --output runs/parity-vs-phase-v220-train
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np

from scripts.dataset_v21 import load_manifest

MANIFEST = "runs/dataset-v2-220-train/manifest.json"
COLS = dict(residual=("log1p_even_energy_over_mad2", "log1p_odd_energy_over_mad2"),
            dirty=("dirty.log1p_even_energy_over_mad2", "dirty.log1p_odd_energy_over_mad2"))
CONTRASTS = (("2−0", 2, 0, "phase alone"), ("3−1", 3, 1, "amplitude present"), ("6−4", 6, 4, "noise present"),
             ("7−5", 7, 5, "amplitude and noise present"))
EDGES = np.arange(0, 181, 15)
QTY = (("qE", "qE = log1p(even energy / MAD²)"), ("qO", "qO = log1p(odd energy / MAD²)"), ("fO", "odd-energy fraction fO"))
BOOT = 500


def odd_fraction(qE, qO):
    e, o = np.expm1(qE), np.expm1(qO)
    den = e + o
    with np.errstate(invalid="ignore", divide="ignore"):
        f = np.where(den > 0, o / den, np.nan)
    return f, int(np.sum(~(den > 0)))


def phi_bin(absphi):
    """Index of the 15° bin with the upper endpoint included: (0,15] -> 0, ..., (165,180] -> 11; 0 -> -1."""
    return np.searchsorted(EDGES, absphi, side="left") - 1


def pairs(d, case_mask, ref_mask):
    """Row indices (case, ref) of the matched pairs; raises on missing or ambiguous matches."""
    key = lambda i, recipe: (d["part"][i], d["source_ids"][i], int(d["slot"][i])) + ((d["recipe_ids"][i].split("/", 1)[-1],) if recipe else ())
    recipe = ref_mask != 0
    ref = {}
    for i in np.flatnonzero(d["mask"] == ref_mask):
        k = key(i, recipe)
        if k in ref:
            raise ValueError(f"ambiguous reference {k} for mask {ref_mask}")
        ref[k] = i
    case = np.flatnonzero(d["mask"] == case_mask)
    missing = [key(i, recipe) for i in case if key(i, recipe) not in ref]
    if missing:
        raise ValueError(f"{len(missing)} mask-{case_mask} rows without a mask-{ref_mask} match, e.g. {missing[:3]}")
    return case, np.asarray([ref[key(i, recipe)] for i in case])


def source_boot(values, sources, rng, stat=np.median):
    """95% interval of stat(values) when whole sources are resampled with replacement (NaN values ignored)."""
    ok = np.isfinite(values)
    values, sources = values[ok], sources[ok]
    if len(values) == 0:
        return np.nan, np.nan
    names, inv = np.unique(sources, return_inverse=True)
    groups = [np.flatnonzero(inv == j) for j in range(len(names))]
    out = []
    for _ in range(BOOT):
        pick = rng.integers(0, len(groups), len(groups))
        out.append(stat(values[np.concatenate([groups[j] for j in pick])]))
    return tuple(np.percentile(out, [2.5, 97.5]))


def summarize(x, values, sources, bins, rng):
    """Per bin: n rows, n sources, median, IQR, source-bootstrap interval of the median."""
    rows = []
    for b in range(len(bins) - 1):
        m = (x > bins[b]) & (x <= bins[b + 1]) & np.isfinite(values)
        v = values[m]
        lo, hi = source_boot(v, sources[m], rng) if m.any() else (np.nan, np.nan)
        rows.append(dict(lo=float(bins[b]), hi=float(bins[b + 1]), n_rows=int(m.sum()), n_sources=len(set(sources[m])),
                         median=float(np.median(v)) if m.any() else np.nan,
                         q25=float(np.percentile(v, 25)) if m.any() else np.nan,
                         q75=float(np.percentile(v, 75)) if m.any() else np.nan, median_lo=float(lo), median_hi=float(hi)))
    return rows


def run(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = load_manifest(MANIFEST, split="train")
    names = list(map(str, d["feature_names"]))
    d["recipe_ids"] = np.asarray(d["recipe_ids"]).astype(str)
    d["source_ids"] = np.asarray(d["source_ids"]).astype(str)
    d["part"] = np.asarray(d["part"]).astype(str)
    src = d["source_ids"]
    n_rows, n_src = len(src), len(set(src))
    phi = d["params"][:, 1]
    A = d["params"][:, 0]
    rng = np.random.default_rng(0)
    out = Path(output)
    (out / "assets").mkdir(parents=True, exist_ok=True)
    P = {c: pairs(d, a, b) for c, a, b, _ in CONTRASTS}
    P["1−0"] = pairs(d, 1, 0)
    pair_counts = {c: dict(pairs=len(i), sources=len(set(src[i])), unique_refs=len(set(j))) for c, (i, j) in P.items()}
    if any(np.any(phi[i] == 0) or np.any(phi[j] != 0) for c, (i, j) in P.items() if c != "1−0"):
        raise ValueError("phase-present member with zero phase, or reference with nonzero phase")
    csv_rows, info = [], dict(rows=n_rows, sources=n_src, pairs=pair_counts, zero_denominator={})
    answers = {}
    for image, (ce, co) in COLS.items():
        qE, qO = d["X"][:, names.index(ce)], d["X"][:, names.index(co)]
        fO, nzero = odd_fraction(qE, qO)
        info["zero_denominator"][image] = nzero
        Q = dict(qE=qE, qO=qO, fO=fO)
        fig, ax = plt.subplots(3, 6, figsize=(30, 13), squeeze=False)
        colours = {"2−0": "#2f6f9f", "3−1": "#c8553d", "6−4": "#3a8f5c", "7−5": "#8a5fb0"}
        mid = (EDGES[:-1] + EDGES[1:]) / 2
        for r, (q, qlab) in enumerate(QTY):
            v = Q[q]
            # distributions vs |φ|: reference group at 0 (controls once per unique control), phase-on rows binned
            a = ax[r, 0]
            for k, (c, cm, rm, lab) in enumerate(CONTRASTS):
                case, ref = P[c]
                refs = np.unique(ref)
                stats = summarize(np.abs(phi[case]), v[case], src[case], EDGES, rng)
                off = (k - 1.5) * 1.2
                med = [s["median"] for s in stats]
                a.errorbar(mid + off, med, yerr=[np.subtract(med, [s["q25"] for s in stats]),
                                                 np.subtract([s["q75"] for s in stats], med)],
                           color=colours[c], marker="o", ms=3, lw=1, capsize=2, label=f"mask {cm} ({lab})")
                rv = v[refs][np.isfinite(v[refs])]
                a.errorbar([off], [np.median(rv)], yerr=[[np.median(rv) - np.percentile(rv, 25)], [np.percentile(rv, 75) - np.median(rv)]],
                           color=colours[c], marker="s", ms=5, capsize=2)
                for s in stats:
                    csv_rows.append(dict(image=image, quantity=q, panel="distribution", contrast=f"mask {cm}", sign="both", **s))
                csv_rows.append(dict(image=image, quantity=q, panel="distribution", contrast=f"mask {rm} (reference, unique rows)",
                                     sign="none", lo=0., hi=0., n_rows=len(rv), n_sources=len(set(src[refs])),
                                     median=float(np.median(rv)), q25=float(np.percentile(rv, 25)),
                                     q75=float(np.percentile(rv, 75)), median_lo=np.nan, median_hi=np.nan))
            a.set(xlabel="|φ| injected (deg); squares at 0 = phase-off reference rows", ylabel=qlab,
                  title=f"{image}: {q} vs |φ| (median, IQR)")
            if r == 0:
                a.legend(fontsize=7)
            if image == "dirty" and q == "fO":
                ins = a.inset_axes([.52, .08, .45, .42])
                dd = np.linspace(.5, 180, 300)
                ins.plot(dd, np.cos(np.radians(dd) / 2) ** 2, color="k", lw=1.2)
                ins.plot([0], [1], "o", mfc="white", mec="k", ms=4)
                ins.set_xlim(0, 180); ins.set_ylim(0, 1.05)
                ins.set_title("IDEAL, not data: noiseless dirty error image,\ncentred point source, one antenna phase "
                              "error δ,\nconjugate baseline pair: fO = cos²(δ/2)\n(undefined at δ = 0; limit 1)", fontsize=6.5)
                ins.set_xlabel("|δ| (deg)", fontsize=7); ins.tick_params(labelsize=6)
            # paired changes
            for k, (c, cm, rm, lab) in enumerate(CONTRASTS):
                a = ax[r, 1 + k]
                case, ref = P[c]
                dv = v[case] - v[ref]
                for sign, sel, col, off in (("+", phi[case] > 0, "#c8553d", -1.5), ("−", phi[case] < 0, "#2f6f9f", 1.5),
                                            ("both", np.ones(len(case), bool), "#24323a", 0)):
                    stats = summarize(np.abs(phi[case][sel]), dv[sel], src[case][sel], EDGES, rng)
                    med = np.array([s["median"] for s in stats])
                    a.errorbar(mid + off, med, yerr=[med - [s["q25"] for s in stats], [s["q75"] for s in stats] - med],
                               color=col, marker="o" if sign != "both" else "_", ms=3 if sign != "both" else 9,
                               lw=1 if sign != "both" else 0, elinewidth=1 if sign != "both" else 0, capsize=2,
                               label={"+": "φ > 0", "−": "φ < 0", "both": "both signs"}[sign])
                    for s in stats:
                        csv_rows.append(dict(image=image, quantity=f"Δ{q}", panel="paired", contrast=c, sign=sign, **s))
                a.axhline(0, color="#999", lw=.8, ls=":")
                a.set(xlabel="|φ| of the phase-present member (deg)", ylabel=f"Δ{q} (case − reference)",
                      title=f"{image}: Δ{q}, {c} ({lab})\n{pair_counts[c]['pairs']} pairs, {pair_counts[c]['sources']} sources")
                if r == 0 and k == 0:
                    a.legend(fontsize=7)
            # amplitude-only comparison
            a = ax[r, 5]
            case, ref = P["1−0"]
            dv = v[case] - v[ref]
            la = np.abs(np.log(A[case]))
            ab = np.unique(np.quantile(la, np.linspace(0, 1, 11)))
            ab[0] = -1e-12
            stats = summarize(la, dv, src[case], ab, rng)
            mids = [(s["lo"] + s["hi"]) / 2 for s in stats]
            med = np.array([s["median"] for s in stats])
            a.errorbar(mids, med, yerr=[med - [s["q25"] for s in stats], [s["q75"] for s in stats] - med],
                       color="#7a6a2f", marker="o", ms=3, capsize=2)
            for s in stats:
                csv_rows.append(dict(image=image, quantity=f"Δ{q}", panel="paired |ln A| deciles", contrast="1−0", sign="none", **s))
            a.axhline(0, color="#999", lw=.8, ls=":")
            a.set(xlabel="|ln A| (decile bins)", ylabel=f"Δ{q}", title=f"{image}: Δ{q}, 1−0 (amplitude only)")
        fig.suptitle(f"{image.capitalize()} image parity vs injected phase error — v220 training rows ({n_rows} rows, {n_src} sources)",
                     fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, .97))
        fig.savefig(out / "assets" / f"{image}.png", dpi=90)
        plt.close(fig)
        answers[image] = describe(image, Q, P, phi, src)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)
    info["answers"] = answers
    (out / "summary.json").write_text(json.dumps(info, indent=1))
    write_report(out, info, csv_rows)
    print("REPORT", out / "report.html", flush=True)


def describe(image, Q, P, phi, src):
    """Numbers behind the three answers: Spearman ρ(|φ|, ΔfO) per contrast, medians in the lowest and highest bins,
    and the +/− sign difference of median ΔfO per bin relative to the pooled IQR."""
    from scipy.stats import spearmanr
    out = {}
    for c, _, _, _ in CONTRASTS:
        case, ref = P[c]
        res = {}
        for q in ("qE", "qO", "fO"):
            dv = Q[q][case] - Q[q][ref]
            ap = np.abs(phi[case])
            ok = np.isfinite(dv)
            b = phi_bin(ap)
            low, high = ok & (b <= 1), ok & (b >= 10)
            diffs = []
            for k in range(12):
                mp, mn = ok & (b == k) & (phi[case] > 0), ok & (b == k) & (phi[case] < 0)
                if mp.sum() >= 10 and mn.sum() >= 10:
                    iqr = np.subtract(*np.percentile(dv[ok & (b == k)], [75, 25]))
                    diffs.append(float((np.median(dv[mp]) - np.median(dv[mn])) / iqr) if iqr > 0 else np.nan)
            res[q] = dict(spearman=float(spearmanr(ap[ok], dv[ok])[0]),
                          median_0_30=float(np.median(dv[low])), median_150_180=float(np.median(dv[high])),
                          sign_diff_over_iqr_max=float(np.nanmax(np.abs(diffs))) if diffs else np.nan,
                          sign_diff_over_iqr_median=float(np.nanmedian(np.abs(diffs))) if diffs else np.nan)
        out[c] = res
    return out


def write_report(out, info, csv_rows):
    from ml.compare_val_by_ec import STYLE
    f3 = lambda x: f"{x:+.3f}"
    cnt = "".join(f"<tr><td>{c}</td><td>{v['pairs']}</td><td>{v['sources']}</td><td>{v['unique_refs']}</td></tr>"
                  for c, v in info["pairs"].items())
    def ans_table(image):
        A = info["answers"][image]
        rows = "".join(f"<tr><td>{c}</td><td>{q}</td><td>{A[c][q]['spearman']:+.2f}</td><td>{f3(A[c][q]['median_0_30'])}</td>"
                       f"<td>{f3(A[c][q]['median_150_180'])}</td><td>{A[c][q]['sign_diff_over_iqr_median']:.2f} / "
                       f"{A[c][q]['sign_diff_over_iqr_max']:.2f}</td></tr>" for c in A for q in ("qE", "qO", "fO"))
        return ("<table><tr><th>Contrast</th><th>Δ quantity</th><th>Spearman ρ(|φ|, Δ)</th><th>median Δ, |φ| ≤ 30°</th>"
                "<th>median Δ, |φ| &gt; 150°</th><th>|median(+) − median(−)| / IQR, median / max over bins</th></tr>"
                + rows + "</table>")
    body = [
        "<h1>Week 14 TODO 3: parity (even/odd energy) vs injected phase error</h1>",
        f"<p>All {info['rows']} v220 <b>training</b> rows from {info['sources']} sources (manifest "
        f"<code>{MANIFEST}</code>, split checked; test never opened). Descriptive only, no model fits. Stored parity "
        "features: the image is split into even and odd parts by point reflection about pixel (128, 128); "
        "q = log1p(mean square of the part / annulus MAD²). fO = expm1(qO) / (expm1(qE) + expm1(qO)) per image; "
        f"zero denominators (missing): residual {info['zero_denominator']['residual']}, dirty {info['zero_denominator']['dirty']}. "
        "A paired ΔfO is the case fraction minus the reference fraction (not the odd fraction of a difference image). "
        "Bins: 15° of |φ|, upper endpoint included. Points: median; bars: interquartile range. Source-bootstrap 95% "
        "intervals of every median (whole sources resampled) are in summary.csv.</p>",
        "<h2>Matched pairs</h2><p class='note'>Pairs differ only in the phase bit (same part, source, slot, recipe; the "
        "control is matched on part, source, slot and shared by all recipes). Signed φ from the phase-present member. "
        "No missing or ambiguous match (the script stops otherwise).</p>",
        f"<table><tr><th>Contrast</th><th>Pairs</th><th>Sources</th><th>Distinct reference rows</th></tr>{cnt}</table>",
        "<h2>Dirty image</h2><img src='assets/dirty.png'>",
        "<p class='note'>Column 1: distributions of qE, qO and fO against |φ| for the four phase-present masks; squares "
        "at 0 are their phase-off reference rows (controls counted once per unique control). Columns 2-5: paired "
        "changes, φ &gt; 0 (red) and φ &lt; 0 (blue) in the same |φ| bins (the two signs need not occur at identical "
        "strengths or on matched recipes), black bar = both signs. Column 6: amplitude-only 1−0 against |ln A|. "
        "Inset: the ideal reference only. The measured dirty image also contains the source (mostly even about the "
        "centre), so its fO is not the error-image fraction of the inset.</p>",
        ans_table("dirty"),
        "<h2>Residual image</h2><img src='assets/residual.png'>",
        "<p class='note'>CLEAN removes most of the source and part of the error pattern, so the residual parity is a "
        "different quantity from the dirty one; same panels as above.</p>",
        ans_table("residual"),
        "<h2>Answers</h2>", "<!--ANSWERS-->",
        "<p class='note'>Files: <a href='summary.csv'>summary.csv</a> (every plotted median/IQR with row and source "
        "counts and source-bootstrap intervals), summary.json.</p>"]
    (out / "report.html").write_text(f"<!doctype html><meta charset='utf-8'><title>Parity vs phase, v220 train</title>{STYLE}"
                                     + "\n".join(body))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", required=True)
    ap.add_argument("--answers", help="HTML snippet with the three short answers: only re-render report.html of an "
                                      "existing output (nothing recomputed)")
    a = ap.parse_args(argv)
    if a.answers:
        out = Path(a.output)
        write_report(out, json.loads((out / "summary.json").read_text()), None)
        r = out / "report.html"
        r.write_text(r.read_text().replace("<!--ANSWERS-->", Path(a.answers).read_text()))
        print("REPORT", r, flush=True)
        return
    if Path(a.output).exists() and any(Path(a.output).iterdir()):
        raise SystemExit(f"{a.output} exists and is not empty; use a fresh output folder")
    run(a.output)


if __name__ == "__main__":
    main()
