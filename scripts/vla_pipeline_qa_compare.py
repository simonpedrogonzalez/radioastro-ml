"""Report of one or several VLA pipeline QA runs (one experiment/variant each), v5 evaluation.

Each run of scripts/vla_pipeline_qa.py holds one experiment (A or B) with one set of self-calibration options (image
size, masking) and its flagging recipes. This reads the retained per-case results, labels every case with the v5
evaluation (design doc, "Requested v5 evaluation setup", 2026-11-16) and writes:

  Table 0  glossary: one phrase per dimension/category, thresholds and the reference definition;
  then per run and recipe configuration (never pooled across runs):
  Table 1  one ungrouped row: Config (coverage, runtime) | Pipeline Result | Recovery | Image | Run;
  Table 2  the same columns for Improvement expected / No improvement expected (+ exception/unavailable accounting);
  Table 3  the same columns for the No improvement expected subgroups (Uncorrupted, Noise only, Cancelling, Small);
  Cases    filters and one row per planned case and recipe (pending ones included), with its flag counts.

Given a B run with --target-autoflag on and one run of the same configuration with it off, the report leads with the
paired on/off comparison (docs/vla_target_autoflag_v220_test.md): cases matched by manifest part and case id, every
case accounted for, mean paired final-eC difference (on - off) with a 95% source-bootstrap interval, label changes,
data removed, usable output lost/gained, per corruption group, and injected-antenna flag scoring for antenna errors.

Every bar selects exactly its own cases (run, configuration, group/subgroup, dimension, category, blocked reason).
Retained per-case evidence (all raw metrics, thresholds, reasons, version, legacy v3 labels as history) is written to
descriptions/, image thumbnails to images/ (rendered from the FITS the eC evaluation used; existing PNGs are reused).
Restored-image metrics are cached in image_metrics/ without labels. Run folders are only read; nothing is executed.

  bin/run ml scripts/vla_pipeline_qa_compare.py --output runs/vla-pipeline-qa-compare RUN [RUN ...]
"""
from __future__ import annotations

import argparse
import hashlib
import html as htmllib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.vla_pipeline_qa import (ACCOUNTING_STATES, BLOCKED_REASONS, CRITERIA_VERSION, EPSILON_RMS, EPSILON_SNR,
                                     EXCEPTION, GROUPS, IMAGE, IMAGE_METRIC_VERSION, RECOVERY, RESULTS, SUBGROUPS,
                                     TOL_CHANGE, TOL_REFERENCE, V5_VERSION, antenna_flag_split, check_tolerance,
                                     describe, flag_counts, gain_mask, image_label, image_measure, matched_reference,
                                     my_criteria, safe, target_autoflag, v5_labels, write_json)

CORRUPTIONS = {0: "control", 1: "amp", 2: "phase", 4: "noise", 3: "amp+phase", 5: "amp+noise", 6: "phase+noise",
               7: "amp+phase+noise"}
TEAL, BLUE, VERMILION, GRAY, PURPLE, AMBER, LIGHT = "#009E73", "#0072B2", "#D55E00", "#777777", "#CC79A7", "#E69F00", "#bbbbbb"
NAMES = dict(success="Success", partial_success="Partial success", failure="Failure", solved="Solved",
             improved="Improved", similar="Similar", degraded="Degraded", cleaner="Cleaner", worse="Worse", mixed="Mixed",
             applied="Applied", blocked="Blocked", unavailable="unavailable", error="error", unknown="unknown",
             pending="pending", improvement_expected="Improvement expected",
             no_improvement_expected="No improvement expected", exception="Exception: gain-only negative D",
             uncorrupted="Uncorrupted", noise_only="Noise only", cancelling="Cancelling Corruptions", small="Small",
             low_initial_snr="Low Initial SNR", solution_lowers_snr="Solution Lowers SNR", empty_model="Empty Model/Mask",
             other="Other", reason_unknown="Reason unknown")
COLORS = dict(success=TEAL, partial_success=BLUE, failure=VERMILION, solved=TEAL, improved=BLUE, similar=GRAY,
              degraded=VERMILION, cleaner=BLUE, worse=VERMILION, mixed=PURPLE, applied=BLUE, blocked=AMBER)
# Report dimensions in column order: key in the case rows / filters, heading, scientific categories
DIMENSIONS = (("result", "Pipeline Result", RESULTS), ("recovery", "Recovery", RECOVERY), ("image", "Image", IMAGE),
              ("application", "Run", ("applied", "blocked")))
NAMED_REASONS = ("low_initial_snr", "solution_lowers_snr")     # always shown; other reasons only when present
FILTER_KEYS = ("run", "config", "group", "subgroup", "result", "recovery", "image", "application", "reason")
# [USER] 2026-11-18 (Week 12, Tanmoy TODO 1): extra eC before/after scatter per summary row, colored by Run outcome
# (blocked split by reason) and by injected corruption kind, to check where blocked cases fall.
RUN_OUTCOMES = ("applied",) + tuple(f"blocked:{r}" for r in BLOCKED_REASONS)
NAMES.update({f"blocked:{r}": f"Blocked — {NAMES[r]}" for r in BLOCKED_REASONS}, control="none (control)")
COLORS_RUN = {"applied": BLUE, "blocked:low_initial_snr": AMBER, "blocked:solution_lowers_snr": VERMILION,
              "blocked:empty_model": PURPLE, "blocked:other": "#000000", "blocked:reason_unknown": "#56B4E9"}
COLORS_CORRUPTION = {"control": "#000000", "amp": BLUE, "phase": VERMILION, "noise": "#999999", "amp+phase": PURPLE,
                     "amp+noise": "#56B4E9", "phase+noise": AMBER, "amp+phase+noise": TEAL}
name = lambda k: NAMES.get(k, k)


def configuration(p, recipe):
    """Label and sort key, e.g. 'B · 512 px · center · flags off'."""
    flags = "flags off" if recipe.endswith("flagging_off") else "flags on"
    gain = recipe.split(":")[1]
    flags = flags if gain == "phase_amp" else f"{gain} · {flags}"          # older runs had several gain recipes
    if p["experiment"] == "A":
        return f"A · true model · {flags}", ("A", 0, "", recipe)
    o = p.get("options") or {}
    size = o.get("selfcal_imsize")
    parts = ["B", f"{size} px" if size else "pipeline size", o.get("selfcal_masking", "auto")]
    if o.get("calonly_model_fix") is False:
        parts.append("calonly fix OFF")
    if target_autoflag(o) == "on":
        parts.append("autoflag on")
    return " · ".join(parts + [flags]), ("B", size or 10 ** 9, " ".join(parts[2:]), recipe)


def input_identity(unit):
    """What the regenerated input of a case was (from its unit record): case parameters, injected gain and, when the
    run audited regeneration, the data hashes. None if the case has no unit record."""
    if not unit:
        return None
    r = unit.get("regen") or {}
    return dict(case=r.get("case"), gain_complex=r.get("gain_complex"), v_sha256=r.get("v_sha256"),
                nominal_noise_sha256=r.get("nominal_noise_sha256"),
                noise_delta_sha256=(r.get("paired_noise") or {}).get("noise_delta_sha256"),
                verification=(r.get("verification") or {}).get("status"))


def clean_image(root, case_dir):
    path = root / "cases" / case_dir / "imaging" / "clean.fits.gz"
    return str(path) if path.exists() else None


def render_pair(before, after, out_before, out_after, label):
    """Before/after CLEAN images through the canonical imaging plotter (inferno, WCS axes, colorbar, beam), on one
    shared symmetric scale: +-99.5th percentile of |pixel| over both images. Returns (vmin, vmax) in mJy/beam."""
    from scripts.imaging.plot_utils import casa_image_to_png, shared_fits_display_limits
    limits = shared_fits_display_limits([Path(before), Path(after)])
    for path, out, when in ((before, out_before, "before"), (after, out_after, "after")):
        casa_image_to_png(Path(path), Path(out), title=f"{label} clean {when}", draw_beam=True,
                          display_limits_mjy_per_beam=limits, dpi=90)
    return list(limits)


def superseded(result):
    """B flagging_off results without the calonly model-write fix carry the known flux-scale error."""
    if not result["recipe"].endswith("flagging_off") or not result["recipe"].startswith("B:"):
        return False
    fix = result["recipe_record"].get("calonly_model_fix")
    return not (isinstance(fix, dict) and fix.get("applied"))


def load(run, tol_change=TOL_CHANGE, tol_ref=TOL_REFERENCE):
    """One row per recipe of the run, holding every planned case with its v5 labels (Image is added later)."""
    run = run.resolve()
    p = json.loads((run / "plan.json").read_text())
    from scripts.vla_pipeline_qa import case_runs, source_runs
    plan_of, masks_of, damage_of = {}, {}, {}
    for source_run in source_runs(p):                      # one source run, or every part of a dataset manifest
        sp = json.loads((source_run / "plan.json").read_text())
        plan_of.update({c["id"]: s for s in sp["source_plans"] for c in s["cases"]})
        masks_of.update({x["id"]: str(source_run / x["reference_masks"]) for x in sp["prepared_sources"]})
        rows_path = source_run / "rows.json"               # per-kind removal damage d = eC(case) - eC(kind removed)
        if rows_path.exists():
            damage_of.update({r["case"]: r for r in json.loads(rows_path.read_text())["rows"]})
    run_of = case_runs(p)
    archived = {}

    def eC_of(case_id):
        if case_id not in archived:
            path = run_of.get(case_id, Path(p["source_run"])) / "cases" / case_id / "case.json"
            archived[case_id] = json.loads(path.read_text()).get("eC") if path.exists() else None
        return archived[case_id]

    unit_files = list((run / "units").glob("*.json"))
    units = {x.stem: json.loads(x.read_text()) for x in unit_files}
    unit_times = sorted(x.stat().st_mtime for x in unit_files)     # case completion times (elapsed of killed calls)
    log = run / "execute.json"
    calls = json.loads(log.read_text()) if log.exists() else []
    rows = []
    for recipe in p["recipes"]:
        label, key = configuration(p, recipe)
        cases = []
        for u in p["units"]:
            cid = u["case"]
            splan = plan_of[cid]
            params = next(c for c in splan["cases"] if c["id"] == cid)
            mask = gain_mask(params)
            ref = matched_reference(splan, cid, eC_of)
            path = run / "results" / f"{cid}__{safe(recipe)}.json"
            result = json.loads(path.read_text()) if path.exists() else None
            labels = v5_labels(mask, eC_of(cid), ref.get("eC"), result, cid in units, tol_change, tol_ref)
            if labels["group"] == "unavailable" and ref.get("status") == "unavailable":
                labels["group_reason"] = ref.get("reason")
            part = run_of.get(cid, Path(p["source_run"]))
            item = dict(case=cid, label=next(r["id"] for r in splan["rows"] if r["case"] == cid),
                        part=str(part), source=splan["source"], antenna=params.get("antenna"),
                        input=input_identity(units.get(cid)),
                        corruption=CORRUPTIONS[mask], mask=mask, d=damage_of.get(cid, {}).get("d"),
                        eC_archived=eC_of(cid), reference_id=ref.get("id"), reference_reason=ref.get("reason"),
                        clean_before=clean_image(part, cid), masks=masks_of.get(splan["source"]),
                        id=f"{run}|{cid}|{recipe}", **labels)
            if result is None:
                item.update(action="–", legacy=dict(category=labels["application"]),
                            description="No result record although the case finished." if cid in units else
                            "Not run yet (no result record).")
            else:
                ev = result.get("evaluation", {})
                crit = my_criteria(result, mask & 3 != 0, ref)          # legacy v3: historical metadata only
                reused = bool(ev.get("evaluation_reused"))
                rec = result["recipe_record"]
                baselines = (rec.get("target_autoflag") or {}).get("baselines")
                item.update(action=crit["action"], legacy=crit, seconds=rec.get("seconds"),
                            evaluation_reused=reused, flags=flag_counts(rec) if result["experiment"] == "B" else None,
                            autoflag_antenna=antenna_flag_split(baselines, params.get("antenna")) if mask & 3 else None,
                            clean_after=item["clean_before"] if reused else clean_image(run, f"{cid}/{safe(recipe)}"),
                            flux_before=(ev.get("before") or {}).get("flux_error"),
                            flux_after=(ev.get("after") or {}).get("flux_error"),
                            superseded=superseded(result), description=describe(result, labels),
                            notes=result["recipe_record"].get("pipeline_notes", []),
                            evidence=dict(recipe_record=result["recipe_record"], evaluation={
                                k: v for k, v in ev.items() if k not in ("before", "after")}, reference=ref))
            cases.append(item)
        off = dict(p, options=dict(p.get("options") or {}, target_autoflag="off"))
        rows.append(dict(run=run.name, run_id=str(run), tag=run.name, config=label, key=key, recipe=recipe, cases=cases, calls=calls,
                         target_autoflag=target_autoflag(p.get("options")) if p["experiment"] == "B" else None,
                         base_config=configuration(off, recipe)[0],
                         unit_times=unit_times, superseded=any(c.get("superseded") for c in cases)))
    return rows


V5_FIELDS = ("group", "subgroup", "group_reason", "D", "reference", "reference_id", "reference_reason", "eC_archived",
             "eC_before", "eC_after", "change", "remaining", "recovery", "recovery_reason", "result", "application",
             "blocked_reason", "stop_reasons", "image", "image_reason", "epsilon_rms", "epsilon_snr", "rms_before",
             "rms_after", "mean_before", "mean_after", "peak_before", "peak_after", "snr_before", "snr_after", "r_rms",
             "r_snr", "off_pixels", "source_pixels", "off_beams", "units", "flux_before", "flux_after",
             "image_metric_version", "evaluation_reused", "progress_status", "progress_pct", "progress_required_pct",
             "progress_small_D", "flags", "autoflag_antenna", "part", "source", "antenna")


def add_image_metrics(rows, cache, eps_rms=EPSILON_RMS, eps_snr=EPSILON_SNR):
    """Image dimension per case from the retained restored CLEAN FITS (before: archived case, after: evaluation image)
    and the source's fixed reference masks. Raw metrics are cached by product identity and metric version only; the
    label is applied at the requested tolerances every time, so changing a tolerance never reuses old categories.
    Before is reused as after only when the QA evaluation established an unchanged input (evaluation_reused)."""
    cache.mkdir(parents=True, exist_ok=True)
    masks_cache, done, reused = {}, 0, 0
    for row in rows:
        for c in row["cases"]:
            if c["application"] in ("pending", "error"):
                c.update(image=c["application"], image_reason="no after image")
                continue
            before, after, masks = c.get("clean_before"), c.get("clean_after"), c.get("masks")
            if not (before and after and masks and Path(masks).exists()):
                c.update(image="unavailable", image_reason="missing restored CLEAN FITS or reference masks "
                         f"(before={bool(before)}, after={bool(after)}, masks={bool(masks)})")
                continue
            ident = [IMAGE_METRIC_VERSION, "strict-meta-v2", "raw-v1"] + [
                (x, Path(x).stat().st_size, Path(x).stat().st_mtime) for x in (before, after, masks)]
            path = cache / (hashlib.sha256(json.dumps(ident).encode()).hexdigest()[:24] + ".json")
            if path.exists():
                raw = json.loads(path.read_text())
                reused += 1
            else:
                if masks not in masks_cache:
                    with np.load(masks, allow_pickle=False) as z:
                        masks_cache[masks] = dict(annulus=np.asarray(z["annulus"], bool),
                                                  source=np.asarray(z["source"], bool))
                raw = image_measure(before, after, masks_cache[masks])
                path.write_text(json.dumps(raw))
                done += 1
            c.update(image_label(raw, eps_rms, eps_snr))
    print(f"IMAGE METRICS computed {done}, cached {reused}")


def elapsed_hours(calls, unit_times):
    """Summed wall time of every --execute call. A call killed before it recorded its end (preemption, time limit)
    ends at the last case it completed (unit file time before the next call started)."""
    total = 0.
    starts = [c["started"] for c in calls if "started" in c]
    for i, c in enumerate(calls):
        if "started" not in c:
            continue
        end = c.get("finished")
        if end is None:
            limit = starts[i + 1] if i + 1 < len(starts) else float("inf")
            inside = [t for t in unit_times if c["started"] <= t < limit]
            end = max(inside) if inside else c["started"]
        total += end - c["started"]
    return total / 3600 if calls else None


def stats(cases):
    """Coverage, per-dimension counts (blocked split by reason) and recipe runtime of a set of cases."""
    secs = [c["seconds"] for c in cases if c.get("seconds") is not None]
    return dict(ids=[c["id"] for c in cases], planned=len(cases),
                finished=sum(c["application"] != "pending" for c in cases),
                available=sum(c["recovery"] in RECOVERY for c in cases),
                image_available=sum(c.get("image") in IMAGE for c in cases),
                counts={key: dict(Counter(str(c.get(key)) for c in cases)) for key, _, _ in DIMENSIONS},
                reasons=dict(Counter(c["blocked_reason"] for c in cases if c["application"] == "blocked")),
                runtime=dict(timed=len(secs), median_min=float(np.median(secs)) / 60, min_min=min(secs) / 60,
                             max_min=max(secs) / 60, recipe_hours=sum(secs) / 3600) if secs else dict(timed=0),
                progress=progress_stats(cases), ec=ec_stats(cases))


# ---------------------------------------------------------------- recovery progress plots
# [USER] 2026-11-18: per summary row, progress = 100 (before - after) / D for the cases of that row with D > 0.
# [USER] 2026-11-18 (later): static matplotlib images instead of the hand-drawn SVG swarms. One PNG per row with two
# panels (by Pipeline Result, by Recovery): per category a Tukey box and one jittered point per case. Every case is
# drawn; symlog axis (linear within +-100%) shared by all rows, so extreme small-D values stay on the plot.

POINT_FIELDS = ("id", "label", "case", "result", "recovery", "eC_before", "eC_after", "reference", "D", "remaining",
                "progress_pct", "progress_required_pct", "progress_small_D")
NO_PROGRESS = "Not applicable: no positive initial joint gain damage"
LINTHRESH = 100.                        # symlog: linear within +-100 %, logarithmic beyond


def progress_stats(cases):
    """Eligible points (progress defined: finite metrics and D > 0) sorted by (progress, id), with the denominators."""
    points = sorted(({k: c.get(k) for k in POINT_FIELDS} for c in cases if c.get("progress_status") == "applicable"),
                    key=lambda p: (p["progress_pct"], p["id"]))
    na = sum(c.get("progress_status") == "not_applicable" for c in cases)
    return dict(points=points, total=len(cases), plotted=len(points), not_applicable=na,
                missing=len(cases) - len(points) - na)


def progress_range(summaries):
    """One common y range over every summary row (0 and 100 always included, nothing clipped)."""
    values = [p["progress_pct"] for s in summaries for p in s["table1"]["progress"]["points"]]
    lo, hi = min(values + [-LINTHRESH]), max(values + [2 * LINTHRESH])
    pad = lambda v: v * 1.5 if abs(v) > LINTHRESH else v * 1.15
    return pad(lo), pad(hi)


def progress_groups(points, dim, cats):
    """[(category, points)] for one panel: All first, then the categories present in the given order."""
    present = [k for k in cats if any(p[dim] == k for p in points)]
    present += sorted({str(p[dim]) for p in points} - set(present))
    return [("all", points)] + [(k, [p for p in points if str(p[dim]) == k]) for k in present]


def progress_png(st, path, ylim):
    """Two panels (by Pipeline Result, by Recovery); per category a box (1.5 IQR whiskers) and every case as a point."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter

    points = st["points"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), dpi=110, sharey=True)
    for ax, (dim, title, cats) in zip(axes, (("result", "by Pipeline Result", RESULTS),
                                             ("recovery", "by Recovery", RECOVERY))):
        groups = progress_groups(points, dim, cats)
        for x, (k, pts) in enumerate(groups):
            v = np.array([p["progress_pct"] for p in pts], float)
            jitter = np.random.default_rng(x).uniform(-.28, .28, v.size)     # deterministic
            if k == "all":
                ax.scatter(x + jitter, v, s=6, color="#888", alpha=.35, lw=0, zorder=2)
            elif k in cats and k in COLORS:
                ax.scatter(x + jitter, v, s=8, color=COLORS[k], alpha=.6, lw=0, zorder=2)
            else:                                                            # accounting state: hollow
                ax.scatter(x + jitter, v, s=10, facecolors="none", edgecolors="#444", lw=.6, zorder=2)
            ax.boxplot(v, positions=[x], widths=.6, whis=1.5, showfliers=False, patch_artist=True, zorder=3,
                       boxprops=dict(facecolor="none", edgecolor="#222", lw=1.1),
                       medianprops=dict(color="#000", lw=1.8), whiskerprops=dict(color="#222", lw=1),
                       capprops=dict(color="#222", lw=1))
        ax.set_xticks(range(len(groups)), [f"{'All' if k == 'all' else name(k)}\nn={len(p)}" for k, p in groups],
                      fontsize=8)
        ax.set_xlim(-.6, len(groups) - .4)
        for y in (0, 100):
            ax.axhline(y, color="#333", lw=.8, ls="--", zorder=1)
        ax.set_yscale("symlog", linthresh=LINTHRESH, linscale=2.5)
        ax.set_ylim(*ylim)
        ticks = [t for t in (-1e5, -1e4, -1e3, -100, -50, 0, 50, 100, 1e3, 1e4, 1e5, 1e6) if ylim[0] <= t <= ylim[1]]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks], fontsize=8)
        ax.grid(axis="y", color="#e6e6e6", lw=.6, zorder=0)
        ax.set_title(title, fontsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("recovery progress (%)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


EC_FIELDS = ("id", "result", "recovery", "eC_before", "eC_after", "corruption")
EC_PANELS = (("result", "by Pipeline Result", RESULTS, COLORS), ("recovery", "by Recovery", RECOVERY, COLORS))
EC_PANELS_RUN = (("run_outcome", "by Run", RUN_OUTCOMES, COLORS_RUN),
                 ("corruption", "by corruption", tuple(CORRUPTIONS.values()), COLORS_CORRUPTION))


def run_outcome(c):
    """Run category of a case: applied, blocked:<reason>, or the accounting state."""
    return f"blocked:{c.get('blocked_reason')}" if c["application"] == "blocked" else c["application"]


def finite(x):
    return x is not None and math.isfinite(x)


def ec_stats(cases):
    """Cases with finite measured eC before and after (any group), for the before/after scatter."""
    points = [{**{k: c.get(k) for k in EC_FIELDS}, "run_outcome": run_outcome(c)}
              for c in cases if finite(c.get("eC_before")) and finite(c.get("eC_after"))]
    return dict(points=points, total=len(cases), plotted=len(points))


def ec_range(summaries):
    """One common square log range over every summary row (eC spans decades; a few cases reach eC > 1)."""
    values = [v for s in summaries for p in s["table1"]["ec"]["points"] for v in (p["eC_before"], p["eC_after"]) if v > 0]
    return min(values + [.1]) / 1.3, max(values + [1.]) * 1.3


def ec_png(st, path, lim, tol=TOL_CHANGE, panels=EC_PANELS):
    """eC before (x) vs after (y) on log axes, one panel per (key, title, categories, colors) of panels (default by
    Pipeline Result and by Recovery). y = x and the +-tol band (absolute, so it widens toward small eC on log axes).
    Larger categories are drawn first."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = st["points"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 4.1), dpi=110, sharex=True, sharey=True, layout="constrained")
    grid = np.geomspace(*lim, 400)
    for ax, (dim, title, cats, colors) in zip(axes, panels):
        ax.plot(grid, grid, color="#222", lw=.9, zorder=1)
        for sign in (-1, 1):
            band = grid + sign * tol
            ax.plot(grid[band > 0], band[band > 0], color="#555", lw=.7, ls="--", zorder=1)
        groups = progress_groups(points, dim, cats)[1:]
        for k, pts in sorted(groups, key=lambda g: -len(g[1])):
            x = [p["eC_before"] for p in pts]
            y = [p["eC_after"] for p in pts]
            label = f"{name(k)} ({len(pts)})"
            if k in cats and k in colors:
                ax.scatter(x, y, s=8, color=colors[k], alpha=.55, lw=0, zorder=2, label=label)
            else:                                                            # accounting state: hollow
                ax.scatter(x, y, s=10, facecolors="none", edgecolors="#444", lw=.6, zorder=2, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        handles, labels = ax.get_legend_handles_labels()
        order = [labels.index(f"{name(k)} ({len(p)})") for k, p in groups]          # legend in category order
        ax.set_xlabel("eC before (archived)", fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(color="#eee", lw=.6, zorder=0)
        ax.legend([handles[i] for i in order], [labels[i] for i in order], fontsize=7, loc="upper left",
                  frameon=False, markerscale=1.5, handletextpad=.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("eC after recipe", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def ec_cell(st, img, what="eC before vs after"):
    head = f"<small>plotted {st['plotted']} / {st['total']} (finite eC before and after)</small>"
    if not st["plotted"]:
        return f"<td class=progress>{head}<br><i>No case with measured eC before and after</i></td>"
    return (f"<td class=progress>{head}<br><a href='{htmllib.escape(img)}'><img class=prog "
            f"src='{htmllib.escape(img)}' alt='{what}, {st['plotted']} cases'></a></td>")


def progress_cell(st, img):
    """Summary cell: coverage line and the row's progress image (or why there is none)."""
    head = (f"<small>plotted {st['plotted']} / {st['total']} · not applicable {st['not_applicable']} · "
            f"missing/invalid {st['missing']}</small>")
    if not st["plotted"]:
        why = (NO_PROGRESS if st["not_applicable"] and not st["missing"] else
               f"No plotted case: {st['missing']} with missing/invalid metrics"
               + (f"; {st['not_applicable']} not applicable (no positive initial joint gain damage)"
                  if st["not_applicable"] else "") if st["total"] else "No cases in this row")
        return f"<td class=progress>{head}<br><i>{htmllib.escape(why)}</i></td>"
    return (f"<td class=progress>{head}<br><a href='{htmllib.escape(img)}'><img class=prog "
            f"src='{htmllib.escape(img)}' alt='recovery progress, {st['plotted']} cases'></a></td>")


def summarize(row):
    """Tables 1-3 of one run configuration. Group/subgroup partitions must reconcile with the ungrouped total."""
    cases = row["cases"]
    groups = list(GROUPS) + [g for g in (EXCEPTION, "unavailable") if any(c["group"] == g for c in cases)]
    table2 = {g: stats([c for c in cases if c["group"] == g]) for g in groups}
    table3 = {s: stats([c for c in cases if c["subgroup"] == s]) for s in SUBGROUPS}
    if sum(t["planned"] for t in table2.values()) != len(cases):
        raise ValueError(f"{row['run']} {row['config']}: groups do not reconcile with the total")
    if sum(t["planned"] for t in table3.values()) != table2["no_improvement_expected"]["planned"]:
        raise ValueError(f"{row['run']} {row['config']}: subgroups do not reconcile with No improvement expected")
    for st in [stats(cases)] + list(table2.values()) + list(table3.values()):   # every case in exactly one bar
        for key, _, _ in DIMENSIONS:
            if sum(n for _, _, n, _ in entries(key, st)) != st["planned"]:
                raise ValueError(f"{row['run']} {row['config']}: {key} bars do not cover every case")
    return dict(run=row["run"], run_id=row["run_id"], config=row["config"], recipe=row["recipe"], superseded=row["superseded"],
                table1=stats(cases), table2=table2, table3=table3,
                elapsed_hours=elapsed_hours(row["calls"], row.get("unit_times", [])),
                parallel=sorted({c["parallel"] for c in row["calls"]}),
                cpus=sorted({str(c.get("slurm_cpus") or c.get("cpu_count")) for c in row["calls"]}))


def entries(key, st, no_partial=False):
    """(label, filter part, count, color) of every bar of one dimension: all scientific categories (zero included),
    blocked split by reason (the two named reasons always), then the accounting states that occur."""
    counts = st["counts"][key]
    if key == "application":
        out = [("Applied", dict(application="applied"), counts.get("applied", 0), COLORS["applied"])]
        out += [(f"Blocked — {name(r)}", dict(application="blocked", reason=r), st["reasons"].get(r, 0), AMBER)
                for r in BLOCKED_REASONS if r in NAMED_REASONS or st["reasons"].get(r)]
    else:
        cats = next(c for k, _, c in DIMENSIONS if k == key)
        out = [(name(k), {key: k}, counts.get(k, 0), COLORS[k]) for k in cats if not (no_partial and k == "partial_success")]
    return out + [(name(a), {key: a}, counts[a], LIGHT) for a in ACCOUNTING_STATES if counts.get(a)]


def bar(label, n, scale, color, flt):
    """One clickable count bar; flt is the exact filter state it selects (replaces all previous filters)."""
    esc = htmllib.escape
    return (f"<div class=bar tabindex=0 role=button title='{esc(label)}: {n}' data-filter='{esc(json.dumps(flt))}'>"
            f"<span class=lab>{esc(label)}</span><span class=fill style='width:{100 * n / scale:.0f}px;"
            f"background:{color}'></span><span>{n}</span></div>")


def badge(k):
    style = f"background:{COLORS[k]};color:#fff" if k in COLORS else "border:1px dashed #999"
    return f"<span class=badge style='{style}'>{htmllib.escape(name(k))}</span>"


def corruption_cell(c):
    """Kind, per-kind removal damage of the injected kinds and the archived total eC."""
    out = [c["corruption"]]
    d, mask = c.get("d"), c.get("mask", 0)
    if d is not None and mask:
        out.append(" / ".join(f"d_{k} {d[i]:.3f}" for i, k in enumerate(("amp", "phase", "noise")) if mask >> i & 1))
    if c.get("eC_archived") is not None:
        out.append(f"eC={c['eC_archived']:.3f}")
    return "<br>".join(out)


def image_cell(c, key):
    path = c.get(f"{key}_png")
    if not path:
        return "<td><small>–</small></td>"
    note = f"<br><small>±{c['png_scale'][1]:.3g} mJy/beam</small>" if key == "after" else ""
    if key == "after" and c.get("evaluation_reused"):
        note += "<br><small>input unchanged</small>"
    return f"<td><a href='{path}'><img src='{path}' loading=lazy width=160></a>{note}</td>"


def glossary(eps_rms, eps_snr):
    """Table 0: one phrase per dimension/category, thresholds and the reference definition."""
    t, r = TOL_CHANGE, TOL_REFERENCE
    rows = [
        ("Quantities", "eC, reference, D, change, remaining",
         "eC: relative L2 error of the recovered CLEAN model at the evaluation beam against the known truth (0 = perfect). "
         "Reference: archived eC of the same case with both amplitude and phase injections removed (same source, noise "
         "realization, noise multiplier and evaluation settings; match validated). D = before − reference (signed joint "
         "gain damage); change = after − before (positive = worse); remaining = after − reference."),
        ("Thresholds", f"eC {t} / {r} absolute, image {eps_rms:.0%} / {eps_snr:.0%} relative",
         f"Recovery change counts only if |change| > {t}; Solved if after ≤ reference + {r}; RMS/SNR change counts only "
         f"if > {eps_rms:.0%} / {eps_snr:.0%}. A value exactly at a tolerance is Similar / within tolerance. Practical "
         "tolerances, not significance tests."),
        ("Group", name("improvement_expected"), f"amplitude/phase injected and D > {r}."),
        ("Group", name("no_improvement_expected"), "no expected benefit in this benchmark (RMS/SNR may still change):"),
        ("Subgroup", name("uncorrupted"), "nothing injected."),
        ("Subgroup", name("noise_only"), "only noise injected, any amount."),
        ("Subgroup", name("cancelling"), "noise and gains injected, D < 0: removing the gains alone makes recovery worse."),
        ("Subgroup", name("small"), f"gains injected, 0 ≤ D ≤ {r}."),
        ("Group", name(EXCEPTION), "gain only with D < 0: unexpected, kept visible pending investigation."),
        ("Pipeline Result", "Success / Partial success / Failure",
         "evaluation label, not the pipeline's QA score. Improvement expected: Solved → Success, Improved → Partial "
         "success, Similar/Degraded → Failure. No improvement expected: Degraded → Failure, otherwise Success."),
        ("Recovery", name("solved"), f"Improvement expected: remaining ≤ {r}, whatever the reduction (checked first). "
                                     f"Other groups: change < −{t} and remaining ≤ {r}."),
        ("Recovery", name("improved"), f"change < −{t} and remaining > {r}."),
        ("Recovery", name("similar"), f"|change| ≤ {t}."),
        ("Recovery", name("degraded"), f"change > {t}."),
        ("Recovery progress (%)", "100 (before − after) / D = 100 (1 − remaining / D)",
         "progress toward the matched reference for cases with D > 0: 0% unchanged, 100% after = reference, negative = "
         "worse, above 100% = better than the reference (never clamped). Not defined for D ≤ 0 (controls, noise only, "
         f"Cancelling, exceptions): counted as not applicable. An Improvement expected case is Solved from "
         f"100 (1 − {r} / D)% on, so the cutoff depends on D (shown per point). A benchmark, not proof of recovered "
         "antenna gains. Small D (< 0.01) amplifies the percentage and is flagged."),
        ("Recovery progress (%)", "plot per summary row",
         "left panel by Pipeline Result, right panel by Recovery, each with an All column first. Per column a box "
         "(median, quartiles, whiskers to the most extreme values within 1.5 IQR) and every case as one jittered point "
         "(Success/Solved teal, Partial success/Improved blue, Failure/Degraded vermilion, Similar gray, All gray; "
         "hollow = accounting state). Same y axis in every row: linear within ±100%, logarithmic beyond, so the few "
         "extreme small-D values stay visible without crushing 0…100%. Dashed lines at 0% and 100%. Click to enlarge; "
         "per-case values are in the case table."),
        ("eC before vs after", "plot per summary row",
         "every case with measured eC before (archived) and after the recipe, any group; same two colorings. Solid "
         f"line y = x (unchanged); dashed lines y = x ± {t} (inside the band: Similar; the band is absolute, so it looks "
         "wider at small eC on the log axes). Below the band = eC reduced, above = worse. Same square log axis in "
         "every row; larger categories drawn first."),
        ("eC before vs after (by Run, by corruption)", "plot per summary row",
         "the same points and axes, colored by Run outcome (Applied blue; Blocked split by reason: Low Initial SNR "
         "amber, Solution Lowers SNR vermilion, Empty Model/Mask purple, Other black, Reason unknown light blue) and by "
         "injected corruption kind (none, amp, phase, noise and their combinations; noise = extra Gaussian thermal "
         "noise). Shows where blocked cases and each corruption kind fall relative to y = x."),
        ("Image", "RMS, SNR",
         "restored CLEAN images on fixed regions of the reference geometry: RMS = standard deviation over the off-source "
         "annulus (Jy/beam), SNR = (peak in the true-source ellipse − annulus mean) / RMS; same units/beam/geometry required."),
        ("Image", name("cleaner"), "both better, or one better and the other similar."),
        ("Image", name("similar"), "both similar."),
        ("Image", name("worse"), "both worse, or one worse and the other similar."),
        ("Image", name("mixed"), "one better, one worse."),
        ("Run", name("applied"), "a final gain correction was retained (a later failed trial does not override it)."),
        ("Run", f"Blocked — {name('low_initial_snr')}", "initial S/N checks prevented correction trials."),
        ("Run", f"Blocked — {name('solution_lowers_snr')}",
         "trials failed the S/N checks and no correction remains (incl. a revoked provisional first interval)."),
        ("Run", f"Blocked — {name('empty_model')} / {name('other')} / {name('reason_unknown')}",
         "other evidence (e.g. RMS increase only, no valid solutions), shown only when present."),
        ("Accounting", "unavailable, error, unknown, pending",
         "missing measurement, failed execution, unknown decision, not run yet: never scientific outcomes."),
    ]
    return ("<h2>Table 0. Glossary</h2><div class=scroll><table><tr><th>Dimension</th><th>Category</th><th>Meaning</th></tr>"
            + "".join(f"<tr><td>{a}</td><td>{htmllib.escape(b)}</td><td>{htmllib.escape(c)}</td></tr>" for a, b, c in rows)
            + "</table></div>")


def flags_text(c):
    """Case-table flag counts: already flagged, newly flagged by the target autoflagger (fraction of the samples
    available at its start) and flagged afterward by hif_selfcal's applycal."""
    fl = c.get("flags")
    if not fl:
        return "<small>–</small>"
    out = []
    if fl["target_autoflag"] == "on":
        if fl["total"]:
            out.append(f"already {fl['already_flagged']:.0f} / {fl['total']:.0f}")
        out.append(f"autoflag +{fl['autoflag_new']:.0f} ({100 * fl['autoflag_new_fraction']:.2f}% of available)"
                   if fl["autoflag_new"] is not None and fl["autoflag_new_fraction"] is not None
                   else f"autoflag {fl['autoflag_status'] or 'not recorded'}")
    else:
        out.append("autoflag off")
    out.append(f"self-cal +{fl['selfcal_new']:.0f}" if fl["selfcal_new"] is not None else f"self-cal {fl['selfcal_status']}")
    return "<small>" + "<br>".join(out) + "</small>"


def progress_text(c):
    """Numeric progress of the case table (and why there is none)."""
    if c.get("progress_status") == "applicable":
        return (f"{c['progress_pct']:.1f}%<br><small>Solved from {c['progress_required_pct']:.1f}%"
                + ("<br>small D: amplified" if c.get("progress_small_D") else "") + "</small>")
    return "<small>n/a (D ≤ 0)</small>" if c.get("progress_status") == "not_applicable" else "<small>–</small>"


# ---------------------------------------------------------------- target autoflag: paired on/off comparison
# docs/vla_target_autoflag_v220_test.md: cases matched by manifest part and case id; lead = mean paired difference in
# final eC (on - off, lower is better) with a 95% interval from resampling sources (cases kept together).

PAIR_BOOTS = 10000
PAIR_GROUPS = tuple(CORRUPTIONS[m] for m in (0, 1, 2, 4, 3, 5, 6, 7))     # clean control, then the seven groups
PAIR_STATUS = dict(usable="usable pair (final eC in both runs)", lost="usable output lost (off only)",
                   gained="usable output gained (on only)", neither="no usable output in either run",
                   missing_off="not in the autoflag-off run", missing_on="not in the autoflag-on run",
                   input_differs="input or pre-pipeline eC differs (excluded)")


def autoflag_pairs(rows):
    """(off row, on row) for every autoflag-on configuration with exactly one autoflag-off row of the same
    configuration (apart from autoflagging) and recipe. Returns (pairs, notes on unpaired on rows)."""
    pairs, notes = [], []
    for on in (r for r in rows if r.get("target_autoflag") == "on"):
        offs = [r for r in rows if r.get("target_autoflag") == "off" and r.get("base_config") == on["base_config"]
                and r["recipe"] == on["recipe"]]
        if len(offs) == 1:
            pairs.append((offs[0], on))
        else:
            notes.append(f"{on['run']} · {on['config']}: {len(offs)} autoflag-off runs of the same configuration "
                         "(need exactly one), not paired")
    return pairs, notes


def source_mean(values, sources, boots=PAIR_BOOTS, seed=0):
    """Mean of values with a 95% interval from resampling their sources with replacement (cases kept together)."""
    v, s = np.asarray(values, float), np.asarray(sources).astype(str)
    if not v.size:
        return dict(n=0, sources=0, mean=None, lo=None, hi=None)
    names, idx = np.unique(s, return_inverse=True)
    total, count = np.bincount(idx, v, len(names)), np.bincount(idx, minlength=len(names))
    draws = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=boots)
    means = (draws @ total) / (draws @ count)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return dict(n=int(v.size), sources=len(names), mean=float(v.mean()), lo=float(lo), hi=float(hi), boots=boots)


def input_check(a, b):
    """Same regenerated input in both runs: case parameters and gain always, data hashes where both runs audited."""
    if a is None or b is None:
        return dict(status="unknown", reason="no unit record in " + ("both runs" if a is None and b is None else
                                                                      "the off run" if a is None else "the on run"))
    hashes = ("v_sha256", "nominal_noise_sha256", "noise_delta_sha256")
    diff = [k for k in ("case", "gain_complex") if a.get(k) != b.get(k)]
    diff += [k for k in hashes if a.get(k) and b.get(k) and a[k] != b[k]]
    compared = [k for k in hashes if a.get(k) and b.get(k)]
    return dict(status="differs" if diff else "same", differs=diff, hashes_compared=compared)


def usable(c):
    return finite(c.get("eC_after"))


def pair_records(off_row, on_row):
    """One record per case of either run, keyed by (manifest part, case id), with its accounting status."""
    off = {(c["part"], c["case"]): c for c in off_row["cases"]}
    on = {(c["part"], c["case"]): c for c in on_row["cases"]}
    out = []
    for key in sorted(set(off) | set(on)):
        a, b = off.get(key), on.get(key)
        c = a or b
        rec = dict(part=key[0], case=key[1], label=c["label"], source=c["source"], corruption=c["corruption"],
                   mask=c["mask"], antenna=c.get("antenna"), eC_archived=c.get("eC_archived"))
        if a is None or b is None:
            out.append(dict(rec, status="missing_off" if a is None else "missing_on",
                            on_link=(b or {}).get("evidence_file"), off_link=(a or {}).get("evidence_file")))
            continue
        check = input_check(a.get("input"), b.get("input"))
        pre = [x for x in ("eC_archived", "eC_before") if a.get(x) != b.get(x)
               and (x == "eC_archived" or (finite(a.get(x)) and finite(b.get(x))))]
        rec.update(input=check, pre_eC_differs=pre, off_link=a.get("evidence_file"), on_link=b.get("evidence_file"),
                   after_off=a.get("eC_after"), after_on=b.get("eC_after"),
                   recovery_off=a["recovery"], recovery_on=b["recovery"], result_off=a["result"], result_on=b["result"],
                   application_off=a["application"], application_on=b["application"],
                   flags_off=a.get("flags"), flags_on=b.get("flags"), antenna_split=b.get("autoflag_antenna"),
                   reason_off=None if usable(a) else a.get("recovery_reason"),
                   reason_on=None if usable(b) else b.get("recovery_reason"))
        if check["status"] == "differs" or pre:
            status = "input_differs"
        else:
            status = {(True, True): "usable", (True, False): "lost", (False, True): "gained",
                      (False, False): "neither"}[(usable(a), usable(b))]
        if status == "usable":
            rec["diff"] = b["eC_after"] - a["eC_after"]
        out.append(dict(rec, status=status))
    return out


def pair_stats(records, boots=PAIR_BOOTS):
    """Summary of a set of pair records: accounting, mean paired final-eC difference (source bootstrap), label
    changes, data removed by the autoflagger and self-calibration, output lost/gained, antenna-error flag scoring."""
    accounting = {k: sum(r["status"] == k for r in records) for k in PAIR_STATUS}
    if sum(accounting.values()) != len(records):
        raise ValueError("paired accounting does not cover every case")
    use = [r for r in records if r["status"] == "usable"]
    both = [r for r in records if "recovery_off" in r and r["status"] != "input_differs"]
    out = dict(cases=len(records), accounting=accounting,
               diff=source_mean([r["diff"] for r in use], [r["source"] for r in use], boots),
               diff_median=float(np.median([r["diff"] for r in use])) if use else None,
               better=sum(r["diff"] < 0 for r in use), worse=sum(r["diff"] > 0 for r in use),
               compared_labels=len(both),
               recovery_changed=sum(r["recovery_off"] != r["recovery_on"] for r in both),
               result_changed=sum(r["result_off"] != r["result_on"] for r in both),
               recovery_transitions=dict(Counter(f"{r['recovery_off']} → {r['recovery_on']}" for r in both
                                                 if r["recovery_off"] != r["recovery_on"])),
               result_transitions=dict(Counter(f"{r['result_off']} → {r['result_on']}" for r in both
                                               if r["result_off"] != r["result_on"])))
    fl = [r["flags_on"] for r in both if (r.get("flags_on") or {}).get("autoflag_new") is not None
          and r["flags_on"].get("available")]
    out["autoflag"] = dict(cases=len(fl), available=sum(f["available"] for f in fl),
                           newly_flagged=sum(f["autoflag_new"] for f in fl),
                           fraction=(sum(f["autoflag_new"] for f in fl) / sum(f["available"] for f in fl)) if fl else None,
                           median_case_fraction=float(np.median([f["autoflag_new_fraction"] for f in fl])) if fl else None,
                           cases_with_new_flags=sum(f["autoflag_new"] > 0 for f in fl),
                           not_recorded=len(both) - len(fl))
    for side in ("off", "on"):
        sc = [r[f"flags_{side}"] for r in both if (r.get(f"flags_{side}") or {}).get("selfcal_new") is not None]
        out[f"selfcal_{side}"] = dict(cases=len(sc), newly_flagged=sum(f["selfcal_new"] for f in sc),
                                      total=sum(f["selfcal_total"] or 0 for f in sc),
                                      cases_with_new_flags=sum(f["selfcal_new"] > 0 for f in sc))
    ant = [r for r in both if r.get("antenna_split") and r["antenna_split"]["touching"]["available"]
           and r["antenna_split"]["other"]["available"]]
    pooled = lambda k, what: sum(r["antenna_split"][k][what] for r in ant)
    out["antenna"] = dict(
        cases=len(ant),
        touching=pooled("touching", "newly_flagged") / pooled("touching", "available") if ant else None,
        other=pooled("other", "newly_flagged") / pooled("other", "available") if ant else None,
        diff=source_mean([r["antenna_split"]["touching"]["fraction"] - r["antenna_split"]["other"]["fraction"]
                          for r in ant], [r["source"] for r in ant], boots),
        touching_higher=sum(r["antenna_split"]["touching"]["fraction"] > r["antenna_split"]["other"]["fraction"]
                            for r in ant))
    return out


def autoflag_comparison(rows, boots=PAIR_BOOTS):
    """Every on/off pair of configurations: all case records, overall and per-corruption statistics."""
    pairs, notes = autoflag_pairs(rows)
    out = []
    for off_row, on_row in pairs:
        records = pair_records(off_row, on_row)
        out.append(dict(off_run=off_row["run_id"], on_run=on_row["run_id"], config=on_row["base_config"],
                        recipe=on_row["recipe"], overall=pair_stats(records, boots),
                        groups={g: pair_stats([r for r in records if r["corruption"] == g], boots) for g in PAIR_GROUPS},
                        records=records))
    return dict(pairs=out, notes=notes) if out or notes else None


def autoflag_html(cmp):
    """On/off section leading the comparison report."""
    esc, pct = htmllib.escape, lambda x, d=2: "–" if x is None else f"{100 * x:.{d}f}%"
    g = lambda x, d=4: "–" if x is None else f"{x:+.{d}f}"
    ci = lambda m: (f"{g(m['mean'])} [{g(m['lo'])}, {g(m['hi'])}]" if m["n"] else "–")
    out = ["<h2>Target autoflagging: on versus off (paired)</h2>"]
    for note in cmp["notes"]:
        out.append(f"<p><b>Not paired:</b> {esc(note)}</p>")
    for pr in cmp["pairs"]:
        o = pr["overall"]
        d = o["diff"]
        if d["n"]:
            verdict = ("lower (better) with autoflagging" if d["hi"] < 0 else "higher (worse) with autoflagging"
                       if d["lo"] > 0 else "no clear difference")
            lead = (f"Mean paired difference in final eC (on − off, lower is better): <b>{g(d['mean'])}</b>, 95% interval "
                    f"[{g(d['lo'])}, {g(d['hi'])}] from {d['boots']:,} resamples of the {d['sources']} sources (cases of "
                    f"a source kept together): <b>{verdict}</b>. <b>{d['n']}</b> usable pairs of {o['cases']} cases "
                    f"(median difference {g(o['diff_median'])}; lower with autoflagging in {o['better']}, higher in "
                    f"{o['worse']}).")
        else:
            lead = f"No usable pair among {o['cases']} cases."
        af = o["autoflag"]
        out.append(
            f"<h3>{esc(pr['config'])}</h3><p><small>off: {esc(pr['off_run'])}<br>on: {esc(pr['on_run'])}</small></p>"
            f"<p>{lead}</p><p>Labels changed between the runs (cases present in both with the same input, {o['compared_labels']}): "
            f"Recovery {o['recovery_changed']}, Pipeline Result {o['result_changed']}. Autoflagging removed "
            f"{pct(af['fraction'])} of the samples available at its start ({af['newly_flagged']:.0f} of "
            f"{af['available']:.0f}; median per case {pct(af['median_case_fraction'])}; {af['cases_with_new_flags']} of "
            f"{af['cases']} cases with new flags; {af['not_recorded']} without counts). Self-calibration then flagged "
            f"{o['selfcal_on']['newly_flagged']:.0f} samples with autoflagging on and {o['selfcal_off']['newly_flagged']:.0f} "
            f"off. Usable output lost {o['accounting']['lost']}, gained {o['accounting']['gained']}.</p>")
        out.append("<p><small>Accounting of every case:</small></p><table><tr><th>Status</th><th>Cases</th></tr>"
                   + "".join(f"<tr><td>{esc(PAIR_STATUS[k])}</td><td class=n>{n}</td></tr>"
                             for k, n in o["accounting"].items())
                   + f"<tr><th>total</th><th class=n>{o['cases']}</th></tr></table>")
        trans = lambda t: "; ".join(f"{esc(k)} {n}" for k, n in sorted(t.items(), key=lambda x: -x[1])) or "none"
        out.append(f"<p><small>Recovery changes: {trans(o['recovery_transitions'])}.<br>Pipeline Result changes: "
                   f"{trans(o['result_transitions'])}.</small></p>")
        head = ("<tr><th>Group</th><th>Cases</th><th>Usable pairs</th><th>Δ final eC (on − off) [95%]</th>"
                "<th>Recovery changed</th><th>Pipeline Result changed</th><th>Autoflag removed</th>"
                "<th>Self-cal flags off / on</th><th>Output lost / gained</th><th>Antenna error: new flags on "
                "injected-antenna baselines vs others</th></tr>")
        body = []
        for grp, st in [("all", o)] + list(pr["groups"].items()):
            a = st["antenna"]
            ad = a["diff"]
            ant = (f"{pct(a['touching'], 3)} vs {pct(a['other'], 3)} ({a['cases']} cases; mean per-case difference "
                   f"{100 * ad['mean']:+.3f} pp [{100 * ad['lo']:+.3f}, {100 * ad['hi']:+.3f}]; higher on the injected "
                   f"antenna in {a['touching_higher']})" if a["cases"] else "–")
            body.append(f"<tr><td>{esc(name(grp) if grp != 'all' else 'All cases')}</td><td class=n>{st['cases']}</td>"
                        f"<td class=n>{st['diff']['n']}</td><td class=n>{ci(st['diff'])}</td>"
                        f"<td class=n>{st['recovery_changed']} / {st['compared_labels']}</td>"
                        f"<td class=n>{st['result_changed']} / {st['compared_labels']}</td>"
                        f"<td class=n>{pct(st['autoflag']['fraction'])}</td>"
                        f"<td class=n>{st['selfcal_off']['newly_flagged']:.0f} / {st['selfcal_on']['newly_flagged']:.0f}</td>"
                        f"<td class=n>{st['accounting']['lost']} / {st['accounting']['gained']}</td><td>{ant}</td></tr>")
        out.append("<p><small>By clean control and the seven corruption groups. Intervals: per group, its sources "
                   "resampled. Antenna-error rows: newly flagged fraction (pooled samples) on cross-correlation "
                   "baselines touching the injected antenna versus all other baselines; the injection record is used "
                   "only to score the flags afterwards.</small></p><div class=scroll><table>" + head + "".join(body)
                   + "</table></div>")
        link = lambda p, t: f"<a href='{esc(p)}'>{t}</a>" if p else "–"
        cells = []
        for r in pr["records"]:
            fl = r.get("flags_on") or {}
            cells.append(f"<tr><td>{esc(Path(r['part']).name)}</td><td>{esc(r['label'])}<br><small>{esc(r['case'])}"
                         f"</small></td><td>{esc(r['corruption'])}</td><td>{esc(PAIR_STATUS[r['status']])}</td>"
                         f"<td class=n>{g(r.get('after_off'))}</td><td class=n>{g(r.get('after_on'))}</td>"
                         f"<td class=n>{g(r.get('diff'))}</td>"
                         f"<td>{esc(name(r.get('recovery_off', '–')))} → {esc(name(r.get('recovery_on', '–')))}</td>"
                         f"<td>{esc(name(r.get('result_off', '–')))} → {esc(name(r.get('result_on', '–')))}</td>"
                         f"<td class=n>{pct(fl.get('autoflag_new_fraction'))}</td>"
                         f"<td>{link(r.get('off_link'), 'off')} · {link(r.get('on_link'), 'on')}</td></tr>")
        out.append(f"<details><summary>Every case ({len(pr['records'])}), with links to both case records</summary>"
                   "<div class=scroll><table><tr><th>Part</th><th>Case</th><th>Corruption</th><th>Status</th>"
                   "<th>final eC off</th><th>final eC on</th><th>Δ</th><th>Recovery off → on</th>"
                   "<th>Pipeline Result off → on</th><th>Autoflag removed</th><th>Case records</th></tr>"
                   + "".join(cells) + "</table></div></details>")
    return "".join(out)


def write_report(output, summaries, rows, runs, filename, eps_rms=EPSILON_RMS, eps_snr=EPSILON_SNR, paired=None):
    f = lambda x, d=3: "–" if x is None else f"{x:.{d}f}"
    esc = htmllib.escape
    out = ["<!doctype html><meta charset=utf-8><title>VLA pipeline QA report</title><style>body{font-family:"
           "sans-serif;max-width:1600px;margin:2em auto;padding:0 1em}table{border-collapse:collapse;margin:0}"
           ".scroll{overflow-x:auto;margin:.6em 0}td,th{border:1px solid #ccc;padding:3px 7px;text-align:left;"
           "vertical-align:top}th{background:#f3f3f3}td.n{text-align:right}tr.old td{color:#999}.bar{display:flex;"
           "align-items:center;gap:4px;font-size:12px;cursor:pointer;line-height:15px}.bar .lab{width:170px}"
           ".fill{display:inline-block;height:11px}.badge{padding:1px 6px;border-radius:3px;font-size:12px;"
           "white-space:nowrap}.partial{color:#D55E00;font-weight:bold}details{font-size:12px}small{color:#555}"
           ".grp{cursor:pointer;text-decoration:underline dotted}.filters label{margin-right:.6em;white-space:nowrap}"
           "img.prog{width:560px;display:block}"
           "</style>",
           f"<h1>VLA pipeline QA report</h1><p>{len(runs)} run(s): {', '.join(esc(r.name) for r in runs)}. "
           f"Labels: {V5_VERSION}. Target self-calibration on simulated residual corruptions, not the full "
           "calibrator-transfer VLA pipeline. Legacy v3 My Criteria labels are kept only in the exported evidence.</p>",
           autoflag_html(paired) if paired else "", glossary(eps_rms, eps_snr)]
    if any(s["superseded"] for s in summaries):
        out.append("<p><b>Grey rows</b>: B flagging_off without the calonly model-write fix (superseded, reference "
                   "only).</p>")
    # one count scale per dimension over all tables
    scale = {key: max([1] + [n for s in summaries for st in [s["table1"]] for _, _, n, _ in entries(key, st)])
             for key, _, _ in DIMENSIONS}
    ylim, eclim = progress_range(summaries), ec_range(summaries)
    (output / "images").mkdir(parents=True, exist_ok=True)
    head = "".join(f"<th>{h}</th>" + ("<th>Recovery progress (%)</th><th>eC before vs after</th>"
                                      "<th>eC before vs after (by Run, by corruption)</th>"
                                      if key == "recovery" else "") for key, h, _ in DIMENSIONS)

    def image(kind, st, base, draw):
        """One image per summary row and plot kind, named by the row's exact filter."""
        if not st["plotted"]:
            return None
        ident = hashlib.sha256(json.dumps(base, sort_keys=True).encode()).hexdigest()[:10]
        img = f"images/{kind}__{safe(base.get('subgroup') or base.get('group') or 'all')}__{ident}.png"
        draw(st, output / img)
        return img

    def cells(st, base, no_partial=False):
        prog = image("progress", st["progress"], base, lambda s, path: progress_png(s, path, ylim))
        ec = image("ec", st["ec"], base, lambda s, path: ec_png(s, path, eclim))
        ec_run = image("ec_run", st["ec"], base, lambda s, path: ec_png(s, path, eclim, panels=EC_PANELS_RUN))
        return "".join("<td>" + "".join(bar(label, n, scale[key], color, {**base, **part})
                                        for label, part, n, color in entries(key, st, no_partial)) + "</td>"
                       + (progress_cell(st["progress"], prog) + ec_cell(st["ec"], ec)
                          + ec_cell(st["ec"], ec_run, "eC before vs after by Run and corruption")
                          if key == "recovery" else "")
                       for key, _, _ in DIMENSIONS)

    def runtime(st):
        r = st["runtime"]
        return (f"{f(r['median_min'], 1)} min (range {f(r['min_min'], 1)}–{f(r['max_min'], 1)}), "
                f"{f(r['recipe_hours'], 2)} recipe-h, {r['timed']} timed" if r["timed"] else "no timed recipe")

    def cover(st):
        partial = " <span class=partial>partial</span>" if st["finished"] < st["planned"] else ""
        return (f"{st['planned']} planned / {st['finished']} finished / {st['available']} eC available / "
                f"{st['image_available']} image available{partial}")

    def label(text, flt, st):
        return (f"<b class=grp tabindex=0 role=button data-filter='{esc(json.dumps(flt))}'>{esc(text)}</b><br>"
                f"<small>{cover(st)}<br>{runtime(st)}</small>")

    for s in summaries:
        base = dict(run=s["run_id"], config=s["config"])
        old = " class=old" if s["superseded"] else ""
        elapsed = (f"known elapsed {f(s['elapsed_hours'], 2)} h (sum of the run's recorded --execute calls, whole "
                   "cases and all recipes of the run" + (f", parallel {'/'.join(map(str, s['parallel']))}, CPUs "
                                                          f"{'/'.join(s['cpus'])}" if s["parallel"] else "") + ")"
                   if s["elapsed_hours"] is not None else "elapsed not recorded")
        out.append(f"<h2>{esc(s['config'])}</h2><p><small>run {esc(s['run_id'])} · {elapsed}. Runtime per row: the "
                   "recipe's own CASA process (median, range) and summed recipe-hours, not elapsed time. Click a bar "
                   "to list exactly its cases, a row label for the whole row.</small></p>")
        out.append(f"<h3>Table 1. All cases</h3><div class=scroll><table><tr><th>Config</th>{head}</tr>"
                   f"<tr{old}><td>{label(s['config'], base, s['table1'])}</td>{cells(s['table1'], base)}</tr>"
                   "</table></div>")
        out.append(f"<h3>Table 2. By initial group</h3><div class=scroll><table><tr><th>Group</th>{head}</tr>")
        for g, st in s["table2"].items():
            flt = {**base, "group": g}
            out.append(f"<tr{old}><td>{label(name(g), flt, st)}</td>"
                       f"{cells(st, flt, no_partial=g != 'improvement_expected')}</tr>")
        out.append("</table></div><p><small>Partial success applies only to Improvement expected.</small></p>"
                   f"<h3>Table 3. No improvement expected, by subgroup</h3><div class=scroll><table><tr><th>Subgroup</th>"
                   f"{head}</tr>")
        for sg, st in s["table3"].items():
            flt = {**base, "group": "no_improvement_expected", "subgroup": sg}
            out.append(f"<tr{old}><td>{label(name(sg), flt, st)}</td>{cells(st, flt, no_partial=True)}</tr>")
        out.append("</table></div>")

    # Cases: filters and table
    def select(key, text, values):
        return (f"<label>{text} <select data-key={key}><option value=''>all</option>"
                + "".join(f"<option value='{esc(v)}'>{esc(t)}</option>" for v, t in values) + "</select></label> ")
    present = lambda key: list(dict.fromkeys(str(c.get(key)) for r in rows for c in r["cases"] if c.get(key) is not None))
    ordered = lambda key, cats: [(k, name(k)) for k in list(cats) + [x for x in present(key) if x not in cats]]
    out.append("<h2>Cases</h2><p class=filters>"
               + select("run", "Run", list(dict.fromkeys((s["run_id"], s["run"]) for s in summaries)))
               + select("config", "Configuration", [(c, c) for c in dict.fromkeys(s["config"] for s in summaries)])
               + select("group", "Group", ordered("group", GROUPS + (EXCEPTION, "unavailable")))
               + select("subgroup", "Subgroup", ordered("subgroup", SUBGROUPS))
               + select("result", "Pipeline Result", ordered("result", RESULTS))
               + select("recovery", "Recovery", ordered("recovery", RECOVERY))
               + select("image", "Image", ordered("image", IMAGE))
               + select("application", "Run outcome", ordered("application", ("applied", "blocked")))
               + select("reason", "Blocked reason", ordered("blocked_reason", BLOCKED_REASONS))
               + "<button id=reset>reset</button> <b id=count></b> <span id=active></span></p>"
               "<p><small><b>Corruption</b>: injected kinds; d_k = eC(case) − eC(same case with kind k removed), archived "
               "removal damage (per-kind values do not add up to D). <b>Images</b>: restored CLEAN image used for eC, "
               "before (archived case) and after the recipe, one shared linear scale per case (±99.5th percentile of "
               "|pixel| over both, shown under the after image); click to enlarge. r_RMS = (RMS before − after) / before, "
               "r_SNR = (SNR after − before) / before: positive = better.</small></p>"
               "<div class=scroll><table id=cases><tr><th>Configuration</th><th>Source / case</th><th>Corruption</th>"
               "<th>Group</th><th>Pipeline Result</th><th>Recovery</th><th>Recovery progress (%)</th><th>Image</th>"
               "<th>Run</th><th>Flags (samples)</th>"
               "<th>eC before → after</th><th>Reference eC / D / remaining</th><th>CLEAN before</th><th>CLEAN after</th>"
               "<th>RMS before → after</th><th>SNR before → after</th><th>Flux error</th><th>Recipe runtime (min)</th>"
               "<th>Description</th></tr>")
    g = lambda x, d=4: "–" if x is None else f"{x:.{d}g}"
    for row in rows:
        for c in row["cases"]:
            link = c.get("evidence_file")
            notes = "<br>".join(esc(n) for n in c.get("notes", []))
            details = (f"<details><summary>evidence</summary>{notes or 'no pipeline log lines'}"
                       + (f"<br><a href='{esc(link)}'>{esc(link)}</a>" if link else "") + "</details>"
                       if notes or link else "")
            D = c.get("D")
            group = (f"{esc(name(c['group']))}" + (f"<br>{esc(name(c['subgroup']))}" if c.get("subgroup") else "")
                     + f"<br><small>{esc(c.get('group_reason') or '')}</small>")
            run_cell = badge(c["application"]) + (f"<br><small>{esc(name(c['blocked_reason']))}</small>"
                                                  if c.get("blocked_reason") else "")
            rec_note = f"<br><small>{esc(c['recovery_reason'])}</small>" if c.get("recovery_reason") else ""
            image_note = (f"<br><small>{esc(c['image_reason'])}</small>" if c.get("image_reason") else
                          f"<br><small>r_RMS {c['r_rms']:+.3f}<br>r_SNR {c['r_snr']:+.3f}</small>"
                          if c.get("r_rms") is not None and c.get("r_snr") is not None else "")
            attrs = dict(run=row["run_id"], config=row["config"], group=c["group"], subgroup=c.get("subgroup") or "",
                         result=c["result"], recovery=c["recovery"], image=c.get("image"), application=c["application"],
                         reason=c.get("blocked_reason") or "", id=c["id"])
            out.append(
                "<tr " + " ".join(f"data-{k}='{esc(str(v))}'" for k, v in attrs.items())
                + f"{' class=old' if c.get('superseded') else ''}><td>{esc(row['config'])}</td>"
                f"<td>{esc(c['label'])}<br><small>{c['case']}</small></td><td>{corruption_cell(c)}</td>"
                f"<td>{group}</td><td>{badge(c['result'])}</td><td>{badge(c['recovery'])}{rec_note}</td>"
                f"<td class=n>{progress_text(c)}</td>"
                f"<td>{badge(c.get('image'))}{image_note}</td><td>{run_cell}</td><td class=n>{flags_text(c)}</td>"
                f"<td class=n>{f(c.get('eC_before'))} → {f(c.get('eC_after'))}<br>change {f(c.get('change'))}</td>"
                f"<td class=n>{f(c.get('reference'))}<br>D {f(D, 4)}<br>remaining {f(c.get('remaining'))}"
                f"<br><small>{esc(c.get('reference_id') or c.get('reference_reason') or '–')}</small></td>"
                f"{image_cell(c, 'before')}{image_cell(c, 'after')}"
                f"<td class=n>{g(c.get('rms_before'))} → {g(c.get('rms_after'))}<br><small>r_RMS {f(c.get('r_rms'))}</small></td>"
                f"<td class=n>{g(c.get('snr_before'))} → {g(c.get('snr_after'))}<br><small>r_SNR {f(c.get('r_snr'))}</small></td>"
                f"<td class=n>{f(c.get('flux_before'))} → {f(c.get('flux_after'))}</td>"
                f"<td class=n>{f(c['seconds'] / 60 if c.get('seconds') is not None else None, 1)}</td>"
                f"<td>{esc(c['description'])}{details}</td></tr>")
    out.append("</table></div><script>"
               "const sel=[...document.querySelectorAll('select[data-key]')],rows=[...document.querySelectorAll("
               "'#cases tr[data-id]')];"
               "function apply(){let n=0;for(const tr of rows){const ok=sel.every(s=>!s.value||tr.dataset[s.dataset.key]"
               "===s.value);tr.style.display=ok?'':'none';n+=ok}"
               "document.getElementById('count').textContent=n+' / '+rows.length+' cases';"
               "document.getElementById('active').textContent=sel.filter(s=>s.value).map(s=>"
               "s.dataset.key+'='+s.value).join(', ')}"
               "function setFilter(f){for(const s of sel){const v=f[s.dataset.key]||'';if(v&&![...s.options]"
               ".some(o=>o.value===v))s.add(new Option(v,v));s.value=v}apply();document.getElementById('cases')"
               ".scrollIntoView()}"
               "for(const s of sel)s.onchange=apply;document.getElementById('reset').onclick=()=>setFilter({});"
               "for(const b of document.querySelectorAll('[data-filter]')){const go=()=>setFilter(JSON.parse(b.dataset.filter));"
               "b.onclick=go;b.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();go()}}}"
               "apply()</script>")
    (output / filename).write_text("\n".join(out))


def build(runs, output, filename="comparison.html", eps_rms=EPSILON_RMS, eps_snr=EPSILON_SNR,
          tol_change=TOL_CHANGE, tol_ref=TOL_REFERENCE, boots=PAIR_BOOTS):
    eps_rms, eps_snr = check_tolerance("epsilon_rms", eps_rms), check_tolerance("epsilon_snr", eps_snr)
    tol_change, tol_ref = check_tolerance("tol_change", tol_change), check_tolerance("tol_ref", tol_ref)
    rows = [row for run in runs for row in load(run, tol_change, tol_ref)]
    rows.sort(key=lambda r: r["key"])
    paths_of = {}
    for row in rows:                        # identity = absolute run path; file names stay readable when unique
        paths_of.setdefault(row["run"], set()).add(row["run_id"])
    for row in rows:
        if len(paths_of[row["run"]]) > 1:
            row["tag"] = f"{row['run']}-{hashlib.sha256(row['run_id'].encode()).hexdigest()[:8]}"
    output.mkdir(parents=True, exist_ok=True)
    add_image_metrics(rows, output / "image_metrics", eps_rms, eps_snr)
    thresholds = dict(tol_change=tol_change, tol_reference=tol_ref, epsilon_rms=eps_rms, epsilon_snr=eps_snr)
    for row in rows:      # retained evidence per case (after the image metrics), linked from Description
        for c in row["cases"]:
            if "evidence" in c:
                c["evidence_file"] = f"descriptions/{row['tag']}__{c['case']}__{safe(row['recipe'])}.json"
                write_json(output / c["evidence_file"], dict(
                    run=row["run"], run_path=row["run_id"], configuration=row["config"], case=c["case"], label=c["label"],
                    description=c["description"], v5_version=V5_VERSION, thresholds=thresholds,
                    v5={k: c.get(k) for k in V5_FIELDS},
                    legacy_v3=dict(c["legacy"], criteria_version=CRITERIA_VERSION), **c.pop("evidence")))

    images = output / "images"
    images.mkdir(exist_ok=True)
    rendered = reused = 0
    for row in rows:                        # before/after CLEAN thumbnails, one shared color scale per case
        for c in row["cases"]:
            before, after = c.pop("clean_before", None), c.pop("clean_after", None)
            if not (before and after):
                continue
            stem = f"images/{row['tag']}__{c['case']}__{safe(row['recipe'])}"
            pb, pa, scale = output / f"{stem}__before.png", output / f"{stem}__after.png", output / f"{stem}.json"
            newest = max(Path(before).stat().st_mtime, Path(after).stat().st_mtime)
            if pb.exists() and pa.exists() and scale.exists() and scale.stat().st_mtime >= newest:
                c["png_scale"] = json.loads(scale.read_text())
                reused += 1
            else:
                try:
                    c["png_scale"] = render_pair(before, after, pb, pa, c["label"])
                except Exception as exc:    # a broken FITS must not stop the report
                    print("IMAGE FAILED", c["case"], row["recipe"], exc)
                    continue
                scale.write_text(json.dumps(c["png_scale"]))
                rendered += 1
            c["before_png"], c["after_png"] = f"{stem}__before.png", f"{stem}__after.png"
    print(f"IMAGES rendered {rendered}, reused {reused}")
    summaries = [summarize(r) for r in rows]
    paired = autoflag_comparison(rows, boots)
    write_json(output / filename.replace(".html", ".json"), dict(paired_target_autoflag=paired,
        v5_version=V5_VERSION, thresholds=thresholds, image_metric_version=IMAGE_METRIC_VERSION,
        legacy_criteria_version=CRITERIA_VERSION, runs=[str(r.resolve()) for r in runs], summaries=summaries,
        cases={f"{r['run_id']} | {r['config']}": [{k: v for k, v in c.items() if k != "notes"} for c in r["cases"]]
               for r in rows}))
    write_report(output, summaries, rows, runs, filename, eps_rms, eps_snr, paired)
    print("REPORT", (output / filename).resolve())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="vla_pipeline_qa output folders")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--epsilon-rms", type=float, default=EPSILON_RMS,
                    help="relative RMS change tolerance of the Image dimension (default 0.05 = 5%%)")
    ap.add_argument("--epsilon-snr", type=float, default=EPSILON_SNR,
                    help="relative SNR change tolerance of the Image dimension (default 0.05 = 5%%)")
    args = ap.parse_args()
    build(args.runs, args.output, eps_rms=args.epsilon_rms, eps_snr=args.epsilon_snr)


if __name__ == "__main__":
    main()
