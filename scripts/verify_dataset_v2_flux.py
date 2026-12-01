"""Verify which flux rule every source of a dataset-v2 manifest was simulated with.

Two rules have been used for the simulated calibrator point source:

* **original flux**: the source's own measured flux, either the total CLEAN-model flux from
  imaging the original observation (``original_clean``) or the flux the NRAO calibration
  pipeline set for that calibrator (``nrao_pipeline``);
* **old matched SNR**: the flux in the 2026-09-09 thermal run's ``<id>_matched_snr.ms``,
  chosen so the simulation reproduces the original image's dynamic range.

For each source this reads the dataset plan, re-reads the independent source of each candidate
flux, and checks the flux actually present in the retained noiseless reference:

* ``record_flux_jy``: component flux written into the noiseless reference MS;
* ``vis_rms_amp_jy``: RMS |V| measured from that MS's DATA column at preparation
  (``V_L2 / sqrt(valid_sample_count)``); for a phase-centre point source this equals the flux;
* ``recovered_clean_flux_jy``: CLEAN model flux recovered from the noiseless image (info only).

A source passes when all of these agree with the planned flux and the planned flux equals the
source's original (CLEAN or NRAO) flux. Matching the old matched-SNR flux instead is reported
as ``MATCHED_SNR``. Every case of a source has the same sky flux (the cases only add gain
errors and noise), so per-case distributions are the per-source ones weighted by cases.

    bin/run ml python scripts/verify_dataset_v2_flux.py --output runs/<fresh-dir> \
        [--manifest runs/dataset-v2-220-{train,val,test}/manifest.json ...]

Writes sources.csv, summary.json, flux_distribution.png and report.html; exits 1 on any failure.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFESTS = [f"runs/dataset-v2-220-{s}/manifest.json" for s in ("train", "val", "test")]
RTOL_META = 1e-6   # JSON floats copied between files
RTOL_VIS = 1e-4    # float32 visibilities summed in float64
MATCH_TOL = 1e-3   # "equals" when comparing to an independently stored candidate flux


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b, rtol):
    return a is not None and b is not None and math.isclose(a, b, rel_tol=rtol)


def resolve(base, value):
    p = Path(value)
    return p if p.is_absolute() else base / p


def thermal_entries(thermal_dir, cache={}):
    if thermal_dir not in cache:
        cache[thermal_dir] = {e["id"]: e for e in load(thermal_dir / "report.json")["samples"]}
    return cache[thermal_dir]


def check_source(split, part, run_dir, prepared, cases):
    sid = prepared["id"]
    spec = prepared["flux_spec"]
    flux = float(spec["flux_jy"])
    thermal_dir = Path(prepared["parent_ms"]).parents[2]
    entry = thermal_entries(thermal_dir)[sid]
    row = dict(split=split, part=part, source=sid, cases=cases, flux_policy=spec["flux_policy"],
               flux_method=spec.get("flux_method", "original_clean"), planned_flux_jy=flux,
               nominal_source_snr=prepared["nominal_source_snr"], thermal_run=thermal_dir.name)
    problems = []

    # Candidate 1: original-observation CLEAN model flux (always re-read from its QA file).
    qa_path = spec.get("original_qa") or thermal_dir / sid / "original" / "default_imaging" / "qa.json"
    qa_path = Path(qa_path)
    if qa_path.is_file():
        if spec.get("original_qa_sha256") and sha(qa_path) != spec["original_qa_sha256"]:
            problems.append("original QA changed since planning")
        row["original_clean_flux_jy"] = float(load(qa_path)["tclean_summary"]["final_model_flux_jy"])
    # Candidate 2: NRAO pipeline flux recorded by the thermal run's flux decision.
    decision = entry.get("flux_decision")
    if decision and decision.get("method") == "nrao_pipeline":
        row["nrao_flux_jy"] = float(decision["flux_jy"])
    # Candidate 3: the old matched-SNR simulation flux (legacy thermal run only).
    sim_meta = resolve(thermal_dir, entry["simulation_metadata"])
    if "matched_snr" in sim_meta.name:
        row["matched_snr_flux_jy"] = float(load(sim_meta)["components"][0]["flux"][0])

    # What was actually simulated (retained noiseless reference + preparation-time DATA norms).
    if [float(c["flux"][0]) for c in spec["sky"]] != [flux]:
        problems.append("plan sky flux != planned flux")
    record = load(run_dir / "sources" / sid / "recovery" / "noiseless" / "record.json")
    row["record_flux_jy"] = float(record["components"][0]["flux"][0])
    row["recovered_clean_flux_jy"] = float(record["convergence"]["final_model_flux_jy"])
    norm = next(iter(prepared["norms"].values()))
    row["vis_rms_amp_jy"] = norm["V_L2"] / math.sqrt(norm["valid_sample_count"])
    if not close(row["record_flux_jy"], flux, RTOL_META):
        problems.append("noiseless reference flux != planned flux")
    if not close(row["vis_rms_amp_jy"], flux, RTOL_VIS):
        problems.append(f"measured RMS |V| {row['vis_rms_amp_jy']:.6g} != planned flux")

    # Classify the rule.
    if row["flux_method"] == "nrao_pipeline":
        rule = "NRAO_PIPELINE" if close(row.get("nrao_flux_jy"), flux, MATCH_TOL) else None
    else:
        rule = "ORIGINAL_CLEAN" if close(row.get("original_clean_flux_jy"), flux, MATCH_TOL) else None
    if rule is None and close(row.get("matched_snr_flux_jy"), flux, MATCH_TOL):
        rule = "MATCHED_SNR"
    row["rule"] = rule or "UNKNOWN"
    if row["rule"] not in ("ORIGINAL_CLEAN", "NRAO_PIPELINE"):
        problems.append(f"flux follows rule {row['rule']}")
    if "matched_snr_flux_jy" in row:
        row["planned_over_matched_snr"] = flux / row["matched_snr_flux_jy"]
    row["ok"] = not problems
    row["problems"] = "; ".join(problems)
    return row


def collect(manifests):
    rows = []
    for m in manifests:
        manifest = load(m)
        for part in manifest["parts"]:
            run_dir = ROOT / part["run"]
            plan = load(run_dir / "plan.json")
            cases = {sp["source"]: len(sp["cases"]) for sp in plan["source_plans"]}
            for prepared in plan["prepared_sources"]:
                rows.append(check_source(manifest["split"], part["tag"], run_dir, prepared,
                                         cases[prepared["id"]]))
            if sum(cases.values()) != part["kept"]:
                raise ValueError(f"{part['run']}: plan cases {sum(cases.values())} != manifest rows {part['kept']}")
        if sum(r["cases"] for r in rows if r["split"] == manifest["split"]) != manifest["rows"]:
            raise ValueError(f"{m}: case count mismatch")
    return rows


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = [("ORIGINAL_CLEAN", "v2", "original CLEAN (v2 sources)"),
              ("ORIGINAL_CLEAN", None, "original CLEAN (ext62/small28 fallback)"),
              ("NRAO_PIPELINE", None, "NRAO pipeline (ext62/small28)")]
    def members(rule, part):
        return [r for r in rows if r["rule"] == rule and ((r["part"] == "v2") == (part == "v2"))]
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    flux = np.array([r["planned_flux_jy"] for r in rows])
    bins = np.linspace(0, flux.max() * 1.02, 45)
    data = [[r["planned_flux_jy"] for r in members(rule, part)] for rule, part, _ in groups]
    labels = [f"{label} (n={len(d)})" for (_, _, label), d in zip(groups, data)]
    ax[0].hist(data, bins=bins, stacked=True, label=labels)
    other = [r["planned_flux_jy"] for r in rows if r["rule"] not in ("ORIGINAL_CLEAN", "NRAO_PIPELINE")]
    if other:
        ax[0].hist(other, bins=bins, histtype="step", color="k", lw=2, label=f"other rule (n={len(other)})")
    ax[0].set(xlabel="simulated point-source flux [Jy]", ylabel="sources (×85 cases each)",
              title=f"Flux distribution, {len(rows)} sources")
    ax[0].legend(fontsize=8)

    legacy = [r for r in rows if "matched_snr_flux_jy" in r]
    ax[1].scatter([r["original_clean_flux_jy"] for r in legacy], [r["planned_flux_jy"] for r in legacy],
                  s=14, label="vs original CLEAN flux")
    ax[1].scatter([r["matched_snr_flux_jy"] for r in legacy], [r["planned_flux_jy"] for r in legacy],
                  s=14, marker="x", label="vs old matched-SNR flux")
    lim = [0, 1.05 * max([flux.max()] + [r["matched_snr_flux_jy"] for r in legacy])]
    ax[1].plot(lim, lim, "k--", lw=1)
    ax[1].set(xlim=lim, ylim=lim, xlabel="candidate flux [Jy]",
              ylabel="simulated flux [Jy]", title=f"v2 sources (n={len(legacy)}): which rule?")
    ax[1].legend(fontsize=8)

    x = np.array([r["planned_flux_jy"] for r in rows])
    ax[2].scatter(x, [r["vis_rms_amp_jy"] / r["planned_flux_jy"] - 1 for r in rows], s=12,
                  label="measured RMS |V| (noiseless MS)")
    ax[2].scatter(x, [r["recovered_clean_flux_jy"] / r["planned_flux_jy"] - 1 for r in rows], s=12,
                  marker="x", label="CLEAN-recovered flux (noiseless image)")
    ax[2].axhline(0, color="k", lw=1)
    ax[2].set(xlabel="planned flux [Jy]", ylabel="relative difference",
              title="Simulated data vs planned flux")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def summarize(rows):
    flux = np.array([r["planned_flux_jy"] for r in rows])
    weights = np.array([r["cases"] for r in rows])
    by = Counter((r["split"], r["part"], r["rule"]) for r in rows)
    legacy = [r["planned_over_matched_snr"] for r in rows if "planned_over_matched_snr" in r]
    return dict(
        sources=len(rows), cases=int(weights.sum()), failures=sum(not r["ok"] for r in rows),
        rules=dict(Counter(r["rule"] for r in rows)),
        sources_by_split_part_rule=[dict(split=s, part=p, rule=k, sources=n) for (s, p, k), n in sorted(by.items())],
        flux_jy=dict(min=float(flux.min()), median=float(np.median(flux)), max=float(flux.max()),
                     p05=float(np.percentile(flux, 5)), p95=float(np.percentile(flux, 95))),
        case_weighted_median_flux_jy=float(np.median(np.repeat(flux, weights))),
        v2_planned_over_old_matched_snr=dict(n=len(legacy), min=min(legacy), median=float(np.median(legacy)),
                                             max=max(legacy)) if legacy else None,
        max_rel_vis_rms_error=max(abs(r["vis_rms_amp_jy"] / r["planned_flux_jy"] - 1) for r in rows),
    )


def report(out, summary, rows, manifests):
    fails = [r for r in rows if not r["ok"]]
    table = "".join(f"<tr><td>{html.escape(d['split'])}</td><td>{html.escape(d['part'])}</td>"
                    f"<td>{html.escape(d['rule'])}</td><td>{d['sources']}</td></tr>"
                    for d in summary["sources_by_split_part_rule"])
    fail_html = ("<p><b>All sources pass.</b></p>" if not fails else
                 "<ul>" + "".join(f"<li>{html.escape(r['split'])}/{html.escape(r['part'])} "
                                  f"{html.escape(r['source'])}: {html.escape(r['problems'])}</li>" for r in fails) + "</ul>")
    f = summary["flux_jy"]
    m = summary["v2_planned_over_old_matched_snr"]
    (out / "report.html").write_text(f"""<!doctype html><html><head><meta charset="utf-8">
<title>Dataset v2 flux rule check</title></head><body style="font-family:sans-serif;max-width:1200px;margin:auto">
<h1>Dataset v2 flux rule check</h1>
<p>Manifests: {', '.join(html.escape(str(x)) for x in manifests)}</p>
<p>{summary['sources']} sources, {summary['cases']} cases. Rules: {html.escape(json.dumps(summary['rules']))}.
Failures: {summary['failures']}. Flux [Jy]: min {f['min']:.4g}, 5% {f['p05']:.4g}, median {f['median']:.4g},
95% {f['p95']:.4g}, max {f['max']:.4g}. Largest relative difference between measured RMS |V| of the
noiseless MS and the planned flux: {summary['max_rel_vis_rms_error']:.2e}.</p>
{f"<p>v2 sources: simulated flux / old matched-SNR flux ranges {m['min']:.3g} to {m['max']:.3g} (median {m['median']:.3g}).</p>" if m else ""}
{fail_html}
<img src="flux_distribution.png" style="width:100%">
<table border="1" cellpadding="4" style="border-collapse:collapse"><tr><th>split</th><th>part</th><th>rule</th><th>sources</th></tr>{table}</table>
<p>Per-source values: <a href="sources.csv">sources.csv</a>. Script: scripts/verify_dataset_v2_flux.py.</p>
</body></html>""")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", nargs="+", default=DEFAULT_MANIFESTS)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    rows = collect([ROOT / m for m in args.manifest])
    args.output.mkdir(parents=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(args.output / "sources.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    plot(rows, args.output / "flux_distribution.png")
    report(args.output, summary, rows, args.manifest)
    print(json.dumps({k: summary[k] for k in ("sources", "cases", "failures", "rules", "flux_jy",
                                              "v2_planned_over_old_matched_snr", "max_rel_vis_rms_error")}, indent=2))
    for r in rows:
        if not r["ok"]:
            print("FAIL", r["split"], r["part"], r["source"], r["problems"])
    print("wrote", args.output)
    return 1 if summary["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
