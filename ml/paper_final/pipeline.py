"""§4: the frozen model after target self-calibration (Table 4, Figure 4, coverage, v5.1 export).

One row per planned case of the QA run and recipe. Inputs of a scored after image:
  * reused  — the QA run recorded an unchanged input and reused its evaluation (before eC == after eC == archived):
              the case's original 99 test inputs;
  * changed — the PICK4 columns are extracted from the measured after products (cases/<case>/<label>/record.json,
              paths relative to the QA run; reference masks relative to the source run) with the unchanged extractors,
              through a "shadow" dataset folder whose cases point at those products. The extractors recompute eC from
              the after CLEAN planes and assert it equals the recorded after eC, the scoring cross-check.
Nothing else is substituted: no before image, no 22-input padding. Rows without inputs keep their exclusion reason.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from ml import feature_catalogue as fc
from ml import image_feature_experiment as ife
from scripts.preprocessing.schema import atomic_write_json

RECIPE = "B:phase_amp:flagging_on"
PRODUCTS = ("dirty", "clean", "residual", "psf", "model")
SHADOW_SPLIT = "after"
EXCLUDED_FIELD = "2009+724"


def _same(a, b):
    return Path(a).resolve() == Path(b).resolve()


def rows(run, recipe, test_manifest):
    """One record per planned case of `recipe` in QA run `run`, joined to the original test row ID."""
    from scripts.vla_pipeline_qa import safe
    from scripts.vla_pipeline_qa_compare import load
    run = Path(run).resolve()
    configs = [c for c in load(run) if c["recipe"] == recipe]
    if len(configs) != 1:
        raise SystemExit(f"{run}: {len(configs)} configurations with recipe {recipe!r}")
    parts = fc.part_runs(test_manifest)
    out = []
    for c in configs[0]["cases"]:
        tag = next((t for t, r in parts if _same(ife._resolve(r), c["part"])), None)
        rec = dict(case=c["case"], row_id=f"{tag}/{c['label']}" if tag else None, part=tag, source=c["source"],
                   mask=c["mask"], application=c["application"], recovery=c["recovery"], result=c["result"],
                   group=c["group"], subgroup=c.get("subgroup"), reference=c.get("reference"),
                   eC_before=c.get("eC_archived"), eC_after=c.get("eC_after"),
                   reused=bool(c.get("evaluation_reused")), source_run=str(c["part"]), status=None, reason=None,
                   missing_products=[], record=None, accounting=accounting(c))
        if tag is None:
            rec.update(status="excluded", reason="source run is not a part of the test manifest")
        else:
            path = run / "results" / f"{c['case']}__{safe(recipe)}.json"
            ev = (json.loads(path.read_text()).get("evaluation") or {}) if path.exists() else {}
            classify(rec, ev, run / "cases" / c["case"] / safe(recipe), run)
        out.append(rec)
    return out


def classify(rec, ev, cell, run):
    """Status of one row: reused | changed (after products present) | excluded, with the exact reason."""
    if ev.get("status") != "measured" or rec["eC_after"] is None:
        rec.update(status="excluded", reason=f"no measured after eC ({ev.get('status') or 'no result record'})")
        return
    if ev.get("evaluation_reused"):
        before, after = (ev.get("before") or {}).get("eC"), (ev.get("after") or {}).get("eC")
        if before is None or before != after or before != rec["eC_before"]:
            rec.update(status="excluded", reason="reused evaluation without identical before/after/archived eC")
        else:
            rec.update(status="reused", reason=ev.get("reason"))
        return
    record_path = cell / "record.json"
    if not record_path.exists():
        rec.update(status="excluded", reason="changed case: after record.json missing",
                   missing_products=[str(record_path)])
        return
    record = json.loads(record_path.read_text())
    products = record.get("products") or {}
    missing = [str(run / products[k]) if k in products else f"{cell}/<{k} not recorded>" for k in PRODUCTS
               if k not in products or not (run / products[k]).exists()]
    if missing:
        rec.update(status="excluded", reason="changed case: after products missing", missing_products=missing)
        return
    after = ev.get("after") or {}
    if after.get("X") is None or ev.get("feature_names") is None:
        rec.update(status="excluded", reason="changed case: stored after base features missing")
        return
    rec.update(status="changed", record=dict(products={k: str((run / v).resolve()) for k, v in products.items()},
                                             X=after["X"], names=ev["feature_names"], eD=after.get("eD")))


def accounting(c):
    """v5.1 accounting fields kept distinct (recovery precedence is scripts.vla_pipeline_qa.recovery_outcome)."""
    rec = (c.get("evidence") or {}).get("recipe_record") or {}
    stages = rec.get("flag_stages") or []
    template = next((s for s in stages if s.get("stage") == "hifv_flagtargetsdata"), None)
    flags = c.get("flags") or {}
    notes = c.get("notes") or rec.get("pipeline_notes") or []
    return dict(
        group=c.get("group"), subgroup=c.get("subgroup"), application=c.get("application"),
        blocked_reason=c.get("blocked_reason"), recovery=c.get("recovery"), result=c.get("result"),
        reference=c.get("reference"), remaining=c.get("remaining"), change=c.get("change"),
        no_template=bool(template and "no template file" in str(template.get("reason", ""))),
        template_stage=None if template is None else dict(status=template.get("status"), added=template.get("added"),
                                                          reason=template.get("reason")),
        gain_application_flags=flags.get("selfcal_new"), gain_application_flag_status=flags.get("selfcal_status"),
        rfi_flags=flags.get("autoflag_new"), rfi_pass=flags.get("target_autoflag"),
        native_qa_score=rec.get("qa_score", "unavailable (not recorded)"),
        warnings=[n for n in notes if "QA execution failed" in n or "Template generation failed" in n])


def check_precedence(rows_, tol=None):
    """Improvement expected rows whose measured after eC reaches reference + tol must be Solved (v5.1)."""
    from scripts.vla_pipeline_qa import ROUNDOFF, TOL_REFERENCE
    tol = TOL_REFERENCE if tol is None else tol
    bad = [r["case"] for r in rows_ if r["group"] == "improvement_expected" and r["eC_after"] is not None
           and r["reference"] is not None and r["eC_after"] <= r["reference"] + tol + ROUNDOFF
           and r["recovery"] != "solved"]
    return dict(checked=sum(r["group"] == "improvement_expected" for r in rows_), violations=bad)


def coverage(rows_):
    """Counts by status and reason, and by source, mask, outcome and status."""
    out = dict(planned=len(rows_), measured=sum(r["eC_after"] is not None for r in rows_),
               by_status=dict(Counter(r["status"] for r in rows_)),
               by_reason=dict(Counter(r["reason"] for r in rows_ if r["status"] == "excluded")),
               missing_products=sorted({p for r in rows_ for p in r["missing_products"]}))
    for key in ("source", "mask", "recovery", "application"):
        out[f"by_{key}"] = {str(k): dict(Counter(r["status"] for r in rows_ if r[key] == k))
                            for k in sorted({r[key] for r in rows_}, key=str)}
    return out


# ---------------------------------------------------------------- shadow dataset of changed after images

def write_shadow(folder, changed, source_plans):
    """plan.json, after.npz and cases/<case>/case.json for the changed rows; product paths are absolute. Labels other
    than eC and eD are placeholders (never scored): o = 0, d = NaN, p = 0, pi = 1, b from the mask."""
    from scripts.dataset_v2_matched_extract import FEATURES
    folder.mkdir(parents=True, exist_ok=True)
    prepared = {}
    for r in changed:
        if list(r["record"]["names"]) != list(FEATURES):
            raise ValueError(f"{r['case']}: stored after features are not the 22 FEATURES")
        p = source_plans[r["case"]]
        prepared[p["id"]] = dict(p, reference_masks=str((Path(r["source_run"]) / p["reference_masks"]).resolve()))
        case_dir = folder / "cases" / r["case"]
        case_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(case_dir / "case.json", dict(products=r["record"]["products"], eC=r["eC_after"],
                                                       shadow_of=r["row_id"]))
    plan = dict(split=SHADOW_SPLIT, prepared_sources=list(prepared.values()),
                note="shadow of QA after products for feature extraction only (ml.paper_final.pipeline)")
    atomic_write_json(folder / "plan.json", plan)
    n = len(changed)
    mask = np.asarray([r["mask"] for r in changed], int)
    np.savez(folder / f"{SHADOW_SPLIT}.npz", case_ids=np.asarray([r["case"] for r in changed]),
             row_ids=np.asarray([r["row_id"].split("/", 1)[1] for r in changed]),
             source_ids=np.asarray([source_plans[r["case"]]["id"] for r in changed]),
             X=np.asarray([[np.nan if v is None else v for v in r["record"]["X"]] for r in changed], float),
             feature_names=np.asarray(FEATURES), eC=np.asarray([r["eC_after"] for r in changed], float),
             eD=np.asarray([np.nan if r["record"]["eD"] is None else r["record"]["eD"] for r in changed], float),
             mask=mask, b=((mask[:, None] >> np.arange(3)) & 1).astype(float), o=np.zeros((n, 3)),
             pi=np.ones((n, 3)), d=np.full((n, 3), np.nan), p=np.zeros((n, 3)))
    return folder


def prepared_of(rows_, qa_run):
    """{case: prepared_sources entry of its source run}."""
    from scripts.vla_pipeline_qa import source_paths
    p = json.loads((Path(qa_run) / "plan.json").read_text())
    return {r["case"]: source_paths(p, r["case"])[3] for r in rows_ if r["status"] == "changed"}


def extract(folder, kinds, jobs, runner=subprocess.run):
    """Run the unchanged extractors on the shadow folder; returns {kind: [("", folder, table)]}."""
    files = {}
    for k in kinds:
        out = folder / "tables" / f"{k}_{SHADOW_SPLIT}.npz"
        if not out.exists():
            cmd = [sys.executable, "-m", f"scripts.features.{fc.EXTRACTORS[k]}", "--run", str(folder), "--output",
                   str(out), "--jobs", str(jobs)]
            print("EXTRACT", " ".join(cmd), flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            runner(cmd, check=True)
        files[k] = [("", str(folder), str(out))]
    return files


def shadow_data(folder):
    from ml import multitask as mt
    return mt.load_split(folder, SHADOW_SPLIT, ife.FEATURE_VIEW, dirty=True)


def autoflag_sensitivity(on_run, autoflag_run, exclude=EXCLUDED_FIELD, boots=10000):
    """Paired autoflag on − off final eC from saved records, all pairs and without one field."""
    from scripts.vla_pipeline_qa_compare import autoflag_pairs, load, pair_records, pair_stats
    rows_ = load(Path(on_run).resolve()) + load(Path(autoflag_run).resolve())
    pairs, notes = autoflag_pairs(rows_)
    out = []
    for off_row, on_row in pairs:
        recs = pair_records(off_row, on_row)
        keep = [r for r in recs if exclude not in str(r["source"])]
        out.append(dict(recipe=on_row["recipe"], all=_brief(pair_stats(recs, boots)),
                        **{f"without_{exclude}": _brief(pair_stats(keep, boots))}))
    return dict(pairs=out, notes=notes)


def _brief(s):
    return dict(usable=s["accounting"]["usable"], mean=s["diff"]["mean"], lo=s["diff"]["lo"], hi=s["diff"]["hi"],
                sources=s["diff"]["sources"])


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
