"""Screening between steps 1-2 and step 3 (docs/feature_selection_plan.md §7): which candidate units Optuna searches.

  python -m ml.feature_screen --boruta ml/runs/feature-selection-v220/boruta --loo ml/runs/feature-selection-v220/loo \
      --output ml/runs/feature-selection-v220/screen.json

  drop       Boruta-rejected (rejected by the test for EVERY output; unresolved is not rejected) AND leave-one-out
             neutral or harmful, AND not in a correlated cluster whose joint removal is needed or a trade-off
  force in   leave-one-out needed: present in every Optuna trial, not searched
  search     everything else (including harmful units that Boruta kept)
config "screen_override" ({unit: drop|force|search}) wins over the rule and is listed. Writes screen.json and a one-page
screen.html next to it. Both inputs must come from the same config units (checked).
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

from ml import feature_catalogue as fc
from ml import fft_ablation_report as rep
from ml import image_feature_experiment as ife
from scripts.preprocessing.schema import atomic_write_json

WARN_SEARCH = 25


def boruta_label(boruta, u):
    """kept (confirmed/tentative for some output), rejected (rejected by the test for EVERY output), undecided
    (otherwise: unresolved somewhere and never kept), untested (all columns held by a fixed unit)."""
    if u not in boruta["kept"]:
        return "untested"
    if boruta["kept"][u]:
        return "kept"
    return "rejected" if boruta["rejected_all"][u] else "undecided"


def screen(boruta, loo, fixed, candidates, overrides):
    """{unit: dict(decision, reason)} and the lists. boruta: boruta.json; loo: loo.json. A unit in a cluster whose
    joint removal is needed (or a trade-off) is never dropped: one-at-a-time removal cannot show what correlated units
    carry together."""
    protected = {}
    for cid, c in loo.get("clusters_removed", {}).items():
        if c["label"] in ("needed", "trade-off"):
            for u in c["units"]:
                protected[u] = f"{cid} removal {c['label']}"
    out = {}
    for u in candidates:
        b = boruta_label(boruta, u)
        lab = loo["units"].get(u, {}).get("label", "missing")
        if lab == "needed":
            d, why = "force", "leave-one-out: needed"
        elif b == "rejected" and lab in ("neutral", "harmful") and u not in protected:
            d, why = "drop", f"Boruta rejected by every output and leave-one-out {lab}"
        else:
            d, why = "search", f"Boruta {b}, leave-one-out {lab}" + (f"; protected: {protected[u]}" if u in protected else "")
        if u in overrides:
            if overrides[u] not in ("drop", "force", "search"):
                raise ValueError(f"screen_override {u}: {overrides[u]!r} (drop, force or search)")
            if overrides[u] != d:
                why = f"OVERRIDE ({overrides[u]}; rule said {d}: {why})"
                d = overrides[u]
        out[u] = dict(decision=d, reason=why, boruta=b, loo=lab)
    lists = {k: [u for u in candidates if out[u]["decision"] == k] for k in ("drop", "force", "search")}
    return out, lists


def run(a):
    cfg = fc.load_config(a.config)
    boruta = json.loads((ife._resolve(a.boruta) / "boruta.json").read_text())
    loo = json.loads((ife._resolve(a.loo) / "loo.json").read_text())
    if boruta["candidates"] != loo["candidates"] or boruta["fixed"] != loo["fixed"]:
        raise SystemExit("Boruta and leave-one-out were run on different fixed/candidate units")
    unknown = [u for u in cfg.get("screen_override", {}) if u not in loo["candidates"]]
    if unknown:
        raise SystemExit(f"screen_override names units that are not candidates: {unknown}")
    per, lists = screen(boruta, loo, loo["fixed"], loo["candidates"], cfg.get("screen_override", {}))
    warn = (f"{len(lists['search'])} search units: {cfg['optuna']['trials']} trials cover 2^{len(lists['search'])} "
            "subsets thinly; consider merging a correlated cluster (split_columns off) or raising optuna.trials"
            if len(lists["search"]) > WARN_SEARCH else None)
    out = dict(fixed=loo["fixed"], forced=lists["force"], search=lists["search"], dropped=lists["drop"], units=per,
               overrides=cfg.get("screen_override", {}), warning=warn, boruta=str(a.boruta), loo=str(a.loo),
               config=cfg["path"], rule="drop = Boruta-rejected by every output AND leave-one-out neutral/harmful AND not in a cluster whose "
                                        "joint removal is needed/trade-off; force = "
                                        "leave-one-out needed; search = the rest")
    path = ife._resolve(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, out)
    rows = [[f"<code>{html.escape(u)}</code>", html.escape(p["boruta"]), html.escape(p["loo"]),
             f"<b>{p['decision']}</b>", html.escape(p["reason"])] for u, p in per.items()]
    page = (f"<!doctype html><meta charset='utf-8'><title>Feature screen</title>{rep.CSS}"
            "<style>body{font:15px system-ui;max-width:1100px;margin:auto;padding:1.5rem}"
            "td,th{border:1px solid #ccd;padding:.3rem .6rem}table{border-collapse:collapse}</style>"
            f"<h1>Feature screen</h1><p>{html.escape(out['rule'])}. Fixed: {', '.join(out['fixed'])}. "
            f"Forced {len(lists['force'])}, search {len(lists['search'])}, dropped {len(lists['drop'])}.</p>"
            + (f"<p class='worse'>⚠ {html.escape(warn)}</p>" if warn else "")
            + rep.table(["Unit", "Boruta", "Leave-one-out", "Decision", "Reason"], rows, 1))
    Path(str(path.with_suffix("")) + ".html").write_text(page)
    print(json.dumps({k: out[k] for k in ("forced", "search", "dropped", "warning")}, indent=1))
    print("Screen:", path, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=fc.CONFIG)
    ap.add_argument("--boruta", required=True, help="ml.feature_boruta output folder")
    ap.add_argument("--loo", required=True, help="ml.feature_loo output folder")
    ap.add_argument("--output", required=True, help="screen.json path")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
