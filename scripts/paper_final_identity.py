"""Source identity records for the final evaluation (docs/paper_final_evaluation.md §1, step 2). CASA side.

For every template of the v220 source census (runs/v220-source-census/sources.json: template ID, split, collection and
extracted MS), read from the MS the observed field names and phase centres (FIELD PHASE_DIR) and the parent
observation (OBSERVATION PROJECT, TIME_RANGE, OBSERVER), and from extraction_metadata.json beside the MS any parent
execution ID. Nothing is grouped or judged here: ml.paper_final.identity groups shared fields and parent observations.

  bin/run casa scripts/paper_final_identity.py --census runs/v220-source-census \
      --output ml/runs/paper-final-v220/identity/identity.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Metadata keys that name the parent execution block, in order of preference (the first present is used).
EXECUTION_KEYS = ("execution_block_uid", "execblock_uid", "eb_uid", "execution_block", "execblock", "eb",
                  "sdm_name", "asdm_name", "asdm", "sdm", "uid", "archive_id", "obs_id")


def execution_id(metadata):
    """(key, value) of the first parent-execution key in the extraction metadata, or (None, None)."""
    for key in EXECUTION_KEYS:
        value = (metadata or {}).get(key)
        if isinstance(value, (str, int)) and str(value).strip():
            return key, str(value).strip()
    return None, None


def read_ms(ms):
    """Field names and phase centres (deg) and the OBSERVATION rows of one MS."""
    from casatools import table
    from scripts.source_identity import read_phase_centres
    tb = table()
    tb.open(str(Path(ms) / "OBSERVATION"))
    try:
        obs = [dict(project=str(tb.getcell("PROJECT", i)), observer=str(tb.getcell("OBSERVER", i)),
                    telescope=str(tb.getcell("TELESCOPE_NAME", i)),
                    time_range_s=[float(x) for x in tb.getcell("TIME_RANGE", i)]) for i in range(tb.nrows())]
    finally:
        tb.close()
    fields = [dict(name=n, ra_deg=ra, dec_deg=dec) for n, ra, dec in read_phase_centres(Path(ms))]
    return fields, obs


def records(census, reader=read_ms):
    out = []
    for s in json.loads((census / "sources.json").read_text()):
        ms = Path(s["ms"])
        meta_path = ms.parent / "extraction_metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else None
        key, value = execution_id(meta)
        rec = dict(id=s["id"], split=s["split"], part=s["part"], ms=str(ms), extraction_metadata=str(meta_path)
                   if meta is not None else None, metadata=meta, execution_key=key, execution_id=value)
        try:
            rec["fields"], rec["observations"] = reader(ms)
        except Exception as exc:                                  # recorded, never guessed
            rec.update(fields=None, observations=None, error=f"{type(exc).__name__}: {exc}")
        if rec.get("fields") and any(not math.isfinite(f["ra_deg"]) for f in rec["fields"]):
            rec["error"] = "nonfinite phase centre"
        out.append(rec)
        print("IDENTITY", rec["id"], rec["split"], [f["name"] for f in rec.get("fields") or []], value or "-",
              rec.get("error", ""), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--census", type=Path, default=Path("runs/v220-source-census"))
    ap.add_argument("--output", type=Path, default=Path("ml/runs/paper-final-v220/identity/identity.json"))
    a = ap.parse_args(argv)
    census = a.census if a.census.is_absolute() else ROOT / a.census
    output = a.output if a.output.is_absolute() else ROOT / a.output
    output.parent.mkdir(parents=True, exist_ok=True)
    recs = records(census)
    output.write_text(json.dumps(dict(census=str(census), sources=recs), indent=1))
    print(f"wrote {output} ({len(recs)} sources, {sum('error' in r for r in recs)} unreadable)")


if __name__ in {"__main__", "<run_path>"}:
    main()
