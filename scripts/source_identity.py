"""Check that each extracted MS observes the calibrator its source ID names.

The ID comes from the folder name (``<id>/<id>/<id>.ms``); nothing else in the pipeline checks
that the field inside the MS is that calibrator (docs/CALIBRATOR_FIELD_MISMATCHES.md). This reads
the FIELD table's PHASE_DIR (the image centre) and requires it to lie within ``TOL_ARCSEC`` of
the ID's position in the VLA calibrator catalog. For a mismatch it names the nearest catalog
calibrator, i.e. what the MS actually holds.

    bin/run casa scripts/source_identity.py --ids-file ids.txt [--extracted-root DIR]

Exits 1 if any source fails. Needs casatools (CASA) to read the MS.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "collect" / "vla_calibrators_bands_v2.csv"
DEFAULT_EXTRACTED_ROOT = ROOT / "collect" / "extracted"
TOL_ARCSEC = 5.0  # same tolerance as the fetcher's extraction check

_RA = re.compile(r"^\s*(\d+)h(\d+)m([\d.]+)s\s*$")
_DEC = re.compile(r"^\s*([+-]?)(\d+)d(\d+)'([\d.]+)\"?\s*$")


def parse_ra(text: str) -> float:
    m = _RA.match(text)
    if not m:
        raise ValueError(f"bad RA {text!r}")
    h, mi, s = int(m[1]), int(m[2]), float(m[3])
    return 15.0 * (h + mi / 60 + s / 3600)


def parse_dec(text: str) -> float:
    m = _DEC.match(text)
    if not m:
        raise ValueError(f"bad Dec {text!r}")
    value = int(m[2]) + int(m[3]) / 60 + float(m[4]) / 3600
    return -value if m[1] == "-" else value


def load_catalog(path: Path = CATALOG) -> dict[str, tuple[float, float]]:
    """{calibrator id: (ra_deg, dec_deg)} from the J2000 rows (one per band; same position)."""
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["frame"] == "J2000" and row["name"] not in out:
                out[row["name"]] = (parse_ra(row["ra"]), parse_dec(row["dec"]))
    return out


def separation_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    h = math.sin((d2 - d1) / 2) ** 2 + math.cos(d1) * math.cos(d2) * math.sin((r2 - r1) / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(h)))) * 3600


def read_phase_centres(ms: Path) -> list[tuple[str, float, float]]:
    """[(field name, ra_deg, dec_deg)] from the MS FIELD table."""
    from casatools import table

    tb = table()
    tb.open(str(ms / "FIELD"))
    try:
        names = list(tb.getcol("NAME"))
        phase = tb.getcol("PHASE_DIR")  # (2, n_poly, n_field), radians
    finally:
        tb.close()
    return [(n, math.degrees(phase[0, 0, i]) % 360.0, math.degrees(phase[1, 0, i]))
            for i, n in enumerate(names)]


def nearest(catalog, ra, dec):
    return min(((separation_arcsec(ra, dec, *pos), name) for name, pos in catalog.items()),
               default=(math.inf, None))


def check_sources(ids, extracted_root=DEFAULT_EXTRACTED_ROOT, catalog=None,
                  reader=read_phase_centres, tol_arcsec=TOL_ARCSEC) -> list[dict]:
    """One result per ID: ok, reason, fields [(name, separation_arcsec)], nearest catalog match."""
    catalog = load_catalog() if catalog is None else catalog
    results = []
    for sid in ids:
        res = {"id": sid, "ok": False, "reason": "", "fields": [], "nearest": None}
        ms = Path(extracted_root) / sid / sid / f"{sid}.ms"
        if sid not in catalog:
            res["reason"] = "id not in calibrator catalog"
        elif not ms.is_dir():
            res["reason"] = f"no MS at {ms}"
        else:
            fields = reader(ms)
            ra0, dec0 = catalog[sid]
            seps = [(name, separation_arcsec(ra0, dec0, ra, dec)) for name, ra, dec in fields]
            res["fields"] = [(n, round(s, 3)) for n, s in seps]
            bad = [(n, ra, dec) for (n, ra, dec), (_, s) in zip(fields, seps) if s > tol_arcsec]
            if not fields:
                res["reason"] = "MS has no fields"
            elif bad:
                sep, name = nearest(catalog, bad[0][1], bad[0][2])
                res["nearest"] = (name, round(sep, 3))
                res["reason"] = (f"field {bad[0][0]} is {max(s for _, s in seps) / 3600:.3f} deg "
                                 f"from {sid}; nearest catalog source {name} ({sep:.2f} arcsec)")
            else:
                res["ok"] = True
        results.append(res)
    return results


def require_identities(ids, extracted_root=None, **kwargs) -> list[dict]:
    """Raise SystemExit listing every source whose MS is not the named calibrator."""
    results = check_sources(ids, extracted_root or DEFAULT_EXTRACTED_ROOT, **kwargs)
    failed = [r for r in results if not r["ok"]]
    for r in results:
        print(f"IDENTITY {r['id']}: {'OK' if r['ok'] else 'FAIL'} {r['fields']} {r['reason']}",
              flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} source(s) fail the identity check: "
                         + ", ".join(r["id"] for r in failed))
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", type=lambda s: [x.strip() for x in s.split(",") if x.strip()], default=[])
    p.add_argument("--ids-file", type=Path)
    p.add_argument("--extracted-root", type=Path, default=DEFAULT_EXTRACTED_ROOT)
    p.add_argument("--tol-arcsec", type=float, default=TOL_ARCSEC)
    a = p.parse_args(argv)
    ids = list(a.ids)
    if a.ids_file:
        ids += [l.split("#", 1)[0].strip() for l in a.ids_file.read_text().splitlines()]
    ids = sorted({i for i in ids if i})
    if not ids:
        p.error("no source IDs given")
    require_identities(ids, a.extracted_root, tol_arcsec=a.tol_arcsec)
    print(f"IDENTITY all {len(ids)} OK")


if __name__ in {"__main__", "<run_path>"}:
    main()
