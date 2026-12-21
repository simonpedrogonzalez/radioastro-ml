"""fig-snrcorr example: Gaussian noise and a one-antenna phase error with EQUAL ||Delta V / sigma||_2.

Spec: docs/paper_figures_sections_1_2.md, section 1. Template 1119-030, set up from the v220 training part that
holds it (runs/dataset-v2-matched-train), so imaging, flux, reference and noise seed are the dataset's (slot 0).
Delta V is measured against the same uncorrupted visibilities with the same thermal noise (regular = V + n):
phase  observed = g V + n          ->  Delta V = (g - 1) V   (gain only, before the noise)
noise  observed = V + a n          ->  Delta V = (a - 1) n,  so a = 1 + ||Delta V_phase / sigma|| / ||n / sigma||

Stages (ML = bin/run ml python, CASA = bin/run casa):
  ML:   python -m scripts.snrcorr_example --output OUT --setup --dataset runs/dataset-v2-matched-train
  ML:   python -m scripts.create_dataset_v2_matched --output OUT --config OUT/prepare_config.json --prepare
  CASA: scripts/snrcorr_example.py --output OUT --measure      -> OUT/measure.json (phase Delta V, ||n/sigma||, a)
  ML:   python -m scripts.snrcorr_example --output OUT --plan  -> control, phase, noise(a) cases
  ML:   python -m scripts.create_dataset_v2_matched --output OUT --execute
  CASA: scripts/snrcorr_example.py --output OUT --verify       -> OUT/verify.json (both Delta V re-measured on the
        rebuilt observed visibilities, hash-checked against the committed cases, and both e_C)
The dataset run is only read, for its configuration.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.create_dataset_v2 import file_sha  # noqa: E402
from scripts.dataset_v2 import canonical_case, stream_seed  # noqa: E402
from scripts.injection_bounds_report import digest  # noqa: E402
from scripts.preprocessing.schema import atomic_write_json  # noqa: E402

SOURCE = "1119-030"
ANTENNA = 7          # ea09, the larger-contribution antenna of the parametrization run
PHI = -90.0
SLOT = 0
TOLERANCE = 1e-3     # the two ||Delta V / sigma|| must agree to 0.1 %


def setup(output, dataset):
    output, dataset = output.resolve(), dataset.resolve()
    plan = json.loads((dataset / "plan.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / "prepare_config.json", dict(plan["configuration"], source_ids=[SOURCE]))
    atomic_write_json(output / "setup.json", dict(dataset=str(dataset), dataset_plan_sha256=file_sha(dataset / "plan.json")))
    print("WROTE", output / "prepare_config.json")


def _context(output):
    index = json.loads((output / "source_index.json").read_text())
    config = index["configuration"]
    prepared = json.loads((output / "prepared" / f"{SOURCE}.json").read_text())
    if prepared["norms"][str(ANTENNA)]["name"] != "ea09":
        raise ValueError("antenna numbering differs from the parametrization run")
    seed = stream_seed(config["seed"], SOURCE, f"noise:{SLOT}")
    return index, config, prepared, seed


def _build(output, scratch):
    """Noiseless V and regular = V + n exactly as create_dataset_v2_matched.execute_unit builds them."""
    from scripts import create_dataset_v1 as g
    from scripts.create_dataset_v2 import original_flux_spec, thermal_source
    from scripts.create_dataset_v2_matched import column_hash
    from scripts.injection_bounds_pilot import prepare_v
    from scripts.simulation import add_thermal_noise_inplace, initialize_weights

    _, config, prepared, seed = _context(output)
    source = thermal_source(config, SOURCE)
    if file_sha(source.simulation_metadata) != prepared["thermal_metadata_sha256"]:
        raise ValueError("parent simulation changed")
    flux_spec = original_flux_spec(source, config)
    if flux_spec != prepared["flux_spec"]:
        raise ValueError("flux provenance changed")
    noise_model, noise_params, sigma = g._noise_request(source)
    if sigma != prepared["sigma0_jy"]:
        raise ValueError("nominal noise changed")
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    os.chdir(scratch)   # CASA temporary lattices land in scratch, as in execute_unit
    v = prepare_v(source, scratch, flux_spec["sky"], v2=True, simulation_flags=config.get("simulation_flags"))
    initialize_weights(v, sigma)
    regular = scratch / "regular.ms"
    shutil.copytree(v, regular)
    add_thermal_noise_inplace(regular, noise_model=noise_model, noise_parameters=noise_params, seed=seed)
    initialize_weights(regular, sigma)
    return v, regular, sigma, column_hash(v), column_hash(regular, minus=v)


def _observed(v, regular, case, work, sigma):
    """observed = gain(V) + a (regular - V), as execute_unit does before imaging."""
    from scripts.create_dataset_v2 import _gain_inject
    from scripts.injection_bounds_pilot import add_paired_noise
    from scripts.simulation import initialize_weights
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    observed = work / "observed.ms"
    shutil.copytree(v, observed)
    _gain_inject(v, observed, case, work)
    add_paired_noise(v, regular, observed, scale=case["a"])
    initialize_weights(observed, sigma)
    return observed


def _cases(prepared, seed, a):
    ref = prepared["reference_sha256"]
    return dict(control=canonical_case(SOURCE, ref, SLOT, seed, 1., 0., 1., None),
                phase=canonical_case(SOURCE, ref, SLOT, seed, 1., PHI, 1., ANTENNA),
                noise=canonical_case(SOURCE, ref, SLOT, seed, 1., 0., a, None))


def measure(output):
    from scripts.noise_snr_audit import measure_pair
    output = output.resolve()
    _, _, prepared, seed = _context(output)
    scratch = output / "scratch_measure"
    cwd = Path.cwd()
    try:
        v, regular, sigma, v_hash, noise_hash = _build(output, scratch)
        phase_case = _cases(prepared, seed, 1.)["phase"]
        observed = _observed(v, regular, phase_case, scratch / "phase", sigma)
        dv_phase = measure_pair(regular, observed, sigma)
        n = measure_pair(v, regular, sigma)
    finally:
        os.chdir(cwd)
        shutil.rmtree(scratch, ignore_errors=True)
    a = 1. + dv_phase["SNR_corr_actual"] / n["SNR_corr_actual"]
    out = dict(source=SOURCE, antenna=ANTENNA, phi_deg=PHI, noise_seed=seed, sigma_jy=sigma,
               dV_phase_over_sigma=dv_phase["SNR_corr_actual"], n_over_sigma=n["SNR_corr_actual"],
               valid_complex_samples=n["valid_complex_samples"], a=a, r=a / prepared["nominal_source_snr"],
               snr0=prepared["nominal_source_snr"], v_sha256=v_hash, nominal_noise_sha256=noise_hash)
    atomic_write_json(output / "measure.json", out)
    print("MEASURE", json.dumps(out))


def plan(output):
    output = output.resolve()
    index, config, prepared, seed = _context(output)
    m = json.loads((output / "measure.json").read_text())
    if m["noise_seed"] != seed:
        raise ValueError("measure.json belongs to another noise seed")
    cases = _cases(prepared, seed, m["a"])
    unit = dict(id=f"{SOURCE}:snrcorr", source=SOURCE, slot=SLOT, recipe=None, cases=[c["id"] for c in cases.values()])
    payload = json.loads(json.dumps(dict(
        schema=3, split=config["split"], smoke=False, configuration=config, configuration_hash=digest(config),
        source_index=index["audit"], prepared_sources=[prepared],
        source_plans=[dict(source=SOURCE, split=config["split"], recipes=[], units=[unit], rows=[],
                           cases=list(cases.values()), noise_seeds=[seed], counts=dict(units=1, cases=len(cases)))],
        experiment=dict(kind="snrcorr_equal_dV", roles={k: c["id"] for k, c in cases.items()}, measure=m),
        counts=dict(sources=1, units=1, cases=len(cases)))))
    path = output / "plan.json"
    if path.exists() and json.loads(path.read_text()) != payload:
        raise ValueError("Plan changed; use a fresh output directory")
    atomic_write_json(path, payload)
    (output / "shards").mkdir(exist_ok=True)
    atomic_write_json(output / "shards" / "N1.json", dict(num_shards=1, plan_sha256=file_sha(path),
                                                          owner={unit["id"]: 0}, estimated_serial_seconds=[0]))
    print("PLAN", {k: c["id"] for k, c in cases.items()}, "a =", m["a"])


def verify(output):
    from scripts.noise_snr_audit import measure_pair
    output = output.resolve()
    p = json.loads((output / "plan.json").read_text())
    roles = p["experiment"]["roles"]
    cases = {c["id"]: c for c in p["source_plans"][0]["cases"]}
    recs = {k: json.loads((output / "cases" / cid / "case.json").read_text()) for k, cid in roles.items()}
    scratch = output / "scratch_verify"
    measured = {}
    cwd = Path.cwd()
    try:
        v, regular, sigma, v_hash, noise_hash = _build(output, scratch)
        for k, rec in recs.items():
            if rec["v_sha256"] != v_hash or rec["nominal_noise_sha256"] != noise_hash:
                raise ValueError(f"rebuilt V or noise differs from the committed {k} case")
        for k in ("phase", "noise"):
            observed = _observed(v, regular, cases[roles[k]], scratch / k, sigma)
            measured[k] = measure_pair(regular, observed, sigma)["SNR_corr_actual"]
            shutil.rmtree(scratch / k)
    finally:
        os.chdir(cwd)
        shutil.rmtree(scratch, ignore_errors=True)
    rel = abs(measured["noise"] - measured["phase"]) / measured["phase"]
    out = dict(source=SOURCE, antenna=ANTENNA, phi_deg=PHI, a=cases[roles["noise"]]["a"],
               r=cases[roles["noise"]]["a"] / p["prepared_sources"][0]["nominal_source_snr"],
               noise_seed=cases[roles["phase"]]["noise_seed"],
               dV_over_sigma=measured, relative_difference=rel, within_tolerance=rel <= TOLERANCE,
               eC={k: r["eC"] for k, r in recs.items()}, cases=roles,
               products={k: r["products"] for k, r in recs.items()})
    atomic_write_json(output / "verify.json", out)
    print("VERIFY", json.dumps({k: out[k] for k in ("a", "r", "dV_over_sigma", "relative_difference", "eC")}))
    if not out["within_tolerance"]:
        raise SystemExit(f"||Delta V/sigma|| differ by {rel:.2%} > {TOLERANCE:.1%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dataset", type=Path)
    stage = ap.add_mutually_exclusive_group(required=True)
    for name in ("setup", "measure", "plan", "verify"):
        stage.add_argument(f"--{name}", action="store_true")
    a = ap.parse_args()
    if a.setup:
        if a.dataset is None:
            ap.error("--setup needs --dataset")
        setup(a.output, a.dataset)
    elif a.measure:
        measure(a.output)
    elif a.plan:
        plan(a.output)
    else:
        verify(a.output)


if __name__ == "__main__":
    main()
