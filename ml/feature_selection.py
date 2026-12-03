"""Run the whole feature selection (docs/feature_selection_plan.md) for one config: Boruta, leave-one-out, screen, Optuna.

  bin/submit ml-cpu python -m ml.feature_selection --config config/feature_selection_reduced.json --jobs 8
  python -m ml.feature_selection --config config/feature_selection_reduced.json --steps screen optuna   # later steps only
  python -m ml.feature_selection --config config/feature_selection_reduced.json --report-only          # rebuild reports

Outputs go to <output>/{boruta,loo,screen.json,optuna} (<output> = --output, else the config's "output"). Every step
resumes: completed fits, the Boruta checkpoint and the Optuna journal are reused, so rerunning the same command after
a time limit continues where it stopped. The feature tables must exist first:
python -m ml.feature_catalogue --config <config> --commands prints the extraction commands.
"""
from __future__ import annotations

import argparse
import time

from ml import feature_boruta, feature_catalogue as fc, feature_loo, feature_optuna, feature_screen
from ml import image_feature_experiment as ife

STEPS = ("boruta", "loo", "screen", "optuna")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=fc.CONFIG)
    ap.add_argument("--output", help="output root (default: the config's 'output')")
    ap.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--report-only", action="store_true", help="no fitting; rebuild the reports of completed steps")
    a = ap.parse_args(argv)
    cfg = fc.load_config(a.config)
    root = a.output or cfg.get("output")
    if not root:
        raise SystemExit("--output is required (the config has no 'output')")
    root = ife._resolve(root)
    out = dict(boruta=root / "boruta", loo=root / "loo", screen=root / "screen.json", optuna=root / "optuna")
    common = ["--config", a.config]
    fit = ["--jobs", str(a.jobs)] + (["--report-only"] if a.report_only else [])
    for step in [s for s in STEPS if s in a.steps]:
        start = time.time()
        print(f"==== {step} ({a.config})", flush=True)
        if step == "boruta":
            feature_boruta.main(common + ["--output", str(out["boruta"])] + fit)
        elif step == "loo":
            feature_loo.main(common + ["--output", str(out["loo"])] + fit)
        elif step == "screen":
            feature_screen.main(common + ["--boruta", str(out["boruta"]), "--loo", str(out["loo"]),
                                          "--output", str(out["screen"])])
        else:
            feature_optuna.main(common + ["--screen", str(out["screen"]), "--output", str(out["optuna"])] + fit)
        print(f"==== {step} done in {(time.time() - start) / 60:.1f} min", flush=True)
    print("Reports:", *(p / "report.html" for p in (out["boruta"], out["loo"], out["optuna"] / "confirm")), sep="\n  ")


if __name__ == "__main__":
    main()
