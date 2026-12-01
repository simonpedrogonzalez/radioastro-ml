"""Fourier-feature ablations (docs/fft_ablation_plan.md): individual versions, interactions, block combinations,
then the existing image blocks. Every configuration is all22 (+ dirty task) + a Fourier block, fitted with
ml.image_feature_experiment.fit_set (xgb_mlp: deterministic XGB experts, source-held-out OOF, seeds 42/43/44 for
the second-stage MLP), selected on validation as every earlier run. Test is untouched.

  # 1. feature tables (once per split; CPU only)
  python -m scripts.features.extract_fourier_variants --run runs/dataset-v2-matched-train --output runs/fft-ablations-v1/train.npz --jobs 8
  python -m scripts.features.extract_fourier_variants --run runs/dataset-v2-matched-val --output runs/fft-ablations-v1/val.npz --jobs 8
  # 2. all stages + report (resumable: completed configurations with matching hashes are reused)
  python -m ml.fft_ablation --output ml/runs/fft-ablations-v1 --jobs 8
  # report only (after a partial or complete run)
  python -m ml.fft_ablation --output ml/runs/fft-ablations-v1 --report-only

Stages (config/fft_ablations.json):
  A      29 individual versions, each with an explicit matched comparator;
  B-int  8 extra arms completing four 2x2 interaction comparisons;
  B-comb the lowest-eC and lowest-J block per channel (C incl. M0, R) from A/B-int, all22 + every non-empty
         subset of those blocks (<= 15, existing ones reused);
  C      for each distinct eC/J-winning Fourier set F: all22 + {energy, radial, energy+radial} with and without F,
         and the same contexts with the original sets (context_references: C0+R0, C0, R0), so the redesign is
         tested against the original features inside the final model; plus context_additions: the original C0+R0
         together with each winner (column union), so "does the redesign add to the original?" is answered too.
         Adding these to a finished run fits only them.
Share columns (S.*, peak.k*, patch.k*) enter as z of the log share against the TRAINING controls (mask 0); all
other columns directly. Configurations whose complete train and validation input matrices are byte-identical to an
already fitted one are recorded as aliases and not refitted.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import time
from pathlib import Path

import numpy as np

from ml import image_feature_experiment as ife
from ml import multitask as mt
from scripts.features import fourier_variants as fv
from scripts.features.extract import file_sha256
from scripts.features.fourier import excess
from scripts.preprocessing.schema import atomic_write_json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = "config/fft_ablations.json"
MIN_CHECK_SOURCES = 3
FIT_CODE = ("ml/multitask.py",)


def fit_code_hash():
    """Hashes of the fitting code only: multitask.py and the source of image_feature_experiment.fit_set, so report-only
    edits elsewhere do not invalidate completed fits on resume."""
    import inspect
    out = {f: file_sha256(ROOT / f) for f in FIT_CODE}
    out["image_feature_experiment.fit_set"] = hashlib.sha256(inspect.getsource(ife.fit_set).encode()).hexdigest()
    return out


def load_recipes(path=CONFIG):
    doc = json.loads(ife._resolve(path).read_text())
    ids = [c["id"] for c in doc["configs"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate configuration ids")
    for c in doc["configs"]:
        unknown = [n for n in c["columns"] if n not in fv.NAMES]
        if unknown:
            raise ValueError(f"{c['id']}: unknown columns {unknown}")
        for cmp in c["compare"]:
            if cmp["vs"] not in ids:
                raise ValueError(f"{c['id']}: comparator {cmp['vs']} undefined")
    for it in doc["interactions"]:
        if any(a not in ids for a in it["arms"]):
            raise ValueError(f"Interaction {it['title']}: unknown arm")
    return doc


def load_fft_table(path, root, data, split):
    """Variant table joined to data's rows (split npz and plan hashes checked by ife.load_table)."""
    t = ife.load_table(path, root, data, split)
    if t["names"] != list(fv.NAMES):
        raise ValueError(f"{path}: columns differ from scripts/features/fourier_variants.py NAMES (re-extract)")
    with np.load(ife._resolve(path), allow_pickle=False) as z:
        t["code_sha256"] = str(z["code_sha256"])
        version = int(z["feature_version"]) if "feature_version" in z.files else 1
    if version != fv.FEATURE_VERSION:
        raise ValueError(f"{path}: feature version {version}, code is {fv.FEATURE_VERSION} (re-extract)")
    return t


class Builder:
    """Input matrices of configurations: all22 + context blocks (energy/radial) + Fourier columns."""

    def __init__(self, train, val, fft, image=None):
        self.train, self.val, self.fft, self.image = train, val, fft, image
        self.control = np.asarray(train["mask"]) == 0
        self.col = {n: j for j, n in enumerate(fft["train"]["names"])}
        self.mads = {}   # control MAD of each share column used (tiny MAD -> undefined z, reported)

    def fourier(self, columns):
        names, tr, va = [], [], []
        for n in columns:
            j = self.col[n]
            a, b = self.fft["train"]["X"][:, j], self.fft["val"]["X"][:, j]
            if fv.is_share(n):
                ref = a[self.control][:, None]
                med = np.nanmedian(ref)
                self.mads[n] = float(1.4826 * np.nanmedian(np.abs(ref - med)))
                a, b, n = excess(a[:, None], ref)[:, 0], excess(b[:, None], ref)[:, 0], n + ".z"
            names.append("fft." + n); tr.append(a); va.append(b)
        return names, tr, va

    def build(self, definition):
        names = list(map(str, self.train["feature_names"]))
        xtr, xva = [self.train["X"]], [self.val["X"]]
        for block in definition["context"]:
            if self.image is None:
                raise ValueError("Context blocks need --image-train/--image-val")
            n, a, v = ife.block_columns(block, self.image["train"], self.image["val"], self.control, "R")
            names += n; xtr.append(a); xva.append(v)
        n, a, v = self.fourier(definition["columns"])
        names += n; xtr += [x[:, None] for x in a]; xva += [x[:, None] for x in v]
        names = np.asarray(names)
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate input columns in {definition}")
        tr, va = np.column_stack(xtr), np.column_stack(xva)
        return dict(self.train, X=tr, feature_names=names), dict(self.val, X=va, feature_names=names)


def matrix_hash(tr, va):
    h = hashlib.sha256()
    for x in (tr["X"], va["X"]):
        h.update(np.ascontiguousarray(x, np.float64).tobytes())
        h.update(str(x.shape).encode())
    return h.hexdigest()


def union(blocks, recipes):
    """Column union in configuration-file order of the blocks (first occurrence kept)."""
    order = {c["id"]: i for i, c in enumerate(recipes["configs"])}
    cols = []
    for b in sorted(blocks, key=order.get):
        cols += [n for n in recipes["by_id"][b]["columns"] if n not in cols]
    return cols


class Runner:
    """Fits or reuses configurations. The registry is rebuilt on every run, in stage order, from what is on disk:
    a configuration is reused only if its folder holds a complete fit whose key matches the current definition,
    data/code provenance, seeds AND the hash of its freshly built input matrices (so a corrected feature value
    can never reuse an old fit). Aliases are made only by matrix hash, only to configurations already complete
    in this run. Without --fit (report-only), unfitted configurations are simply absent."""

    def __init__(self, output, builder, seeds, jobs, provenance, fit=True):
        self.output, self.builder, self.seeds, self.jobs, self.fit = output, builder, seeds, jobs, fit
        self.provenance = provenance
        self.registry, self.by_hash, self.fit_seconds = {}, {}, []

    def save(self):
        atomic_write_json(self.output / "registry.json", self.registry)

    def folder_complete(self, cid, key):
        folder = self.output / "configs" / cid
        cfg = folder / "config.json"
        if not cfg.exists():
            return False
        c = json.loads(cfg.read_text())
        return c.get("complete", False) and c.get("key") == key and all(
            (folder / f"seed{s}" / name).exists() for s in self.seeds
            for name in ("results.json", "predictions_val_xgb_mlp.npz"))

    def ensure(self, cid, definition, meta, remaining=0):
        """Fit, reuse or alias one configuration; returns the id whose predictions it uses (None if unavailable)."""
        tr, va = self.builder.build(definition)
        mh = matrix_hash(tr, va)
        n_features = int(tr["X"].shape[1])
        alias = self.by_hash.get(mh)
        if alias is not None and alias != cid:
            self.registry[cid] = dict(meta, definition=definition, matrix_hash=mh, alias_of=alias, n_features=n_features)
            self.save()
            print(f"{cid}: input matrices identical to {alias}; recorded as alias", flush=True)
            return alias
        key = hashlib.sha256(json.dumps(dict(definition=definition, provenance=self.provenance, seeds=self.seeds,
                                             matrix_hash=mh), sort_keys=True).encode()).hexdigest()
        folder = self.output / "configs" / cid
        cfg_file = folder / "config.json"
        if cfg_file.exists() and json.loads(cfg_file.read_text()).get("key") != key:
            raise SystemExit(f"{folder} was fitted with a different definition, input matrix, data, code or seeds; "
                             "use a fresh --output (fits are never overwritten)")
        record = dict(meta, definition=definition, matrix_hash=mh, alias_of=None, n_features=n_features,
                      added_features=tr["feature_names"][self.builder.train["X"].shape[1]:].tolist())
        if not self.folder_complete(cid, key):
            if not self.fit:
                return None
            folder.mkdir(parents=True, exist_ok=True)
            atomic_write_json(cfg_file, dict(record, key=key, provenance=self.provenance, complete=False))
            seconds = ife.fit_set(tr, va, folder, self.seeds, self.jobs)
            atomic_write_json(cfg_file, dict(record, key=key, provenance=self.provenance, complete=True, seconds=seconds))
            self.fit_seconds.append(seconds)
            mean = float(np.mean(self.fit_seconds))
            print(f"{cid}: fitted in {seconds:.0f} s; mean {mean:.0f} s/configuration; "
                  f"<= {remaining} more in this stage, about {remaining * mean / 60:.0f} min", flush=True)
        self.registry[cid] = record
        self.by_hash[mh] = cid
        self.save()
        return cid


def channel(cfg):
    return "C" if cfg["channel"] in ("C", "M") else cfg["channel"]


def stage_means(output, registry, ids, seeds, val):
    """Mean over seeds of validation eC RMSE and J per configuration (fitted or aliased)."""
    out = {}
    for cid in ids:
        target = registry[cid]["alias_of"] or cid
        ec, J = [], []
        for s in seeds:
            r = json.loads((output / "configs" / target / f"seed{s}" / "results.json").read_text())
            ec.append(r["metrics"]["y_all"]["rmse"]); J.append(r["losses"]["J"])
        out[cid] = dict(eC=float(np.mean(ec)), J=float(np.mean(J)))
    return out


def best(means, ids, key, registry):
    return min(ids, key=lambda c: (means[c][key], registry[c]["n_features"], c))


def check_prerequisites(a, feature_code):
    """Gate before any fitting: the CASA/NumPy backend check passed on >= MIN_CHECK_SOURCES training sources
    (docs/fft_ablation_plan.md §6), the radial-reference correctness gate (§9) passed for exactly the feature code
    the tables were extracted with, and the energy/radial tables needed by stage C exist."""
    problems = []
    rpath = ife._resolve(a.radial_check)
    if not rpath.exists():
        problems.append(f"radial check {rpath} missing (python -m scripts.check_radial_reference --output {a.radial_check})")
    else:
        rc = json.loads(rpath.read_text())
        if not rc.get("passed"):
            problems.append(f"radial check {rpath} FAILED ({rc.get('n_pass')}/{rc.get('n_checks')})")
        if rc.get("fourier_variants_sha256") != feature_code.get("scripts/features/fourier_variants.py"):
            problems.append("radial check was run on different feature code than the extracted tables")
    path = ife._resolve(a.backend_check)
    if not path.exists():
        problems.append(f"backend check {path} missing (run scripts/check_fourier_backends.py first)")
    else:
        b = json.loads(path.read_text())
        if not b.get("passed"):
            problems.append(f"backend check {path} FAILED ({b.get('n_pass')}/{b.get('n_cases')}): {b.get('decision')}")
        n = len(b.get("sources") or [])
        if n < MIN_CHECK_SOURCES and not a.allow_incomplete_backend_check:
            problems.append(f"backend check used {n} real training sources; the plan requires {MIN_CHECK_SOURCES}")
    for p in (a.image_train, a.image_val):
        if not ife._resolve(p).exists():
            problems.append(f"energy/radial table {p} missing (stage C needs it)")
    if problems:
        raise SystemExit("Not starting the ablation:\n  " + "\n  ".join(problems))


def run(a):
    recipes = load_recipes(a.config)
    recipes["by_id"] = {c["id"]: c for c in recipes["configs"]}
    seeds = a.seeds or recipes["seeds"]
    output = ife._resolve(a.output)
    output.mkdir(parents=True, exist_ok=True)
    train = mt.load_split(ife._resolve(a.train), "train", ife.FEATURE_VIEW, dirty=True)
    val = mt.load_split(ife._resolve(a.val), "val", ife.FEATURE_VIEW, dirty=True)
    fft = dict(train=load_fft_table(a.fft_train, a.train, train, "train"),
               val=load_fft_table(a.fft_val, a.val, val, "val"))
    if fft["train"]["code_sha256"] != fft["val"]["code_sha256"]:
        raise SystemExit("Train and validation variant tables were extracted with different feature code")
    if not a.report_only:
        check_prerequisites(a, json.loads(fft["train"]["code_sha256"]))
    image = None
    if all(ife._resolve(p).exists() for p in (a.image_train, a.image_val)):
        image = dict(train=ife.load_table(a.image_train, a.train, train, "train"),
                     val=ife.load_table(a.image_val, a.val, val, "val"))
    provenance = dict(train_npz=file_sha256(ife._resolve(a.train) / "train.npz"),
                      val_npz=file_sha256(ife._resolve(a.val) / "val.npz"),
                      fft_code=fft["train"]["code_sha256"],
                      fit_code=fit_code_hash(),
                      image_tables=None if image is None else [file_sha256(ife._resolve(p)) for p in (a.image_train, a.image_val)])
    runner = Runner(output, Builder(train, val, fft, image), seeds, a.jobs, provenance, fit=not a.report_only)
    stages = {"A": [], "B-int": [], "B-comb": [], "C": []}
    for stage in ("A", "B-int"):
        todo = [c for c in recipes["configs"] if c["stage"] == stage]
        for i, c in enumerate(todo):
            got = runner.ensure(c["id"], dict(context=[], columns=c["columns"]),
                                dict(stage=stage, channel=c["channel"], change=c["change"]), len(todo) - i - 1)
            if got is not None:
                stages[stage].append(c["id"])
    singles = [c["id"] for c in recipes["configs"] if c["id"] in runner.registry and c["channel"] in ("C", "R")]
    selection = {}
    if len(stages["A"]) + len(stages["B-int"]) == len(recipes["configs"]):
        means = stage_means(output, runner.registry, singles, seeds, val)
        blocks = []
        for ch in ("C", "R"):
            ids = [c for c in singles if channel(recipes["by_id"][c]) == ch]
            for key in ("eC", "J"):
                b = best(means, ids, key, runner.registry)
                selection[f"{ch} {key}"] = b
                if b not in blocks:
                    blocks.append(b)
        subsets = [s for r in range(2, len(blocks) + 1) for s in itertools.combinations(blocks, r)]
        for i, s in enumerate(subsets):
            cid = " & ".join(sorted(s, key=list(recipes["by_id"]).index))
            got = runner.ensure(cid, dict(context=[], columns=union(s, recipes)),
                                dict(stage="B-comb", channel="CR", blocks=list(s),
                                     change="Combination of " + ", ".join(s)), len(subsets) - i - 1)
            if got is not None:
                stages["B-comb"].append(cid)
        selection["blocks"] = blocks
        if len(stages["B-comb"]) == len(subsets):
            fourier_ids = [c for c in stages["A"] + stages["B-int"] + stages["B-comb"] if c != "B"]
            means = stage_means(output, runner.registry, fourier_ids, seeds, val)
            winners = []
            for key in ("eC", "J"):
                w = best(means, fourier_ids, key, runner.registry)
                selection[f"winner {key}"] = w
                if w not in winners:
                    winners.append(w)
            if image is None:
                print("Stage C skipped: no --image-train/--image-val tables", flush=True)
            else:
                refs = [r for r in recipes.get("context_references", []) if r not in winners]
                add = recipes.get("context_additions", {})                # original + winner, union of columns
                todo = [(ctx, None, None) for ctx in recipes["context_sets"]] + \
                       [(ctx, w, None) for w in winners for ctx in recipes["context_sets"]] + \
                       [(ctx, r, None) for r in refs for ctx in recipes["context_sets"]] + \
                       [(ctx, w, add["base"]) for w in winners if w != add.get("base") for ctx in add.get("contexts", [])]

                def columns(w):
                    return recipes["by_id"][w]["columns"] if w in recipes["by_id"] else runner.registry[w]["definition"]["columns"]
                for i, (ctx, w, base) in enumerate(todo):
                    cols = [] if w is None else columns(w)
                    if base:
                        cols = list(dict.fromkeys(columns(base) + cols))
                    f = f"{base} + {w}" if base else w
                    cid = ctx if w is None else f"{ctx} + [{f}]"
                    got = runner.ensure(cid, dict(context=ctx.split("+"), columns=cols),
                                        dict(stage="C", channel="CR" if w else "", context=ctx, fourier=f,
                                             reference=w in refs and not base, adds_to=base,
                                             change=f"all22 + {ctx}" + (f" + Fourier set {f}" if w else " (no Fourier)")),
                                        len(todo) - i - 1)
                    if got is not None:
                        stages["C"].append(cid)
    atomic_write_json(output / "control_mads.json", runner.builder.mads)
    atomic_write_json(output / "stages.json", dict(stages=stages, selection=selection, seeds=seeds,
                                                    config=str(a.config), provenance=provenance,
                                                    train=str(a.train), val=str(a.val),
                                                    fft_tables=[str(a.fft_train), str(a.fft_val)],
                                                    image_tables=[str(a.image_train), str(a.image_val)] if image else None))
    from ml import fft_ablation_report
    fft_ablation_report.write(output, recipes, runner.registry, stages, selection, seeds, val,
                              boots=recipes["bootstrap"], margin=recipes["practical_margin"],
                              extraction=[ife._resolve(str(p) + ".json") for p in (a.fft_train, a.fft_val)],
                              backend_check=ife._resolve(a.backend_check) if a.backend_check else None,
                              radial_check=ife._resolve(a.radial_check) if a.radial_check else None)
    print("FFT ablation report:", output / "report.html", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="runs/dataset-v2-matched-train")
    ap.add_argument("--val", default="runs/dataset-v2-matched-val")
    ap.add_argument("--fft-train", default="runs/fft-ablations-v1/train.npz")
    ap.add_argument("--fft-val", default="runs/fft-ablations-v1/val.npz")
    ap.add_argument("--image-train", default="runs/image-features-v2/train.npz", help="energy/radial table (stage C)")
    ap.add_argument("--image-val", default="runs/image-features-v2/val.npz")
    ap.add_argument("--backend-check", default="runs/fft-ablations-v1/backend_check.json",
                    help="scripts.check_fourier_backends output; must exist and pass before any fitting")
    ap.add_argument("--radial-check", default="runs/fft-ablations-v1/radial_check.json",
                    help="scripts.check_radial_reference output; must have passed for the tables' feature code")
    ap.add_argument("--allow-incomplete-backend-check", action="store_true",
                    help="accept a passed backend check on fewer than 3 real sources (local smoke only)")
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, help="default: the config's seeds (42 43 44)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--report-only", action="store_true", help="no fitting; report what is complete")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
