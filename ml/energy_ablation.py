"""Energy-feature ablation (docs/energy_ablation_plan.md): a separate campaign with its own tables, registry,
predictions and report.

  # 1. energy-variant tables (one pass over the residual/restored images; no CASA, no FFT) and the figure
  python -m scripts.features.extract_energy_variants --run runs/dataset-v2-matched-train --output runs/energy-ablations-v1/train.npz --jobs 8
  python -m scripts.features.extract_energy_variants --run runs/dataset-v2-matched-val --output runs/energy-ablations-v1/val.npz --jobs 8
  python -m scripts.features.extract_energy_variants --run runs/dataset-v2-matched-train --preview runs/energy-ablations-v1/preview.png
  # 2. resolved recipes and column counts; nothing is fitted
  python -m ml.energy_ablation --output ml/runs/energy-ablations-v1 --dry-run
  # 3. all stages + report (resumable; completed fits with matching hashes are reused)
  python -m ml.energy_ablation --output ml/runs/energy-ablations-v1 --jobs 8

Stages (each needs the previous one complete):
  individual   B, G, E0 and the 8 edits of E0 (config/energy_ablations.json): 11 fits.
  combination  the lowest-eC edit + the lowest-J remaining compatible edit (ties: fewer inputs, then ID); if no edit
               beats E0 on either mean score, the predeclared E-noise + E-tail. Skipped (and recorded) if incompatible,
               a no-op or identical to a single edit: <= 1 fit.
  full model   K = AP + F (frozen radii recipe AP + the FFT incumbent F of config/radial_fourier_ablations.json),
               K + E0 (= the existing AP + E + F), and K + each distinct lowest-eC / lowest-J energy finalist of the
               two stages above (B/G -> K, E0 -> K + E0): <= 4 fits.
Every configuration is all22 (+ dirty task) + columns, fitted with ml.image_feature_experiment.fit_set (xgb_mlp,
seeds 42/43/44), selected on validation; E-asinh recipes by ml.energy_asinh (fold-local train-only scales).
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from ml import energy_asinh
from ml import fft_ablation as fa
from ml import image_feature_experiment as ife
from ml import multitask as mt
from ml import radial_ablation as ra
from scripts.features import energy, energy_variants as ev, extract_energy_variants as xev
from scripts.features.extract import file_sha256
from scripts.preprocessing.schema import atomic_write_json

CONFIG = "config/energy_ablations.json"
MAX_FITS = dict(individual=11, combination=1, full=4)
GROUPS = dict(C=[f"energy.C.{s}" for s in energy.STATS], R=[f"energy.R.{s}" for s in energy.STATS],
              M=[f"energy.model.{m}_over_s" for m in energy.MODEL5])


# ---------------------------------------------------------------- recipes

def load_doc(path=CONFIG):
    doc = json.loads(ife._resolve(path).read_text())
    doc["by_id"] = {c["id"]: c for c in doc["configs"]}
    if len(doc["by_id"]) != len(doc["configs"]):
        raise ValueError(f"{path}: duplicate ids")
    named = [x for c in doc["comparisons"] for x in (c["candidate"], c["vs"])] + \
        [x for pair in doc["conflicts"] for x in pair] + doc["fallback_pair"]
    unknown = [x for x in named if x not in doc["by_id"]]
    if unknown:
        raise ValueError(f"{path}: unknown configuration ids {unknown}")
    return doc


def recipe(doc, ids):
    """Energy recipe of one configuration or a composition of edits; None = no energy columns (B); False = the edits
    conflict. Removals are a union; every other setting may be set by one edit only."""
    if any(doc["by_id"][i].get("energy") is False for i in ids):
        return None
    if any(set(pair) <= set(ids) for pair in doc["conflicts"]):
        return False
    out, setby = dict(doc["defaults"], drop=list(doc["defaults"]["drop"])), {}
    for i in ids:
        for k, v in doc["by_id"][i].get("set", {}).items():
            if k == "drop":
                out["drop"] = sorted(set(out["drop"]) | set(v))
            elif k in setby and out[k] != v:
                return False
            else:
                out[k], setby[k] = v, i
    return out


def uses_table(rec):
    return bool(rec) and (rec["r_norm"] == "noise" or rec["tail"] or rec["mean"])


# ---------------------------------------------------------------- columns

class Builder(ra.Builder):
    """ra.Builder (all22 + radii/FFT context) whose energy block follows an energy recipe. energy=True is the legacy
    block itself; a recipe dict composes: remove columns, change the retained R normalization, mark retained original
    columns for fit-time asinh, then append tail/mean columns."""

    def __init__(self, train, val, polar, image, fft, variants):
        super().__init__(train, val, polar, image, fft)
        self.var = variants
        self.vcol = {n: j for j, n in enumerate(variants["train"]["names"])}
        self.icol = {n: j for j, n in enumerate(image["train"]["names"])}
        self.checks = self.verify()

    def I(self, name):
        j = self.icol[name]
        return self.image["train"]["X"][:, j], self.image["val"]["X"][:, j]

    def V(self, name):
        j = self.vcol[name]
        return self.var["train"]["X"][:, j], self.var["val"]["X"][:, j]

    def noise_stats(self):
        """E0's R/s statistics converted to R/nominal RMS, per split."""
        out = []
        for i in (0, 1):
            s = 10. ** self.I("energy.log10_s")[i]
            got = ev.to_noise({k: self.I(f"energy.R.{k}")[i] for k in energy.STATS}, s, self.V("energy_v.nominal_rms")[i])
            out.append(got)
        return out

    def verify(self):
        """log10(s) of the variant table = E0's; the converted R statistics = the directly extracted R / nominal RMS
        statistics (first and second moments). Raises on a mismatch; returns the evidence for the report."""
        out = {}
        for i, split in enumerate(("train", "val")):
            a, b = self.I("energy.log10_s")[i], self.V("energy_v.log10_s")[i]
            if not np.allclose(a, b, rtol=0, atol=1e-12):
                raise ValueError(f"{split}: energy-variant log10(s) differs from the energy table (different images?)")
            conv, worst = self.noise_stats()[i], 0.
            for k in energy.STATS:
                x, y = conv[k], self.V(f"check.R_over_nrms.{k}")[i]
                if not np.array_equal(np.isnan(x), np.isnan(y)):
                    raise ValueError(f"{split}: R/nominal-RMS {k} availability differs from the direct statistics")
                f = np.isfinite(x)
                if f.any():
                    rel = np.abs(x[f] - y[f]) / np.maximum(np.abs(y[f]), 1e-300)
                    worst = max(worst, float(np.where(y[f] == 0, np.abs(x[f]), rel).max()))
            if worst > 1e-9:
                raise ValueError(f"{split}: converted R statistics differ from the direct ones (max rel {worst:.3g})")
            n = self.V("energy_v.nominal_rms")[i]
            out[split] = dict(log10_s_max_abs_diff=float(np.max(np.abs(a - b))), conversion_max_rel_error=worst,
                              invalid_nominal_rms=int((~(np.isfinite(n) & (n > 0))).sum()),
                              tail_available=int(np.nansum(self.V("energy_v.R.tail1_ok")[i])))
        return out

    def columns(self, e):
        """[(name, (train, val), compress)] of an energy recipe in E0 order."""
        if e is True:
            return [(n, v, False) for n, v in super().energy(True)]
        out = [("energy.log10_s", self.I("energy.log10_s"), False)]
        keep = lambda g: [n for n in GROUPS[g] if not e["min"] or n.endswith(".rms")] \
            if g not in e["drop"] and not (e["min"] and g == "M") else []
        out += [(n, self.I(n), True) for n in keep("C")]
        R = keep("R")
        if e["r_norm"] == "noise" and R:
            conv = self.noise_stats()
            out += [(n.replace("energy.R.", "energy.R_nrms."), tuple(c[n.split(".")[-1]] for c in conv), True) for n in R]
        else:
            out += [(n, self.I(n), True) for n in R]
        out += [(n, self.I(n), True) for n in keep("M")]
        if not e["asinh"]:
            out = [(n, v, False) for n, v, _ in out]
        if e["tail"]:
            out += [(n, self.V(n), False) for n in ("energy_v.R.tail1_frac", "energy_v.R.tail1_ok")]
        if e["mean"]:
            out.append(("energy_v.R.mean_over_s", self.V("energy_v.R.mean_over_s"), False))
        return out

    def energy(self, e):
        return [(n, v) for n, v, _ in self.columns(e)]

    def build(self, d):
        tr, va = super().build(d)
        e = d.get("energy")
        if isinstance(e, dict) and e["asinh"]:
            index = {n: j for j, n in enumerate(map(str, tr["feature_names"]))}
            tr["asinh_columns"] = [index[n] for n, _, c in self.columns(e) if c and n in index]
        return tr, va


# ---------------------------------------------------------------- tables and gates

def load_variants(path, root, data, split):
    t = ife.load_table(path, root, data, split)
    if t["names"] != list(ev.NAMES):
        raise ValueError(f"{path}: columns differ from energy_variants.NAMES (re-extract)")
    with np.load(ife._resolve(path), allow_pickle=False) as z:
        t["code_sha256"], version = str(z["code_sha256"]), int(z["feature_version"])
    if version != ev.FEATURE_VERSION:
        raise ValueError(f"{path}: feature version {version}, code is {ev.FEATURE_VERSION} (re-extract)")
    t["feature_version"] = version                                # the NPZ is authoritative; the sidecar must agree
    side = ife._resolve(str(path) + ".json")
    t["info"] = json.loads(side.read_text()) if side.exists() else None
    if t["info"] is not None and (t["info"].get("feature_version") != version
                                  or t["info"].get("code_sha256") != json.loads(t["code_sha256"])):
        raise ValueError(f"{side}: sidecar from another extraction (version or code hashes differ; re-extract)")
    t["path"] = str(ife._resolve(path))
    return t


def problems(variants):
    out = []
    if variants["train"]["code_sha256"] != variants["val"]["code_sha256"]:
        out.append("train and validation energy-variant tables were extracted with different feature code")
    if json.loads(variants["train"]["code_sha256"]) != xev.code_sha256():
        out.append("energy-variant tables were extracted with different code than the current files (re-extract)")
    for split in ("train", "val"):
        if variants[split]["info"] is None:
            out.append(f"{split} energy-variant sidecar .json missing")
    return out


def empty_polar(train, val):
    return {k: dict(names=[], X=np.zeros((len(d["X"]), 0))) for k, d in (("train", train), ("val", val))}


# ---------------------------------------------------------------- definitions and selection

def definition(rec, variants, context=None):
    d = dict(context or {})
    if rec is not None:
        d["energy"] = rec
        if uses_table(rec):
            d["variant_code"] = variants["train"]["code_sha256"]
        if rec["asinh"]:
            d["asinh_code"] = energy_asinh.code_hash()
    return d


def select_pair(an, doc, ids, total):
    """Plan §3: lowest-eC edit, then lowest-J remaining compatible edit; if no edit improves E0 on either mean score,
    the predeclared fallback pair. Returns (pair or None, info)."""
    ref = doc["reference"]
    edits = [c for c in ids if doc["by_id"][c].get("edit")]
    rank = {k: sorted(edits, key=lambda c: (an.point[c][k], total[c], c)) for k in ("eC", "J")}
    info = dict(eC_best=rank["eC"][0], J_best=rank["J"][0], excluded=[])
    if not any(an.point[c]["eC"] < an.point[ref]["eC"] or an.point[c]["J"] < an.point[ref]["J"] for c in edits):
        pair = list(doc["fallback_pair"])
        info["rule"] = f"no edit improves {ref} on either mean score: predeclared pair {' + '.join(pair)}"
    else:
        e1 = rank["eC"][0]
        e2 = None
        for c in (c for c in rank["J"] if c != e1):                  # skipped (incompatible) ones are recorded
            if recipe(doc, [e1, c]) is False:
                info["excluded"].append(c)
            else:
                e2 = c
                break
        info["rule"] = "lowest-eC edit + lowest-J remaining compatible edit"
        if e2 is None:
            info["skipped"] = "no compatible second edit"
            return None, info
        pair = [e1, e2]
    order = [c["id"] for c in doc["configs"]]
    pair = sorted(pair, key=order.index)
    info["pair"] = pair
    comb = recipe(doc, pair)
    if comb is False:
        info["skipped"] = f"{' + '.join(pair)} conflict"
        return None, info
    same = [c for c in pair if recipe(doc, [c]) == comb]
    if same:
        info["skipped"] = f"the composed recipe is identical to {same[0]} (an edit is a no-op)"
        return None, info
    return pair, info


def finalists(an, ids, total):
    out = []
    for k in ("eC", "J"):
        w = min(ids, key=lambda c: (an.point[c][k], total[c], c))
        if w not in out:
            out.append(w)
    return out


def full_context(doc):
    fm = doc["full_model"]
    rdoc = ra.load_family(fm["radii_config"])
    hdoc = json.loads(ife._resolve(fm["fft_config"]).read_text())
    fdoc = fa.load_recipes(hdoc["fft_incumbent"]["fft_config"])
    fdoc["by_id"] = {c["id"]: c for c in fdoc["configs"]}
    return dict(radii=ra.settings(rdoc, [fm["radii"]]), fft=fa.union(hdoc["fft_incumbent"]["blocks"], fdoc))


# ---------------------------------------------------------------- run

def fft_problems(fft):
    """The F columns of K come from the FFT variant tables: train and validation must be extracted with the same
    feature code (as ml.fft_ablation requires; load_fft_table already checks names and feature version)."""
    if fft["train"]["code_sha256"] != fft["val"]["code_sha256"]:
        return ["train and validation FFT tables were extracted with different feature code"]
    return []


def run(a):
    doc = load_doc(a.config)
    seeds = a.seeds or doc["seeds"]
    output = ife._resolve(a.output)
    output.mkdir(parents=True, exist_ok=True)
    train = mt.load_split(ife._resolve(a.train), "train", ife.FEATURE_VIEW, dirty=True)
    val = mt.load_split(ife._resolve(a.val), "val", ife.FEATURE_VIEW, dirty=True)
    image = dict(train=ife.load_table(a.image_train, a.train, train, "train"),
                 val=ife.load_table(a.image_val, a.val, val, "val"))
    variants = dict(train=load_variants(a.energy_train, a.train, train, "train"),
                    val=load_variants(a.energy_val, a.val, val, "val"))
    if not (a.report_only or a.dry_run) and problems(variants):
        raise SystemExit("Not starting the energy ablation:\n  " + "\n  ".join(problems(variants)))
    polar = fft = None
    if all(ife._resolve(p).exists() for p in (a.polar_train, a.polar_val, a.fft_train, a.fft_val)):
        polar = dict(train=ra.load_polar(a.polar_train, a.train, train, "train"),
                     val=ra.load_polar(a.polar_val, a.val, val, "val"))
        fft = dict(train=fa.load_fft_table(a.fft_train, a.train, train, "train"),
                   val=fa.load_fft_table(a.fft_val, a.val, val, "val"))
        bad = fft_problems(fft)
        if bad:
            raise SystemExit("Not starting the energy ablation (full-model FFT tables):\n  " + "\n  ".join(bad))
        if not (a.report_only or a.dry_run):
            ra.check_prerequisites(polar)
    builder = Builder(train, val, polar or empty_polar(train, val), image, fft, variants)
    K = full_context(doc) if polar else None
    checks = dict(tables=builder.checks, equality=equality(builder, doc, K))
    if a.dry_run:
        return dry_run(doc, builder, K, checks)
    provenance = dict(train_npz=file_sha256(ife._resolve(a.train) / "train.npz"),
                      val_npz=file_sha256(ife._resolve(a.val) / "val.npz"), fit_code=fa.fit_code_hash())
    runner = fa.Runner(output, builder, seeds, a.jobs, provenance, fit=not a.report_only)
    from ml import energy_ablation_report as rep
    from ml.radial_ablation_report import Lazy
    analysis = Lazy(output, runner.registry, seeds, val, doc["bootstrap"], doc["practical_margin"])
    stages, selection, defs = {"individual": [], "combination": [], "full": []}, {}, {}

    def fit(stage, cid, d, meta, left):
        if runner.ensure(cid, d, dict(meta, stage=stage), left) is not None:
            stages[stage].append(cid); defs[cid] = d

    todo = [(c["id"], definition(recipe(doc, [c["id"]]), variants), c) for c in doc["configs"]]
    for i, (cid, d, c) in enumerate(todo):
        fit("individual", cid, d, dict(kind=c["kind"], change=c["change"]), len(todo) - i - 1)
    if len(stages["individual"]) == len(todo) and a.until != "individual":
        ids = stages["individual"]
        pair, info = select_pair(analysis.of(ids), doc, ids, analysis.total(ids))
        selection["combination"] = info
        if pair:
            cid = " + ".join(pair)
            fit("combination", cid, definition(recipe(doc, pair), variants),
                dict(kind="combination", blocks=pair, change="Combination of " + ", ".join(pair)), 0)
        done = not pair or stages["combination"]
        if done and a.until == "full" and K is None:
            selection["full"] = "skipped: no polar/FFT tables (--polar-train/--polar-val/--fft-train/--fft-val)"
        elif done and a.until == "full":
            pool = stages["individual"] + stages["combination"]
            fin = finalists(analysis.of(pool), pool, analysis.total(pool))
            name = lambda c: "K" if c in ("B", "G") else "K + E0" if c == "E0" else f"K + {c}"   # K holds log10(s)
            mapped = list(dict.fromkeys(name(c) for c in fin))
            selection["full"] = dict(finalists=fin, mapped=mapped, K=doc["full_model"]["change"])
            context = dict(K, polar_code=polar["train"]["code_sha256"], fft_code=fft["train"]["code_sha256"])
            todo = [("K", definition(None, variants, context), "K = AP + F", None),
                    ("K + E0", definition(recipe(doc, ["E0"]), variants, context), "K + E0 (= AP + E + F)", "E0")]
            for c in fin:
                if name(c) not in ("K", "K + E0"):
                    todo.append((name(c), definition(defs[c]["energy"], variants, context), f"K + {c} energy recipe", c))
            for i, (cid, d, change, arm) in enumerate(todo):
                fit("full", cid, d, dict(kind="full model", change=change, arm=arm), len(todo) - i - 1)
    atomic_write_json(output / "stages.json", dict(stages=stages, selection=selection, seeds=seeds, definitions=defs,
                                                    provenance=provenance, checks=checks, dropped=builder.dropped))
    preview = ife._resolve(a.energy_train).parent / "preview.png"
    rep.write(output, doc, runner.registry, stages, selection, seeds, val, analysis, checks, variants, builder,
              preview if preview.exists() else None)
    print("Energy ablation report:", output / "report.html", flush=True)


def equality(builder, doc, K):
    """Plan §5: the E0 recipe reproduces the legacy energy block bit for bit, alone and inside K (= AP + E + F)."""
    E0 = recipe(doc, ["E0"])
    out = {}
    for label, ctx in (("E0 = all22 + legacy energy block", {}), ("K + E0 = AP + E + F", K)):
        if ctx is None:
            out[label] = "not checked (no polar/FFT tables)"
            continue
        a, b = builder.build(dict(ctx, energy=E0)), builder.build(dict(ctx, energy=True))
        same = all(np.array_equal(x["X"], y["X"], equal_nan=True) and list(x["feature_names"]) == list(y["feature_names"])
                   for x, y in zip(a, b))
        if not same:
            raise ValueError(f"{label}: the E0 recipe does not reproduce the legacy matrix")
        out[label] = f"identical ({a[0]['X'].shape[1]} inputs)"
    return out


def dry_run(doc, builder, K, checks):
    n22 = builder.train["X"].shape[1]
    print("== individual (all22 + energy recipe)")
    for c in doc["configs"]:
        rec = recipe(doc, [c["id"]])
        tr, _ = builder.build(dict(energy=rec) if rec else {})
        vs = [x["vs"] for x in doc["comparisons"] if x["candidate"] == c["id"]]
        print(f"  {c['id']:<8} +{tr['X'].shape[1] - n22:>3} columns ({len(tr.get('asinh_columns', []))} asinh)  "
              f"vs {', '.join(vs) or '-':<8} {c['kind']:<15} {json.dumps(rec)}")
    print("  conflicts:", "; ".join(" x ".join(p) for p in doc["conflicts"]), "| fallback pair:",
          " + ".join(doc["fallback_pair"]))
    if K:
        tr, _ = builder.build(K)
        print(f"== full model: K = AP + F has {tr['X'].shape[1]} inputs ({tr['X'].shape[1] - n22} beyond all22)")
    print("Checks:", json.dumps(checks))
    print("Maximum fits:", MAX_FITS, "=", sum(MAX_FITS.values()), "configurations x 3 seeds")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--train", default="runs/dataset-v2-matched-train")
    ap.add_argument("--val", default="runs/dataset-v2-matched-val")
    ap.add_argument("--image-train", default="runs/image-features-v2/train.npz", help="legacy energy block (E0)")
    ap.add_argument("--image-val", default="runs/image-features-v2/val.npz")
    ap.add_argument("--energy-train", default="runs/energy-ablations-v1/train.npz",
                    help="energy-variant table (scripts.features.extract_energy_variants)")
    ap.add_argument("--energy-val", default="runs/energy-ablations-v1/val.npz")
    ap.add_argument("--polar-train", default="runs/polar-ablations-v1/train.npz", help="full model: AP columns")
    ap.add_argument("--polar-val", default="runs/polar-ablations-v1/val.npz")
    ap.add_argument("--fft-train", default="runs/fft-ablations-v1/train.npz", help="full model: F columns")
    ap.add_argument("--fft-val", default="runs/fft-ablations-v1/val.npz")
    ap.add_argument("--output", required=True)
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--until", choices=("individual", "combination", "full"), default="full")
    ap.add_argument("--dry-run", action="store_true", help="print resolved recipes, column counts and checks; no fitting")
    ap.add_argument("--report-only", action="store_true", help="no fitting; report what is complete")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
