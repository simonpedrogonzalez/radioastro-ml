"""Fourier-feature ablations (docs/fft_ablation_plan.md): individual versions, interactions, block combinations,
then the existing image blocks. Every configuration is all22 (+ dirty task) + a Fourier block, fitted with
ml.image_feature_experiment.fit_set (xgb_mlp: deterministic XGB experts, source-held-out OOF, seeds 42/43/44 for
the second-stage MLP), selected on validation as every earlier run. Test is untouched.

  # 1. feature tables (once per split; CPU only)
  python -m scripts.features.extract_fourier_variants --run runs/dataset-v2-matched-train --output runs/fft-ablations-v1/train.npz --jobs 8
  python -m scripts.features.extract_fourier_variants --run runs/dataset-v2-matched-val --output runs/fft-ablations-v1/val.npz --jobs 8
  # 2. all stages + report (resumable: completed configurations with matching hashes are reused)
  python -m ml.fft_ablation --output ml/runs/fft-ablations-v1 --jobs 8
  # §11 (stages D/E): the peak-component tables, then the same command (completed fits are reused)
  python -m scripts.features.extract_fourier_peaks --run runs/dataset-v2-matched-train --output runs/fft-ablations-v1/peaks_train.npz --jobs 8
  python -m scripts.features.extract_fourier_peaks --run runs/dataset-v2-matched-val --output runs/fft-ablations-v1/peaks_val.npz --jobs 8
  # §12 (stages PH/PH-full): the residual phase tables, then the same command
  python -m scripts.features.extract_fourier_phase --run runs/dataset-v2-matched-train --output runs/fft-ablations-v1/phase_train.npz --jobs 8
  python -m scripts.features.extract_fourier_phase --run runs/dataset-v2-matched-val --output runs/fft-ablations-v1/phase_val.npz --jobs 8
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
  D      §11 first pass (config representation.configs): linear shares Clin/Rlin, and P10 / RI10 / P10+RI10 at the
         same ten distinct peaks (separate table: scripts.features.extract_fourier_peaks -> --peaks-train/--peaks-val);
  E      §11 confirmation on energy+radial + [F] for representation.confirmation.channels (set after reviewing D).
  PH     §12 (config phase): P = R0 (reused) + residual amplitude shares Ramp, + M2 / M4 / M2+M4 phase moments
         (separate table: scripts.features.extract_fourier_phase -> --phase-train/--phase-val);
  PH-full §12 on the original-FFT full context I = energy+radial + [C0+R0]: I + Ramp, then + the lowest-eC and
         lowest-J phase rows of PH (<= 2 distinct).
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

    def __init__(self, train, val, fft, image=None, peaks=None, phase=None, phasec=None):
        self.train, self.val, self.fft, self.image, self.peaks, self.phase = train, val, fft, image, peaks, phase
        self.phasec = phasec
        self.phccol = {n: j for j, n in enumerate(phasec["train"]["names"])} if phasec else {}
        self.control = np.asarray(train["mask"]) == 0
        self.col = {n: j for j, n in enumerate(fft["train"]["names"])}
        self.pcol = {n: j for j, n in enumerate(peaks["train"]["names"])} if peaks else {}
        self.phcol = {n: j for j, n in enumerate(phase["train"]["names"])} if phase else {}
        self.mads = {}   # control MAD of each share column used (tiny MAD -> undefined z, reported)

    def control_z(self, n, a, b):
        """Training-control z of a share column (train values a, val values b)."""
        ref = a[self.control][:, None]
        med = np.nanmedian(ref)
        self.mads[n] = float(1.4826 * np.nanmedian(np.abs(ref - med)))
        return excess(a[:, None], ref)[:, 0], excess(b[:, None], ref)[:, 0], n + ".z"

    def fourier(self, columns):
        """Variant columns (shares -> training-control z), '<share>@lin' = the same share on the linear scale
        (10**log share, then the same control z; §11.1), pk.* peak components (§11.2, used directly) and ph.* phase-table
        columns (§12: amplitude shares -> control z, moments directly)."""
        from scripts.features import fourier_phase as fph, fourier_phase_c as fpc
        names, tr, va = [], [], []
        for n in columns:
            if n.startswith(fpc.PREFIX):                          # CLEAN-model phase table (Week 14 C extension)
                if n not in fpc.INPUTS:
                    raise ValueError(f"{n}: not a C phase-table model input")
                j = self.phccol[n]
                a, b = self.phasec["train"]["X"][:, j], self.phasec["val"]["X"][:, j]
                if fpc.is_share(n):
                    a, b, n = self.control_z(n, a, b)
                names.append("fft." + n); tr.append(a); va.append(b)
                continue
            if n.startswith("ph."):
                if n not in fph.NAMES[:len(fph.AMP) + len(fph.MOMENTS)]:
                    raise ValueError(f"{n}: not a §12 model input")
                j = self.phcol[n]
                a, b = self.phase["train"]["X"][:, j], self.phase["val"]["X"][:, j]
                if fph.is_share(n):
                    a, b, n = self.control_z(n, a, b)
                names.append("fft." + n); tr.append(a); va.append(b)
                continue
            if n.startswith("pk."):
                j = self.pcol[n]
                names.append("fft." + n); tr.append(self.peaks["train"]["X"][:, j]); va.append(self.peaks["val"]["X"][:, j])
                continue
            base, linear = n.removesuffix("@lin"), n.endswith("@lin")
            j = self.col[base]
            a, b = self.fft["train"]["X"][:, j], self.fft["val"]["X"][:, j]
            if linear:
                if not fv.is_share(base):
                    raise ValueError(f"{n}: only share columns have a linear version")
                a, b, n = 10. ** a, 10. ** b, base + ".lin"
            if fv.is_share(base):
                a, b, n = self.control_z(n, a, b)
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
    if tr.get("pca_groups"):           # fit-time PCA (ml.profile_pca): same raw columns, different model inputs
        h.update(json.dumps(tr["pca_groups"]).encode())
    if tr.get("asinh_columns"):        # fit-time asinh (ml.energy_asinh): same raw columns, different model inputs
        h.update(("asinh" + json.dumps(tr["asinh_columns"])).encode())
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
        n_features = int(tr.get("n_model_inputs", tr["X"].shape[1]))     # PCA arms: inputs after compression (fitted rank)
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
            if tr.get("pca_groups"):
                from ml import profile_pca
                seconds = profile_pca.fit_set(tr, va, folder, self.seeds, self.jobs)
            elif tr.get("asinh_columns"):
                from ml import energy_asinh
                seconds = energy_asinh.fit_set(tr, va, folder, self.seeds, self.jobs)
            else:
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


def peaks_table(path, root, data, split):
    """One split's §11.2 peak-component table joined to data's rows, with its code hash (names/version checked)."""
    from scripts.features import fourier_peaks as fp
    t = ife.load_table(path, root, data, split)
    if t["names"] != list(fp.NAMES):
        raise ValueError(f"{path}: columns differ from scripts/features/fourier_peaks.py NAMES (re-extract)")
    with np.load(ife._resolve(path), allow_pickle=False) as z:
        t["code_sha256"], version = str(z["code_sha256"]), int(z["feature_version"])
    if version != fp.FEATURE_VERSION:
        raise ValueError(f"{path}: feature version {version}, code is {fp.FEATURE_VERSION} (re-extract)")
    return t


def peaks_checks(t, fft_split, path="peaks table"):
    """The selected peaks are exactly those behind the variant table's peak.k1/k3/k10 (log10 of summed |U|² equals
    them), and missingness is consistent (p, Re, Im, u, v missing exactly where a rank is unavailable)."""
    from scripts.features import fourier_peaks as fp
    col, vcol = {n: j for j, n in enumerate(t["names"])}, {n: j for j, n in enumerate(fft_split["names"])}
    X = t["X"]
    for ch in fp.CHANNELS:
        for k in (1, 3, 10):
            with np.errstate(divide="ignore", invalid="ignore"):
                s = np.log10(sum(X[:, col[f"pk.{ch}.p{j}"]] for j in range(1, k + 1)))
            ref = fft_split["X"][:, vcol[f"{ch}.base.peak.k{k}"]]
            avail = X[:, col[f"pk.{ch}.avail{k}"]] == 1
            if not np.allclose(s[avail], ref[avail], rtol=0, atol=1e-9):
                raise ValueError(f"{path}: {ch} peaks differ from the variant table's peak.k{k} (stale table?)")
        for j in range(1, fp.N_PEAKS + 1):
            miss = X[:, col[f"pk.{ch}.avail{j}"]] == 0
            for key in ("p", "re", "im", "u", "v"):
                if not np.array_equal(np.isnan(X[:, col[f"pk.{ch}.{key}{j}"]]), miss):
                    raise ValueError(f"{path}: pk.{ch}.{key}{j} missing where rank {j} is available, or vice versa")


def load_peaks(a, train, val, fft):
    """The §11.2 peak-component tables, or None if absent. Checks before any fit: same code for train/val, the
    selected peaks are exactly those behind the variant table's peak.k1/k3/k10 (log10 of summed |U|² equals them),
    and missingness is consistent (p, Re, Im, u, v missing exactly where a rank is unavailable)."""
    if not all(ife._resolve(p).exists() for p in (a.peaks_train, a.peaks_val)):
        return None
    out = {}
    for split, path, data in (("train", a.peaks_train, train), ("val", a.peaks_val, val)):
        t = peaks_table(path, getattr(a, split), data, split)
        peaks_checks(t, fft[split], path)
        out[split] = t
    if out["train"]["code_sha256"] != out["val"]["code_sha256"]:
        raise SystemExit("Train and validation peak tables were extracted with different feature code")
    return out


def representation(recipes, runner, peaks, winners, stages, selection):
    """§11: stage D = linear shares and the P10 / RI10 / P10+RI10 peak arms (config representation.configs, kept out
    of the stage A-C selection); stage E = matched confirmation on the frozen incumbent energy+radial + [F] for the
    explicitly listed channels: A = +P10, B = A with F's share columns linear, C = A + RI10, D = B + RI10.
    B/D are skipped (inapplicable) when F has no share column of those channels."""
    doc = recipes.get("representation")
    if not doc:
        return
    if peaks is None:
        print("Stages D/E skipped: no --peaks-train/--peaks-val tables (python -m scripts.features.extract_fourier_peaks)",
              flush=True)
        return
    from scripts.features import fourier_peaks as fp

    def definition(context, cols):
        d = dict(context=context, columns=cols)
        if any(n.startswith("pk.") for n in cols):
            d["peaks_code"] = peaks["train"]["code_sha256"]
        return d
    for i, c in enumerate(doc["configs"]):
        pk = c.get("peaks")
        cols = c["columns"] + ([n for part in pk["parts"] for n in fp.columns(pk["channel"], part)] if pk else [])
        if runner.ensure(c["id"], definition([], cols), dict(stage="D", channel=c["channel"], change=c["change"],
                                                             compare=c["compare"]), len(doc["configs"]) - i - 1):
            stages["D"].append(c["id"])
    conf = doc.get("confirmation") or {}
    chans, F = conf.get("channels") or [], conf.get("fourier") or (winners[0] if winners else None)
    inc = f"energy+radial + [{F}]"
    if not chans or inc not in runner.registry:
        return
    tag = "+".join(chans)
    fcols = runner.registry[inc]["definition"]["columns"]
    p10 = [n for ch in chans for n in fp.columns(ch, "controls") + fp.columns(ch, "p")]
    ri = [n for ch in chans for n in fp.columns(ch, "ri")]
    lin = [n + "@lin" if fv.is_share(n) and n.split(".")[0] in chans else n for n in fcols]
    A, B, C, D = (f"{inc} + P10[{tag}]", f"{inc} + P10[{tag}], linear shares", f"{inc} + P10+RI10[{tag}]",
                  f"{inc} + P10+RI10[{tag}], linear shares")
    arms = [(A, fcols + p10, [(inc, f"Do the {tag} peak powers add to the incumbent?")]),
            (C, fcols + p10 + ri, [(A, f"Does {tag} Re/Im add to the peak powers (incumbent + P10)?")])]
    if lin != fcols:
        arms += [(B, lin + p10, [(A, f"Linear instead of log shares for {tag} (incumbent + P10)?")]),
                 (D, lin + p10 + ri, [(B, f"Does {tag} Re/Im add with linear shares?"),
                                      (C, f"Linear instead of log shares for {tag}, with Re/Im?")])]
    selection["confirmation"] = dict(fourier=F, channels=chans, linear_applicable=lin != fcols)
    for i, (cid, cols, cmp) in enumerate(arms):
        if runner.ensure(cid, definition(["energy", "radial"], cols),
                         dict(stage="E", channel=tag, context="energy+radial", change=f"incumbent {inc} arm",
                              compare=[dict(vs=v, question=q) for v, q in cmp]), len(arms) - i - 1):
            stages["E"].append(cid)


def phase_table(path, root, data, split):
    """One split's §12 phase table joined to data's rows, with its code hash (names/version checked)."""
    from scripts.features import fourier_phase as fph
    t = ife.load_table(path, root, data, split)
    if t["names"] != list(fph.NAMES):
        raise ValueError(f"{path}: columns differ from scripts/features/fourier_phase.py NAMES (re-extract)")
    with np.load(ife._resolve(path), allow_pickle=False) as z:
        t["code_sha256"], version = str(z["code_sha256"]), int(z["feature_version"])
    if version != fph.FEATURE_VERSION:
        raise ValueError(f"{path}: feature version {version}, code is {fph.FEATURE_VERSION} (re-extract)")
    return t


def phasec_table(path, root, data, split):
    """One split's CLEAN-model phase table (scripts/features/fourier_phase_c.py) joined to data's rows."""
    from scripts.features import fourier_phase_c as fpc
    t = ife.load_table(path, root, data, split)
    if t["names"] != list(fpc.NAMES):
        raise ValueError(f"{path}: columns differ from scripts/features/fourier_phase_c.py NAMES (re-extract)")
    with np.load(ife._resolve(path), allow_pickle=False) as z:
        t["code_sha256"], version = str(z["code_sha256"]), int(z["feature_version"])
    if version != fpc.FEATURE_VERSION:
        raise ValueError(f"{path}: feature version {version}, code is {fpc.FEATURE_VERSION} (re-extract)")
    return t


def phasec_table_checks(X, fft_split, path="C phase table"):
    """C table vs the variant table: amplitude-ranked power shares equal C.base.S.* (same cells, same ranking), zero
    spectra agree, moments within [-1, 1]."""
    from scripts.features import fourier_phase_c as fpc
    col, vcol = {n: j for j, n in enumerate(fpc.NAMES)}, {n: j for j, n in enumerate(fft_split["names"])}
    zero = X[:, col["ph.C.zero"]] == 1
    worst = 0.
    for cut, _, _ in fpc.CUTS:
        mine, ref = X[:, col[f"ph.C.diag.P.{cut}"]], fft_split["X"][:, vcol[f"C.base.S.{cut}"]]
        if not np.array_equal(np.isnan(mine), np.isnan(ref)):
            raise ValueError(f"{path}: zero/missing spectra differ from the variant table's C.base.S.{cut}")
        ok = ~np.isnan(ref)
        d = float(np.max(np.abs(mine[ok] - ref[ok]))) if ok.any() else 0.
        if d > 1e-9:
            raise ValueError(f"{path}: amplitude-ranked power share {cut} differs from C.base.S by {d:g} (stale table?)")
        worst = max(worst, d)
    for n in fpc.INPUTS:
        if not np.array_equal(np.isnan(X[:, col[n]]), zero):
            raise ValueError(f"{path}: {n} missing where the spectrum is not zero, or vice versa")
    m = X[:, [col[n] for n in fpc.MOMENTS]]
    if np.nanmax(np.abs(m), initial=0) > 1 + 1e-12:
        raise ValueError(f"{path}: a C phase moment lies outside [-1, 1]")
    return dict(rows=len(X), zero_spectra=int(zero.sum()), max_power_share_diff_vs_C_base=worst,
                nyquist_amp_frac_max=float(np.nanmax(X[:, col["ph.C.diag.nyquist_amp_frac"]], initial=0)))


def load_phase(a, train, val, fft):
    """The §12 phase tables, or None if absent. Checks before any fit: same code/version for train and val; the
    amplitude-ranked cells give exactly R0's power shares (ph.R.diag.P.* = R.base.S.*, atol 1e-9), so support,
    cutoffs and ranking are R0's; zero spectra agree with R0's missing shares; every value is missing exactly for a
    zero spectrum; |M2|, |M4| <= 1. Returns the tables plus the check summary."""
    if not all(ife._resolve(p).exists() for p in (a.phase_train, a.phase_val)):
        return None
    out, checks = {}, {}
    for split, path, data in (("train", a.phase_train, train), ("val", a.phase_val, val)):
        t = phase_table(path, getattr(a, split), data, split)
        checks[split] = phase_table_checks(t["X"], fft[split], path)
        out[split] = t
    if out["train"]["code_sha256"] != out["val"]["code_sha256"]:
        raise SystemExit("Train and validation phase tables were extracted with different feature code")
    out["checks"] = checks
    return out


def phase_table_checks(X, fft_split, path="phase table"):
    from scripts.features import fourier_phase as fph
    col, vcol = {n: j for j, n in enumerate(fph.NAMES)}, {n: j for j, n in enumerate(fft_split["names"])}
    zero = X[:, col["ph.R.zero"]] == 1
    worst = 0.
    for cut, _, _ in fph.CUTS:
        mine, ref = X[:, col[f"ph.R.diag.P.{cut}"]], fft_split["X"][:, vcol[f"R.base.S.{cut}"]]
        if not np.array_equal(np.isnan(mine), np.isnan(ref)):
            raise ValueError(f"{path}: zero/missing spectra differ from the variant table's R.base.S.{cut}")
        ok = ~np.isnan(ref)
        d = float(np.max(np.abs(mine[ok] - ref[ok]))) if ok.any() else 0.
        if d > 1e-9:
            raise ValueError(f"{path}: amplitude-ranked power share {cut} differs from R0's by {d:g} (stale table?)")
        worst = max(worst, d)
    for n in (*fph.AMP, *fph.MOMENTS):
        if not np.array_equal(np.isnan(X[:, col[n]]), zero):
            raise ValueError(f"{path}: {n} missing where the spectrum is not zero, or vice versa")
    m = X[:, [col[n] for n in fph.MOMENTS]]
    if np.nanmax(np.abs(m), initial=0) > 1 + 1e-12:
        raise ValueError(f"{path}: a phase moment lies outside [-1, 1]")
    return dict(rows=len(X), zero_spectra=int(zero.sum()), max_power_share_diff_vs_R0=worst,
                nyquist_amp_frac_max=float(np.nanmax(X[:, col["ph.R.diag.nyquist_amp_frac"]], initial=0)))


def phase(recipes, runner, tables, image, stages, selection, seeds, val):
    """§12. Stage PH: P = R0 (reused, never relabelled) and the four arms of config phase.configs. Stage PH-full, once
    the three phase rows are complete and the energy/radial tables exist: I = energy+radial + [C0+R0] (the existing
    stage C reference, reused when present), I + Ramp, and I + Ramp + the blocks of the lowest-eC / lowest-J phase
    row (<= 2 distinct; ties: fewer inputs, then id)."""
    doc = recipes.get("phase")
    if not doc:
        return
    if tables is None:
        print("Stage PH skipped: no --phase-train/--phase-val tables (python -m scripts.features.extract_fourier_phase)",
              flush=True)
        return
    from scripts.features import fourier_phase as fph
    code = tables["train"]["code_sha256"]
    by_id = {c["id"]: c for c in doc["configs"]}

    def definition(context, base, blocks):
        d = dict(context=context, columns=base + [n for b in blocks for n in fph.BLOCKS[b]])
        if blocks:
            d["phase_code"] = code
        return d
    ref = doc["reference"]
    rcols = recipes["by_id"][ref]["columns"]
    if ref not in runner.registry and runner.ensure(ref, dict(context=[], columns=rcols),
                                                    dict(stage="A", channel="R", change=recipes["by_id"][ref]["change"])):
        stages["PH"].append(ref)
    for i, c in enumerate(doc["configs"]):
        if runner.ensure(c["id"], definition([], rcols, c["blocks"]),
                         dict(stage="PH", channel="R", change=c["change"], blocks=c["blocks"], compare=c["compare"]),
                         len(doc["configs"]) - i - 1):
            stages["PH"].append(c["id"])
    rows = [r for r in doc["phase_rows"] if r in stages["PH"]]
    if len(rows) < len(doc["phase_rows"]):
        return
    means = stage_means(runner.output, runner.registry, rows, seeds, val)
    choices = []
    for key in ("eC", "J"):
        b = best(means, rows, key, runner.registry)
        selection[f"phase {key}"] = b
        if b not in choices:
            choices.append(b)
    selection["phase_choices"] = choices
    if image is None:
        print("Stage PH-full skipped: no --image-train/--image-val tables", flush=True)
        return
    full = doc["full"]
    ctx = "+".join(full["context"])
    inc = f"{ctx} + [{full['fourier']}]"
    fcols = recipes["by_id"][full["fourier"]]["columns"]
    if inc not in runner.registry:
        if runner.ensure(inc, dict(context=full["context"], columns=fcols),
                         dict(stage="C", channel="CR", context=ctx, fourier=full["fourier"], reference=True,
                              adds_to=None, change=f"all22 + {ctx} + Fourier set {full['fourier']}")) is None:
            return
        stages["PH-full"].append(inc)
    ramp = f"{inc} + Ramp"
    todo = [(ramp, ["Ramp"], [(inc, "Full context: does accumulated residual amplitude help?")])]
    for c in choices:
        extra = [b for b in by_id[c]["blocks"] if b != "Ramp"]
        won = "/".join(k for k in ("eC", "J") if selection[f"phase {k}"] == c)
        todo.append((f"{inc} + Ramp+{'+'.join(extra)}", by_id[c]["blocks"],
                     [(ramp, f"Full context: does {' + '.join(extra)} (lowest {won} phase row) add to Ramp?")]))
    for i, (cid, blocks, cmp) in enumerate(todo):
        if runner.ensure(cid, definition(full["context"], fcols, blocks),
                         dict(stage="PH-full", channel="CR", context=ctx, change=f"{inc} + {' + '.join(blocks)}",
                              blocks=blocks, compare=[dict(vs=v, question=q) for v, q in cmp]), len(todo) - i - 1):
            stages["PH-full"].append(cid)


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
    peaks = load_peaks(a, train, val, fft)
    phase_tables = load_phase(a, train, val, fft)
    runner = Runner(output, Builder(train, val, fft, image, peaks, phase_tables), seeds, a.jobs, provenance,
                    fit=not a.report_only)
    stages = {"A": [], "B-int": [], "B-comb": [], "C": [], "D": [], "E": [], "PH": [], "PH-full": []}
    winners = []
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
    representation(recipes, runner, peaks, winners, stages, selection)
    phase(recipes, runner, phase_tables, image, stages, selection, seeds, val)
    atomic_write_json(output / "control_mads.json", runner.builder.mads)
    atomic_write_json(output / "stages.json", dict(stages=stages, selection=selection, seeds=seeds,
                                                    config=str(a.config), provenance=provenance,
                                                    train=str(a.train), val=str(a.val),
                                                    fft_tables=[str(a.fft_train), str(a.fft_val)],
                                                    image_tables=[str(a.image_train), str(a.image_val)] if image else None,
                                                    peaks_tables=[str(a.peaks_train), str(a.peaks_val)] if peaks else None,
                                                    phase_tables=[str(a.phase_train), str(a.phase_val)] if phase_tables else None,
                                                    phase_checks=phase_tables["checks"] if phase_tables else None))
    from ml import fft_ablation_report
    fft_ablation_report.write(output, recipes, runner.registry, stages, selection, seeds, val,
                              boots=recipes["bootstrap"], margin=recipes["practical_margin"],
                              extraction=[ife._resolve(str(p) + ".json") for p in (a.fft_train, a.fft_val)],
                              backend_check=ife._resolve(a.backend_check) if a.backend_check else None,
                              radial_check=ife._resolve(a.radial_check) if a.radial_check else None,
                              phase=dict(checks=phase_tables["checks"], preview=ife._resolve(a.phase_preview),
                                         extraction=[ife._resolve(str(p) + ".json") for p in (a.phase_train, a.phase_val)])
                              if phase_tables else None)
    print("FFT ablation report:", output / "report.html", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="runs/dataset-v2-matched-train")
    ap.add_argument("--val", default="runs/dataset-v2-matched-val")
    ap.add_argument("--fft-train", default="runs/fft-ablations-v1/train.npz")
    ap.add_argument("--fft-val", default="runs/fft-ablations-v1/val.npz")
    ap.add_argument("--image-train", default="runs/image-features-v2/train.npz", help="energy/radial table (stage C)")
    ap.add_argument("--image-val", default="runs/image-features-v2/val.npz")
    ap.add_argument("--peaks-train", default="runs/fft-ablations-v1/peaks_train.npz",
                    help="scripts.features.extract_fourier_peaks table (§11 stages D/E; skipped if absent)")
    ap.add_argument("--peaks-val", default="runs/fft-ablations-v1/peaks_val.npz")
    ap.add_argument("--phase-train", default="runs/fft-ablations-v1/phase_train.npz",
                    help="scripts.features.extract_fourier_phase table (§12 stages PH/PH-full; skipped if absent)")
    ap.add_argument("--phase-val", default="runs/fft-ablations-v1/phase_val.npz")
    ap.add_argument("--phase-preview", default="runs/fft-ablations-v1/phase_preview.png",
                    help="extract_fourier_phase --preview figure, copied into the report if present")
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
