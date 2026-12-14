"""Feature catalogue for feature selection (docs/feature_selection_plan.md §3): every block already built by the
ablation campaigns, addressable by one name, combinable into one input matrix.

  python -m ml.feature_catalogue --list                  # every unit the configured tables allow, with column counts
  python -m ml.feature_catalogue --dry-run               # FULL matrix of config/feature_selection.json: units, columns, NaN
  python -m ml.feature_catalogue --commands              # extraction commands for every table, split and dataset part

Datasets may be verified run folders or dataset-v2.1 manifests (dataset-v2-220-* join the v2, ext62 and small28
runs). Feature tables are extracted per run (part) and joined here in the manifest's row order; each part's table is
gated against its own run (split npz and plan hashes, case/row ids), parts must share names and code, and the
cross-table checks (peaks vs variant shares, phase vs R0, energy log10 s) run on the joined tables.

Units (a unit is one recipe block, as in the ablations):
  all22                  the 22 base features (load_split all22 + dirty task)
  image:energy, image:radial          legacy blocks of the image-feature table
  fft:<id>               a config/fft_ablations.json recipe (stage A/B configs and §11 representation configs)
  phase:Ramp|M2|M4       §12 residual amplitude shares / phase moments
  radii:<id>, harmonic:<id>, paper:<id>   config/radii_ablations.json, config/radial_fourier_ablations.json (+ §8 arms)
  energy:<id>            config/energy_ablations.json recipes
Columns are produced by the owning family's Builder, never re-implemented here, so train-only transforms (control z,
fold-local asinh, fold-local PCA) and the gates applied when tables load (code hashes, diag checks) are the
ablations'. A column shared by several units must have identical values; it is present when any selected unit
holds it. A column may not be PCA-grouped or asinh-compressed in one unit and plain in another, and PCA and asinh
units cannot be in one set (the fit code has one fold-local path per configuration). split_columns turns a unit into
one unit per column (not for PCA units): with "split_columns": ["all22"] every base feature is a removable unit
all22/<name>; names of split units still work in baselines and are expanded to their parts. Paths containing "test" are refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from ml import energy_ablation as ea
from ml import energy_asinh
from ml import fft_ablation as fa
from ml import image_feature_experiment as ife
from ml import multitask as mt
from ml import profile_pca
from ml import radial_ablation as ra
from scripts.features.extract import file_sha256

CONFIG = "config/feature_selection.json"
BASE = "all22"
IMAGE_BLOCKS = ("energy", "radial")


def refuse_test(path):
    names = (Path(str(path)).name.lower(), Path(str(path)).parent.name.lower())
    if any(re.search(r"(^|[^a-z])test([^a-z]|$)", n) for n in names):
        raise SystemExit(f"{path}: feature selection never reads test data")
    return path


def load_config(path=CONFIG):
    cfg = json.loads(ife._resolve(path).read_text())
    for k in ("train", "val"):
        refuse_test(cfg["data"][k])
    for v in cfg["tables"].values():
        for s in ("train", "val"):
            refuse_test(v.format(split=s, part="part"))
    units = list(cfg["fixed"]) + list(cfg["candidates"])
    if len(set(units)) != len(units):
        raise ValueError(f"{path}: a unit is listed twice (fixed and candidates must be disjoint)")
    cfg["path"] = str(path)
    return cfg


# ---------------------------------------------------------------- unit specifications

def unit_specs():
    """{unit: dict(kind, payload, tables, change)} of every unit the configs define (tables not yet checked)."""
    specs = {BASE: dict(kind="base", payload=None, tables=(), change="the 22 base features (all22)")}
    for b in IMAGE_BLOCKS:
        specs[f"image:{b}"] = dict(kind="image", payload=b, tables=("image",), change=f"legacy {b} block of the image table")
    fdoc = fa.load_recipes()
    for c in fdoc["configs"]:
        if c["id"] != "B":
            specs[f"fft:{c['id']}"] = dict(kind="fft", payload=list(c["columns"]), tables=("fft",), change=c["change"])
    from scripts.features import fourier_peaks as fp, fourier_phase as fph
    for c in fdoc.get("representation", {}).get("configs", []):
        pk = c.get("peaks")
        cols = list(c["columns"]) + ([n for part in pk["parts"] for n in fp.columns(pk["channel"], part)] if pk else [])
        specs[f"fft:{c['id']}"] = dict(kind="fft", payload=cols, tables=("fft", "peaks") if pk else ("fft",),
                                       change=c["change"])
    for b, cols in fph.BLOCKS.items():
        specs[f"phase:{b}"] = dict(kind="fft", payload=list(cols), tables=("fft", "phase"),
                                   change=f"§12 residual {b} (fourier_phase.py)")
    from scripts.features import fourier_phase_c as fpc
    specs["phase:C"] = dict(kind="fft", payload=list(fpc.INPUTS), tables=("fft", "phasec"),
                            change="Week 14 C-model amplitude shares + CM2/CM4 (fourier_phase_c.py)")
    for fam, key in (("radii", "radii"), ("harmonics", "harmonic")):
        doc = ra.load_family(ra.CONFIGS[fam])
        for c in doc["configs"]:
            if c["id"] != "B":
                specs[f"{key}:{c['id']}"] = dict(kind="ra", payload={key: ra.settings(doc, [c["id"]])}, tables=("polar",),
                                                 change=c["change"])
        if fam == "harmonics":
            for c in doc["paper"]["configs"]:
                specs[f"paper:{c['id']}"] = dict(kind="ra", payload=dict(paper=dict(arm=c["arm"])),
                                                 tables=("polar", "paper"), change=c["change"])
    edoc = ea.load_doc()
    for c in edoc["configs"]:
        rec = ea.recipe(edoc, [c["id"]])
        if rec:
            specs[f"energy:{c['id']}"] = dict(kind="ra", payload=dict(energy=rec), tables=("image", "energy"),
                                              change=c.get("change", c["id"]))
    return specs


# ---------------------------------------------------------------- tables

LOADERS = dict(image=ife.load_table, fft=fa.load_fft_table, peaks=fa.peaks_table, phase=fa.phase_table,
               phasec=fa.phasec_table, polar=ra.load_polar, paper=ra.load_paper, energy=ea.load_variants)
EXTRACTORS = dict(image="extract", fft="extract_fourier_variants", peaks="extract_fourier_peaks",
                  phase="extract_fourier_phase", phasec="extract_fourier_phase_c", polar="extract_polar_features",
                  paper="extract_paper_profiles",
                  energy="extract_energy_variants")
ORDER = tuple(EXTRACTORS)


def part_runs(root):
    """[(tag, run folder)] of a dataset: one part ('', root) for a verified run folder, one per manifest part."""
    if not mt.is_manifest(root):
        return [("", str(root))]
    m = json.loads(ife._resolve(root).read_text())
    return [(e["tag"], e["run"]) for e in m["parts"] if e["kept"]]


def table_files(cfg, name):
    """{split: [(tag, run, table path)]}; manifest datasets need {part} in the table pattern."""
    pattern = cfg["tables"].get(name)
    if pattern is None:
        return None
    out = {}
    for s in ("train", "val"):
        runs = part_runs(cfg["data"][s])
        if len(runs) > 1 and "{part}" not in pattern:
            raise SystemExit(f"tables.{name}: {cfg['data'][s]} has {len(runs)} parts; the pattern needs {{part}}")
        out[s] = [(t, r, refuse_test(pattern.format(split=s, part=t or "run"))) for t, r in runs]
    return out


def available(cfg, name):
    f = table_files(cfg, name)
    return bool(f) and all(ife._resolve(p).exists() for s in f.values() for _, _, p in s)


def load_data(cfg):
    tr = mt.load_split(ife._resolve(cfg["data"]["train"]), "train", ife.FEATURE_VIEW, dirty=True)
    va = mt.load_split(ife._resolve(cfg["data"]["val"]), "val", ife.FEATURE_VIEW, dirty=True)
    return tr, va


def joined(loader, files, data, split):
    """One split's table over every part: each part's table is loaded (and gated) against its own run with the
    family loader, then rows are placed in the dataset's (manifest) order. Parts must share names and code."""
    pieces = []
    tags = np.asarray(data["part"]).astype(str) if "part" in data else None
    for tag, run, path in files:
        if tags is None:
            idx, sub = np.arange(len(data["X"])), data
        else:
            idx = np.nonzero(tags == tag)[0]
            strip = lambda a: np.asarray([x.split("/", 1)[1] for x in map(str, np.asarray(a)[idx])])
            sub = dict(case_ids=strip(data["case_ids"]), row_ids=strip(data["row_ids"]))
        pieces.append((idx, path, loader(path, run, sub, split)))
    first = pieces[0][2]
    for _, path, t in pieces[1:]:
        for key in ("names", "code_sha256", "feature_version"):
            if t.get(key) != first.get(key):
                raise SystemExit(f"{path}: {key} differs from {pieces[0][1]} (extract every part with the same code)")
    X = np.full((len(data["X"]), len(first["names"])), np.nan)
    covered = np.zeros(len(data["X"]), bool)
    for idx, _, t in pieces:
        X[idx], covered[idx] = t["X"], True
    if not covered.all():
        raise ValueError(f"{split}: {int((~covered).sum())} rows belong to no table part")
    out = dict(first, X=X, path=[p for _, p, _ in pieces], file_sha256=[file_sha256(ife._resolve(p)) for _, p, _ in pieces])
    if "info" in first:
        infos = [t.get("info") for _, _, t in pieces]
        if any(i is None for i in infos):
            out["info"] = None
        elif "sampling_check" in first["info"]:
            out["info"] = dict(first["info"], sampling_check=dict(
                passed=all(i["sampling_check"]["passed"] for i in infos),
                sources=[x for i in infos for x in i["sampling_check"].get("sources", [])],
                failed={x: v for i in infos for x, v in i["sampling_check"].get("sources", {}).items()
                        if not v["passed"]}))
    return out


def load_tables(cfg, train, val, need, harmonics=True):
    """Load the tables `need` names with the ablations' loaders and gates (per dataset part, then joined). Raises
    SystemExit on a missing table or a failed gate. Returns ({table: {train, val, ...}}, {table: code/file hashes}).
    harmonics=False (no harmonic:/paper: unit selected): the polar harmonic sampling check does not gate, because it
    covers only radial_fourier columns; a failure is printed and recorded in the polar provenance."""
    need = set(need) | ({"fft"} if need & {"peaks", "phase", "phasec"} else set()) | ({"polar"} if "paper" in need else set())
    missing = [k for k in ORDER if k in need and not available(cfg, k)]
    if missing:
        raise SystemExit(f"Tables missing for the chosen units: {missing} (python -m ml.feature_catalogue --commands "
                         "prints the extraction commands)")
    T = {}
    for k in ORDER:
        if k not in need:
            continue
        f = table_files(cfg, k)
        T[k] = {s: joined(LOADERS[k], f[s], d, s) for s, d in (("train", train), ("val", val))}
    return T, check_tables(T, harmonics)


def needed_tables(units, specs):
    """Table kinds the units need, with the tables their loaders depend on."""
    need = {t for u in units if u in specs for t in specs[u]["tables"]}
    return need | ({"fft"} if need & {"peaks", "phase", "phasec"} else set()) | ({"polar"} if "paper" in need else set())


def check_tables(T, harmonics=True):
    """Gates of loaded tables {kind: {"train": fitting rows, "val": rows they are applied to}}: same feature code in
    both slots and the cross-table checks. Returns {kind: code/file hashes}."""
    code = {}
    for k, t in T.items():
        if k != "image" and t["train"]["code_sha256"] != t["val"]["code_sha256"]:
            raise SystemExit(f"Train and validation {k} tables were extracted with different feature code")
        code[k] = dict(code=t["train"].get("code_sha256"), files=t["train"]["file_sha256"] + t["val"]["file_sha256"])
    if "peaks" in T:
        for s in ("train", "val"):
            fa.peaks_checks(T["peaks"][s], T["fft"][s], f"{s} peaks tables")
    if "phase" in T:
        T["phase"]["checks"] = {s: fa.phase_table_checks(T["phase"][s]["X"], T["fft"][s], f"{s} phase tables")
                                for s in ("train", "val")}
    if "phasec" in T:
        T["phasec"]["checks"] = {s: fa.phasec_table_checks(T["phasec"][s]["X"], T["fft"][s], f"{s} C phase tables")
                                 for s in ("train", "val")}
    if "polar" in T:
        ra.check_prerequisites(T["polar"], sampling=harmonics)
        failed = {s: T["polar"][s]["info"]["sampling_check"].get("failed") for s in ("train", "val")
                  if not T["polar"][s]["info"]["sampling_check"]["passed"]}
        if failed and not harmonics:
            print("Polar harmonic (radial_fourier) sampling check FAILED but does not gate: no harmonic units selected."
                  " Parts/sources:", json.dumps(failed), flush=True)
            code["polar"]["harmonic_sampling_check"] = dict(passed=False, gating=False, sources=failed)
    if "paper" in T:
        bad = ra.paper_problems(T["paper"])
        if bad:
            raise SystemExit("Paper-profile tables:\n  " + "\n  ".join(bad))
    if "energy" in T:
        bad = ea.problems(T["energy"])
        if bad:
            raise SystemExit("Energy-variant tables:\n  " + "\n  ".join(bad))
    return code


def commands(cfg):
    """Extraction commands for every table the config's units need, per split and dataset part."""
    specs = unit_specs()
    need = {t for u in list(cfg["fixed"]) + list(cfg["candidates"]) if u in specs for t in specs[u]["tables"]}
    need |= ({"fft"} if need & {"peaks", "phase", "phasec"} else set()) | ({"polar"} if "paper" in need else set())
    lines = []
    for k in ORDER:
        if k in need:
            for s, files in table_files(cfg, k).items():
                for tag, run, path in files:
                    state = "exists" if ife._resolve(path).exists() else "missing"
                    lines.append(f"bin/submit ml-cpu python -m scripts.features.{EXTRACTORS[k]} --run {run} "
                                 f"--output {path} --jobs 8    # {k} {s} {tag or 'run'} ({state})")
    return lines


# ---------------------------------------------------------------- catalogue

class Catalogue:
    """Columns of a fixed universe of units, and input matrices of any subset (a Runner builder: build(definition))."""

    def __init__(self, train, val, tables, units, specs=None, split_columns=()):
        specs = specs or unit_specs()
        unknown = [u for u in units if u not in specs and not u.startswith(BASE + ":")]
        if unknown:
            raise ValueError(f"Unknown units {unknown}; python -m ml.feature_catalogue --list prints the available ones")
        self.train, self.val, self.T = train, val, tables
        self.base = list(map(str, train["feature_names"]))
        self.control = np.asarray(train["mask"]) == 0
        self.cols, self.owner, self.role, self.groups, self.change = {}, {}, {}, {}, {}
        self.dropped, self.split_parts = [], {}
        self._fb = self._rb = None
        for u in units:
            self.change[u] = specs[u]["change"] if u in specs else f"base column {u.split(':', 1)[1]}"
            self.owner[u] = self._unit(u, specs.get(u))
        for u in split_columns:
            if u not in self.owner:
                raise ValueError(f"split_columns: {u} is not a chosen unit")
            if any(self.role[n] != "plain" and self.role[n] != "asinh" for n in self.owner[u]):
                raise ValueError(f"split_columns: {u} has PCA groups; it can only be used whole")
            i = list(self.owner).index(u)
            items = list(self.owner.items())
            parts = [(f"{u}/{n}", [n]) for n in self.owner[u]]
            self.owner = dict(items[:i] + parts + items[i + 1:])
            self.split_parts[u] = [p for p, _ in parts]
            for p, _ in parts:
                self.change[p] = f"{self.change[u]} — column {p.split('/', 1)[1]}"
        bad = [n for n in self.cols if n not in self.base and np.isnan(self.cols[n][0]).all()]
        for n in bad:                                             # missing in every training row: dropped (ra rule)
            del self.cols[n]
            self.dropped.append(n)
        for u in self.owner:
            self.owner[u] = [n for n in self.owner[u] if n not in bad]
        for u, parts in self.split_parts.items():            # a split column dropped as all-missing: no unit left
            self.split_parts[u] = [p for p in parts if self.owner[p]]
        self.owner = {u: c for u, c in self.owner.items()
                      if c or not ("/" in u and u.split("/", 1)[0] in self.split_parts)}
        empty = [u for u, c in self.owner.items() if not c]
        if empty:
            raise ValueError(f"Units without any usable column: {empty}")
        self.order = {n: i for i, n in enumerate(self.base + [n for n in self.cols if n not in self.base])}

    # ---- unit columns, from the owning family's Builder
    def fb(self):
        if self._fb is None:
            if "fft" not in self.T:
                raise ValueError("FFT units need the fft table")
            self._fb = fa.Builder(self.train, self.val, self.T["fft"], self.T.get("image"), self.T.get("peaks"),
                                  self.T.get("phase"), self.T.get("phasec"))
        return self._fb

    def rb(self):
        if self._rb is None:
            polar = self.T.get("polar") or ea.empty_polar(self.train, self.val)
            fft = self.T.get("fft")
            if "energy" in self.T:
                b = ea.Builder(self.train, self.val, polar, self.T["image"], fft, self.T["energy"])
            else:
                b = ra.Builder(self.train, self.val, polar, self.T.get("image"), fft)
            b.paper_tables = self.T.get("paper")
            b.pcol = {n: j for j, n in enumerate(b.paper_tables["train"]["names"])} if b.paper_tables else {}
            self._rb = b
        return self._rb

    def _add(self, unit, name, a, b, role):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if name in self.cols:
            if not all(np.array_equal(x, y, equal_nan=True) for x, y in zip(self.cols[name], (a, b))):
                raise ValueError(f"Column {name} of {unit} differs from the same-named column of another unit")
            if self.role[name] != role:
                raise ValueError(f"Column {name} is '{self.role[name]}' in one unit and '{role}' in {unit}; "
                                 "choose one of the two units")
        else:
            self.cols[name], self.role[name] = (a, b), role
        return name

    def _unit(self, u, spec):
        if u == BASE:
            for j, n in enumerate(self.base):
                self.cols.setdefault(n, (self.train["X"][:, j], self.val["X"][:, j]))
                self.role.setdefault(n, "plain")
            return list(self.base)
        if u.startswith(BASE + ":"):
            n = u.split(":", 1)[1]
            if n not in self.base:
                raise ValueError(f"{u}: no base feature {n}")
            j = self.base.index(n)
            self.cols.setdefault(n, (self.train["X"][:, j], self.val["X"][:, j]))
            self.role.setdefault(n, "plain")
            return [n]
        missing = [t for t in spec["tables"] if t not in self.T]
        if missing:
            raise ValueError(f"{u} needs tables {missing}")
        if spec["kind"] == "image":
            n, A, V = ife.block_columns(spec["payload"], self.T["image"]["train"], self.T["image"]["val"], self.control, "R")
            return [self._add(u, x, A[:, i], V[:, i], "plain") for i, x in enumerate(n)]
        if spec["kind"] == "fft":
            n, A, V = self.fb().fourier(spec["payload"])
            return [self._add(u, x, a, b, "plain") for x, a, b in zip(n, A, V)]
        tr, va = self.rb().build(spec["payload"])
        names = list(map(str, tr["feature_names"]))
        role = {j: "plain" for j in range(len(names))}
        for g, idx in tr.get("pca_groups", []):
            for j in idx:
                role[j] = f"pca:{g}"
        for j in tr.get("asinh_columns", []):
            role[j] = "asinh"
        for g, idx in tr.get("pca_groups", []):
            members = [names[j] for j in idx]
            if self.groups.setdefault(g, members) != members:
                raise ValueError(f"PCA group {g} has different members in two units")
        return [self._add(u, names[j], tr["X"][:, j], va["X"][:, j], role[j]) for j in range(len(self.base), len(names))]

    # ---- matrices
    def units(self):
        return list(self.owner)

    def columns(self, units):
        names = {n for u in units for n in self.owner[u]}
        return sorted(names, key=self.order.get)

    def expand(self, units):
        """Unit names with every split unit (e.g. 'all22' under split_columns) replaced by its single-column parts."""
        out = []
        for u in units:
            if u in self.owner:
                out.append(u)
            elif u in self.split_parts:
                out += self.split_parts[u]
            else:
                raise ValueError(f"Unit {u} is not in the catalogue")
        return list(dict.fromkeys(out))

    def build(self, definition):
        """Input matrices of definition = dict(units=[...], exclude=[column names], optional). A PCA group keeps
        whichever of its members remain after exclusion (its basis is fitted on those)."""
        units = definition["units"]
        unknown = [u for u in units if u not in self.owner]
        if unknown:
            raise ValueError(f"Units not in the catalogue: {unknown}")
        drop = set(definition.get("exclude", ()))
        names = [n for n in self.columns(units) if n not in drop]
        if not names:
            raise ValueError("Empty feature set")
        tr = np.column_stack([self.cols[n][0] for n in names])
        va = np.column_stack([self.cols[n][1] for n in names])
        index = {n: j for j, n in enumerate(names)}
        out_tr = dict(self.train, X=tr, feature_names=np.asarray(names))
        out_va = dict(self.val, X=va, feature_names=np.asarray(names))
        groups = [(g, [index[n] for n in m if n in index]) for g, m in self.groups.items()]
        groups = [(g, idx) for g, idx in groups if idx]
        asinh = [index[n] for n in names if self.role[n] == "asinh"]
        if groups and asinh:
            raise ValueError("PCA (paper) and asinh (E-asinh) units cannot be in one set: the fit code has one "
                             "fold-local path per configuration")
        if groups:
            out_tr["pca_groups"] = groups
            out_tr["n_model_inputs"] = profile_pca.GroupPCA(groups).fit(tr).n_inputs()
        if asinh:
            out_tr["asinh_columns"] = asinh
        return out_tr, out_va

    def definition(self, units, exclude=()):
        order = list(self.owner)
        d = dict(units=sorted(set(self.expand(units)), key=order.index))
        if exclude:
            d["exclude"] = sorted(set(exclude), key=self.order.get)
        return d

    def unit_correlation(self, units):
        """max |Spearman ρ| over column pairs of two units (training rows; columns shared by both units excluded;
        missing values at the column's mean rank). Returns (units x units matrix, units)."""
        from scipy.stats import rankdata
        names = self.columns(units)
        R = []
        for n in names:
            x = self.cols[n][0]
            r = np.full(len(x), np.nan)
            ok = np.isfinite(x)
            if ok.sum() > 1:
                r[ok] = rankdata(x[ok])
                r[ok] -= r[ok].mean()
            R.append(np.nan_to_num(r))
        R = np.asarray(R)
        sd = np.sqrt((R ** 2).sum(1))
        with np.errstate(invalid="ignore", divide="ignore"):
            C = np.abs((R @ R.T) / np.outer(sd, sd))
        C = np.nan_to_num(C)
        idx = {n: i for i, n in enumerate(names)}
        M = np.zeros((len(units), len(units)))
        for i, u in enumerate(units):
            for j in range(i + 1, len(units)):
                v = units[j]
                a = [idx[n] for n in self.owner[u] if n not in self.owner[v]]
                b = [idx[n] for n in self.owner[v] if n not in self.owner[u]]
                M[i, j] = M[j, i] = float(C[np.ix_(a, b)].max()) if a and b else 1.
        return M


def clusters(M, units, threshold):
    """Connected components of units with max |ρ| > threshold (only components of >= 2 units)."""
    parent = list(range(len(units)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(units)):
        for j in range(i + 1, len(units)):
            if M[i, j] > threshold:
                parent[find(i)] = find(j)
    groups = {}
    for i, u in enumerate(units):
        groups.setdefault(find(i), []).append(u)
    return [g for g in groups.values() if len(g) > 1]


def data_hash(root, split):
    root = ife._resolve(root)
    return file_sha256(root if mt.is_manifest(root) else root / f"{split}.npz")      # manifests hash their parts


def provenance(cfg, code):
    return dict(train_npz=data_hash(cfg["data"]["train"], "train"), val_npz=data_hash(cfg["data"]["val"], "val"),
                tables=code,
                fit_code=fa.fit_code_hash(), pca_code=profile_pca.code_hash(), asinh_code=energy_asinh.code_hash())


def from_config(cfg, train=None, val=None):
    """(catalogue of fixed + candidates, provenance, data) for a loaded config."""
    if train is None:
        train, val = load_data(cfg)
    specs = unit_specs()
    units = list(cfg["fixed"]) + list(cfg["candidates"])
    need = {t for u in units if u in specs for t in specs[u]["tables"]}
    T, code = load_tables(cfg, train, val, need, harmonics=any(u.startswith(("harmonic:", "paper:")) for u in units))
    cat = Catalogue(train, val, T, units, specs, cfg.get("split_columns", ()))
    cat.fixed = cat.expand([u for u in cfg["fixed"]])
    cat.candidates = [u for u in cat.units() if u not in cat.fixed]
    return cat, provenance(cfg, code)


def catalogue_hash(cat):
    return hashlib.sha256(json.dumps({u: cat.owner[u] for u in cat.units()}).encode()).hexdigest()


# ---------------------------------------------------------------- CLI

def list_units(cfg):
    train, val = load_data(cfg)
    specs = unit_specs()
    have = {k for k in ORDER if available(cfg, k)}
    need = {t for s in specs.values() for t in s["tables"]} & have
    try:
        T, _ = load_tables(cfg, train, val, need)
    except (SystemExit, ValueError) as e:
        print("Table gate failed; listing without column counts:", e, file=sys.stderr)
        T = {}
    print(f"{'unit':<28} {'columns':>7}  {'fold-local':<10} change")
    print(f"{BASE:<28} {len(train['feature_names']):>7}  {'':<10} {specs[BASE]['change']} "
          f"(single columns: {BASE}:<name>, e.g. {BASE}:{train['feature_names'][0]})")
    for u, s in specs.items():
        if u == BASE:
            continue
        if not set(s["tables"]) <= set(T):
            print(f"{u:<28} {'—':>7}  {'':<10} [needs tables {list(s['tables'])}] {s['change'][:70]}")
            continue
        try:
            c = Catalogue(train, val, T, [u], specs)
            tr, _ = c.build(dict(units=[u]))
            kind = "PCA" if tr.get("pca_groups") else "asinh" if tr.get("asinh_columns") else ""
            print(f"{u:<28} {len(c.owner[u]):>7}  {kind:<10} {s['change'][:90]}")
        except (ValueError, KeyError) as e:
            print(f"{u:<28} {'!':>7}  {'':<10} unavailable: {e}")


def dry_run(cfg):
    cat, prov = from_config(cfg)
    tr, va = cat.build(cat.definition(cat.units()))
    print(f"FULL: {len(cat.units())} units ({len(cat.fixed)} fixed), {tr['X'].shape[1]} columns, "
          f"{tr.get('n_model_inputs', tr['X'].shape[1])} model inputs; train {len(tr['X'])} rows, val {len(va['X'])} rows")
    for u in cat.units():
        cols = cat.owner[u]
        nan = [int(np.isnan(cat.cols[n][0]).sum()) for n in cols]
        print(f"  {'fixed' if u in cat.fixed else 'cand':<5} {u:<28} {len(cols):>4} columns, "
              f"max train NaN {max(nan)} / {len(tr['X'])}")
    if cat.dropped:
        print("Dropped (missing in every training row):", cat.dropped)
    print("Tables:", ", ".join(f"{k} ({len(v['files'])} files)" for k, v in prov["tables"].items()))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=CONFIG)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true", help="print every unit the configured tables allow")
    g.add_argument("--dry-run", action="store_true", help="build FULL (fixed + candidates) and print its columns")
    g.add_argument("--commands", action="store_true", help="print the extraction commands (per split and part)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.commands:
        print("\n".join(commands(cfg)))
    else:
        list_units(cfg) if a.list else dry_run(cfg)


if __name__ == "__main__":
    main()
