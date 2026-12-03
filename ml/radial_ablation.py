"""Radii/polar-cell and radial-Fourier ablations (docs/radii_ablation_plan.md, docs/radial_fourier_plan.md).

  # 1. polar tables (once per split; CPU only) and the preflight figure
  python -m scripts.features.extract_polar_features --run runs/dataset-v2-matched-train --output runs/polar-ablations-v1/train.npz --jobs 8
  python -m scripts.features.extract_polar_features --run runs/dataset-v2-matched-val --output runs/polar-ablations-v1/val.npz --jobs 8
  python -m scripts.features.extract_polar_features --run runs/dataset-v2-matched-train --preview runs/polar-ablations-v1/preview.png
  # 2. print resolved recipes, comparators, column counts and the maximum number of fits; nothing is fitted
  python -m ml.radial_ablation --output ml/runs/polar-ablations-v1 --dry-run
  # 3. all stages + report (resumable; completed fits with matching hashes are reused)
  python -m ml.radial_ablation --output ml/runs/polar-ablations-v1 --jobs 8
  python -m ml.radial_ablation --output ml/runs/polar-ablations-v1 --report-only

Stages (each needs the previous one complete):
  radii      19 individual recipes (config/radii_ablations.json), then every subset (>= 2) of <= 3 compatible edits
             of A chosen by the deterministic eC/J rule (<= 4 fits); finalists = lowest eC and J among G-anchored.
  harmonics  B, G (aliases) + 16 recipes (config/radial_fourier_ablations.json), the same rule on edits of H3;
             finalists = lowest eC and J among recipes containing harmonics.
  combined   G+R*+H*, G+R*+matched controls, A+H3 and A+H0 (<= 10); then the frozen FFT incumbent
             all22 + energy + legacy radial + F and up to two joint finalists + energy + F (<= 3).
  paper      Fourier plan §8, needs the paper-profile tables (scripts.features.extract_paper_profiles) and complete
             radii + harmonics stages: P0, P17-raw, P17-amp, P17-paper (PCA arms fitted by ml.profile_pca with
             fold-local bases); then S = all22 + energy + legacy radial + original C0+R0 FFT, S + P0, S + P17-paper and
             at most one alternative (P17-raw or P17-amp: lower individual eC than P17-paper, else lower J) (<= 4).

  # §8 tables and figure (separate from the polar tables, which stay valid)
  python -m scripts.features.extract_paper_profiles --run runs/dataset-v2-matched-train --output runs/polar-ablations-v1/paper_train.npz --jobs 8
  python -m scripts.features.extract_paper_profiles --run runs/dataset-v2-matched-val --output runs/polar-ablations-v1/paper_val.npz --jobs 8
  python -m scripts.features.extract_paper_profiles --run runs/dataset-v2-matched-train --preview runs/polar-ablations-v1/paper_preview.png --table runs/polar-ablations-v1/paper_train.npz
Every configuration is all22 (+ dirty task) + columns, fitted with ml.image_feature_experiment.fit_set (xgb_mlp,
seeds 42/43/44), selected on validation. Columns missing in every training row are dropped (same on val).
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from ml import fft_ablation as fa
from ml import image_feature_experiment as ife
from ml import multitask as mt
from ml import profile_pca
from scripts.features import extract_paper_profiles as xpp, extract_polar_features as xp, paper_profiles as pp
from scripts.features import radial_fourier as rf, radial_variants as rv
from scripts.features.extract import file_sha256
from scripts.features.polar_geometry import GEOMETRIES
from scripts.preprocessing.schema import atomic_write_json

CONFIGS = dict(radii="config/radii_ablations.json", harmonics="config/radial_fourier_ablations.json")
MAX_FITS = dict(radii=19 + 4, harmonics=16 + 4, combined=10 + 3, paper=4 + 4)


# ---------------------------------------------------------------- recipes

def load_family(path):
    doc = json.loads(ife._resolve(path).read_text())
    doc["by_id"] = {c["id"]: c for c in doc["configs"]}
    if len(doc["by_id"]) != len(doc["configs"]):
        raise ValueError(f"{path}: duplicate ids")
    for c in doc["comparisons"]:
        if c["candidate"] not in doc["by_id"] and c["candidate"] not in ("B", "G") or c["vs"] not in doc["by_id"] and c["vs"] not in ("B", "G"):
            raise ValueError(f"{path}: comparison {c} names an unknown configuration")
    return doc


def settings(doc, ids):
    """Merged settings of a recipe or of a combination of edits; None if the edits conflict or break a dependency."""
    out, setby = dict(doc["defaults"]), {}
    for i in ids:
        for k, v in doc["by_id"][i]["set"].items():
            if k in setby and out[k] != v:
                return None
            out[k], setby[k] = v, i
    for cond, channel in doc.get("requires", {}).items():
        k, v = cond.split("=")
        if str(out[k]).lower() == v and channel not in out["channels"]:
            return None
    for pair in doc.get("conflicts", []):
        if all(str(out[k]).lower() == v for k, v in (c.split("=") for c in pair)):
            return None
    return out


def select_edits(an, doc, ids, total):
    """Plan §4 rule: lowest-eC edit, lowest-J remaining compatible edit, then at most one supported improvement with
    the largest relative reduction in either lead score (vs base). If no edit improves either point estimate of the
    base, one pair of the best compatible numerical alternatives."""
    base = doc["base"]
    edits = [c for c in ids if doc["by_id"].get(c, {}).get("edit")]
    rank = {k: sorted(edits, key=lambda c: (an.point[c][k], total[c], c)) for k in ("eC", "J")}
    ok = lambda pool: settings(doc, pool) is not None
    e1 = rank["eC"][0]
    info = dict(eC_best=e1, J_best=rank["J"][0], excluded=[])
    if rank["J"][0] != e1 and not ok([e1, rank["J"][0]]):
        info["excluded"].append(rank["J"][0])
    if not (an.point[e1]["eC"] < an.point[base]["eC"] or an.point[rank["J"][0]]["J"] < an.point[base]["J"]):
        second = next((c for c in rank["eC"][1:] if ok([e1, c])), None)
        info["rule"] = f"no edit improves {base} on either point estimate: one pair of the best compatible alternatives"
        return [e1] + ([second] if second else []), info
    pool = [e1]
    e2 = next((c for c in rank["J"] if c not in pool and ok(pool + [c])), None)
    if e2:
        pool.append(e2)
    supported = []
    for c in edits:
        if c in pool or not ok(pool + [c]):
            continue
        x = an.compare(c, doc["by_id"][c].get("supported_vs", base))
        if x and x["answer"] == "Yes":
            gain = max(-an.change(c, base, "eC")["point"], -an.change(c, base, "J")["point"])
            supported.append((-gain, total[c], c))
    if supported:
        pool.append(min(supported)[2])
    info["rule"] = "lowest eC, lowest J compatible, largest supported improvement"
    return pool, info


# ---------------------------------------------------------------- columns

CNAN = complex(np.nan, np.nan)          # a missing complex coefficient: BOTH components missing


def _div(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), CNAN if np.iscomplexobj(a) else np.nan)


def _complex(a, b):
    return np.where(np.isnan(a) | np.isnan(b), CNAN, a + 1j * np.nan_to_num(b))


class Builder:
    """Input matrices: all22 + polar columns (radii and/or harmonic recipe) + optional energy block and frozen FFT
    columns. Identical names are merged once (values must be identical); all-NaN training columns are dropped."""

    def __init__(self, train, val, polar, image=None, fft=None, paper=None):
        self.train, self.val, self.image, self.fft = train, val, image, fft
        self.col = {n: j for j, n in enumerate(polar["train"]["names"])}
        self.polar, self.paper_tables = polar, paper
        self.pcol = {n: j for j, n in enumerate(paper["train"]["names"])} if paper else {}
        self.control = np.asarray(train["mask"]) == 0
        self.fft_builder = fa.Builder(train, val, fft, image) if fft else None
        self.dropped = {}

    def T(self, name):
        j = self.col[name]
        return self.polar["train"]["X"][:, j], self.polar["val"]["X"][:, j]

    def radii(self, s):
        g, out = s["geometry"], []
        T = self.T
        if s["scale"]:
            out.append(("energy.log10_s", T("energy.log10_s")))
        field = T("radial.R.field_ms")
        contrast = s["r_stat"] == "contrast"

        def norm_r(name, power):                     # contrast: ÷ field mean square (energies) or field RMS (means)
            a, b = T(name)
            if not contrast:
                return name, (a, b)
            return f"{name}.contrast", (_div(a, field[0] ** power), _div(b, field[1] ** power))
        for ch in s["channels"]:
            e = s[f"{ch.lower()}_edges"]
            for k in range(5):
                if ch == "C":
                    out += [(f"radial.C.r{k}.{x}" if (g, e) == ("beam", "legacy") else f"radial.{g}.C.{e}.r{k}.{x}",
                             T(f"radial.C.r{k}.{x}" if (g, e) == ("beam", "legacy") else f"radial.{g}.C.{e}.r{k}.{x}"))
                            for x in ("pos_ms", "neg_ms", "frac")]
                elif (g, e, contrast) == ("beam", "legacy", True):
                    out += [(f"radial.R.r{k}.{x}_contrast", T(f"radial.R.r{k}.{x}_contrast")) for x in ("pos", "neg")]
                else:
                    out += [norm_r(f"radial.{g}.R.{e}.r{k}.{x}_ms", 1) for x in ("pos", "neg")]
            if s["peaks"]:
                out += [(f"radial.{g}.{ch}.{e}.r{k}.peak", T(f"radial.{g}.{ch}.{e}.r{k}.peak")) for k in range(5)]
        if s["r_level"]:
            out.append(("energy.R.rms", T("energy.R.rms")))
        if s["psf"]:
            out += [(f"radial.{g}.PSF.r{k}.{x}", T(f"radial.{g}.PSF.r{k}.{x}")) for k in range(5) for x in ("pos_ms", "neg_ms")]
        if s["angular"] != "none":
            for ch in s["channels"]:
                for j in range(len(rv.ANGULAR[ch])):
                    p = f"polar_cell.{g}.{ch}.a{j}"
                    out += [(f"{p}.{x}", T(f"{p}.{x}")) for x in ("valid", "area")]
                    cells = dict(grid=(), cells4=rv.cell_names(4), cells8=rv.cell_names(8), cellsmean=rv.cell_names(8),
                                 pooled8=())[s["angular"]]
                    stats = ("pos_mean", "neg_mean") if s["angular"] == "cellsmean" else ("pos_ms", "neg_ms")
                    for c, x in [("all", x) for x in rv.CELL_STATS] + [(c, x) for c in cells for x in stats]:
                        name = f"{p}.{c}.{x}"
                        out.append(norm_r(name, 1 if x.endswith("ms") else .5) if ch == "R" else (name, T(name)))
                    if s["angular"] == "pooled8":
                        for x in ("pos_ms", "neg_ms"):
                            E = [np.column_stack([T(f"{p}.{c}.{x}")[i] for c in rv.cell_names(8)]) for i in (0, 1)]
                            share = [_div(e, e.sum(1, keepdims=True)) for e in E]
                            out += [(f"{p}.k8.{x}.max_share", tuple(np.where(np.isfinite(sh).any(1), np.max(
                                np.where(np.isfinite(sh), sh, -np.inf), 1), np.nan) for sh in share)),
                                    (f"{p}.k8.{x}.conc", tuple((sh ** 2).sum(1) for sh in share))]
        return out

    def harmonic(self, h):
        g, T, P = h["geometry"], self.T, f"radial_fourier.{h['geometry']}"
        out = [("energy.log10_s", T("energy.log10_s"))] if h["scale"] else []
        for ch in "CR":                                                    # H0 controls, selected geometry
            out += [(f"{P}.{ch}.r{j}.{x}", T(f"{P}.{ch}.r{j}.{x}")) for j in range(rf.n_rings(ch)) for x in ("mu", "L1")]
            out += [(f"{P}.{ch}.{x}", T(f"{P}.{ch}.{x}")) for x in ("Q", "zero")]
        out += [(f"radial_fourier.{gg}.{ch}.r{j}.valid", T(f"radial_fourier.{gg}.{ch}.r{j}.valid"))
                for gg in GEOMETRIES for ch in rf.EDGES for j in range(rf.n_rings(ch))]   # shared availability flags
        blocks = [(ch, v, h["norm"] == "channel") for ch in h["channels"]
                  for v in (("",) if h["input"] == "signed" else ("_pos", "_neg"))]
        if h["psf"]:
            blocks.append(("PSF", "", False))
        for ch, v, normed in blocks:
            Q = T(f"{P}.{ch}.Q")
            sfx = "_overQ" if normed else ""
            M = range(1, h["orders"] + 1)
            z = {(j, m): tuple(_complex(a, b) for a, b in zip(T(f"{P}.{ch}{v}.r{j}.m{m}.a"), T(f"{P}.{ch}{v}.r{j}.m{m}.b")))
                 for j in range(rf.n_rings(ch)) for m in M}
            if normed:                       # divides z; a supported z with Q = 0 -> 0; missing z or Q stays missing
                z = {k: tuple(np.where(np.isnan(x) | np.isnan(q), CNAN, np.where(q > 0, x / np.where(q > 0, q, 1), 0))
                              for x, q in zip(zz, Q)) for k, zz in z.items()}
            name = lambda j, m, x: f"{P}.{ch}{v}.r{j}.m{m}.{x}{sfx}"
            if h["pooling"] == "global":                                   # area-weighted complex mean over rings
                area = [T(f"{P}.{ch}.r{j}.area") for j in range(rf.n_rings(ch))]
                for m in M:
                    pooled = []
                    for i in (0, 1):
                        zz = np.column_stack([z[j, m][i] for j in range(rf.n_rings(ch))])
                        A = np.column_stack([a[i] for a in area])
                        w = np.where(np.isfinite(zz) & np.isfinite(A), A, 0.)          # missing rings: zero weight
                        pooled.append(_div((np.where(np.isfinite(zz), zz, 0) * w).sum(1), w.sum(1)))
                    out.append((f"{P}.{ch}{v}.pool.m{m}.A{sfx}", tuple(np.abs(p) for p in pooled)))
                    if h["orient"] and ch != "PSF":
                        out += [(f"{P}.{ch}{v}.pool.m{m}.{x}{sfx}", tuple(f(p) for p in pooled))
                                for x, f in (("a", np.real), ("b", np.imag))]
                continue
            for (j, m), zz in z.items():
                out.append((name(j, m, "A"), tuple(np.abs(x) for x in zz)))
                if h["orient"] and ch != "PSF":
                    out += [(name(j, m, "a"), tuple(x.real for x in zz)), (name(j, m, "b"), tuple(x.imag for x in zz))]
                if h["products"] != "none" and ch != "PSF" and (j + 1, m) in z:
                    nxt = z[j + 1, m]
                    p = f"{P}.{ch}{v}.r{j}-{j + 1}.m{m}"
                    out.append((f"{p}.AA{sfx}", tuple(np.abs(x) * np.abs(y) for x, y in zip(zz, nxt))))
                    if h["products"] == "complex":
                        cross = [x * np.conj(y) for x, y in zip(zz, nxt)]
                        out += [(f"{p}.re{sfx}", tuple(c.real for c in cross)), (f"{p}.im{sfx}", tuple(c.imag for c in cross))]
        return out

    def paper(self, p):
        """(columns, PCA groups) of one §8 arm: P0 = log10 s + 17-bin controls; raw = + u, cos/sin, phase flags;
        amp = + amplitude-profile groups + flags; paper = + amplitude and phase-profile groups + flags."""
        P = lambda n: (self.paper_tables["train"]["X"][:, self.pcol[n]], self.paper_tables["val"]["X"][:, self.pcol[n]])
        out = [("energy.log10_s", self.T("energy.log10_s"))] + [(n, P(n)) for n in pp.controls()]
        groups = []
        if p["arm"] == "P0":
            return out, groups
        out += [(n, P(n)) for n in pp.phase_flags()]
        for ch in pp.CHANNELS:
            for m in range(1, pp.ORDERS + 1):
                if p["arm"] == "raw":
                    out += [(n, P(n)) for n in pp.amplitude_group(ch, m) + pp.phase_group(ch, m)]
                    continue
                kinds = (("amp", pp.amplitude_group),) + ((("phase", pp.phase_group),) if p["arm"] == "paper" else ())
                for kind, f in kinds:
                    out += [(n, P(n)) for n in f(ch, m)]
                    groups.append((f"paper.{ch}.m{m}.{kind}", f(ch, m)))
        return out, groups

    def energy(self, e):
        """The legacy energy block (E0); ml.energy_ablation overrides this for its variants."""
        n, a, v = ife.block_columns("energy", self.image["train"], self.image["val"], self.control, "R")
        return [(x, (a[:, i], v[:, i])) for i, x in enumerate(n)]

    def build(self, d):
        cols = {}
        parts, groups = [], []
        if d.get("radii"):
            parts += self.radii(d["radii"])
        if d.get("harmonic"):
            parts += self.harmonic(d["harmonic"])
        if d.get("paper"):
            got, groups = self.paper(d["paper"])
            parts += got
        if d.get("energy"):
            parts += self.energy(d["energy"])
        if d.get("fft"):
            n, a, v = self.fft_builder.fourier(d["fft"])
            parts += list(zip(n, zip(a, v)))
        for name, (a, b) in parts:
            a, b = np.asarray(a, float), np.asarray(b, float)
            if name in cols:
                if not all(np.array_equal(x, y, equal_nan=True) for x, y in zip(cols[name], (a, b))):
                    raise ValueError(f"Column {name} has two different definitions")
                continue
            cols[name] = (a, b)
        keep = [n for n, (a, _) in cols.items() if not np.isnan(a).all()]
        self.dropped[json.dumps(d, sort_keys=True)] = [n for n in cols if n not in keep]
        names = np.asarray(list(map(str, self.train["feature_names"])) + keep)
        tr = np.column_stack([self.train["X"]] + [cols[n][0][:, None] for n in keep])
        va = np.column_stack([self.val["X"]] + [cols[n][1][:, None] for n in keep])
        out_tr, out_va = dict(self.train, X=tr, feature_names=names), dict(self.val, X=va, feature_names=names)
        index = {n: j for j, n in enumerate(names)}
        groups = [(g, [index[n] for n in members if n in index]) for g, members in groups]
        groups = [(g, idx) for g, idx in groups if idx]
        if groups:
            out_tr["pca_groups"] = groups
            # the fitted full-train basis (same deterministic rule as the fit): k = min(3, rank, n - 1) per group
            out_tr["n_model_inputs"] = profile_pca.GroupPCA(groups).fit(tr).n_inputs()
        return out_tr, out_va


# ---------------------------------------------------------------- tables and gates

def load_polar(path, root, data, split):
    t = ife.load_table(path, root, data, split)
    if t["names"] != list(xp.NAMES):
        raise ValueError(f"{path}: columns differ from extract_polar_features.NAMES (re-extract)")
    with np.load(ife._resolve(path), allow_pickle=False) as z:
        t["code_sha256"], version = str(z["code_sha256"]), int(z["feature_version"])
    if version != xp.FEATURE_VERSION:
        raise ValueError(f"{path}: feature version {version}, code is {xp.FEATURE_VERSION} (re-extract)")
    side = ife._resolve(str(path) + ".json")
    t["info"] = json.loads(side.read_text()) if side.exists() else None
    t["path"] = str(ife._resolve(path))
    return t


def load_paper(path, root, data, split):
    t = ife.load_table(path, root, data, split)
    if t["names"] != list(pp.NAMES):
        raise ValueError(f"{path}: columns differ from paper_profiles.NAMES (re-extract)")
    with np.load(ife._resolve(path), allow_pickle=False) as z:
        t["code_sha256"], version = str(z["code_sha256"]), int(z["feature_version"])
    if version != pp.FEATURE_VERSION:
        raise ValueError(f"{path}: feature version {version}, code is {pp.FEATURE_VERSION} (re-extract)")
    t["feature_version"] = version                                # the NPZ is authoritative; the sidecar must agree
    side = ife._resolve(str(path) + ".json")
    t["info"] = json.loads(side.read_text()) if side.exists() else None
    if t["info"] is not None:
        if t["info"].get("feature_version") != version:
            raise ValueError(f"{side}: sidecar feature version {t['info'].get('feature_version')!r} differs from the "
                             f"table's {version} (sidecar from another extraction; re-extract)")
        if t["info"].get("code_sha256") != json.loads(t["code_sha256"]):
            raise ValueError(f"{side}: sidecar code hashes differ from the table's (sidecar from another extraction; "
                             "re-extract)")
    t["path"] = str(ife._resolve(path))
    return t


def paper_problems(paper):
    """Same gate as the polar tables, for the §8 tables (checked only when they are used)."""
    problems = []
    if paper["train"]["code_sha256"] != paper["val"]["code_sha256"]:
        problems.append("train and validation paper tables were extracted with different feature code")
    if json.loads(paper["train"]["code_sha256"]) != xpp.code_sha256():
        problems.append("paper tables were extracted with different feature code than the current files (re-extract)")
    for split in ("train", "val"):
        info = paper[split]["info"]
        if info is None:
            problems.append(f"{split} paper sidecar .json missing")
        elif not info["sampling_check"]["passed"]:
            problems.append(f"{split} paper sampling check FAILED: {info['sampling_check']['sources']}")
    return problems


def check_prerequisites(polar, sampling=True):
    """Code and sidecar gates of the polar tables. The sampling check covers the radial_fourier (harmonic) columns
    only; sampling=False skips it for callers that use no harmonic columns (radii columns have their own hard checks
    during extraction: radial_variants.legacy_check and the polar_geometry rho self-check)."""
    problems = []
    if polar["train"]["code_sha256"] != polar["val"]["code_sha256"]:
        problems.append("train and validation polar tables were extracted with different feature code")
    if json.loads(polar["train"]["code_sha256"]) != xp.code_sha256():
        problems.append("polar tables were extracted with different feature code than the current files (re-extract)")
    for split in ("train", "val"):
        info = polar[split]["info"]
        if info is None:
            problems.append(f"{split} sidecar .json missing")
        elif sampling and not info["sampling_check"]["passed"]:
            problems.append(f"{split} sampling check FAILED: {info['sampling_check']['sources']}")
    if problems:
        raise SystemExit("Not starting the ablation:\n  " + "\n  ".join(problems))


# ---------------------------------------------------------------- stages

def family_stage(name, doc, runner, analysis, wrap, extra=()):
    """Individual recipes (plus already-defined extra baselines), then every combination subset of the selected
    edits. Returns (ids, combos, selection info, definition by id)."""
    todo = list(extra) + [(c["id"], wrap(settings(doc, [c["id"]]))) for c in doc["configs"]]
    ids, defs = [], {}
    for i, (cid, d) in enumerate(todo):
        change = doc["by_id"][cid]["change"] if cid in doc["by_id"] else f"{cid} (radii baseline)"
        if runner.ensure(cid, d, dict(stage=name, change=change), len(todo) - i - 1) is not None:
            ids.append(cid); defs[cid] = d
    if len(ids) < len(todo):
        return ids, [], {}, defs
    pool, info = select_edits(analysis.of(ids), doc, [c for c in ids if c in doc["by_id"]], analysis.total(ids))
    order = [c["id"] for c in doc["configs"]]
    info["pool"] = pool = sorted(pool, key=order.index)
    subsets = [s for r in range(2, len(pool) + 1) for s in itertools.combinations(pool, r)]
    combos = []
    for i, sub in enumerate(subsets):
        cid, d = " & ".join(sub), wrap(settings(doc, list(sub)))
        if runner.ensure(cid, d, dict(stage=f"{name}-comb", blocks=list(sub), change="Combination of " + ", ".join(sub)),
                         len(subsets) - i - 1) is not None:
            combos.append(cid); defs[cid] = d
    info["complete"] = len(combos) == len(subsets)
    return ids, combos, info, defs


def run(a):
    docs = {k: load_family(v) for k, v in CONFIGS.items()}
    seeds = a.seeds or docs["radii"]["seeds"]
    output = ife._resolve(a.output)
    output.mkdir(parents=True, exist_ok=True)
    train = mt.load_split(ife._resolve(a.train), "train", ife.FEATURE_VIEW, dirty=True)
    val = mt.load_split(ife._resolve(a.val), "val", ife.FEATURE_VIEW, dirty=True)
    polar = dict(train=load_polar(a.polar_train, a.train, train, "train"), val=load_polar(a.polar_val, a.val, val, "val"))
    if not (a.report_only or a.dry_run):
        check_prerequisites(polar)
    image = fft = None
    if all(ife._resolve(p).exists() for p in (a.image_train, a.image_val)):
        image = dict(train=ife.load_table(a.image_train, a.train, train, "train"),
                     val=ife.load_table(a.image_val, a.val, val, "val"))
    if image and all(ife._resolve(p).exists() for p in (a.fft_train, a.fft_val)):
        fft = dict(train=fa.load_fft_table(a.fft_train, a.train, train, "train"),
                   val=fa.load_fft_table(a.fft_val, a.val, val, "val"))
    paper = None
    if all(ife._resolve(p).exists() for p in (a.paper_train, a.paper_val)):
        paper = dict(train=load_paper(a.paper_train, a.train, train, "train"),
                     val=load_paper(a.paper_val, a.val, val, "val"))
        if not (a.report_only or a.dry_run) and paper_problems(paper):
            raise SystemExit("Not starting the paper-style stage:\n  " + "\n  ".join(paper_problems(paper)))
    builder = Builder(train, val, polar, image, fft, paper)
    if a.dry_run:
        return dry_run(docs, builder)
    provenance = dict(train_npz=file_sha256(ife._resolve(a.train) / "train.npz"),
                      val_npz=file_sha256(ife._resolve(a.val) / "val.npz"), polar_code=polar["train"]["code_sha256"],
                      fit_code=fa.fit_code_hash())
    runner = fa.Runner(output, builder, seeds, a.jobs, provenance, fit=not a.report_only)
    from ml import radial_ablation_report as rep
    analysis = rep.Lazy(output, runner.registry, seeds, val, docs["radii"]["bootstrap"], docs["radii"]["practical_margin"])
    stages, selection, defs = {}, {}, {}
    radii = lambda s: dict(radii=s)
    ids, combos, info, d = family_stage("radii", docs["radii"], runner, analysis, radii)
    stages.update({"radii": ids, "radii-comb": combos}); selection["radii"] = info; defs.update(d)
    if info.get("complete") and a.until != "radii":
        extra = [(c, defs[c]) for c in ("B", "G")]
        ids, combos, info, d = family_stage("harmonics", docs["harmonics"], runner, analysis,
                                            lambda s: dict(harmonic=s), extra)
        stages.update({"harmonics": ids, "harmonics-comb": combos}); selection["harmonics"] = info; defs.update(d)
        if info.get("complete") and a.until != "harmonics":
            combined(docs, runner, analysis, stages, selection, defs, fft is not None)
        if info.get("complete") and a.until == "paper":
            paper_stage(docs, runner, analysis, stages, selection, defs, paper, fft is not None)
    atomic_write_json(output / "stages.json", dict(stages=stages, selection=selection, seeds=seeds, definitions=defs,
                                                    provenance=provenance, dropped=builder.dropped))
    rep.write(output, docs, runner.registry, stages, selection, defs, seeds, val, polar, analysis,
              fft_output=ife._resolve(a.fft_ablation_output) if a.fft_ablation_output else None, paper=paper)
    print("Polar ablation report:", output / "report.html", flush=True)


def finalists(an, ids, total):
    out = []
    for k in ("eC", "J"):
        w = min(ids, key=lambda c: (an.point[c][k], total[c], c))
        if w not in out:
            out.append(w)
    return out


def combined(docs, runner, analysis, stages, selection, recipes, with_fft):
    rdoc, hdoc = docs["radii"], docs["harmonics"]
    r_ids = [c for c in stages["radii"] + stages["radii-comb"] if recipes[c]["radii"]["scale"]]   # G-anchored
    h_ids = [c for c in stages["harmonics"] + stages["harmonics-comb"]
             if "harmonic" in recipes[c] and (recipes[c]["harmonic"]["channels"] or recipes[c]["harmonic"]["psf"])]
    an, total = analysis.of(r_ids + h_ids), analysis.total(r_ids + h_ids)
    Rf, Hf = finalists(an, r_ids, total), finalists(an, h_ids, total)
    selection["finalists"] = dict(radii=Rf, harmonics=Hf)
    control = {"beam": "H0", "circ": "H7-control"}
    todo = []
    for r, h in itertools.product(Rf, Hf):
        geo = recipes[h]["harmonic"]["geometry"]
        todo += [(f"{r} + {h}", r, h), (f"{r} + {control[geo]}", r, control[geo])]
    todo += [("A + H3", "A", "H3"), ("A + H0", "A", "H0")]
    todo = list(dict.fromkeys(todo))
    ids = []
    for i, (cid, r, h) in enumerate(todo):
        d = dict(radii=recipes[r]["radii"], harmonic=recipes[h]["harmonic"])
        if runner.ensure(cid, d, dict(stage="combined", parts=[r, h], change=f"{r} columns + {h} columns"),
                         len(todo) - i - 1) is not None:
            ids.append(cid); recipes[cid] = d
    stages["combined"] = ids
    if len(ids) < len(todo) or not with_fft:
        if not with_fft:
            selection["incumbent"] = "skipped: no FFT/energy tables (--fft-train/--fft-val/--image-train/--image-val)"
        return
    fdoc = fa.load_recipes(hdoc["fft_incumbent"]["fft_config"])
    fdoc["by_id"] = {c["id"]: c for c in fdoc["configs"]}
    F = fa.union(hdoc["fft_incumbent"]["blocks"], fdoc)
    legacy = settings(rdoc, ["L"])
    pool = ids + Rf + Hf
    an, total = analysis.of(pool), analysis.total(pool)
    joint = finalists(an, pool, total)
    selection["incumbent"] = dict(F=F, joint_finalists=joint)
    todo = [("INC", dict(radii=legacy, energy=True, fft=F))]
    for f in joint:
        d = dict(recipes[f])
        if not (d.get("radii") and d["radii"]["channels"]):
            d["radii"] = legacy                                   # keep legacy radial unless the recipe replaces it
        todo.append((f"{f} + E + F", dict(d, energy=True, fft=F)))
    stages["incumbent"] = []
    for i, (cid, d) in enumerate(todo):
        if runner.ensure(cid, d, dict(stage="incumbent", change=cid), len(todo) - i - 1) is not None:
            stages["incumbent"].append(cid); recipes[cid] = d


def paper_definition(arm, paper):
    """Definition of one §8 arm; the table code and (for PCA arms) the fitting-time PCA code enter the resume key."""
    d = dict(arm=arm, table_code=paper["train"]["code_sha256"])
    if arm in ("amp", "paper"):
        d["pca"] = dict(max_components=profile_pca.MAX_COMPONENTS, code=profile_pca.code_hash())
    return d


def paper_alternative(an, total):
    """Plan §8: P17-raw or P17-amp only if its individual eC is lower than P17-paper's; else one with lower J; else
    none. Ties: fewer inputs."""
    alts = ("P17-raw", "P17-amp")
    for k in ("eC", "J"):
        better = [c for c in alts if an.point[c][k] < an.point["P17-paper"][k]]
        if better:
            return min(better, key=lambda c: (an.point[c][k], total[c], c)), f"lower individual {k} than P17-paper"
    return None, "neither P17-raw nor P17-amp has lower individual eC or J than P17-paper: skipped"


def paper_stage(docs, runner, analysis, stages, selection, recipes, paper, with_fft):
    pdoc = docs["harmonics"]["paper"]
    if paper is None:
        selection["paper"] = "skipped: no paper-profile tables (--paper-train/--paper-val)"
        return
    todo = [(c["id"], dict(paper=paper_definition(c["arm"], paper)), c["change"]) for c in pdoc["configs"]]
    stages["paper"] = []
    for i, (cid, d, change) in enumerate(todo):
        if runner.ensure(cid, d, dict(stage="paper", change=change), len(todo) - i - 1) is not None:
            stages["paper"].append(cid); recipes[cid] = d
    if len(stages["paper"]) < len(todo):
        return
    cm = pdoc["complete_model"]
    if not with_fft:
        selection["paper"] = "complete-model arms skipped: no FFT/energy tables (--fft-train/--fft-val/--image-train/--image-val)"
        return
    an, total = analysis.of(stages["paper"]), analysis.total(stages["paper"])
    alt, why = paper_alternative(an, total)
    fdoc = fa.load_recipes(cm["fft_config"])
    S = dict(radii=settings(docs["radii"], ["L"]), energy=True, fft=next(c for c in fdoc["configs"]
                                                                          if c["id"] == cm["fft_set"])["columns"])
    arms = list(cm["mandatory"]) + ([alt] if alt else [])
    selection["paper"] = dict(S=cm["change"], fft_set=cm["fft_set"], alternative=alt, rule=why)
    todo = [(cm["id"], S, cm["change"], None)] + [(f"{cm['id']} + {x}", dict(S, paper=recipes[x]["paper"]),
                                                   f"{cm['id']} + {x} columns", x) for x in arms]
    stages["paper-complete"] = []
    for i, (cid, d, change, arm) in enumerate(todo):
        if runner.ensure(cid, d, dict(stage="paper-complete", change=change, arm=arm), len(todo) - i - 1) is not None:
            stages["paper-complete"].append(cid); recipes[cid] = d


def dry_run(docs, builder):
    n22 = builder.train["X"].shape[1]
    for fam, doc in docs.items():
        print(f"== {fam}: {len(doc['configs'])} individual recipes; base {doc['base']}")
        for c in doc["configs"]:
            s = settings(doc, [c["id"]])
            tr, _ = builder.build(dict(radii=s) if fam == "radii" else dict(harmonic=s))
            vs = [x["vs"] for x in doc["comparisons"] if x["candidate"] == c["id"]]
            print(f"  {c['id']:<13} +{tr['X'].shape[1] - n22:>4} columns  vs {', '.join(vs) or '-':<22} "
                  f"edit={bool(c.get('edit'))}  {json.dumps(c['set'])}")
    if builder.paper_tables:
        print("== paper (Fourier plan §8)")
        for c in docs["harmonics"]["paper"]["configs"]:
            tr, _ = builder.build(dict(paper=dict(arm=c["arm"])))
            print(f"  {c['id']:<10} +{tr['X'].shape[1] - n22:>4} raw columns, "
                  f"{tr.get('n_model_inputs', tr['X'].shape[1]) - n22:>4} model inputs, "
                  f"{len(tr.get('pca_groups', []))} PCA groups")
    print("Maximum fits:", MAX_FITS, "=", sum(MAX_FITS.values()), "configurations x", 3, "seeds (B and G alias)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="runs/dataset-v2-matched-train")
    ap.add_argument("--val", default="runs/dataset-v2-matched-val")
    ap.add_argument("--polar-train", default="runs/polar-ablations-v1/train.npz")
    ap.add_argument("--polar-val", default="runs/polar-ablations-v1/val.npz")
    ap.add_argument("--image-train", default="runs/image-features-v2/train.npz", help="energy block (incumbent stage)")
    ap.add_argument("--image-val", default="runs/image-features-v2/val.npz")
    ap.add_argument("--fft-train", default="runs/fft-ablations-v1/train.npz", help="Fourier-variant tables (incumbent F)")
    ap.add_argument("--fft-val", default="runs/fft-ablations-v1/val.npz")
    ap.add_argument("--fft-ablation-output", default="ml/runs/fft-ablations-v1",
                    help="completed FFT ablation (saved predictions) for the no-training energy x FFT interaction check")
    ap.add_argument("--paper-train", default="runs/polar-ablations-v1/paper_train.npz",
                    help="§8 paper-style profile table (scripts.features.extract_paper_profiles); stage skipped if absent")
    ap.add_argument("--paper-val", default="runs/polar-ablations-v1/paper_val.npz")
    ap.add_argument("--output", required=True)
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--until", choices=("radii", "harmonics", "combined", "paper"), default="paper")
    ap.add_argument("--dry-run", action="store_true", help="print resolved recipes and column counts; no fitting")
    ap.add_argument("--report-only", action="store_true", help="no fitting; report what is complete")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
