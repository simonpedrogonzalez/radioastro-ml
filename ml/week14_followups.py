"""Week 14 follow-ups on v220 (validation protocol of ml/fft_global_ablation.py: xgb_mlp, seeds 45-47, every
metric per seed then averaged, 1000 paired source-bootstrap resamples, 1% margin).

  features  1. Distributions (training rows) of the 16 Fourier summaries (residual R and CLEAN-model C: six log10
               amplitude shares + M2 + M4 each, raw table values) in the clean control and the seven corruption
               groups (median, middle 50%), and the four phase moments against injected |phase| for phase-only (mask 2)
               and phase+noise (mask 6) rows next to the parity-vs-phase odd-fraction curves (summary.csv). No fits.
  fourier   2. From v1 PICK4 (99 inputs): neither block (90), even/odd only (93 = saved "PICK4 - Ramp"), Fourier only
               (106), both (109 = saved "PICK4 + M2 + M4 + C"). Even/odd = PICK4's residual even, residual odd and
               dirty odd energies; Fourier = phase:Ramp + phase:M2 + phase:M4 + phase:C (16 columns). Under the C config;
               the 93 fit (primary config) is adopted after checking definition, input-matrix hash and that its
               provenance differs only by the extra phasec table.
  rms       3. old22 = saved set B (all22 only, 22 inputs) vs the same set with the 13 scaled-MAD columns replaced by
               their ordinary-RMS twins (scripts/features/extract_old22_rms.py), fitted once with the same protocol.
  report    ml/runs/week14-followups-v220/report.html (--answers JSON: {"q1": "...", "q2": "...", "q3": "..."} overrides
            the one-sentence answers; q2/q3 default to an automatic sentence from the statuses).

  bin/run ml python -m ml.week14_followups fourier --jobs 8
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np

from ml import feature_catalogue as fc
from ml import feature_selection_common as fs
from ml import fft_ablation as fa
from ml import fft_ablation_report as rep
from ml import fft_global_ablation as fg
from ml import image_feature_experiment as ife
from ml.compare_val_by_ec import STYLE
from scripts.features import extract_old22_rms as xr

OUT = "ml/runs/week14-followups-v220"
RMS_TABLES = "runs/week14-followups-v220/tables/{part}/old22rms_{split}.npz"
PARITY = "runs/parity-vs-phase-v220-train/summary.csv"
SEEDS, METRICS, LABEL = fg.SEEDS, fg.METRICS, fg.LABEL
HEAD = ("f1_mean", "f1_phase", "eC", "J")           # order of the questions
FOURIER = [fg.RAMP, fg.M2, fg.M4, fg.PHC]
EVENODD = ["all22/log1p_even_energy_over_mad2", "all22/log1p_odd_energy_over_mad2",
           "all22/dirty.log1p_odd_energy_over_mad2"]
GROUPS = ("clean control", "amp", "phase", "amp+phase", "noise", "amp+noise", "phase+noise", "amp+phase+noise")
CUTS = ("k1", "k3", "k10", "k30", "p0.1", "p1")
FEATS = [(ch, f"ph.{ch}.A.{c}", f"{ch} A.{c}") for ch in ("R", "C") for c in CUTS] + \
        [(ch, f"ph.{ch}.M{m}", f"{ch} M{m}") for ch in ("R", "C") for m in (2, 4)]
EDGES = np.arange(0, 181, 15)
PHASE_MASKS = (2, 3, 6, 7)                          # phase, amp+phase, phase+noise, amp+phase+noise


def out_dir():
    p = ife._resolve(OUT)
    (p / "assets").mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------- shared fitting helpers

def adopt(runner, cid, src, definition, allowed_tables=()):
    """Use a saved complete fit read-only: same definition, same freshly built input matrices, same seeds, and
    provenance equal to this runner's except for the named extra tables."""
    src = Path(src).resolve()
    c = json.loads((src / "config.json").read_text())
    tr, va = runner.builder.build(definition)
    mh = fa.matrix_hash(tr, va)
    if not c.get("complete") or c["definition"] != definition or c["matrix_hash"] != mh:
        raise SystemExit(f"{cid}: {src} is not a complete fit of this definition and input matrix")
    a, b = dict(c["provenance"]), dict(runner.provenance)
    ta, tb = dict(a.pop("tables")), dict(b.pop("tables"))
    for t in allowed_tables:
        ta.pop(t, None), tb.pop(t, None)
    if a != b or ta != tb:
        raise SystemExit(f"{cid}: {src} was fitted with different data or code")
    if not all((src / f"seed{s}" / n).exists() for s in SEEDS for n in ("results.json", "predictions_val_xgb_mlp.npz")):
        raise SystemExit(f"{cid}: {src} lacks seed outputs")
    folder = runner.output / "configs" / fs.safe(cid)
    if not folder.exists():
        folder.symlink_to(src)
    elif folder.resolve() != src:
        raise SystemExit(f"{folder} points elsewhere")
    runner.registry[fs.safe(cid)] = {k: v for k, v in c.items() if k not in ("key", "provenance", "complete", "seconds")}
    runner.by_hash[mh] = fs.safe(cid)
    runner.save()
    print(f"{cid}: {c['n_features']} inputs, adopted {src}", flush=True)
    return str(src)


def fit(runner, cid, definition, what):
    runner.fit = True
    got = runner.ensure(fs.safe(cid), definition, dict(units=definition["units"], what=what), 0)
    if got != fs.safe(cid):
        raise SystemExit(f"{cid}: input matrix identical to {got}")
    print(f"{cid}: {runner.registry[got]['n_features']} inputs", flush=True)


def score(cfg, runner, val, ids, pairs, columns):
    sc = fs.Scores(runner, val, cfg["bootstrap"], cfg["margin"], cfg.get("bins", 10))
    sets = {c: dict(point={k: sc.load(fs.safe(c))["point"][k] for k in METRICS},
                    seeds={k: sc.load(fs.safe(c))["seeds"][k] for k in METRICS},
                    n_inputs=runner.registry[fs.safe(c)]["n_features"], columns=columns(c)) for c in ids}
    comps = []
    for name, cand, ref in pairs:
        comps.append(dict(name=name, cand=cand, ref=ref,
                          added=[n for n in sets[cand]["columns"] if n not in set(sets[ref]["columns"])],
                          removed=[n for n in sets[ref]["columns"] if n not in set(sets[cand]["columns"])],
                          change={k: sc.change(fs.safe(cand), fs.safe(ref), k) for k in METRICS}))
    return dict(seeds=SEEDS, margin=cfg["margin"], bootstrap=cfg["bootstrap"], sets=sets, comparisons=comps,
                n_val_rows=int(len(val["eC"])), n_val_sources=len(set(map(str, val["source_ids"]))))


# ---------------------------------------------------------------- 2. Fourier vs even/odd

def fourier(jobs):
    src = ife._resolve(fg.SOURCE) / "optuna" / "confirm"
    p4, _ = fg.saved_refs(src)
    if not set(EVENODD) <= set(p4["units"]) or any(u in p4["units"] for u in (fg.M2, fg.M4, fg.PHC)):
        raise SystemExit("PICK4 must hold the three even/odd columns, Ramp, and no M2/M4/C")
    cfg = fc.load_config(fg.C_CONFIG)
    cat, prov = fc.from_config(cfg)
    D = lambda units: cat.definition(units)
    both = D(p4["units"] + [fg.M2, fg.M4, fg.PHC])
    evenodd = D([u for u in p4["units"] if u != fg.RAMP])
    four = D([u for u in both["units"] if u not in EVENODD])
    neither = D([u for u in evenodd["units"] if u not in EVENODD])
    fits = out_dir() / "fits-fourier"
    (fits / "configs").mkdir(parents=True, exist_ok=True)
    runner = fa.Runner(fits, cat, SEEDS, jobs, prov, fit=False)
    g = ife._resolve(fg.OUT)
    info = dict(neither=dict(what="PICK4 without even/odd and Fourier summaries", reused=None),
                evenodd=dict(what="PICK4 without Ramp (= saved 'PICK4 - Ramp')",
                             reused=adopt(runner, "evenodd", g / "fits-primary/configs/PICK4 - Ramp", evenodd, ("phasec",))),
                fourier=dict(what="PICK4 + M2 + M4 + C without the three even/odd columns", reused=None),
                both=dict(what="PICK4 + M2 + M4 + C (= saved)",
                          reused=adopt(runner, "both", g / "fits-c/configs/PICK4 + M2 + M4 + C", both)))
    fit(runner, "neither", neither, info["neither"]["what"])
    fit(runner, "fourier", four, info["fourier"]["what"])
    pairs = [("Fourier, without even/odd", "fourier", "neither"), ("Fourier, with even/odd", "both", "evenodd"),
             ("even/odd, without Fourier", "evenodd", "neither"), ("even/odd, with Fourier", "both", "fourier")]
    cols = lambda c: cat.columns(runner.registry[fs.safe(c)]["definition"]["units"])
    res = score(cfg, runner, cat.val, ["neither", "evenodd", "fourier", "both"], pairs, cols)
    f_cols, e_cols = sorted(cat.columns(FOURIER)), sorted(cat.columns(EVENODD))
    for comp in res["comparisons"]:
        want = f_cols if comp["name"].startswith("Fourier") else e_cols
        if comp["removed"] or sorted(comp["added"]) != want:
            raise SystemExit(f"{comp['name']}: added {comp['added']}, removed {comp['removed']}")
    n = {c: res["sets"][c]["n_inputs"] for c in res["sets"]}
    if n != dict(neither=90, evenodd=93, fourier=106, both=109):
        raise SystemExit(f"input counts {n}")
    res.update(info=info, config=fg.C_CONFIG, fourier_columns=f_cols, evenodd_columns=e_cols)
    (out_dir() / "fourier.json").write_text(json.dumps(res, indent=1))
    print("fourier done", flush=True)


# ---------------------------------------------------------------- 3. RMS vs scaled MAD on old22

class RMSBuilder:
    """The catalogue's input matrices; a definition with variant 'rms' gets the RMS twins of the scaled-MAD columns."""

    def __init__(self, cat, cfg):
        self.cat, self.train, self.val = cat, cat.train, cat.val
        self.rms, self.files = {}, []
        for split, d in (("train", cat.train), ("val", cat.val)):
            parts = []
            for tag, run in fc.part_runs(cfg["data"][split]):
                path = ife._resolve(RMS_TABLES.format(part=tag or "run", split=split))
                with np.load(path, allow_pickle=False) as z:
                    if str(z["split_npz_sha256"]) != fc.file_sha256(ife._resolve(run) / f"{split}.npz"):
                        raise SystemExit(f"{path}: made from a different {run}/{split}.npz")
                    if list(map(str, z["replaces"])) != list(xr.MAD_NAMES):
                        raise SystemExit(f"{path}: unexpected columns")
                    ids = z["row_ids"].astype(str)
                    parts.append((np.asarray([f"{tag}/{x}" for x in ids]) if tag else ids, z["X"].copy()))
                self.files.append(fc.file_sha256(path))
            rows = np.concatenate([p[0] for p in parts])
            if not np.array_equal(rows, np.asarray(d["row_ids"]).astype(str)):
                raise SystemExit(f"RMS {split} rows differ from the catalogue rows")
            self.rms[split] = np.concatenate([p[1] for p in parts])
        self.digest = fc.hashlib.sha256("".join(self.files).encode()).hexdigest()

    def build(self, definition):
        tr, va = self.cat.build(definition)
        if definition.get("variant") != "rms":
            return tr, va
        names = list(map(str, tr["feature_names"]))
        tr, va = dict(tr, X=tr["X"].copy()), dict(va, X=va["X"].copy())
        for j, n in enumerate(xr.MAD_NAMES):
            if n in names:
                k = names.index(n)
                tr["X"][:, k], va["X"][:, k] = self.rms["train"][:, j], self.rms["val"][:, j]
                names[k] = xr.NAMES[j]
        tr["feature_names"] = va["feature_names"] = np.asarray(names)
        return tr, va


def rms(jobs):
    src = ife._resolve(fg.SOURCE) / "optuna" / "confirm"
    reg = json.loads((src / "registry.json").read_text())
    B = reg["B"]["definition"]
    if reg["B"]["n_features"] != 22 or reg["B"].get("alias_of"):
        raise SystemExit("B is not the 22-input all22 set")
    cfg = fc.load_config(fg.PRIMARY_CONFIG)
    cat, prov = fc.from_config(cfg)
    builder = RMSBuilder(cat, cfg)
    fits = out_dir() / "fits-rms"
    (fits / "configs").mkdir(parents=True, exist_ok=True)
    runner = fa.Runner(fits, builder, SEEDS, jobs, prov, fit=False)
    rdef = dict(B, variant="rms", rms_tables_sha256=builder.digest)
    info = {"old22 (scaled MAD)": dict(what="saved B = all22 only", reused=adopt(runner, "old22 (scaled MAD)", src / "configs/B", B)),
            "old22 (RMS)": dict(what="B with the 13 scaled-MAD columns replaced by ordinary-RMS twins", reused=None)}
    fit(runner, "old22 (RMS)", rdef, info["old22 (RMS)"]["what"])
    cols = lambda c: list(map(str, builder.build(runner.registry[fs.safe(c)]["definition"])[0]["feature_names"]))
    res = score(cfg, runner, cat.val, list(info), [("RMS instead of scaled MAD", "old22 (RMS)", "old22 (scaled MAD)")], cols)
    comp = res["comparisons"][0]
    if sorted(comp["added"]) != sorted(xr.NAMES) or sorted(comp["removed"]) != sorted(xr.MAD_NAMES):
        raise SystemExit(f"RMS comparison changed {comp['added']} / {comp['removed']}")
    for s in ("train", "val"):
        mad = np.column_stack([cat.cols[n][0 if s == "train" else 1] for n in xr.MAD_NAMES])
        res.setdefault("spearman", {})[s] = {n: float(spearman(mad[:, i], builder.rms[s][:, i])) for i, n in enumerate(xr.MAD_NAMES)}
    res.update(info=info, config=fg.PRIMARY_CONFIG, rms_tables_sha256=builder.digest)
    np.savez(out_dir() / "rms_columns_train.npz", mad=np.column_stack([cat.cols[n][0] for n in xr.MAD_NAMES]),
             rms=builder.rms["train"], mask=np.asarray(cat.train["mask"]), names=np.asarray(xr.MAD_NAMES))
    (out_dir() / "rms.json").write_text(json.dumps(res, indent=1))
    print("rms done", flush=True)


def spearman(a, b):
    from scipy.stats import spearmanr
    ok = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[ok], b[ok]).correlation


# ---------------------------------------------------------------- 1. feature distributions

def train_features():
    """Raw R and C table values, mask and signed phase of every training row (manifest part order, rows checked)."""
    cfg = fc.load_config(fg.C_CONFIG)
    R, C = fc.table_files(cfg, "phase")["train"], fc.table_files(cfg, "phasec")["train"]
    cols, mask, phi = {n: [] for _, n, _ in FEATS}, [], []
    for (tag, run, rp), (_, _, cp) in zip(R, C):
        with np.load(ife._resolve(rp), allow_pickle=False) as r, np.load(ife._resolve(cp), allow_pickle=False) as c, \
                np.load(ife._resolve(run) / "train.npz", allow_pickle=False) as d:
            if not (np.array_equal(r["row_ids"], d["row_ids"]) and np.array_equal(c["row_ids"], d["row_ids"])):
                raise SystemExit(f"{tag}: table rows differ from {run}/train.npz")
            for t in (r, c):
                names = list(map(str, t["names"]))
                for _, n, _ in FEATS:
                    if n in names:
                        cols[n].append(t["X"][:, names.index(n)])
            mask.append(d["mask"].astype(int)); phi.append(d["params"][:, 1])
    return {n: np.concatenate(v) for n, v in cols.items()}, np.concatenate(mask), np.concatenate(phi)


def quart(v):
    v = v[np.isfinite(v)]
    return (np.nan,) * 3 if not len(v) else tuple(np.percentile(v, [25, 50, 75]))


def features():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = out_dir()
    X, mask, phi = train_features()
    stats = {n: [dict(group=g, n=int(np.isfinite(X[n][mask == m]).sum()),
                      **dict(zip(("q25", "median", "q75"), map(float, quart(X[n][mask == m])))))
                 for m, g in enumerate(GROUPS)] for _, n, _ in FEATS}
    colors = ["#5b6770", "#2f6f9f", "#c8553d", "#8a5a9e", "#5a8f3c", "#3d8f8f", "#d08a2c", "#7a3b2e"]
    for ch in ("R", "C"):
        fe = [f for f in FEATS if f[0] == ch]
        fig, ax = plt.subplots(2, 4, figsize=(17, 7.2))
        for a, (_, n, lab) in zip(ax.ravel(), fe):
            for m, s in enumerate(stats[n]):
                a.errorbar(m, s["median"], yerr=[[s["median"] - s["q25"]], [s["q75"] - s["median"]]], fmt="o",
                           color=colors[m], capsize=3, ms=5)
            a.set_xticks(range(8), GROUPS, rotation=45, ha="right", fontsize=8)
            a.set_title(lab + (" (log10 amplitude share)" if ".A." in n else " (moment)"), fontsize=10)
            a.axhline(stats[n][0]["median"], color="#5b6770", lw=.7, ls=":")
            a.grid(alpha=.3)
        fig.suptitle(f"{'Residual (R)' if ch == 'R' else 'CLEAN model (C)'} Fourier summaries, training rows: median and "
                     "middle 50% per group (dotted: clean-control median)", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / "assets" / f"groups_{ch}.png", dpi=100)
        plt.close(fig)
    # residual moments vs |phase|, next to the parity-report residual odd fraction, for every phase-present mask
    par = list(csv.DictReader(open(ife._resolve(PARITY))))
    absphi = np.abs(phi)
    curves = {}
    fig, ax = plt.subplots(len(PHASE_MASKS), 2, figsize=(13, 3.3 * len(PHASE_MASKS)), sharex=True)
    for row, m in enumerate(PHASE_MASKS):
        a = ax[row, 0]
        for n, c in zip(("ph.R.M2", "ph.R.M4"), ("#2f6f9f", "#c8553d")):
            pts = []
            for lo, hi in zip(EDGES[:-1], EDGES[1:]):
                v = X[n][(mask == m) & (absphi > lo) & (absphi <= hi)]
                q = quart(v)
                pts.append(dict(lo=float(lo), hi=float(hi), n=int(np.isfinite(v).sum()),
                                q25=float(q[0]), median=float(q[1]), q75=float(q[2])))
            curves[f"mask {m}/{n}"] = pts
            x = [(p["lo"] + p["hi"]) / 2 for p in pts]
            a.plot(x, [p["median"] for p in pts], "o-", color=c, label=n.replace("ph.", ""))
            a.fill_between(x, [p["q25"] for p in pts], [p["q75"] for p in pts], color=c, alpha=.18)
            a.axhline(stats[n][m - 2]["median"], color=c, ls=":", lw=.9)   # matched no-phase group (mask m - 2)
        a.set(title=f"Residual moments, mask {m} ({GROUPS[m]})", ylabel="moment")
        a.legend(fontsize=8); a.grid(alpha=.3)
        a = ax[row, 1]
        for qty, c, lab in (("qE", "#2f6f9f", "even"), ("qO", "#c8553d", "odd")):
            pts = [p for p in par if p["image"] == "residual" and p["quantity"] == qty and p["panel"] == "distribution"
                   and p["contrast"] == f"mask {m}" and p["sign"] == "both"]
            if not pts:
                raise SystemExit(f"{PARITY}: no residual {qty} distribution for mask {m}")
            x = [(float(p["lo"]) + float(p["hi"])) / 2 for p in pts]
            a.plot(x, [float(p["median"]) for p in pts], "s-", color=c, label=f"residual {lab}: {qty} = log1p({lab} energy / MAD²)")
            a.fill_between(x, [float(p["q25"]) for p in pts], [float(p["q75"]) for p in pts], color=c, alpha=.18)
            curves[f"mask {m}/residual {qty}"] = [dict(lo=float(p["lo"]), hi=float(p["hi"]), n=int(p["n_rows"]),
                                                     median=float(p["median"])) for p in pts]
        a.set(title=f"Residual even/odd energies, mask {m} ({GROUPS[m]})", ylabel="log1p(energy / MAD²)")
        a.legend(fontsize=8); a.grid(alpha=.3)
    for a in ax[-1]:
        a.set_xlabel("injected |phase| (deg), 15° bins")
    fig.suptitle("Residual (R) image vs injected phase strength: median and middle 50% "
                 "(dotted: median of the matched group without phase error, mask − 2)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, .975))
    fig.savefig(out / "assets" / "moments_vs_phase.png", dpi=100)
    plt.close(fig)
    from scipy.stats import spearmanr
    rho = {}
    for m in PHASE_MASKS:
        for n in ("ph.R.M2", "ph.R.M4"):
            ok = (mask == m) & np.isfinite(X[n])
            rho[f"mask {m} ({GROUPS[m]})/{n.replace('ph.', '')}"] = float(spearmanr(absphi[ok], X[n][ok]).correlation)
    # bin counts must agree with the parity report's rows (same training rows, same bins)
    for m in PHASE_MASKS:
        a = [p["n"] for p in curves[f"mask {m}/ph.R.M2"]]
        b = [p["n"] for p in curves[f"mask {m}/residual qO"]]
        if a != b:
            print(f"WARNING mask {m}: bin counts {a} vs parity {b}", flush=True)
    (out / "features.json").write_text(json.dumps(dict(stats=stats, curves=curves, spearman_abs_phase=rho,
                                                       n_rows=int(len(mask))), indent=1))
    print("features done", flush=True)


# ---------------------------------------------------------------- report

def forest(res, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    comps = res["comparisons"]
    fig, ax = plt.subplots(1, 4, figsize=(17, 1.1 + .55 * len(comps)), sharey=True)
    col = dict(better="#2e8b57", worse="#c0392b", same="#7f8c8d", unclear="#d4a017")
    for a, k in zip(ax, HEAD):
        for i, c in enumerate(comps):
            ch = c["change"][k]
            a.errorbar(100 * ch["point"], i, xerr=[[100 * (ch["point"] - ch["lo"])], [100 * (ch["hi"] - ch["point"])]],
                       fmt="o", color=col[ch["status"]], capsize=3)
        a.axvline(0, color="k", lw=.8)
        for s in (-1, 1):
            a.axvline(100 * res["margin"] * s, color="k", lw=.5, ls=":")
        a.set(title=LABEL[k], xlabel="improvement, % (95% source bootstrap)")
        a.grid(alpha=.3)
    ax[0].set_yticks(range(len(comps)), [c["name"] for c in comps])
    ax[0].invert_yaxis()
    fig.suptitle(title + " (green better, red worse, grey same, amber unclear; dotted ±1% margin)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def comp_table(res):
    f4 = lambda x: "—" if x is None or not np.isfinite(x) else f"{x:.4f}"
    rows = []
    for comp in res["comparisons"]:
        for k in METRICS:
            rows.append([html.escape(comp["name"]) if k == METRICS[0] else "", LABEL[k] + (" ★" if k in HEAD else ""),
                         f4(res["sets"][comp["ref"]]["point"][k]), f4(res["sets"][comp["cand"]]["point"][k]),
                         fs.cell(comp["change"][k])])
    return rep.table(["Comparison (with vs without)", "Metric", "without", "with", "Improvement (95% interval, status)"], rows, 2)


def set_table(res):
    rows = []
    for c, s in res["sets"].items():
        rows.append([html.escape(c), s["n_inputs"], html.escape(res["info"][c]["what"]),
                     f"<code>{html.escape(res['info'][c]['reused'])}</code>" if res["info"][c]["reused"] else "fitted here"] +
                    [" / ".join(f"{v:.4f}" for v in s["seeds"][k]) + f"<br><b>{s['point'][k]:.4f}</b>" for k in HEAD])
    return rep.table(["Set", "Inputs", "What", "Fit"] + [LABEL[k] + " (seeds 45/46/47, mean)" for k in HEAD], rows, 1)


def say(ch, k):
    c = ch[k]
    return f"{LABEL[k]} {100 * c['point']:+.1f}% [{100 * c['lo']:+.1f}, {100 * c['hi']:+.1f}] ({c['status']})"


def auto_q2(F):
    a, b = F["comparisons"][0]["change"], F["comparisons"][1]["change"]
    return (f"Without even/odd the 16 Fourier summaries change {say(a, 'f1_mean')}, {say(a, 'f1_phase')}, {say(a, 'eC')}, "
            f"{say(a, 'J')}; with even/odd they change {say(b, 'f1_mean')}, {say(b, 'f1_phase')}, {say(b, 'eC')}, {say(b, 'J')}.")


def auto_q3(Rm):
    c = Rm["comparisons"][0]["change"]
    return f"Ordinary RMS instead of scaled MAD in old22 changes {say(c, 'eC')}, {say(c, 'J')} and {say(c, 'f1_mean')}."


def report(answers):
    out = out_dir()
    A = json.loads(Path(answers).read_text()) if answers else {}
    Fe = json.loads((out / "features.json").read_text())
    F = json.loads((out / "fourier.json").read_text())
    Rm = json.loads((out / "rms.json").read_text())
    forest(F, out / "assets" / "fourier_forest.png", "Fourier summaries and even/odd features on PICK4")
    forest(Rm, out / "assets" / "rms_forest.png", "old22: ordinary RMS vs scaled MAD")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with np.load(out / "rms_columns_train.npz") as z:
        mad, rmsv, mask, names = z["mad"], z["rms"], z["mask"], list(map(str, z["names"]))
    show = ["metrics.residual.scaled_mad_jy_per_beam", "dirty.scaled_mad_jy_per_beam", "log1p_odd_energy_over_mad2",
            "dirty.log1p_odd_energy_over_mad2"]
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.2))
    for a, n in zip(ax, show):
        j = names.index(n)
        if "scaled_mad_jy" in n:
            v = np.log10(rmsv[:, j] / mad[:, j])
            for m in range(8):
                q = quart(v[mask == m])
                a.errorbar(m, q[1], yerr=[[q[1] - q[0]], [q[2] - q[1]]], fmt="o", capsize=3)
            a.set_xticks(range(8), GROUPS, rotation=45, ha="right", fontsize=8)
            a.set(title=f"log10(RMS / scaled MAD): {'dirty' if n.startswith('dirty') else 'residual'}", ylabel="log10 ratio")
            a.axhline(0, color="k", lw=.6)
        else:
            a.scatter(mad[:, j], rmsv[:, j], s=2, alpha=.25, c=mask, cmap="tab10")
            lim = [np.nanmin(mad[:, j]), np.nanmax(mad[:, j])]
            a.plot(lim, lim, "k:", lw=.8)
            a.set(title=n, xlabel="scaled-MAD version", ylabel="RMS version")
        a.grid(alpha=.3)
    fig.suptitle("Training rows: how far the ordinary-RMS scale departs from the scaled MAD (median, middle 50% by group; "
                 "scatter coloured by group)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "assets" / "rms_vs_mad.png", dpi=100)
    plt.close(fig)

    fstats = rep.table(["Feature"] + list(GROUPS),
                       [[html.escape(lab)] + [f"{s['median']:.3f}<br><small>[{s['q25']:.3f}, {s['q75']:.3f}]</small>"
                                               for s in Fe["stats"][n]] for _, n, lab in FEATS], 1)
    rho = rep.table(["Rows", "Moment", "Spearman ρ with |phase|"],
                    [[k.split("/")[0], k.split("/")[1], f"{v:+.3f}"] for k, v in Fe["spearman_abs_phase"].items()], 2)
    sp = rep.table(["Column (scaled MAD → RMS)", "Spearman ρ train", "Spearman ρ val"],
                   [[f"<code>{html.escape(n)}</code> → <code>{html.escape(r)}</code>", f"{Rm['spearman']['train'][n]:.3f}",
                     f"{Rm['spearman']['val'][n]:.3f}"] for n, r in zip(xr.MAD_NAMES, xr.NAMES)], 1)
    q1 = A.get("q1", "(answer pending: see the plots)")
    q2 = A.get("q2", auto_q2(F))
    q3 = A.get("q3", auto_q3(Rm))
    proto = (f"Validation only (v220: {F['n_val_rows']} rows, {F['n_val_sources']} sources), xgb_mlp, seeds "
             f"{', '.join(map(str, SEEDS))}; each metric per seed, then averaged. Improvement: positive = the set "
             f"<i>with</i> the change is better (F1 higher, eC RMSE and J lower); 95% interval from {F['bootstrap']} "
             f"paired resamples of validation sources; status at the {100 * F['margin']:g}% margin (better/worse: point "
             "beyond the margin and interval excluding 0; same: interval inside ±margin; otherwise unclear, which is not "
             "equivalence). Same protocol as the Fourier report (ml/runs/fft-global-ablation-v220). PICK4 was chosen on "
             "this validation set (selection optimism applies to its absolute scores, not to the paired differences).")
    body = [
        "<h1>Week 14 follow-ups: Fourier summaries by group, Fourier vs even/odd, RMS vs scaled MAD</h1>",
        "<div class='answer'><b>Answers</b><ol>"
        f"<li><b>Feature distributions.</b> {html.escape(q1)}</li><li><b>Fourier vs even/odd.</b> {html.escape(q2)}</li>"
        f"<li><b>RMS vs scaled MAD (old22).</b> {html.escape(q3)}</li></ol></div>",
        f"<p class='note'>{proto}</p>",
        "<h2>1. Fourier summaries across the clean control and the seven corruption groups</h2>",
        f"<p>Training rows only ({Fe['n_rows']}), raw table values: log10 amplitude share of the top-ranked Fourier cells "
        "(k = 1, 3, 10, 30 cells, 0.1% and 1% of the supported cells) and the amplitude-weighted phase moments "
        "M2, M4 = Σ|F| cos(mφ) / Σ|F| over all supported cells (phase origin at the catalogue position). The models use "
        "the amplitude shares as training-control z; the z transform is monotone, so the group ordering is the same. "
        "R = residual, C = CLEAN model convolved with the restoring beam (7 empty CLEAN models have no C values). "
        "Groups are the injected-corruption mask (amp = gain amplitude, phase = gain phase, noise = extra thermal "
        "noise).</p>",
        "<img src='assets/groups_R.png'><img src='assets/groups_C.png'>",
        "<details><summary>Table: median [25%, 75%] per group</summary>" + fstats + "</details>",
        "<h3>Phase moments vs injected phase strength</h3>",
        "<p>Residual (R) image only. Rows: the four groups with a phase error (phase, amp+phase, phase+noise, "
        "amp+phase+noise), training rows in 15° bins of the injected |phase| (upper edge included, as in the parity "
        "report). Left: the residual phase moments M2, M4 (dotted: median of the matched group without phase error). "
        "Right: the residual even energy qE (blue) and odd energy qO (red), q = log1p(mean square of the even/odd part "
        "/ annulus MAD²), from the "
        "<a href='../../runs/parity-vs-phase-v220-train/report.html'>parity-vs-phase report</a> (its summary.csv, "
        "same rows and bins).</p>", "<img src='assets/moments_vs_phase.png'>", rho,
        "<h2>2. Fourier summaries with and without the even/odd features (from v1 PICK4)</h2>",
        "<p>Four sets with the same other 90 inputs. Even/odd = PICK4's three parity energies "
        f"(<code>{html.escape(', '.join(F['evenodd_columns']))}</code>). Fourier = the 16 residual and CLEAN-model "
        "summaries of the Fourier report (R amplitude shares, R M2/M4, C amplitude shares, C M2/M4). The 93- and "
        "109-input fits are the saved ones; 90 and 106 are fitted here. Questions in order: mean presence F1, phase "
        "F1, eC RMSE, J (★).</p>",
        "<img src='assets/fourier_forest.png'>", comp_table(F), "<h3>Sets and seed-level scores</h3>", set_table(F),
        "<h2>3. old22: ordinary RMS instead of scaled MAD</h2>",
        "<p>The saved 22-feature baseline (B = all22 only) against the same 22 features recomputed from the saved "
        "images with the scale 1.4826·MAD replaced by the ordinary RMS √mean(x²) of the same pixels in all 13 columns "
        "that use it: residual and dirty dynamic range, scale, peak/scale and p99.5/scale (support masks), residual "
        "and dirty even/odd energies (annulus 32–72 px, energy / scale²) and σ_sNA = residual scale / σ_NA. The "
        "other 9 columns are unchanged. Gate: the scaled-MAD columns recomputed from the same images reproduce the "
        "stored ones (rtol 1e-5). Fitted once (seeds 45–47); compared on eC RMSE, J and mean presence F1.</p>",
        "<img src='assets/rms_forest.png'>", comp_table(Rm), set_table(Rm),
        "<h3>How different are the RMS columns?</h3><img src='assets/rms_vs_mad.png'>", sp,
    ]
    (out / "report.html").write_text("<!doctype html><meta charset='utf-8'><title>Week 14 follow-ups v220</title>"
                                     f"{STYLE}{rep.CSS}" + "\n".join(body))
    print("REPORT", out / "report.html", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["features", "fourier", "rms", "report"])
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--answers")
    a = ap.parse_args(argv)
    dict(features=features, fourier=lambda: fourier(a.jobs), rms=lambda: rms(a.jobs),
         report=lambda: report(a.answers))[a.step]()


if __name__ == "__main__":
    main()
