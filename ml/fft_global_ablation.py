"""Week 14 TODO 1: do accumulated Fourier amplitude and phase summaries add classification value to the selected
model (v1 PICK4, Optuna trial 282) or to the reduced FULL set? Validation only (v220 train/val), xgb_mlp,
confirmation seeds 45-47, every metric per seed then averaged, 1000 paired source-bootstrap resamples, 1% margin
(feature_selection_common.Scores). Additive question only: no claim that the summaries can replace local peaks.

  primary  (config/feature_selection_reduced.json; residual table of fourier_phase.py, unchanged)
           PICK4 - phase:Ramp | PICK4 (saved) | PICK4 + phase:M2 + phase:M4
           FULL - Ramp - M2 - M4 | FULL - M2 - M4 | FULL (saved)
           saved PICK4/FULL fits are reused read-only from ml/runs/feature-selection-v220-reduced/optuna/confirm
           after the usual key check; any other existing complete fit with the same key is reused; else fitted.
  c        C-channel extension (config/fft_global_ablation_v220_c.json, table scripts/features/fourier_phase_c.py):
           each row's rightmost set, and the same + phase:C (six C amplitude shares + CM2 + CM4), all four fitted
           under this config's provenance (the extra table changes the fit key, so the two references are refitted
           here and compared with their saved fits as a consistency check).
  report   ml/runs/fft-global-ablation-v220/report.html from primary.json, c_extension.json and the C tables.

  bin/run ml python -m ml.fft_global_ablation primary --jobs 8
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path

import numpy as np

from ml import feature_catalogue as fc
from ml import feature_selection_common as fs
from ml import fft_ablation as fa
from ml import fft_ablation_report as rep
from ml import image_feature_experiment as ife
from ml.compare_val_by_ec import STYLE

PRIMARY_CONFIG = "config/feature_selection_reduced.json"
C_CONFIG = "config/fft_global_ablation_v220_c.json"
SOURCE = "ml/runs/feature-selection-v220-reduced"
OUT = "ml/runs/fft-global-ablation-v220"
SEEDS = [45, 46, 47]
METRICS = ("f1_mean", "f1_amp", "f1_phase", "f1_noise", "f1_any", "eC", "J")
RAMP, M2, M4, PHC = "phase:Ramp", "phase:M2", "phase:M4", "phase:C"


def saved_refs(src):
    reg = json.loads((src / "registry.json").read_text())
    p4, full = reg["PICK4"], reg["FULL"]
    if "trial 282" not in p4.get("change", "") or p4["n_features"] != 99 or p4.get("alias_of"):
        raise SystemExit(f"PICK4 in {src} is not v1 trial 282 with 99 inputs: {p4.get('change')}, {p4['n_features']}")
    if full["n_features"] != 188 or full.get("alias_of"):
        raise SystemExit(f"FULL in {src} does not have 188 inputs")
    return p4["definition"], full["definition"]


def key_of(cat, prov, definition):
    tr, va = cat.build(definition)
    mh = fa.matrix_hash(tr, va)
    return hashlib.sha256(json.dumps(dict(definition=definition, provenance=prov, seeds=SEEDS, matrix_hash=mh),
                                     sort_keys=True).encode()).hexdigest()


def find_fit(key, roots, exclude):
    """An existing complete fit folder with this key (definition, provenance, seeds, input matrix), or None."""
    for root in roots:
        for cfgf in sorted(Path(root).glob("**/configs/*/config.json")):
            if exclude in cfgf.resolve().parents:
                continue
            try:
                c = json.loads(cfgf.read_text())
            except (OSError, ValueError):
                continue
            if c.get("key") == key and c.get("complete"):
                return cfgf.parent
    return None


def run_sets(config, fits, sets, reuse_roots, jobs, saved=None):
    """sets: [(id, definition, what)]. saved: {id: folder} linked and verified read-only. Returns (cfg, cat, runner,
    {id: dict(reused=...)})."""
    cfg = fc.load_config(config)
    if cfg["confirm_seeds"] != SEEDS:
        raise SystemExit("confirm_seeds changed")
    cat, prov = fc.from_config(cfg)
    fits = ife._resolve(fits)
    (fits / "configs").mkdir(parents=True, exist_ok=True)
    runner = fa.Runner(fits, cat, SEEDS, jobs, prov, fit=False)
    info = {}
    for cid, d, what in sets:
        folder = fits / "configs" / fs.safe(cid)
        src = (saved or {}).get(cid)
        if src is None and not folder.exists():
            src = find_fit(key_of(cat, prov, d), reuse_roots, fits.resolve())
        if src is not None and not folder.exists():
            folder.symlink_to(Path(src).resolve())
        runner.fit = src is None and cid not in (saved or {})
        got = runner.ensure(fs.safe(cid), d, dict(units=d["units"], what=what), 0)
        if got is None:
            raise SystemExit(f"{cid}: saved fit does not verify under {config}")
        if got != fs.safe(cid):
            raise SystemExit(f"{cid}: input matrix identical to {got}; the comparison would be empty")
        info[cid] = dict(what=what, n_inputs=runner.registry[fs.safe(cid)]["n_features"],
                         reused=str(Path(src).resolve()) if src is not None else None)
        print(f"{cid}: {info[cid]['n_inputs']} inputs, {'reused ' + info[cid]['reused'] if src else 'fitted'}", flush=True)
    return cfg, cat, runner, info


def scores(cfg, cat, runner, ids, pairs):
    sc = fs.Scores(runner, cat.val, cfg["bootstrap"], cfg["margin"], cfg.get("bins", 10))
    sets = {c: dict(point={k: sc.load(fs.safe(c))["point"][k] for k in METRICS},
                    seeds={k: sc.load(fs.safe(c))["seeds"][k] for k in METRICS},
                    columns=cat.columns(runner.registry[fs.safe(c)]["definition"]["units"])) for c in ids}
    comps = []
    for name, cand, ref in pairs:
        added = [n for n in sets[cand]["columns"] if n not in set(sets[ref]["columns"])]
        removed = [n for n in sets[ref]["columns"] if n not in set(sets[cand]["columns"])]
        comps.append(dict(name=name, cand=cand, ref=ref, added=added, removed=removed,
                          change={k: sc.change(fs.safe(cand), fs.safe(ref), k) for k in METRICS}))
    return dict(seeds=SEEDS, margin=cfg["margin"], bootstrap=cfg["bootstrap"], sets=sets, comparisons=comps,
                n_val_rows=int(len(cat.val["eC"])), n_val_sources=len(set(map(str, cat.val["source_ids"]))))


def expect_columns(comp, expected_added):
    if comp["removed"] or sorted(comp["added"]) != sorted(expected_added):
        raise SystemExit(f"{comp['name']}: columns added {comp['added']}, removed {comp['removed']}; "
                         f"expected exactly {expected_added} added")


def primary(jobs):
    src = ife._resolve(SOURCE) / "optuna" / "confirm"
    p4, full = saved_refs(src)
    cfg = fc.load_config(PRIMARY_CONFIG)
    cat0, _ = fc.from_config(cfg)
    if RAMP not in p4["units"] or M2 in p4["units"] or M4 in p4["units"]:
        raise SystemExit("PICK4 must hold phase:Ramp and neither moment")
    if not {RAMP, M2, M4} <= set(full["units"]):
        raise SystemExit("FULL must hold Ramp, M2 and M4")
    drop = lambda d, us: cat0.definition([u for u in d["units"] if u not in us])
    sets = [("PICK4 - Ramp", drop(p4, {RAMP}), "PICK4 without residual amplitude shares"),
            ("PICK4", p4, "saved v1 PICK4 (trial 282)"),
            ("PICK4 + M2 + M4", cat0.definition(p4["units"] + [M2, M4]), "PICK4 with both residual phase moments"),
            ("FULL - Ramp - M2 - M4", drop(full, {RAMP, M2, M4}), "FULL without residual amplitude or phase moments"),
            ("FULL - M2 - M4", drop(full, {M2, M4}), "FULL without residual phase moments"),
            ("FULL", full, "saved reduced FULL")]
    del cat0
    cfg, cat, runner, info = run_sets(PRIMARY_CONFIG, Path(OUT) / "fits-primary", sets, [ife._resolve(SOURCE),
                                      ife._resolve(OUT)], jobs, saved={"PICK4": src / "configs" / "PICK4",
                                                                       "FULL": src / "configs" / "FULL"})
    pairs = [("PICK4: amplitude", "PICK4", "PICK4 - Ramp"), ("PICK4: phase moments", "PICK4 + M2 + M4", "PICK4"),
             ("FULL: amplitude", "FULL - M2 - M4", "FULL - Ramp - M2 - M4"), ("FULL: phase moments", "FULL", "FULL - M2 - M4")]
    res = scores(cfg, cat, runner, [s[0] for s in sets], pairs)
    ramp_cols, mom_cols = cat.columns([RAMP]), cat.columns([M2, M4])
    for comp in res["comparisons"]:
        expect_columns(comp, ramp_cols if comp["name"].endswith("amplitude") else mom_cols)
    res.update(info=info, config=PRIMARY_CONFIG, phase_checks=cat.T["phase"]["checks"])
    (ife._resolve(OUT) / "primary.json").write_text(json.dumps(res, indent=1))
    print("primary done", flush=True)


def c_extension(jobs):
    src = ife._resolve(SOURCE) / "optuna" / "confirm"
    p4, full = saved_refs(src)
    cfg = fc.load_config(C_CONFIG)
    cat0, _ = fc.from_config(cfg)
    p2 = cat0.definition(p4["units"] + [M2, M4])
    f2 = cat0.definition(full["units"])
    sets = [("PICK4 + M2 + M4", p2, "PICK4 with both residual phase moments (refitted under the C config)"),
            ("PICK4 + M2 + M4 + C", cat0.definition(p2["units"] + [PHC]), "... + C amplitude shares + CM2 + CM4"),
            ("FULL", f2, "reduced FULL (refitted under the C config)"),
            ("FULL + C", cat0.definition(f2["units"] + [PHC]), "FULL + C amplitude shares + CM2 + CM4")]
    del cat0
    cfg, cat, runner, info = run_sets(C_CONFIG, Path(OUT) / "fits-c", sets, [ife._resolve(OUT)], jobs)
    pairs = [("PICK4 row: C summaries", "PICK4 + M2 + M4 + C", "PICK4 + M2 + M4"), ("FULL row: C summaries", "FULL + C", "FULL")]
    res = scores(cfg, cat, runner, [s[0] for s in sets], pairs)
    for comp in res["comparisons"]:
        expect_columns(comp, cat.columns([PHC]))
    res.update(info=info, config=C_CONFIG, phasec_checks=cat.T["phasec"]["checks"])
    (ife._resolve(OUT) / "c_extension.json").write_text(json.dumps(res, indent=1))
    print("C extension done", flush=True)


# ---------------------------------------------------------------- report

LABEL = dict(f1_mean="presence macro F1, mean of 3 (primary)", f1_amp="amplitude-presence F1",
             f1_phase="phase-presence F1", f1_noise="noise-presence F1", f1_any="any-corruption F1",
             eC="eC RMSE", J="J (joint loss)")


def c_table_stats(cfg_path):
    """Distribution of the C and R phase moments on the training (and validation) tables, by phase-bit."""
    cfg = fc.load_config(cfg_path)
    out = {}
    for split in ("train", "val"):
        rows = []
        for (tag, run, path), (_, _, rpath) in zip(fc.table_files(cfg, "phasec")[split], fc.table_files(cfg, "phase")[split]):
            with np.load(ife._resolve(path), allow_pickle=False) as z, np.load(ife._resolve(rpath), allow_pickle=False) as r, \
                    np.load(ife._resolve(run) / f"{split}.npz", allow_pickle=False) as d:
                if not np.array_equal(z["row_ids"], d["row_ids"]) or not np.array_equal(r["row_ids"], d["row_ids"]):
                    raise SystemExit(f"{path}: rows differ from {run}/{split}.npz")
                cn, rn = list(map(str, z["names"])), list(map(str, r["names"]))
                rows.append(dict(C2=z["X"][:, cn.index("ph.C.M2")], C4=z["X"][:, cn.index("ph.C.M4")],
                                 Czero=z["X"][:, cn.index("ph.C.zero")], R2=r["X"][:, rn.index("ph.R.M2")],
                                 R4=r["X"][:, rn.index("ph.R.M4")], mask=d["mask"].astype(int)))
        out[split] = {k: np.concatenate([x[k] for x in rows]) for k in rows[0]}
    return out


def ideal_rows():
    from scripts.features import fourier, fourier_phase_c as fpc
    from tests.test_fourier_phase_c import gaussian
    shape = (128, 128)
    c = (64, 64)
    cases = [("centred symmetric Gaussian", gaussian(shape, c)),
             ("offset 0.5 px", gaussian(shape, (c[0] + .5, c[1]))), ("offset 1 px", gaussian(shape, (c[0] + 1, c[1]))),
             ("offset 2 px", gaussian(shape, (c[0] + 2, c[1]))),
             ("centred + 30% companion 6 px away", gaussian(shape, c) + .3 * gaussian(shape, (c[0] + 6, c[1]))),
             ("centred, elongated (symmetric)", gaussian(shape, c, (6., 2.)))]
    out = []
    for name, img in cases:
        z = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))
        v = fpc.from_coefficients(z, fourier.independent_cells(z.shape))
        out.append((name, v["ph.C.M2"], v["ph.C.M4"]))
    return out


def report():
    out = ife._resolve(OUT)
    P = json.loads((out / "primary.json").read_text())
    Cx = json.loads((out / "c_extension.json").read_text()) if (out / "c_extension.json").exists() else None
    (out / "assets").mkdir(exist_ok=True)
    f4 = lambda x: "—" if x is None or not np.isfinite(x) else f"{x:.4f}"

    def verdict(comp, what):
        c = comp["change"]["f1_mean"]
        ph = comp["change"]["f1_phase"]
        txt = (f"<b>{html.escape(comp['name'])}</b> ({html.escape(what)}): mean presence F1 "
               f"{100 * c['point']:+.2f}% [{100 * c['lo']:+.2f}, {100 * c['hi']:+.2f}] {rep.badge(c['status'])}; "
               f"phase-presence F1 {100 * ph['point']:+.2f}% [{100 * ph['lo']:+.2f}, {100 * ph['hi']:+.2f}] "
               f"{rep.badge(ph['status'])}.")
        if ph["status"] == "better" and c["status"] != "better":
            txt += " The phase-F1 gain supports a phase-detection effect only, not an overall classification gain."
        return f"<li>{txt}</li>"

    def comp_table(res):
        rows = []
        for comp in res["comparisons"]:
            for k in METRICS:
                rows.append([html.escape(comp["name"]) if k == METRICS[0] else "", LABEL[k],
                             f4(res["sets"][comp["ref"]]["point"][k]), f4(res["sets"][comp["cand"]]["point"][k]),
                             fs.cell(comp["change"][k])])
        return rep.table(["Comparison (with vs without)", "Metric", "without", "with", "Improvement (95% interval, status)"], rows, 2)

    def seed_table(res):
        rows = []
        for c, s in res["sets"].items():
            rows.append([html.escape(c), res["info"][c]["n_inputs"]] +
                        [" / ".join(f"{v:.4f}" for v in s["seeds"][k]) + f"<br><b>{s['point'][k]:.4f}</b>" for k in METRICS])
        return rep.table(["Set", "Inputs"] + [LABEL[k] for k in METRICS], rows, 1)

    def diff_table(res):
        rows = [[html.escape(c["name"]), html.escape(c["ref"]), html.escape(c["cand"]),
                 f"{res['info'][c['ref']]['n_inputs']} → {res['info'][c['cand']]['n_inputs']}",
                 f"<code>{html.escape(', '.join(c['added']))}</code>", len(c["removed"])] for c in res["comparisons"]]
        return rep.table(["Comparison", "Without", "With", "Inputs", "Columns added", "Removed"], rows, 1)

    def provenance(res):
        rows = [[html.escape(c), i["n_inputs"], html.escape(i["what"]),
                 f"<code>{html.escape(i['reused'])}</code>" if i["reused"] else "fitted here"] for c, i in res["info"].items()]
        return rep.table(["Set", "Inputs", "What", "Fit"], rows, 1)

    amp_ph = ("<p><b>Definitions (residual R, fourier_phase.py, unchanged).</b> <code>phase:Ramp</code> = six "
              "<i>amplitude</i> shares: log10 Σ<sub>top-k</sub>|F| / Σ|F| of the strongest-ranked Fourier cells (k = 1, 3, 10, "
              "30, 0.1% and 1% of the supported cells; ranked cells, not distinct peaks), turned into training-control z. "
              "<code>phase:M2</code>, <code>phase:M4</code> = amplitude-weighted phase moments Σ|F| cos(mφ) / Σ|F| over "
              "<b>all</b> supported cells (independent non-DC cells, catalogue-centred phase origin), used directly. "
              "The cuts apply to the amplitude shares only; the moments use no cut. Each reference keeps all its other "
              "inputs (power shares, patch, radial, parity features) fixed.</p>")
    body = [f"<h1>Week 14 TODO 1: accumulated Fourier amplitude and phase summaries</h1>",
            f"<p>Validation only (v220: {P['n_val_rows']} rows, {P['n_val_sources']} sources), xgb_mlp, seeds "
            f"{', '.join(map(str, P['seeds']))}; every metric is computed per seed and then averaged. Improvement: "
            f"positive = the set <i>with</i> the summaries is better (F1 higher, eC RMSE and J lower), 95% interval from "
            f"{P['bootstrap']} paired resamples of the validation sources, status at the {100 * P['margin']:g}% margin "
            "(better/worse: point beyond the margin and interval excluding 0; same: interval within ±margin; else "
            "unclear, which does not mean equivalent). Primary metric, declared before running: mean per-kind presence "
            "macro F1 (f1_mean). Additive question only: this does not test whether the summaries could replace the "
            "local peak/patch blocks (that needs a matched removal of those blocks). Selection optimism: PICK4 was "
            "chosen on this validation set.</p>", amp_ph,
            "<h2>Verdicts (primary metric)</h2>",
            "<ul>" + "".join(verdict(c, w) for c, w in zip(P["comparisons"], (
                "what residual amplitude shares add to PICK4 without them",
                "what M2 + M4 add once amplitude is present", "what residual amplitude shares add to FULL without any",
                "what M2 + M4 add once amplitude is present"))) + "</ul>",
            "<h2>Paired comparisons, residual summaries</h2>", comp_table(P),
            "<h2>Seed-level scores</h2><p class='note'>Seeds 45 / 46 / 47, mean in bold.</p>", seed_table(P),
            "<h2>Feature differences and input counts</h2>", diff_table(P), provenance(P),
            f"<p class='note'>Phase-table gates (power shares equal R.base.S.*, zero spectra agree): "
            f"<code>{html.escape(json.dumps(P['phase_checks']))}</code></p>"]
    if Cx:
        st = c_table_stats(C_CONFIG)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
        tr = st["train"]
        ph = (tr["mask"] & 2) > 0
        for a, (k, lab) in zip(ax, (("C2", "C: M2"), ("C4", "C: M4"), ("R2", "R: M2"), ("R4", "R: M4"))):
            bins = np.linspace(-1, 1, 81)
            for sel, name, col in ((~ph, "no phase error injected", "#2f6f9f"), (ph, "phase error injected", "#c8553d")):
                v = tr[k][sel]
                a.hist(v[np.isfinite(v)], bins=bins, histtype="step", density=True, color=col, label=name)
            a.set(title=f"{lab} (training rows)", xlabel="moment")
        ax[0].legend(fontsize=8)
        fig.savefig(out / "assets" / "moments.png", dpi=100, bbox_inches="tight")
        plt.close(fig)
        q = lambda v: " / ".join(f"{x:.3f}" for x in np.nanquantile(v, [.05, .25, .5, .75, .95]))
        drows = [[split, name, int(np.isfinite(d[k]).sum()), q(d[k])] for split in ("train", "val")
                 for d in [st[split]] for k, name in (("C2", "C M2"), ("C4", "C M4"), ("R2", "R M2"), ("R4", "R M4"))]
        ideal = ideal_rows()
        body += ["<h2>Extension: CLEAN-model (C) channel</h2>",
                 "<p><b>Separate, explicitly labelled extension.</b> The Week 14 note does not say C, R or both; the "
                 "primary result above is the residual answer. Here the six C amplitude shares and CM2/CM4 are added "
                 "<i>together</i> (unit <code>phase:C</code>, scripts/features/fourier_phase_c.py: the R arithmetic "
                 "reused on C = CLEAN model convolved with the restoring beam, in its own versioned table) to each row's "
                 "rightmost set, so the comparison measures the joint incremental value of C after the R summaries. "
                 "Amplitude shares use training-control z (training mask-0 rows only). The extra table changes the fit "
                 "key, so both references are refitted under the C config; the table below compares them with the "
                 "primary fits.</p>",
                 "<h3>C moment distributions (measured before interpreting)</h3>",
                 "<p class='note'>Ideal case: a real image point-symmetric about the phase origin has a real spectrum, "
                 "so M2 = M4 = 1. Offsets from the catalogue position and asymmetric components lower them "
                 "(synthetic 128 px examples below, same arithmetic). The actual CLEAN model can be asymmetric.</p>",
                 rep.table(["Synthetic C plane", "M2", "M4"], [[html.escape(n), f"{a:.4f}", f"{b:.4f}"] for n, a, b in ideal], 1),
                 rep.table(["Split", "Moment", "Rows", "5% / 25% / 50% / 75% / 95%"], drows, 2),
                 f"<p class='note'>Empty CLEAN models (zero C spectrum, all C values missing): train "
                 f"{int(np.nansum(st['train']['Czero']))}, val {int(np.nansum(st['val']['Czero']))}. "
                 f"C-table gates (power shares equal C.base.S.*, zero spectra agree, rows aligned): "
                 f"<code>{html.escape(json.dumps(Cx['phasec_checks']))}</code></p>",
                 "<img src='assets/moments.png'>",
                 "<h3>Verdicts (primary metric)</h3>",
                 "<ul>" + "".join(verdict(c, "joint C amplitude + CM2/CM4 after the R summaries")
                                  for c in Cx["comparisons"]) + "</ul>",
                 comp_table(Cx), "<h3>Seed-level scores</h3>", seed_table(Cx), diff_table(Cx), provenance(Cx)]
        rows = []
        for c in ("PICK4 + M2 + M4", "FULL"):
            a, b = P["sets"][c]["seeds"], Cx["sets"][c]["seeds"]
            rows.append([html.escape(c)] + [f"{max(abs(x - y) for x, y in zip(a[k], b[k])):.2g}" for k in METRICS])
        body += ["<p class='note'>Refitted references vs their primary fits: largest per-seed absolute difference per "
                 "metric (0 = identical predictions; nonzero = refit noise of the second-stage MLP).</p>",
                 rep.table(["Set"] + [LABEL[k] for k in METRICS], rows, 1)]
    else:
        body.append("<h2>Extension: CLEAN-model (C) channel</h2><p>Not run yet.</p>")
    (out / "report.html").write_text(f"<!doctype html><meta charset='utf-8'><title>FFT global summaries v220</title>"
                                     f"{STYLE}{rep.CSS}" + "\n".join(body))
    print("REPORT", out / "report.html", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["primary", "c", "report"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args(argv)
    ife._resolve(OUT).mkdir(parents=True, exist_ok=True)
    dict(primary=lambda: primary(a.jobs), c=lambda: c_extension(a.jobs), report=report)[a.step]()


if __name__ == "__main__":
    main()
