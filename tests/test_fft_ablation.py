"""Checks that protect the FFT-ablation decisions (docs/fft_ablation_plan.md §6); no CASA, no dataset files."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml import fft_ablation as fa
from ml import fft_ablation_report as rep
from ml import image_feature_experiment as ife
from ml import multitask as mt
from scripts.features import fourier, fourier_variants as fv
from scripts.report_fourier_toy import toy_header


def header(n):
    h = toy_header(p0=(n / 2, n / 2))
    h["CDELT2"], h["RADESYS"], h["EQUINOX"] = .6 / 3600, "FK5", 2000.
    h["BMAJ"], h["BMIN"], h["BPA"] = 3 / 3600, 2 / 3600, 30.
    return h


def planes(n=32, seed=0, psf=None):
    rng = np.random.default_rng(seed)
    y, x = np.indices((n, n)) - n / 2
    model = np.zeros((n, n)); model[n // 2, n // 2] = 1.
    return dict(C=rng.normal(size=(n, n)), R=rng.normal(size=(n, n)), omega=np.ones((n, n), bool),
                rho=np.hypot(x, y) / 2, header=header(n), s=2., model=model,
                psf=np.exp(-(x**2 + y**2) / 8) + .01 * rng.normal(size=(n, n)) if psf is None else psf,
                psf_header=header(n))


def grid(n):
    keep = fourier.independent_cells((n, n))
    _, u, v = fourier.phase_centered_fft(np.zeros((n, n)), header(n))
    return keep, u, v


class Legacy(unittest.TestCase):
    def test_base_and_q_equal_legacy_fourier_exactly(self):
        for seed in range(3):
            p = planes(32, seed)
            values = fv.variants(p)
            fv.legacy_check(values, fourier.fourier(p)[0])   # raises on any difference
            self.assertEqual(list(values), list(fv.NAMES))

    def test_share_columns(self):
        self.assertTrue(fv.is_share("R.base.S.k1") and fv.is_share("C.win.patch.k3") and fv.is_share("R.q.peak.k30"))
        self.assertFalse(fv.is_share("R.base.peak_cpb") or fv.is_share("R.mask.Ta.k1") or fv.is_share("R.ctx.retained_frac"))


class Peaks(unittest.TestCase):
    def test_conjugate_pair_is_one_peak_and_patch_counts_each_cell_once(self):
        n = 32
        keep, u, v = grid(n)
        P = np.full((n, n), 1e-6)
        cy = cx = n // 2
        for dy, dx in ((3, 5), (-3, -5)):              # one fringe: a Hermitian pair
            P[cy + dy, cx + dx] = 1.
        P[cy + 3, cx + 6] = P[cy - 3, cx - 6] = .5      # a neighbour of the fringe (inside its radius-1 disk)
        out = fv.variant_features(P, u, v, 1., keep)
        total = P[keep].sum()
        self.assertAlmostEqual(10 ** out["peak.k1"], 1. / total)
        self.assertAlmostEqual(10 ** out["patch.k1"], (1. + .5 + 3e-6) / total)   # 5-cell disk, conjugate once
        F = np.where(keep | keep[::-1, ::-1], P, 0.)
        heights = F.ravel()[fv.distinct_peaks(F, np.ones((n, n), bool))]
        self.assertEqual(heights[0], 1.)
        self.assertEqual(np.sum(heights == 1.), 1)       # the Hermitian pair is one peak
        self.assertNotIn(.5, heights)                    # the neighbour is no local maximum

    def test_suppression_within_three_pixels_modulo_conjugacy(self):
        n = 32
        cy = cx = n // 2
        F = np.zeros((n, n))
        for (y, x), h in (((cy + 4, cx + 4), 1.), ((cy + 4, cx + 7), .8), ((cy + 4, cx + 12), .6)):
            F[y, x] = F[2 * cy - y, 2 * cx - x] = h
        F[cy - 2, cx - 5] = F[cy + 2, cx + 5] = .7      # 3 px from the conjugate of the first peak
        heights = F.ravel()[fv.distinct_peaks(F, np.ones((n, n), bool))]
        self.assertEqual(sorted(heights.tolist(), reverse=True), [1., .6])


class Plateaus(unittest.TestCase):
    def test_hermitian_plateau_across_the_edge_is_one_peak(self):
        # A 16-cell plateau wrapping across the left/right edge (halves 8+ px apart, beyond suppression) plus its
        # conjugate image: one structure, so one peak. Without the periodic merge this gives two.
        n = 32
        F = np.zeros((n, n))
        partner = fv.partner_index((n, n)).ravel()
        for x in [*range(24, 32), *range(0, 8)]:
            F[6, x] = 1.
            F.ravel()[partner[6 * n + x]] = 1.
        self.assertEqual(len(fv.distinct_peaks(F, np.ones((n, n), bool))), 1)


class RadialReference(unittest.TestCase):
    """The fixed §9 correctness gate (scripts/check_radial_reference.py): every fixture must pass."""

    def test_gate_fixtures_all_pass(self):
        from scripts.check_radial_reference import run_checks
        checks, _ = run_checks()
        failed = [c["name"] for c in checks if not c["passed"]]
        self.assertEqual(failed, [])
        self.assertEqual(len(checks), 22)

    def test_old_estimator_failure_is_gone(self):
        from scripts.check_radial_reference import grid, legacy_four_band, symmetric, z_of
        keep, u, v, r = grid()
        P = symmetric(np.where(r > 0, r, 1.) ** -2.)
        a, z, *_ = z_of(P, keep, u, v)
        z_old, _ = legacy_four_band(a, np.hypot(u[keep], v[keep]))
        self.assertGreater(np.max(z_old), 5)          # the reviewed artifact (7.8 in the audit)
        self.assertLess(np.nanmax(np.abs(z)), 1e-3)


class Denominators(unittest.TestCase):
    def test_zero_power_and_zero_psf_give_missing_not_errors(self):
        n = 32
        keep, u, v = grid(n)
        self.assertTrue(all(np.isnan(x) for x in fv.variant_features(np.zeros((n, n)), u, v, 1., keep).values()))
        values = fv.variants(planes(n, psf=np.zeros((n, n))))
        for var in ("mask", "half", "q", "maskwin", "qwin"):
            self.assertTrue(np.isnan(values[f"R.{var}.S.k1"]))
        self.assertTrue(np.isnan(values["R.ctx.retained_frac"]))
        self.assertFalse(np.isnan(values["R.base.S.k1"]))

    def test_fixed_support_and_floor(self):
        values = fv.variants(planes(32))
        support = values["diag.mask.n_cells"]
        self.assertGreater(support, 0)
        self.assertLessEqual(values["diag.qwin.floor_cells"], support)
        self.assertAlmostEqual(values["R.ctx.retained_frac"], support / fourier.independent_cells((32, 32)).sum())


def fake_data(n=40, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 2, (n, 3))
    d = np.where(b, rng.normal(0, .2, (n, 3)), 0.)
    return dict(X=rng.normal(size=(n, 22)), feature_names=np.asarray([f"f{i}" for i in range(22)]),
                mask=np.r_[np.zeros(5, int), rng.integers(1, 8, n - 5)], source_ids=np.asarray([f"s{i % 4}" for i in range(n)]),
                row_ids=np.asarray([f"r{i}" for i in range(n)]), case_ids=np.asarray([f"c{i}" for i in range(n)]),
                b=b.astype(float), d=d, o=np.ones((n, 3)), pi=np.ones((n, 3)), y_all=rng.random(n) * 2,
                eC=None, p=np.where(b, rng.normal(0, .2, (n, 3)), 0.), eD=rng.random(n), with_dirty=True)


class Scores(unittest.TestCase):
    def test_row_J_reproduces_raw_losses_and_bootstrap_unit_weights(self):
        val = fake_data()
        val["eC"] = val["y_all"]
        scale = mt.scales(val)
        raw = np.random.default_rng(1).normal(size=(len(val["X"]), 11))
        j = rep.row_J(raw, val, scale)
        self.assertAlmostEqual(j.mean(), mt.raw_losses(raw, val, scale)["J"], places=12)
        sc = dict(E2=np.random.default_rng(2).random((2, len(j))), J=np.vstack([j, j]))
        sel = dict(all=np.ones(len(j), bool), lt=val["eC"] < .1, gt=val["eC"] > 1)
        s = rep.scores(sc, np.ones(len(j)), sel)
        self.assertAlmostEqual(float(s["J"][0]), j.mean())
        self.assertAlmostEqual(float(s["eC"][0]), np.mean([np.sqrt(e.mean()) for e in sc["E2"]]))

    def test_verdicts(self):
        m = .01
        self.assertEqual(rep.status(dict(point=-.05, lo=-.08, hi=-.02), m), "better")
        self.assertEqual(rep.status(dict(point=-.05, lo=-.08, hi=.01), m), "unclear")
        self.assertEqual(rep.status(dict(point=.002, lo=-.005, hi=.008), m), "same")
        self.assertEqual(rep.status(dict(point=.03, lo=.01, hi=.05), m), "worse")
        better, same = dict(status="better", hi=-.01), dict(status="same", hi=.005)
        self.assertEqual(rep.answer(better, same, m), "Yes")
        self.assertEqual(rep.answer(better, dict(status="unclear", hi=.04), m), "Trade-off")
        self.assertEqual(rep.answer(same, same, m), "No difference")


def fake_fit_folder(output, cid, val, ec_noise, seeds, rng, other_noise=.05):
    """A complete fitted folder whose validation eC predictions have roughly RMSE ec_noise (other outputs:
    raw-scale noise other_noise, which drives J)."""
    scale = mt.scales(val)
    for s in seeds:
        raw = mt.targets(val, scale) + rng.normal(0, other_noise, (len(val["X"]), 11))
        raw[:, 4:7] = np.where(val["b"] == 1, 3., -3.)
        dec = mt.decode(raw, scale)
        dec[:, 3] = val["y_all"] + rng.normal(0, ec_noise, len(val["X"]))
        raw[:, 3] = mt.targets(dict(val, y_all=dec[:, 3]), scale)[:, 3]
        dec = mt.decode(raw, scale)
        folder = output / "configs" / cid / f"seed{s}"
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "predictions_val_xgb_mlp.npz", row_ids=val["row_ids"], raw=raw, decoded=dec)
        (folder / "results.json").write_text(json.dumps(dict(scale=np.asarray(scale).tolist(),
                                                             losses=mt.raw_losses(raw, val, scale),
                                                             metrics=mt.task_metrics(dec, val)), default=float))
        (output / "configs" / cid / "config.json").write_text(json.dumps(dict(complete=True, seconds=0)))


class Recommendation(unittest.TestCase):
    def test_considers_every_configuration_and_reports_all_outputs(self):
        val = fake_data(200, 5)
        val["source_ids"] = np.asarray([f"s{i % 8}" for i in range(200)])
        val["eC"] = val["y_all"]
        rng = np.random.default_rng(0)
        recipes = fa.load_recipes()
        recipes["by_id"] = {c["id"]: c for c in recipes["configs"]}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plan = {"B": (.10, 22), "C0+R0": (.30, 38), "energy": (.12, 38), "energy + [C0+R0]": (.02, 54)}
            registry = {}
            for cid, (noise, n) in plan.items():
                fake_fit_folder(out, cid, val, noise, [42, 43], rng)
                registry[cid] = dict(stage="C" if "energy" in cid else "A", alias_of=None, n_features=n,
                                     change=cid, channel="", context="energy", fourier="C0+R0" if "+ [" in cid else None)
            stages = {"A": ["B", "C0+R0"], "B-int": [], "B-comb": [], "C": ["energy", "energy + [C0+R0]"]}
            rep.write(out, recipes, registry, stages, {}, [42, 43], val, boots=200, margin=.01)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["recommendation"]["eC"]["winner"], "energy + [C0+R0]")
            self.assertEqual(summary["recommendation"]["eC"]["use"], "energy + [C0+R0]")
            self.assertEqual(summary["recommendation"]["eC"]["fourier_winner"], "C0+R0")
            self.assertEqual(set(summary["all_metrics"]), set(plan))      # all outputs for every configuration
            for c in plan:
                for k in ("dirty_amp MAE active", "dirty_phase MAE active", "dirty_noise MAE active",
                          "eC RMSE, eC < 0.1", "eC RMSE, eC > 1", "eD MAE", "presence_noise F1@0.5"):
                    self.assertIn(k, summary["all_metrics"][c])
            self.assertEqual({r["id"] for r in summary["leaderboard"]}, set(plan))
            rows = (out / "all_metrics.csv").read_text().splitlines()
            self.assertEqual(len(rows), 1 + len(plan))


    def test_original_sets_in_the_final_model_are_compared_and_guard_the_winner(self):
        val = fake_data(200, 8)
        val["source_ids"] = np.asarray([f"s{i % 8}" for i in range(200)])
        val["eC"] = val["y_all"]
        rng = np.random.default_rng(3)
        recipes = fa.load_recipes()
        recipes["by_id"] = {c["id"]: c for c in recipes["configs"]}
        self.assertEqual(recipes["context_references"], ["C0+R0", "C0", "R0"])
        self.assertEqual(recipes["context_additions"], dict(base="C0+R0", contexts=["energy+radial"]))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plan = {"B": (.30, 22, None, None), "C0+R0": (.25, 38, None, None), "energy": (.20, 38, None, None),
                    "energy + [Cpeak]": (.10, 44, "Cpeak", False), "energy + [C0+R0]": (.10, 54, "C0+R0", True),
                    "energy + [R0]": (.15, 42, "R0", True), "energy + [C0+R0 + Cpeak]": (.12, 60, "C0+R0 + Cpeak", False)}
            registry = {}
            for cid, (noise, n, f, ref) in plan.items():
                fake_fit_folder(out, cid, val, noise, [42, 43], rng)
                registry[cid] = dict(stage="C" if "energy" in cid else "A", alias_of=None, n_features=n, change=cid,
                                     channel="", context="energy", fourier=f, reference=ref,
                                     adds_to="C0+R0" if f and " + " in f else None)
            stages = {"A": ["B", "C0+R0"], "B-int": [], "B-comb": [], "C": [c for c in plan if "energy" in c]}
            rep.write(out, recipes, registry, stages, {}, [42, 43], val, boots=200, margin=.01)
            s = json.loads((out / "summary.json").read_text())
            # The redesigned set, instead of and added to the original pair, against the pair in the same context.
            self.assertEqual([(c["candidate"], c["comparator"]) for c in s["context_vs_original"]],
                             [("energy + [Cpeak]", "energy + [C0+R0]"), ("energy + [C0+R0 + Cpeak]", "energy + [C0+R0]")])
            self.assertTrue(s["context_vs_original"][1]["question"].startswith("Does Cpeak add to the original C0+R0"))
            self.assertEqual([c["original"] for c in s["context"]], [False, True, True, False])
            # A smaller original set in the final model is a reference the winner must beat.
            self.assertIn("energy + [R0]", s["recommendation"]["eC"]["guard_checked"]["energy + [Cpeak]"])
            self.assertIn("Does the redesign beat the original", (out / "report.html").read_text())


class RecommendationTradeoff(unittest.TestCase):
    def test_tradeoff_against_incumbent_is_flagged_whatever_its_size(self):
        # Review reproduction: a SMALLER set improves eC RMSE over C0+R0 (0.20 -> 0.10) but J becomes much worse.
        val = fake_data(200, 6)
        val["source_ids"] = np.asarray([f"s{i % 8}" for i in range(200)])
        val["eC"] = val["y_all"]
        rng = np.random.default_rng(1)
        recipes = fa.load_recipes()
        recipes["by_id"] = {c["id"]: c for c in recipes["configs"]}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plan = {"B": (.30, 22, .05), "C0+R0": (.20, 38, .05), "R0": (.10, 30, 2.)}
            registry = {}
            for cid, (noise, n, other) in plan.items():
                fake_fit_folder(out, cid, val, noise, [42, 43], rng, other_noise=other)
                registry[cid] = dict(stage="A", alias_of=None, n_features=n, change=cid, channel="")
            stages = {"A": list(plan), "B-int": [], "B-comb": [], "C": []}
            rep.write(out, recipes, registry, stages, {}, [42, 43], val, boots=200, margin=.01)
            r = json.loads((out / "summary.json").read_text())["recommendation"]["eC"]
            # Joint guard: R0 is better on eC but J worsens > 1% (against B and the incumbent): NOT recommended.
            # The fallback must pass the guard too: B is worse than the incumbent, which beats B on both metrics.
            self.assertEqual(r["winner"], "R0")
            self.assertIn("C0+R0", r["failed_guard"]["R0"])
            self.assertEqual(r["use"], "C0+R0")
            self.assertFalse(r["tradeoff_vs_incumbent"])

    def test_larger_candidate_must_not_worsen_J_against_the_incumbent(self):
        # A LARGER set improves eC over the incumbent but J worsens ~30%: the incumbent is kept.
        val = fake_data(200, 7)
        val["source_ids"] = np.asarray([f"s{i % 8}" for i in range(200)])
        val["eC"] = val["y_all"]
        rng = np.random.default_rng(2)
        recipes = fa.load_recipes()
        recipes["by_id"] = {c["id"]: c for c in recipes["configs"]}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            plan = {"B": (.30, 22, .05), "C0+R0": (.20, 38, .05), "Cpeak": (.10, 60, .3)}
            registry = {}
            for cid, (noise, n, other) in plan.items():
                fake_fit_folder(out, cid, val, noise, [42, 43], rng, other_noise=other)
                registry[cid] = dict(stage="A", alias_of=None, n_features=n, change=cid, channel="")
            rep.write(out, recipes, registry, {"A": list(plan), "B-int": [], "B-comb": [], "C": []}, {}, [42, 43], val,
                      boots=200, margin=.01)
            s = json.loads((out / "summary.json").read_text())
            r = s["recommendation"]["eC"]
            self.assertEqual(r["winner"], "Cpeak")
            self.assertGreater(r["vs_incumbent"]["J"]["hi"], .01)       # J may worsen > 1% against the incumbent
            self.assertEqual(r["vs_incumbent"]["eC"]["status"], "better")
            self.assertEqual(r["use"], "C0+R0")
            self.assertIn("fails the guard", r["text"])


class BackendCheckLogic(unittest.TestCase):
    def test_compare_runs_without_casa_and_covers_radial_features(self):
        import scripts.check_fourier_backends as cfb
        old = cfb.casa_fft
        cfb.casa_fft = lambda y, header, work: fourier.phase_centered_fft(y, header)   # NumPy stand-in for ia.fft
        try:
            cases = [cfb.compare(n, y, h, None, rot) for n, y, h, rot in cfb.synthetic(cfb.header_for)]
        finally:
            cfb.casa_fft = old
        self.assertTrue(all(c["passed"] for c in cases), [c["name"] for c in cases if not c["passed"]])
        noise = next(c for c in cases if c["name"].startswith("noise"))
        self.assertEqual(noise["errors"]["features"], 0.)

    def test_split_tied_crest_is_a_tie_difference_not_a_failure(self):
        # Two points give a cosine fringe with exactly equal crests; 1e-13 round-off splits a crest into extra peaks,
        # which changes the distinct-peak shares peak.k* (CHPC 2026-11-30: 111 vs 115 peaks, peak.k30 off by 2.8e-5).
        import scripts.check_fourier_backends as cfb
        name, y, h, rot = next(f for f in cfb.synthetic(cfb.header_for) if f[0].startswith("displaced"))
        rng = np.random.default_rng(0)
        old = cfb.casa_fft
        cfb.casa_fft = lambda y, header, work: (lambda z, u, v: (z * (1 + 1e-13 * rng.standard_normal(z.shape)), u, v))(
            *fourier.phase_centered_fft(y, header))
        try:
            c = cfb.compare(name, y, h, None, rot)
        finally:
            cfb.casa_fft = old
        self.assertTrue(c["tied_top_cells"])
        self.assertNotEqual(*c["diagnostic_differences"]["n_peaks"])          # the crest really split
        a, b = c["tie_position_differences"]["peak.k30"]
        self.assertGreater(abs(a - b), 1e-9)                                   # would fail the feature tolerance
        self.assertTrue(c["passed"])
        self.assertLessEqual(c["errors"]["features"], cfb.TOL["features"])


class Builder(unittest.TestCase):
    def tables(self, n, seed):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(n, len(fv.NAMES)))
        col = list(fv.NAMES).index
        X[:, col("C.win.angconc")] = X[:, col("C.base.angconc")]   # identical values under two definitions
        return dict(names=list(fv.NAMES), X=X)

    def test_z_uses_training_controls_and_aliases_identical_matrices(self):
        train, val = fake_data(40, 0), fake_data(30, 1)
        fft = dict(train=self.tables(40, 2), val=self.tables(30, 3))
        b = fa.Builder(train, val, fft)
        tr, va = b.build(dict(context=[], columns=["R.base.S.k1", "R.base.peak_cpb"]))
        j = list(fv.NAMES).index("R.base.S.k1")
        ctrl = fft["train"]["X"][train["mask"] == 0, j]
        med = np.median(ctrl)
        mad = 1.4826 * np.median(np.abs(ctrl - med))
        np.testing.assert_allclose(va["X"][:, 22], (fft["val"]["X"][:, j] - med) / mad)
        self.assertEqual(list(tr["feature_names"][22:]), ["fft.R.base.S.k1.z", "fft.R.base.peak_cpb"])
        recipes = dict(configs=[dict(id="Ck", columns=["C.base.S.k1", "C.base.peak_cpb"]),
                                dict(id="C0", columns=["C.base.S.k1", "C.base.S.k3", "C.base.peak_cpb"])])
        recipes["by_id"] = {c["id"]: c for c in recipes["configs"]}
        self.assertEqual(fa.union(["C0", "Ck"], recipes), ["C.base.S.k1", "C.base.peak_cpb", "C.base.S.k3"])
        fitted = []

        def fake_fit(tr, va, folder, seeds, jobs):
            fitted.append(folder.name)
            for s in seeds:
                (folder / f"seed{s}").mkdir(parents=True, exist_ok=True)
                (folder / f"seed{s}" / "results.json").write_text("{}")
                (folder / f"seed{s}" / "predictions_val_xgb_mlp.npz").write_bytes(b"")
            return 0.
        old = ife.fit_set
        ife.fit_set = fake_fit
        cols = lambda *c: dict(context=[], columns=list(c))
        try:
            with tempfile.TemporaryDirectory() as tmp:
                runner = fa.Runner(Path(tmp), b, [42], 1, dict(x=1))
                self.assertEqual(runner.ensure("a", cols("C.base.angconc"), {}), "a")
                self.assertEqual(runner.ensure("b", cols("C.win.angconc"), {}), "a")   # identical matrices: alias
                self.assertEqual(runner.ensure("c", cols("C.base.angconc"), {}), "a")  # same definition: alias
                self.assertEqual(runner.ensure("d", cols("C.base.S.k1"), {}), "d")
                self.assertEqual(fitted, ["a", "d"])
                reg = json.loads((Path(tmp) / "registry.json").read_text())
                self.assertEqual(reg["b"]["alias_of"], "a")
                # Resume: same key reuses.
                again = fa.Runner(Path(tmp), b, [42], 1, dict(x=1))
                self.assertEqual(again.ensure("a", cols("C.base.angconc"), {}), "a")
                self.assertEqual(fitted, ["a", "d"])
                # A changed provenance refuses to overwrite.
                with self.assertRaises(SystemExit):
                    fa.Runner(Path(tmp), b, [42], 1, dict(x=2)).ensure("a", cols("C.base.angconc"), {})
                # A changed feature value (same definition, same provenance) never reuses the old fit.
                j = list(fv.NAMES).index("C.base.angconc")
                b.fft["val"]["X"][0, j] += 1.
                with self.assertRaises(SystemExit):
                    fa.Runner(Path(tmp), b, [42], 1, dict(x=1)).ensure("a", cols("C.base.angconc"), {})
                b.fft["val"]["X"][0, j] -= 1.
                # A missing prediction file makes a fit incomplete.
                (Path(tmp) / "configs" / "d" / "seed42" / "predictions_val_xgb_mlp.npz").unlink()
                ro = fa.Runner(Path(tmp), b, [42], 1, dict(x=1), fit=False)
                self.assertIsNone(ro.ensure("d", cols("C.base.S.k1"), {}))
                # Report-only: an unfitted configuration is absent and can never become an alias target.
                self.assertIsNone(ro.ensure("e", cols("R.base.S.k3"), {}))
                self.assertIsNone(ro.ensure("f", cols("R.base.S.k3"), {}))
                self.assertNotIn("e", ro.registry)
                self.assertNotIn("f", ro.registry)
                self.assertEqual(set(ro.by_hash.values()), set())
                self.assertEqual(fitted, ["a", "d"])
        finally:
            ife.fit_set = old

    def test_prerequisites_gate_fitting(self):
        code = {"scripts/features/fourier_variants.py": "abc"}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for name in ("tr.npz", "va.npz"):
                (tmp / name).write_bytes(b"")
            check, radial = tmp / "check.json", tmp / "radial.json"
            radial.write_text(json.dumps(dict(passed=True, fourier_variants_sha256="abc")))
            args = lambda **k: type("A", (), dict(dict(backend_check=str(check), radial_check=str(radial),
                                                       image_train=str(tmp / "tr.npz"), image_val=str(tmp / "va.npz"),
                                                       allow_incomplete_backend_check=False), **k))
            with self.assertRaises(SystemExit):                       # missing backend check
                fa.check_prerequisites(args(), code)
            check.write_text(json.dumps(dict(passed=False, sources=["a", "b", "c"])))
            with self.assertRaises(SystemExit):                       # failed backend check
                fa.check_prerequisites(args(), code)
            check.write_text(json.dumps(dict(passed=True, sources=["a"])))
            with self.assertRaises(SystemExit):                       # too few sources
                fa.check_prerequisites(args(), code)
            fa.check_prerequisites(args(allow_incomplete_backend_check=True), code)
            check.write_text(json.dumps(dict(passed=True, sources=["a", "b", "c"])))
            fa.check_prerequisites(args(), code)
            with self.assertRaises(SystemExit):                       # missing energy/radial table
                fa.check_prerequisites(args(image_val=str(tmp / "missing.npz")), code)
            with self.assertRaises(SystemExit):                       # radial gate run on other feature code
                fa.check_prerequisites(args(), {"scripts/features/fourier_variants.py": "other"})
            radial.write_text(json.dumps(dict(passed=False, fourier_variants_sha256="abc")))
            with self.assertRaises(SystemExit):                       # radial gate failed
                fa.check_prerequisites(args(), code)
            with self.assertRaises(SystemExit):                       # radial gate missing
                fa.check_prerequisites(args(radial_check=str(tmp / "none.json")), code)

    def test_recipe_file_counts_and_columns(self):
        r = fa.load_recipes()
        stages = [c["stage"] for c in r["configs"]]
        self.assertEqual(stages.count("A"), 29)
        self.assertEqual(stages.count("B-int"), 8)
        self.assertEqual(len(r["interactions"]), 4)


class Representation(unittest.TestCase):
    """§11: linear shares, and power vs Re/Im at the same ten distinct peaks (§11.3 checks before fitting)."""

    def pk(self, x, centre, n=32):
        from scripts.features import fourier_peaks as fp
        return fp.channel_features("C", x, np.ones((n, n), bool), header(n), centre)

    def test_equal_power_shifted_sinusoids_differ_only_in_re_im(self):
        n = 32
        y, x = np.indices((n, n))
        a, b = (self.pk(np.cos(2 * np.pi * (3 * x + 5 * y) / n + ph), (n / 2, n / 2)) for ph in (0., np.pi / 2))
        self.assertAlmostEqual(a["pk.C.p1"], b["pk.C.p1"], places=12)
        self.assertAlmostEqual(a["pk.C.p1"], 1., places=12)              # all power in one Hermitian pair
        self.assertEqual((a["pk.C.u1"], a["pk.C.v1"]), (b["pk.C.u1"], b["pk.C.v1"]))
        self.assertGreater(abs(a["pk.C.re1"] - b["pk.C.re1"]) + abs(a["pk.C.im1"] - b["pk.C.im1"]), 1.)

    def test_translation_sign_reversal_and_fractional_origin(self):
        n = 32
        img = np.random.default_rng(4).normal(size=(n, n))
        c = (13., 17.)
        base = self.pk(img, c)
        keys = [f"pk.C.{k}{j}" for k in ("p", "re", "im", "u", "v") for j in range(1, 11)]
        moved = self.pk(np.roll(img, (3, -5), axis=(0, 1)), (c[0] - 5, c[1] + 3))   # periodic shift, centre follows
        np.testing.assert_allclose([moved[k] for k in keys], [base[k] for k in keys], atol=1e-12)
        fixed = self.pk(np.roll(img, (3, -5), axis=(0, 1)), c)                       # same centre: phase changes only
        np.testing.assert_allclose([fixed[f"pk.C.p{j}"] for j in range(1, 11)], [base[f"pk.C.p{j}"] for j in range(1, 11)])
        self.assertGreater(max(abs(fixed[f"pk.C.re{j}"] - base[f"pk.C.re{j}"]) for j in range(1, 11)), 1e-3)
        neg = self.pk(-img, c)
        for j in range(1, 11):
            self.assertAlmostEqual(neg[f"pk.C.re{j}"], -base[f"pk.C.re{j}"], places=12)
            self.assertAlmostEqual(neg[f"pk.C.im{j}"], -base[f"pk.C.im{j}"], places=12)
        frac = self.pk(img, (13.37, 16.81))                                        # unit modulus incl. Nyquist cells
        for j in range(1, 11):
            self.assertAlmostEqual(frac[f"pk.C.p{j}"], base[f"pk.C.p{j}"], places=12)
            self.assertAlmostEqual(frac[f"pk.C.re{j}"] ** 2 + frac[f"pk.C.im{j}"] ** 2, frac[f"pk.C.p{j}"], places=12)

    def test_same_peaks_as_variant_table_and_zero_plane(self):
        n = 32
        pl = planes(n, seed=3)
        values = fv.variants(pl)
        from scripts.features import fourier_peaks as fp
        got = fp.features(pl, (10.5, 20.25))
        for ch in "CR":
            for k in (1, 3, 10):
                s = sum(got[f"pk.{ch}.p{j}"] for j in range(1, k + 1))
                self.assertAlmostEqual(math.log10(s), values[f"{ch}.base.peak.k{k}"], places=10)
        zero = self.pk(np.zeros((n, n)), (16, 16))
        self.assertEqual(zero["pk.C.zero"], 1.)
        self.assertEqual(sum(zero[f"pk.C.avail{j}"] for j in range(1, 11)), 0.)
        self.assertTrue(all(np.isnan(zero[f"pk.C.{k}{j}"]) for k in ("p", "re", "im", "u", "v") for j in range(1, 11)))

    def test_linear_shares_use_the_same_cells_and_control_z(self):
        train, val = fake_data(40, 0), fake_data(30, 1)
        fft = dict(train=self.tables(40, 2), val=self.tables(30, 3))
        b = fa.Builder(train, val, fft)
        (nl, *_), (nn, *_) = b.fourier(["C.base.S.k3"]), b.fourier(["C.base.S.k3@lin"])
        self.assertEqual((nl, nn), (["fft.C.base.S.k3.z"], ["fft.C.base.S.k3.lin.z"]))
        _, tr, va = b.fourier(["C.base.S.k3@lin"])
        j = list(fv.NAMES).index("C.base.S.k3")
        lin = 10. ** fft["train"]["X"][:, j]
        ref = lin[train["mask"] == 0]
        med, mad = np.median(ref), 1.4826 * np.median(np.abs(ref - np.median(ref)))
        np.testing.assert_allclose(tr[0], (lin - med) / mad)
        self.assertFalse(np.allclose(tr[0], b.fourier(["C.base.S.k3"])[1][0]))
        np.testing.assert_array_equal(np.isnan(va[0]), np.isnan(fft["val"]["X"][:, j]))
        with self.assertRaises(ValueError):
            b.fourier(["C.base.peak_cpb@lin"])

    tables = Builder.tables

    def test_recipe_representation_arms(self):
        from scripts.features import fourier_peaks as fp
        doc = fa.load_recipes()["representation"]
        self.assertEqual([c["id"] for c in doc["configs"]],
                         ["Clin", "C-P10", "C-RI10", "C-P10+RI10", "Rlin", "R-P10", "R-RI10", "R-P10+RI10"])
        self.assertEqual(doc["confirmation"]["channels"], [])
        for c in doc["configs"]:
            for n in c["columns"]:
                self.assertIn(n.removesuffix("@lin"), fv.NAMES)
            for part in (c.get("peaks") or {}).get("parts", []):
                self.assertTrue(set(fp.columns(c["channel"], part)) <= set(fp.NAMES))
            for cmp in c["compare"]:
                self.assertIn(cmp["vs"], [x["id"] for x in doc["configs"]] + ["C0", "R0"])


if __name__ == "__main__":
    unittest.main()
