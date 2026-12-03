"""Checks for the energy ablation (docs/energy_ablation_plan.md §5)."""
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml import energy_ablation as ea
from ml import energy_asinh as eas
from ml import fft_ablation as fa
from ml import multitask as mt
from scripts.features import energy, energy_variants as ev, extract_energy_variants as xev


class Statistics(unittest.TestCase):
    def test_first_and_second_moment_rescaling(self):
        rng = np.random.default_rng(0)
        r = rng.normal(size=5000) * 3e-3 + 1e-4
        s, n = .7, 2e-4
        direct = dict(zip(energy.STATS, energy.stats(r / n)))
        conv = ev.to_noise(dict(zip(energy.STATS, map(np.asarray, energy.stats(r / s)))), s, n)
        for k in energy.STATS:
            self.assertAlmostEqual(float(conv[k]) / direct[k], 1, places=12)
        bad = ev.to_noise({"rms": np.asarray([1., 1., 1.])}, np.ones(3), np.asarray([0., np.nan, -1.]))
        self.assertTrue(np.isnan(bad["rms"]).all())                      # no invented denominator

    def test_tail_uniform_concentrated_zero_and_rounding(self):
        self.assertAlmostEqual(ev.tail(np.ones(1000))[0], 10 / 1000)      # k = 1% of N
        self.assertAlmostEqual(ev.tail(-np.ones(150))[0], 2 / 150)        # k = ceil(1.5) = 2, sign ignored
        x = np.zeros(1000); x[7] = -5
        self.assertEqual(ev.tail(x), (1., 1.))                            # all energy in one pixel
        frac, ok = ev.tail(np.zeros(100))
        self.assertTrue(np.isnan(frac)); self.assertEqual(ok, 0.)
        tiny = ev.tail(np.r_[np.full(99, 1e-200), 2e-200])                # rescaled: no underflow
        self.assertAlmostEqual(tiny[0], 4 / (99 + 4))
        self.assertEqual(ev.tail(np.ones(5))[0], 1 / 5)                   # k = max(1, ...)

    def test_signed_mean_and_scale(self):
        omega = np.ones((20, 20), bool)
        I = np.zeros((20, 20)); I[3, 3] = 2.
        rng = np.random.default_rng(1)
        R = rng.normal(size=(20, 20)); R -= R.mean()
        v = ev.features(R, I, omega, .5)
        self.assertAlmostEqual(v["energy_v.R.mean_over_s"], 0, places=14)
        self.assertEqual(v["energy_v.log10_s"], math.log10(2.))
        v = ev.features(R + .3, I, omega, .5)
        self.assertAlmostEqual(v["energy_v.R.mean_over_s"], .3 / 2)
        self.assertEqual(ev.features(R, np.zeros((20, 20)), omega, .5)["energy_v.log10_s"], math.log10(.5))
        self.assertTrue(np.isnan(ev.features(R, I, omega, np.nan)["check.R_over_nrms.rms"]))

    def test_provenance(self):
        self.assertEqual(set(xev.code_sha256()), set(xev.CODE_FILES))
        self.assertIn("scripts/features/energy.py", xev.CODE_FILES)


class AsinhTransform(unittest.TestCase):
    def test_signs_zeros_missing_and_scales(self):
        X = np.array([[-4., 0., 5., np.nan], [2., 0., np.nan, np.nan], [0., 0., -1., np.nan], [1., 0., 3., np.nan]])
        t = eas.Asinh([0, 1, 2, 3]).fit(X)
        np.testing.assert_allclose(t.a, [1.5, 1., 3., 1.])               # median |x|; zero / unavailable -> 1
        Y = t.transform(X)
        np.testing.assert_array_equal(np.sign(Y[:, :3]), np.sign(X[:, :3]))
        np.testing.assert_array_equal(np.isnan(Y), np.isnan(X))
        self.assertEqual(Y[2, 0], 0.)
        np.testing.assert_allclose(Y[0, 0], np.arcsinh(-4 / 1.5))
        part = eas.Asinh([0]).fit(X[:2])                                   # scales come from the fitting rows only
        self.assertEqual(part.a[0], 3.)
        self.assertEqual(list(eas.Asinh([1]).names(["a", "b"])), ["a", "b.asinh"])


class FoldLocal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        d = mt.load_split("runs/dataset-v2-matched-smoke-20261105", "train", "combined8", dirty=True)
        d["source_ids"] = np.asarray([f"s{i % 5}" for i in range(len(d["X"]))])
        rng = np.random.default_rng(0)
        d["X"] = np.column_stack([d["X"], np.exp(rng.normal(size=(len(d["X"]), 3)) * 4)])
        d["feature_names"] = np.asarray(list(map(str, d["feature_names"])) + ["e0", "e1", "e2"])
        cls.d = d
        p = dict(learning_rate=.1, max_depth=2, n_estimators=5)
        cls.fitted = {"xgb_independent": dict(params=[p] * len(mt.outputs(True))), "xgb_shared": dict(params=p)}

    def finish(self, tr):
        out = {}
        for name, shared in (("xgb_independent", False), ("xgb_shared", True)):
            sc = mt.scales(tr)
            out[name] = dict(self.fitted[name], model=mt.fit_xgb(tr["X"], tr, self.fitted[name]["params"], sc,
                                                                  shared=shared, jobs=1), scale=sc)
        return out

    def test_no_columns_equals_expert_stage(self):
        d = self.d
        fitted = self.finish(d)
        a = mt.expert_stage(d, d, fitted, 1)
        b = eas.fold_local_stage(d, d, d, fitted, 1, [], [])
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x["X"] if isinstance(x, dict) else x, y["X"] if isinstance(y, dict) else y)

    def test_fold_scales_use_fold_training_rows_only(self):
        w = self.d["X"].shape[1]
        cols = [w - 3, w - 2, w - 1]
        d = dict(self.d, asinh_columns=cols)
        full, raw, tr, va = eas.transformed(d, d, cols)
        self.assertNotIn("asinh_columns", tr)
        fitted = self.finish(tr)
        record = []
        st, sv, oof = eas.fold_local_stage(raw, tr, va, fitted, 1, cols, record)
        from sklearn.model_selection import GroupKFold
        folds = list(GroupKFold(n_splits=3).split(d["X"], groups=d["source_ids"]))
        for (a, _), got in zip(folds, record):
            expect = eas.Asinh(cols).fit(d["X"][a]).a
            np.testing.assert_allclose(list(got.values()), expect)
        self.assertEqual(len(record), 3)
        np.testing.assert_array_equal(st["X"][:, :w], tr["X"])           # MLP sees the full-train scales
        self.assertTrue(np.isfinite(oof).all())


def tables(n=30, seed=4):
    """Fake legacy image table (energy block only) and a consistent energy-variant table."""
    rng = np.random.default_rng(seed)
    log_s = rng.uniform(-1, 0, n)
    stats = np.abs(rng.normal(size=(n, 15))) * 1e-3
    image = dict(names=list(energy.NAMES), X=np.column_stack([log_s, stats]))
    nrms = rng.uniform(1e-4, 2e-4, n)
    nrms[0] = np.nan                                                    # one invalid nominal RMS
    conv = ev.to_noise({k: stats[:, 5 + i] for i, k in enumerate(energy.STATS)}, 10. ** log_s, nrms)
    tail = rng.uniform(.01, .5, n); ok = np.ones(n); tail[1], ok[1] = np.nan, 0.
    X = np.column_stack([nrms, log_s, tail, ok, rng.normal(size=n) * 1e-4] + [conv[k] for k in energy.STATS])
    return image, dict(names=list(ev.NAMES), X=X, code_sha256=json.dumps({"v": 1}))


def builder(image=None, var=None):
    image, var = (image, var) if image is not None else tables()
    rng = np.random.default_rng(3)
    n = len(image["X"])
    base = dict(X=rng.normal(size=(n, 22)), feature_names=np.asarray([f"f{i}" for i in range(22)]),
                mask=np.r_[np.zeros(5), np.ones(n - 5)], source_ids=np.asarray([f"s{i % 5}" for i in range(n)]))
    return ea.Builder(base, copy.deepcopy(base), ea.empty_polar(base, base), dict(train=image, val=copy.deepcopy(image)),
                      None, dict(train=var, val=copy.deepcopy(var)))


class Recipes(unittest.TestCase):
    def setUp(self):
        self.doc = ea.load_doc()
        self.b = builder()

    def names(self, ids):
        rec = ea.recipe(self.doc, ids)
        tr, _ = self.b.build(dict(energy=rec) if rec else {})
        return list(tr["feature_names"][22:]), tr

    def test_e0_reproduces_the_legacy_block(self):
        rec = ea.recipe(self.doc, ["E0"])
        a, b = self.b.build(dict(energy=rec)), self.b.build(dict(energy=True))
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x["X"], y["X"])
            self.assertEqual(list(x["feature_names"]), list(y["feature_names"]))
        self.assertEqual(list(a[0]["feature_names"][22:]), list(energy.NAMES))

    def test_individual_recipes(self):
        self.assertEqual(self.names(["B"])[0], [])
        self.assertEqual(self.names(["G"])[0], ["energy.log10_s"])
        self.assertEqual(self.names(["E-min"])[0], ["energy.log10_s", "energy.C.rms", "energy.R.rms"])
        got = self.names(["E-noR"])[0]
        self.assertEqual(len(got), 11); self.assertFalse(any(n.startswith("energy.R.") for n in got))
        got, tr = self.names(["E-noise"])
        self.assertEqual(got, [n.replace("energy.R.", "energy.R_nrms.") for n in energy.NAMES])
        j, k = got.index("energy.R_nrms.pos_ms"), list(energy.NAMES).index("energy.R.pos_ms")
        x = tr["X"][:, 22 + j]
        expect = self.b.image["train"]["X"][:, k] * (10. ** self.b.image["train"]["X"][:, 0] / self.b.var["train"]["X"][:, 0]) ** 2
        np.testing.assert_allclose(x[1:], expect[1:], rtol=1e-12)        # mean square: (s / n)^2
        self.assertTrue(np.isnan(x[0]))                                  # invalid nominal RMS -> missing
        self.assertEqual(self.names(["E-tail"])[0][-2:], ["energy_v.R.tail1_frac", "energy_v.R.tail1_ok"])
        self.assertEqual(self.names(["E-mean"])[0][-1], "energy_v.R.mean_over_s")
        got, tr = self.names(["E-asinh"])
        self.assertEqual(got, list(energy.NAMES))
        self.assertEqual(tr["asinh_columns"], list(range(23, 38)))       # the 15 non-log columns, not log10(s)

    def test_composition_order_and_conflicts(self):
        got, tr = self.names(["E-min", "E-noise", "E-asinh", "E-mean"])  # remove, renormalize, compress, append
        self.assertEqual(got, ["energy.log10_s", "energy.C.rms", "energy.R_nrms.rms", "energy_v.R.mean_over_s"])
        self.assertEqual(tr["asinh_columns"], [23, 24])
        self.assertEqual(ea.recipe(self.doc, ["E-noC", "E-noM"])["drop"], ["C", "M"])
        for pair in (["E-min", "E-noC"], ["E-noR", "E-noise"], ["E-noR", "E-tail"]):
            self.assertIs(ea.recipe(self.doc, pair), False)
        self.assertIsNone(ea.recipe(self.doc, ["B"]))

    def test_transform_and_table_code_enter_hash_and_key(self):
        e0, ea_ = (self.b.build(dict(energy=ea.recipe(self.doc, [c]))) for c in ("E0", "E-asinh"))
        np.testing.assert_array_equal(e0[0]["X"], ea_[0]["X"])           # identical raw matrices ...
        self.assertNotEqual(fa.matrix_hash(*e0), fa.matrix_hash(*ea_))   # ... never aliased
        var = dict(train=self.b.var["train"])
        d = ea.definition(ea.recipe(self.doc, ["E-asinh"]), var)
        self.assertEqual(d["asinh_code"], eas.code_hash())
        self.assertNotIn("variant_code", d)
        self.assertIn("variant_code", ea.definition(ea.recipe(self.doc, ["E-tail"]), var))
        with tempfile.TemporaryDirectory() as tmp:                       # a changed definition never reuses a fit
            folder = Path(tmp) / "configs" / "E0"
            folder.mkdir(parents=True)
            (folder / "config.json").write_text(json.dumps(dict(key="stale", complete=True)))
            runner = fa.Runner(Path(tmp), self.b, [42], 1, dict(p=1))
            with self.assertRaises(SystemExit):
                runner.ensure("E0", dict(energy=ea.recipe(self.doc, ["E0"])), {})

    def test_verify_refuses_mismatched_tables(self):
        image, var = tables()
        bad = copy.deepcopy(var); bad["X"][3, 1] += 1e-6                 # log10(s) from different images
        with self.assertRaises(ValueError):
            builder(image, bad)
        bad = copy.deepcopy(var); bad["X"][3, ev.NAMES.index("check.R_over_nrms.neg_ms")] *= 1.001
        with self.assertRaises(ValueError):
            builder(image, bad)
        self.assertEqual(self.b.checks["train"]["invalid_nominal_rms"], 1)
        self.assertEqual(self.b.checks["train"]["tail_available"], 29)


class Selection(unittest.TestCase):
    class Stub:
        def __init__(self, scores):
            self.point = {c: dict(eC=e, J=j) for c, (e, j) in scores.items()}

    def setUp(self):
        self.doc = ea.load_doc()
        self.ids = [c["id"] for c in self.doc["configs"]]
        self.total = {c: 30 for c in self.ids}

    def scores(self, **over):
        base = {c: (1., 1.) for c in self.ids}
        base.update({k.replace("_", "-"): v for k, v in over.items()})
        return self.Stub(base)

    def test_lowest_ec_then_lowest_compatible_j(self):
        an = self.scores(E_noR=(.8, 1.1), E_noise=(.95, .7), E_tail=(.97, .8), E_mean=(.99, .9))
        pair, info = ea.select_pair(an, self.doc, self.ids, self.total)
        self.assertEqual(pair, ["E-noR", "E-mean"])                      # E-noise, E-tail conflict with E-noR
        self.assertEqual(info["excluded"], ["E-noise", "E-tail"])

    def test_fallback_pair_when_nothing_improves_e0(self):
        an = self.scores(E0=(.5, .5))
        pair, info = ea.select_pair(an, self.doc, self.ids, self.total)
        self.assertEqual(pair, ["E-noise", "E-tail"])
        self.assertIn("predeclared", info["rule"])

    def test_ties_fewer_inputs_then_id_and_noop_skip(self):
        an = self.scores(E_noC=(.9, 1.), E_noM=(.9, .9))
        total = dict(self.total, **{"E-noM": 20})
        pair, info = ea.select_pair(an, self.doc, self.ids, total)
        self.assertEqual(info["eC_best"], "E-noM")                       # eC tie: fewer inputs
        self.assertEqual(pair, ["E-noM", "E-asinh"])                     # J tie among the rest: ID, config order
        doc = copy.deepcopy(self.doc)
        doc["by_id"]["E-mean"]["set"] = {}                               # a no-op edit
        an = self.scores(E_noC=(.9, 1.), E_mean=(1., .9))
        pair, info = ea.select_pair(an, doc, self.ids, self.total)
        self.assertIsNone(pair)
        self.assertIn("identical", info["skipped"])


class Report(unittest.TestCase):
    def test_partial_report_without_optional_diagnostics(self):
        from ml import energy_ablation_report as er
        from ml.radial_ablation_report import Lazy
        from tests.test_fft_ablation import fake_data, fake_fit_folder
        val = fake_data(120, 6)
        val["source_ids"] = np.asarray([f"s{i % 6}" for i in range(120)])
        val["eC"] = val["y_all"]
        doc = ea.load_doc()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rng = np.random.default_rng(0)
            registry = {}
            for c, noise in (("B", .3), ("E0", .25), ("E-tail", .24)):
                fake_fit_folder(out, c, val, noise, [42], rng)
                registry[c] = dict(stage="individual", alias_of=None, n_features=22 + 16 * (c != "B"),
                                   change=doc["by_id"][c]["change"], kind=doc["by_id"][c]["kind"])
            an = Lazy(out, registry, [42], val, 50, .01)
            stages = {"individual": ["B", "E0", "E-tail"]}
            er.write(out, doc, registry, stages, {}, [42], val, an, {}, dict(train={}, val={}))
            text = (out / "report.html").read_text()
            self.assertIn("Answer", text)
            self.assertIn("Full model: pending", text)
            self.assertIn("not available", text)
            for f in ("leaderboard.csv", "comparisons.csv", "all_metrics.csv", "summary.json"):
                self.assertTrue((out / f).exists())


class ReviewFixes(unittest.TestCase):
    """Review 2026-12-02: verdict follows the guard, pending on incomplete stages, FFT code gate, exact top-1%
    pixels, finite-only asinh median, energy CSV columns."""
    SEL = dict(full=dict(finalists=["E-tail"], mapped=["K + E-tail"]))
    REG = {"K + E-tail": dict(arm="E-tail")}

    def rec(self, ec, j):
        return dict(eC=dict(use=ec), J=dict(use=j))

    def test_verdict_follows_the_guard_on_both_metrics(self):
        from ml import energy_ablation_report as er
        st = {"full": ["K", "K + E0", "K + E-tail"]}
        v = lambda r: er.full_verdict(st, self.REG, self.SEL, r)[0]
        self.assertEqual(v(self.rec("K + E-tail", "K + E-tail")), "replace E0 by E-tail")
        self.assertEqual(v(self.rec("K", "K")), "remove E0")                 # a "Yes" vs K + E0 alone is not enough
        self.assertEqual(v(self.rec("K + E0", "K + E0")), "keep E0")
        self.assertEqual(v(self.rec("K + E-tail", "K")), "inconclusive")

    def test_incomplete_or_skipped_full_stage_is_pending(self):
        from ml import energy_ablation_report as er
        v, why = er.full_verdict({"full": ["K", "K + E0"]}, self.REG, self.SEL, self.rec("K + E0", "K + E0"))
        self.assertEqual(v, "pending")
        self.assertIn("K + E-tail", why)
        self.assertEqual(er.full_verdict({"full": []}, {}, {"full": "skipped: x"}, None)[0], "pending")
        self.assertEqual(er.full_verdict({"full": []}, {}, {}, None)[0], "pending")

    def test_report_verdict_matches_guard_when_e0_removal_wins(self):
        from ml import energy_ablation_report as er
        from ml.radial_ablation_report import Lazy
        from tests.test_fft_ablation import fake_data, fake_fit_folder
        val = fake_data(120, 6)
        val["source_ids"] = np.asarray([f"s{i % 6}" for i in range(120)])
        val["eC"] = val["y_all"]
        doc = ea.load_doc()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            rng = np.random.default_rng(1)
            registry = {}
            for c, noise, n, stage in (("B", .3, 22, "individual"), ("E0", .28, 38, "individual"),
                                       ("E-tail", .27, 40, "individual"), ("K", .10, 70, "full"),
                                       ("K + E0", .30, 86, "full"), ("K + E-tail", .25, 88, "full")):
                fake_fit_folder(out, c, val, noise, [42], rng, other_noise=noise / 3)
                registry[c] = dict(stage=stage, alias_of=None, n_features=n, change=c, kind="x",
                                   arm="E-tail" if c == "K + E-tail" else None)
            an = Lazy(out, registry, [42], val, 50, .01)
            stages = {"individual": ["B", "E0", "E-tail"], "full": ["K", "K + E0", "K + E-tail"]}
            er.write(out, doc, registry, stages, self.SEL, [42], val, an, {}, dict(train={}, val={}))
            s = json.loads((out / "summary.json").read_text())
            self.assertEqual(s["recommendation"]["full"]["eC"]["use"], "K")
            self.assertEqual(s["verdict"][0], "remove E0")
            head = (out / "leaderboard.csv").read_text().splitlines()[0]
            self.assertNotIn("fourier", head)
            self.assertIn("eC_rel_vs_reference_point", head)
            row = next(r for r in (out / "leaderboard.csv").read_text().splitlines() if r.startswith("full,K + E-tail,"))
            self.assertIn("K + E0", row)
            self.assertTrue((out / "comparisons.csv").read_text().startswith("kind,candidate,reference"))

    def test_fft_tables_must_share_feature_code(self):
        self.assertEqual(ea.fft_problems(dict(train=dict(code_sha256="a"), val=dict(code_sha256="a"))), [])
        self.assertTrue(ea.fft_problems(dict(train=dict(code_sha256="a"), val=dict(code_sha256="b"))))

    def test_top_pixels_exactly_k_with_ties(self):
        R = np.ones((20, 20)); omega = np.ones((20, 20), bool); omega[0] = False
        top, k = xev.top_pixels(R, omega)                                # all |R| tied
        self.assertEqual(k, math.ceil(.01 * 380))
        self.assertEqual(int(top.sum()), k)
        self.assertFalse((top & ~omega).any())
        R[5, 5] = 9.
        top, _ = xev.top_pixels(R, omega)
        self.assertTrue(top[5, 5])
        self.assertEqual(int(top.sum()), k)

    def test_asinh_median_ignores_infinities(self):
        X = np.array([[1.], [2.], [3.], [np.inf], [np.inf], [np.inf]])
        self.assertEqual(eas.Asinh([0]).fit(X).a[0], 2.)


if __name__ == "__main__":
    unittest.main()
