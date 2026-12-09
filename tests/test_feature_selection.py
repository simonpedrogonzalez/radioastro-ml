"""Checks for feature selection (docs/feature_selection_plan.md §10): catalogue = family Builders, metrics = task
metrics, Boruta statistics and shadows, leave-one-out labels, screening, Optuna resume and Pareto picks."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ml import feature_boruta as fb
from ml import feature_catalogue as fc
from ml import feature_loo as fl
from ml import feature_optuna as fo
from ml import feature_screen as fsc
from ml import feature_selection_common as fs
from ml import fft_ablation as fa
from ml import multitask as mt
from ml import radial_ablation as ra
from scripts.features import extract_polar_features as xp, fourier_variants as fv, paper_profiles as pp


def data(n, seed, p=22):
    rng = np.random.default_rng(seed)
    b = rng.random((n, 3)) < .5
    b[:3] = True
    o = (rng.random((n, 3)) < .7) | ~b
    o[:3] = True
    d = np.where(b, rng.random((n, 3)), 0.)
    return dict(X=rng.normal(size=(n, p)), feature_names=np.asarray([f"base{j}" for j in range(p)]),
                mask=np.where(np.arange(n) % 4 == 0, 0, 1), row_ids=np.asarray([f"r{i}" for i in range(n)]),
                case_ids=np.asarray([f"c{i}" for i in range(n)]), source_ids=np.asarray([f"s{i % 6}" for i in range(n)]),
                b=b.astype(float), o=o.astype(float), pi=np.full((n, 3), .7), d=d, y_all=rng.random(n),
                eC=None, p=rng.random((n, 3)) * b, eD=rng.random(n), with_dirty=True)


def table(names, n, seed, positive=False):
    X = np.random.default_rng(seed).random((n, len(names))) if positive else \
        np.random.default_rng(seed).normal(size=(n, len(names)))
    return dict(names=list(names), X=X)


def tables(n_tr=60, n_va=40):
    img = ["energy.C.rms", "energy.R.rms"]                         # names not produced by the polar table
    return dict(fft={"train": table(fv.NAMES, n_tr, 1), "val": table(fv.NAMES, n_va, 2)},
                polar={"train": table(xp.NAMES, n_tr, 3, True), "val": table(xp.NAMES, n_va, 4, True)},
                paper={"train": table(pp.NAMES, n_tr, 5), "val": table(pp.NAMES, n_va, 6)},
                image={"train": table(img, n_tr, 7), "val": table(img, n_va, 8)})


class CatalogueMatchesBuilders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr, cls.va = data(60, 0), data(40, 1)
        for d in (cls.tr, cls.va):
            d["eC"] = d["y_all"]
        cls.T = tables()
        cls.units = ["all22", "fft:C0", "fft:Rscore+H", "radii:AP", "harmonic:H3", "paper:P17-paper", "image:energy"]
        cls.cat = fc.Catalogue(cls.tr, cls.va, cls.T, cls.units)

    def same(self, mine, ref):
        a = {str(n): (mine[0]["X"][:, j], mine[1]["X"][:, j]) for j, n in enumerate(mine[0]["feature_names"])}
        b = {str(n): (ref[0]["X"][:, j], ref[1]["X"][:, j]) for j, n in enumerate(ref[0]["feature_names"])}
        b = {n: v for n, v in b.items() if not np.isnan(v[0]).all()}
        self.assertEqual(set(a), set(b))
        for n in a:
            for x, y in zip(a[n], b[n]):
                np.testing.assert_array_equal(x, y, err_msg=n)

    def test_fft_units_equal_fft_builder(self):
        cols = fa.load_recipes()["configs"]
        cols = {c["id"]: c["columns"] for c in cols}
        ref = fa.Builder(self.tr, self.va, self.T["fft"]).build(dict(context=[], columns=cols["C0"] + cols["Rscore+H"]))
        self.same(self.cat.build(dict(units=["all22", "fft:C0", "fft:Rscore+H"])), ref)

    def test_polar_and_paper_units_equal_radial_builder(self):
        doc = ra.load_family(ra.CONFIGS["radii"])
        rb = ra.Builder(self.tr, self.va, self.T["polar"], paper=self.T["paper"])
        self.same(self.cat.build(dict(units=["all22", "radii:AP"])), rb.build(dict(radii=ra.settings(doc, ["AP"]))))
        mine = self.cat.build(dict(units=["all22", "paper:P17-paper"]))
        ref = rb.build(dict(paper=dict(arm="paper")))
        self.same(mine, ref)
        names = list(mine[0]["feature_names"])
        self.assertEqual(sorted((g, [names[j] for j in idx]) for g, idx in mine[0]["pca_groups"]),
                         sorted((g, [list(ref[0]["feature_names"])[j] for j in idx]) for g, idx in ref[0]["pca_groups"]))
        self.assertEqual(mine[0]["n_model_inputs"], ref[0]["n_model_inputs"])

    def test_union_shares_columns_and_subsets_drop_them(self):
        full = self.cat.build(self.cat.definition(self.units))[0]
        names = list(full["feature_names"])
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(names.count("energy.log10_s"), 1)          # radii:AP, harmonic:H3 and paper:P17-paper share it
        less = self.cat.build(self.cat.definition([u for u in self.units if u != "harmonic:H3"]))[0]
        self.assertIn("energy.log10_s", list(less["feature_names"]))
        self.assertLess(less["X"].shape[1], full["X"].shape[1])

    def test_conflicts_and_split_columns(self):
        T = dict(self.T, image={"train": table(["radial.C.r0.pos_ms"], 60, 9), "val": table(["radial.C.r0.pos_ms"], 40, 9)})
        with self.assertRaisesRegex(ValueError, "differs"):                # same name, different values
            fc.Catalogue(self.tr, self.va, T, ["all22", "image:radial", "radii:AP"])
        with self.assertRaisesRegex(ValueError, "PCA"):
            fc.Catalogue(self.tr, self.va, self.T, ["all22", "paper:P17-paper"], split_columns=["paper:P17-paper"])
        c = fc.Catalogue(self.tr, self.va, self.T, ["all22", "fft:Rscore+H"], split_columns=["fft:Rscore+H"])
        whole = fc.Catalogue(self.tr, self.va, self.T, ["all22", "fft:Rscore+H"]).owner["fft:Rscore+H"]
        self.assertEqual(c.units(), ["all22"] + [f"fft:Rscore+H/{n}" for n in whole])
        with self.assertRaisesRegex(ValueError, "Unknown units"):
            fc.Catalogue(self.tr, self.va, self.T, ["fft:nope"])

    def test_split_base_features_and_expand(self):
        c = fc.Catalogue(self.tr, self.va, self.T, ["all22", "fft:C0"], split_columns=["all22"])
        parts = [f"all22/base{j}" for j in range(22)]
        self.assertEqual(c.units(), parts + ["fft:C0"])
        self.assertEqual(c.expand(["all22", "fft:C0"]), parts + ["fft:C0"])
        tr, _ = c.build(c.definition(["all22/base3", "fft:C0"], exclude=["base3"]))
        self.assertNotIn("base3", list(tr["feature_names"]))
        self.assertEqual(c.build(c.definition(["all22"]))[0]["X"].shape[1], 22)

    def test_correlation_clusters(self):
        M = self.cat.unit_correlation(["fft:C0", "fft:Rscore+H", "radii:AP"])
        self.assertEqual(M.shape, (3, 3))
        self.assertEqual(fc.clusters(np.array([[0, .95, .1], [.95, 0, .2], [.1, .2, 0]]), list("abc"), .9), [["a", "b"]])

    def test_test_paths_refused(self):
        for p in ("runs/dataset-v2-220-test", "x/fft_test.npz", "runs/test/train.npz"):
            with self.assertRaises(SystemExit):
                fc.refuse_test(p)
        fc.refuse_test("runs/latest-train/fft_train.npz")


class ManifestJoin(unittest.TestCase):
    def test_parts_are_placed_in_manifest_order_and_must_agree(self):
        data = dict(X=np.zeros((5, 1)), part=np.asarray(["b", "a", "b", "a", "a"]),
                    case_ids=np.asarray(["b/c0", "a/c0", "b/c1", "a/c1", "a/c2"]),
                    row_ids=np.asarray(["b/r0", "a/r0", "b/r1", "a/r1", "a/r2"]))
        seen = {}

        def loader(path, run, sub, split, code="x"):
            seen[run] = list(sub["case_ids"])
            return dict(names=["f"], X=np.asarray([[float(c[1:]) + (10 if run == "B" else 0)] for c in sub["case_ids"]]),
                        code_sha256=code)
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for tag, run in (("a", "A"), ("b", "B")):
                Path(tmp, tag).write_bytes(b"t")
                files.append((tag, run, str(Path(tmp, tag))))
            t = fc.joined(loader, files, data, "train")
            self.assertEqual(seen, {"A": ["c0", "c1", "c2"], "B": ["c0", "c1"]})      # part-local ids
            self.assertEqual(t["X"][:, 0].tolist(), [10., 0., 11., 1., 2.])
            with self.assertRaises(SystemExit):
                fc.joined(lambda p, r, s, sp: loader(p, r, s, sp, code=r), files, data, "train")

    def test_manifest_patterns_need_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            m = Path(tmp, "m.json")
            m.write_text(json.dumps(dict(parts=[dict(tag="v2", run="r1", kept=3), dict(tag="ext", run="r2", kept=2)])))
            cfg = dict(data=dict(train=str(m), val=str(m)), tables=dict(fft="t/fft_{split}.npz"))
            with self.assertRaises(SystemExit):
                fc.table_files(cfg, "fft")
            cfg["tables"]["fft"] = "t/{part}/fft_{split}.npz"
            self.assertEqual(fc.table_files(cfg, "fft")["val"], [("v2", "r1", "t/v2/fft_val.npz"),
                                                                 ("ext", "r2", "t/ext/fft_val.npz")])


class PolarSamplingGate(unittest.TestCase):
    def test_harmonic_sampling_check_gates_only_when_asked(self):
        info = lambda ok: dict(sampling_check=dict(passed=ok, sources={"s1": dict(passed=ok)}))
        code = json.dumps(xp.code_sha256(), sort_keys=True)
        polar = dict(train=dict(code_sha256=code, info=info(False)), val=dict(code_sha256=code, info=info(True)))
        with self.assertRaises(SystemExit):
            ra.check_prerequisites(polar)
        ra.check_prerequisites(polar, sampling=False)                  # radii-only callers pass
        polar["val"]["info"] = None                                     # the sidecar is still required
        with self.assertRaises(SystemExit):
            ra.check_prerequisites(polar, sampling=False)


class Metrics(unittest.TestCase):
    def test_point_values_reproduce_task_metrics_and_losses(self):
        val = data(300, 3)
        val["eC"] = val["y_all"]
        rng = np.random.default_rng(4)
        raw = rng.normal(size=(300, 11))
        scale = mt.scales(val)
        dec = mt.decode(raw, scale)
        r = fs._rows(raw, dec, scale, val)
        v = fs.seed_values(r, np.ones((1, 300)), dict(lt=val["eC"] < .1, gt=val["eC"] > 1))
        m = mt.task_metrics(dec, val)
        self.assertAlmostEqual(v["eC"][0], m["y_all"]["rmse"], places=12)
        self.assertAlmostEqual(v["eD"][0], m["eD"]["rmse"], places=12)
        self.assertAlmostEqual(v["J"][0], mt.raw_losses(raw, val, scale)["J"], places=12)
        for k in mt.KINDS:
            self.assertAlmostEqual(v[f"d_{k}"][0], m[k]["damage_rmse"], places=12)
            self.assertAlmostEqual(v[f"dirty_{k}"][0], m["dirty"][k]["damage_rmse"], places=12)
            self.assertAlmostEqual(v[f"f1_{k}"][0], m[k]["macro_f1"], places=12)
        from sklearn.metrics import f1_score
        any_f1 = f1_score(val["b"].any(1), (dec[:, 4:7] >= .5).any(1), average="macro", labels=[False, True],
                          zero_division=0)
        self.assertAlmostEqual(v["f1_any"][0], any_f1, places=12)

    def test_weights_resample_rows(self):
        cm = np.stack([np.array([1, 0, 0, 0.]), np.array([0, 1, 0, 0.]), np.array([0, 0, 1, 0.]), np.array([0, 0, 0, 1.])])
        f = fs.macro_f1(cm, np.array([[1, 1, 1, 1.], [2, 0, 0, 2.]]))
        self.assertAlmostEqual(f[0], .5)
        self.assertAlmostEqual(f[1], 1.)


class BorutaStatistics(unittest.TestCase):
    def test_bh_and_decisions(self):
        self.assertEqual(fb.bh([.001, .2, .03], .05).tolist(), [True, False, True])
        dec = np.zeros((1, 3), int)
        hits = np.array([[20, 0, 10]])
        out = fb.decide(dec, hits, 20, .1, True)
        self.assertEqual(out.tolist(), [[1, -1, 0]])
        self.assertEqual(fb.decide(dec, np.array([[2, 0, 1]]), 2, .1, True).tolist(), [[0, 0, 0]])   # too early

    def test_each_column_gets_its_own_shadow_and_resumes(self):
        rng = np.random.default_rng(0)
        n = 200
        x = rng.normal(size=n)
        X = np.column_stack([rng.normal(size=n), x, 2 * x + 1, rng.normal(size=n)])
        seen = []

        class Model:
            def __init__(self, k):
                self.k = k

            def get_score(self, importance_type):
                return {f"f{j}": float(j == 1) for j in range(self.k)}

        def fit(mat, tr, params, scale, shared, jobs):
            seen.append(mat.copy())
            return [Model(mat.shape[1]) for _ in fb.OUTPUTS]
        tr = data(n, 1)
        opt = dict(perc=75, alpha=.1, two_step=True, max_iter=3)
        with tempfile.TemporaryDirectory() as tmp:
            res = fb.boruta(tr, X, [1, 2, 3], None, opt, 1, Path(tmp) / "s.npz", "k", fit=fit, log=lambda *_: None)
            m = seen[0]
            self.assertEqual(m.shape[1], 1 + 3 + 3)                     # untested column 0 present, not shadowed
            np.testing.assert_array_equal(m[:, 0], X[:, 0])
            self.assertTrue(np.array_equal(np.sort(m[:, 4]), np.sort(X[:, 1])))   # a permutation of column 1
            self.assertFalse(np.allclose(m[:, 5], 2 * m[:, 4] + 1))     # shadows permuted independently
            self.assertEqual(res["iterations"], 3)
            self.assertEqual(len(res["feature_kept"]), 3)
            again = fb.boruta(tr, X, [1, 2, 3], None, dict(opt, max_iter=4), 1, Path(tmp) / "s.npz", "k", fit=fit,
                              log=lambda *_: None)
            self.assertEqual(len(seen), 4)                               # resumed: one more iteration only
            self.assertEqual(again["iterations"], 4)

    def test_null_columns_are_not_kept(self):
        n = 50
        X = np.random.default_rng(0).normal(size=(n, 20))

        class Model:
            def __init__(self, k):
                self.k = k

            def get_score(self, importance_type):
                return {f"f{j}": 1. for j in range(self.k)}
        fit = lambda mat, tr, params, scale, shared, jobs: [Model(mat.shape[1]) for _ in fb.OUTPUTS]
        with tempfile.TemporaryDirectory() as tmp:
            res = fb.boruta(data(n, 1), X, list(range(20)), None, dict(perc=75, alpha=.1, two_step=True, max_iter=30),
                            1, Path(tmp) / "s.npz", "k", fit=fit, log=lambda *_: None)
        self.assertFalse(any(res["feature_kept"]))
        self.assertTrue(all(res["feature_rejected_all"]))

    def test_units_are_summarised_not_scored(self):
        """A unit is rejected only if EVERY column is rejected everywhere and kept if ANY column is kept; neither
        depends on the unit's size or on how many columns pass."""
        names = ["a1", "b1"] + [f"c{i}" for i in range(43)]
        res = dict(feature_kept=[False, True] + [False] * 42 + [True], feature_confirmed=[False, True] + [False] * 43,
                   feature_rejected_all=[True, False] + [True] * 42 + [False])
        cat = SimpleNamespace(candidates=["A", "B", "C", "Z"],
                              owner=dict(A=["a1"], B=["b1"], C=[f"c{i}" for i in range(43)], Z=["fixed_only"]))
        u = fb.unit_summary(cat, names, res)
        self.assertEqual(u["rejected_all"], dict(A=True, B=False, C=False))
        self.assertEqual(u["kept"], dict(A=False, B=True, C=True))     # one of 43 columns kept is enough
        self.assertEqual(u["confirmed"], dict(A=False, B=True, C=False))
        self.assertEqual(u["untestable"], ["Z"])

    def test_finds_planted_signal_with_real_experts(self):
        n = 600
        tr = data(n, 2, p=4)
        rng = np.random.default_rng(5)
        sig = rng.normal(size=(n, 2))
        tr["b"] = np.column_stack([sig[:, 0] > 0] * 3).astype(float)
        tr["o"] = np.ones((n, 3)); tr["pi"] = np.ones((n, 3))
        tr["d"] = np.abs(sig[:, :1]) * tr["b"] + .01 * rng.random((n, 3))
        tr["y_all"] = np.abs(sig[:, 0]) + .3 * sig[:, 1]
        tr["p"] = tr["d"] * .5; tr["eD"] = tr["y_all"] * 2
        X = np.column_stack([tr["X"], sig, rng.normal(size=(n, 2))])
        tr["X"] = X
        params = [dict(n_estimators=30, max_depth=2, learning_rate=.1)] * 11
        with tempfile.TemporaryDirectory() as tmp:
            res = fb.boruta(tr, X, [4, 5, 6, 7], params, dict(perc=75, alpha=.1, two_step=True, max_iter=25), 2,
                            Path(tmp) / "s.npz", "k", log=lambda *_: None)
        self.assertTrue(res["feature_kept"][0])                          # the signal column
        self.assertFalse(res["feature_kept"][2] or res["feature_kept"][3])   # the noise columns
        self.assertEqual(res["status"][fb.OUTPUTS.index("eC")][0], "confirmed")


class LooAndScreen(unittest.TestCase):
    def test_labels(self):
        def sc(ec, J):
            return SimpleNamespace(change=lambda c, r, k: dict(status={"eC": ec, "J": J}.get(k, "same"), point=0.))
        self.assertEqual(fl.label(sc("worse", "same"), "x")[0], "needed")
        self.assertEqual(fl.label(sc("better", "unclear"), "x")[0], "harmful")
        self.assertEqual(fl.label(sc("better", "worse"), "x")[0], "trade-off")
        self.assertEqual(fl.label(sc("same", "unclear"), "x")[0], "neutral")

    def test_screen_rule_and_overrides(self):
        units = ["a", "b", "c", "d", "e"]
        status = {"a": ["rejected"] * 11, "b": ["rejected"] * 11, "c": ["confirmed"] + ["rejected"] * 10,
                  "d": ["rejected"] * 11, "e": ["unresolved"] + ["rejected"] * 10}
        boruta = dict(units=units, kept={"a": False, "b": False, "c": True, "d": False, "e": False},
                      rejected_all={u: all(x == "rejected" for x in status[u]) for u in units},
                      status=[[status[u][o] for u in units] for o in range(11)])
        loo = dict(units={u: dict(label=l) for u, l in (("a", "neutral"), ("b", "needed"), ("c", "harmful"),
                                                        ("d", "trade-off"), ("e", "neutral"))})
        per, lists = fsc.screen(boruta, loo, ["all22"], units, {})
        self.assertEqual(lists, dict(drop=["a"], force=["b"], search=["c", "d", "e"]))
        self.assertEqual(per["e"]["boruta"], "undecided")                      # unresolved is not rejected
        per, lists = fsc.screen(boruta, loo, ["all22"], units, {"a": "search"})
        self.assertIn("a", lists["search"])
        self.assertIn("OVERRIDE", per["a"]["reason"])
        with self.assertRaises(ValueError):
            fsc.screen(boruta, loo, [], ["a"], {"a": "maybe"})

    def test_cluster_removal_protects_its_members(self):
        boruta = dict(kept={"a": False, "b": False}, rejected_all={"a": True, "b": True})
        loo = dict(units={"a": dict(label="neutral"), "b": dict(label="neutral")},
                   clusters_removed={"FULL - cluster1": dict(units=["a", "b"], label="needed")})
        per, lists = fsc.screen(boruta, loo, ["all22"], ["a", "b"], {})
        self.assertEqual(lists["drop"], [])
        self.assertIn("protected", per["a"]["reason"])
        loo["clusters_removed"]["FULL - cluster1"]["label"] = "neutral"
        self.assertEqual(fsc.screen(boruta, loo, ["all22"], ["a", "b"], {})[1]["drop"], ["a", "b"])


class Recommendation(unittest.TestCase):
    def test_passing_runner_up_is_found(self):
        from ml import fft_ablation_report as rep
        pts = {"FULL": (1., 1.), "W": (.90, 1.03), "R": (.95, .95), "B": (2., 2.)}
        n = 400

        def sc(e, j):
            rng = np.random.default_rng(0)
            noise = rng.normal(size=n) * 1e-3
            return dict(E2=np.asarray([np.full(n, e ** 2) + noise]), J=np.asarray([np.full(n, j) + noise]))
        val = dict(eC=np.full(n, .5), source_ids=np.asarray([f"s{i % 20}" for i in range(n)]))
        an = rep.Analysis({c: sc(*v) for c, v in pts.items()}, val, 200, .01)
        total = dict(FULL=10, W=8, R=9, B=1)
        rec = rep.recommend(an, list(pts), total, ["B"], "FULL", .01)
        self.assertEqual(rec["eC"]["winner"], "W")                 # W wins eC but worsens J by 3%: fails the guard
        self.assertEqual(rec["eC"]["use"], "R")                    # R is better on both: used (was "keep FULL")


class OptunaParts(unittest.TestCase):
    def test_column_finalists_keep_highest_f1_even_outside_ec_j_front(self):
        from ml.column_optuna import finalists
        with tempfile.TemporaryDirectory() as tmp:
            study = fo.study_for(Path(tmp) / "columns.journal")
            values = [(1., 5., .82), (2., 2., .84), (5., 1., .81), (4., 4., .86)]
            for i, (ec, loss, f1) in enumerate(values):
                mask = {f"c{j}": i == j for j in range(len(values))}
                study.enqueue_trial(mask)
                t = study.ask()
                for n in mask:
                    t.suggest_categorical(n, [False, True])
                t.set_user_attr("scores", dict(F1=f1))
                study.tell(t, (ec, loss))
            self.assertEqual(finalists(study, ("eC", "J")), [0, 2, 1, 3])

    def test_pareto_and_picks(self):
        t = [dict(number=i, eC=e, J=j, units=[str(i)], n_units=1)
             for i, (e, j) in enumerate([(1, 5), (2, 2), (5, 1), (3, 3), (2, 2)])]
        front = fo.pareto(t)
        self.assertEqual([x["number"] for x in front], [0, 1, 2, 4])
        p = fo.picks(front, 3)
        self.assertEqual([x["number"] for x in p], [0, 2, 1])
        self.assertEqual(p[2]["why"], ["balanced"])

    def test_balanced_point_of_a_three_point_front(self):
        front = [dict(number=i, eC=e, J=j, units=[str(i)], n_units=1) for i, (e, j) in enumerate([(1, 3), (1.5, 1.5), (3, 1)])]
        self.assertEqual([x["why"] for x in fo.picks(front, 3)], [["lowest eC"], ["lowest J"], ["balanced"]])
        self.assertEqual(fo.picks(front, 3)[2]["number"], 1)

    def test_spread_picks_fill_from_front_then_second_layer(self):
        mk = lambda pts, n0: [dict(number=n0 + i, eC=e, J=j, units=[str(n0 + i)], n_units=1)
                              for i, (e, j) in enumerate(pts)]
        front = mk([(1, 5), (1.2, 3.8), (2, 2), (3.8, 1.2), (5, 1)], 0)
        second = mk([(2.5, 2.5), (1.5, 5)], 10)
        p = fo.picks(front, 6, second)
        self.assertEqual([x["number"] for x in p[:3]], [0, 4, 2])         # anchors unchanged
        self.assertEqual({x["number"] for x in p[3:5]}, {1, 3})            # rest of the front before layer 2
        self.assertEqual(p[5]["why"], ["spread (2nd front)"])
        self.assertEqual(len({frozenset(x["units"]) for x in p}), 6)
        self.assertEqual(len(fo.picks(front, 9, second)), 7)               # capped by distinct subsets
        self.assertEqual([x["number"] for x in fo.picks(front, 3, second)], [0, 4, 2])

    def test_picks_count_distinct_input_matrices(self):
        # trials 1 and 3 have different units but the same columns (overlapping units): one confirmation slot
        cols = {"a": {"x"}, "b": {"y"}, "ab": {"x", "y"}, "c": {"z"}}
        mk = lambda n, e, j, units: dict(number=n, eC=e, J=j, units=units, n_units=len(units))
        front = [mk(0, 1, 5, ["c"]), mk(1, 2, 3, ["a", "b"]), mk(2, 5, 1, ["a"]), mk(3, 2.1, 2.9, ["ab"])]
        key = lambda t: frozenset(set().union(*(cols[u] for u in t["units"])))
        p = fo.picks(front, 4, (), key)
        self.assertEqual(len({key(x) for x in p}), len(p))
        self.assertEqual(len(p), 3)                                        # only 3 distinct matrices exist
        self.assertEqual(len(fo.picks(front, 4)), 4)                       # default key: unit sets

    def test_report_figures_keep_references(self):
        from unittest.mock import MagicMock, patch
        ids = ["FULL", "SCREENED", *[f"PICK{i}" for i in range(1, 7)], "B", "INC", "S", "AP", "AP+E0+F"]
        drawn = []
        sc = MagicMock(margin=.01, W=np.ones((3, 2)), val={"source_ids": ["s1", "s2"]})
        sc.runner.seeds = [45]
        stub = {n: MagicMock(return_value="") for n in ("write_csv", "leaderboard_plot", "leaderboard",
                                                       "metrics_tables", "bin_table", "flat_table")}
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(fs, **stub), \
                patch.object(fs, "bin_figure", lambda sc, bins, group, *a: drawn.append(group)):
            fs.report(tmp, "t", "", sc, ids, {c: c for c in ids}, "FULL", plot_groups=[
                ("picks", ["FULL", *ids[2:8]]), ("refs", ["FULL", "SCREENED", "B", "INC", "S", "AP", "AP+E0+F"])])
            page = (Path(tmp) / "report.html").read_text()
        self.assertEqual(sorted({c for g in drawn for c in g}), sorted(ids))
        self.assertTrue(all(g[0] == "FULL" and len(g) <= len(fs.COLORS) for g in drawn))
        self.assertIn("bins_2.png", page)

    def test_journal_of_another_experiment_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = fo.study_for(Path(tmp) / "j.journal", 2, dict(forced=["M2"]))
            s.optimize(lambda tr: (float(tr.suggest_categorical("a", [True, False])), 1.), n_trials=2)
            fo.study_for(Path(tmp) / "j.journal", 2, dict(forced=["M2"]))
            with self.assertRaises(SystemExit):
                fo.study_for(Path(tmp) / "j.journal", 2, dict(forced=[]))

    def test_study_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            s = fo.study_for(Path(tmp) / "j.journal", 2)
            s.optimize(lambda tr: (float(tr.suggest_categorical("a", [True, False])), 1.), n_trials=3)
            again = fo.study_for(Path(tmp) / "j.journal", 2)
            self.assertEqual(len(again.trials), 3)


if __name__ == "__main__":
    unittest.main()
