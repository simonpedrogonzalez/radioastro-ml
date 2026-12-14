"""Fixture tests of ml.paper_final (docs/paper_final_evaluation.md, "Deliver and verify")."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml import feature_catalogue as fc
from ml import multitask as mt
from ml.paper_final import dataset as ds
from ml.paper_final import model as md
from ml.paper_final import pipeline as pl
from ml.paper_final import report as rp
from ml.paper_final import scores as sc


def matched(sources=("S1", "S2"), tag="v2", recipes=12, seed=0):
    """Matched rows of a few templates: control + recipes x 7 masks, with consistent removal damages."""
    rng = np.random.default_rng(seed)
    rows, mask, source, eC = [], [], [], []
    for s in sources:
        rows.append(f"{tag}/{s}:control:slot0"); mask.append(0); source.append(s); eC.append(.02 + rng.random() * .01)
        for r in range(recipes):
            for m in range(1, 8):
                rows.append(f"{tag}/{s}:r{r:02d}:m{m}:slot0"); mask.append(m); source.append(s)
                eC.append(.05 + rng.random())
    mask, eC = np.asarray(mask), np.asarray(eC)
    index = {r: i for i, r in enumerate(rows)}
    d, p = np.zeros((len(rows), 3)), np.zeros((len(rows), 3))
    for i, r in enumerate(rows):
        t, s, rec, m, slot = ds.parse_row(r)
        for k in range(3):
            if m >> k & 1:
                rest = m & ~(1 << k)
                j = index[f"{t}/{s}:control:slot0" if rest == 0 else f"{t}/{s}:r{rec:02d}:m{rest}:slot0"]
                d[i, k], p[i, k] = eC[i] - eC[j], rng.random()
    b = ((mask[:, None] >> np.arange(3)) & 1).astype(float)
    return dict(row_ids=np.asarray(rows), mask=mask, source_ids=np.asarray(source), eC=eC, eD=eC * 2, d=d, p=p, b=b,
                part=np.full(len(rows), tag), X=rng.normal(size=(len(rows), 4)))


def dev_data(n_sources=6, seed=0, width=5):
    """Small multitask fitting set (every class active in every fold)."""
    rng = np.random.default_rng(seed)
    mask = np.tile(np.arange(8), 3 * n_sources)
    n = len(mask)
    b = ((mask[:, None] >> np.arange(3)) & 1).astype(float)
    X = rng.normal(size=(n, width))
    X[::7, 1] = np.nan                                             # e.g. an empty CLEAN model: undefined ratio
    eC = np.abs(X[:, 0]) * .3 + b.sum(1) * .2 + .01
    d = b * (eC[:, None] * .3 + rng.normal(scale=.01, size=(n, 3)))
    return dict(X=X, feature_names=np.asarray([f"f{j}" for j in range(width)]), mask=mask, b=b, o=np.ones((n, 3)),
                pi=np.ones((n, 3)), d=d, p=b * .1, eD=eC * 1.5, eC=eC, y_all=eC, with_dirty=True,
                source_ids=np.repeat([f"S{i}" for i in range(n_sources)], 24),
                row_ids=np.asarray([f"v2/S{i // 24}:r{i:03d}" for i in range(n)]))


class Joins(unittest.TestCase):
    def test_shuffled_missing_duplicate(self):
        data = matched()
        ids = np.random.default_rng(1).permutation(data["row_ids"])
        idx = ds.join(data, ids)
        self.assertTrue(np.array_equal(data["row_ids"][idx], ids))
        with self.assertRaises(ValueError):
            ds.join(data, list(ids[:-1]) + ["v2/S9:control:slot0"])
        dup = dict(data, row_ids=np.r_[data["row_ids"][:-1], data["row_ids"][:1]])
        with self.assertRaises(ValueError):
            ds.join(dup, ids)

    def test_removal_links_all_masks(self):
        data = matched()
        rec = ds.check_split(data, "train", expected={"train": (2, 170)})
        self.assertEqual(rec["templates"], 2)
        self.assertEqual(rec["removal_links"], 2 * 12 * sum(bin(m).count("1") for m in range(1, 8)))
        bad = dict(data, d=data["d"].copy())
        bad["d"][5, 0] += 1e-3 if data["b"][5, 0] else 0
        bad["d"][6, 1] = .5 if not data["b"][6, 1] else bad["d"][6, 1] + .5
        with self.assertRaises(ValueError):
            ds.check_split(bad, "train", expected=None)
        with self.assertRaises(ValueError):
            ds.check_split(data, "train", expected={"train": (3, 255)})

    def test_table1_and_supplement(self):
        data = matched()
        data["d"][3, 0] = -5e-7 if data["b"][3, 0] else data["d"][3, 0]
        t1 = ds.table1({"train": data})
        self.assertEqual(t1[0]["controls"], 2)
        self.assertEqual(t1[0]["per_combination"], [2])
        sup = ds.supplement({"train": data})
        total = next(r for r in sup if r["mask"] == "all")
        self.assertEqual(total["rows"], 170)
        self.assertEqual(total["d_amp_active"], int(data["b"][:, 0].sum()))


class Identity(unittest.TestCase):
    RECORDS = [dict(id="A", split="train", fields=[dict(name="J0242-215", ra_deg=40.6, dec_deg=-21.5)]),
               dict(id="B", split="train", fields=[dict(name="0242-215", ra_deg=10., dec_deg=5.)]),
               dict(id="C", split="train", fields=[dict(name="X", ra_deg=40.6 + 1e-4, dec_deg=-21.5)]),
               dict(id="D", split="val", fields=[dict(name="Y", ra_deg=200., dec_deg=30.)], execution_id="eb1"),
               dict(id="E", split="test", fields=[dict(name="Z", ra_deg=100., dec_deg=-30.)], execution_id="eb1"),
               dict(id="F", split="train", fields=[dict(name="W", ra_deg=0., dec_deg=0.)])]

    def test_groups_and_audit(self):
        groups, links = ds.identity_groups(self.RECORDS)
        self.assertEqual(groups["A"], groups["B"])
        self.assertEqual(groups["A"], groups["C"])
        self.assertEqual(groups["D"], groups["E"])
        self.assertNotEqual(groups["A"], groups["F"])
        audit = ds.audit(self.RECORDS, groups, links)
        self.assertEqual(audit["repeated_training_objects"], 1)
        self.assertEqual(audit["repeated_training_sources"], 3)
        self.assertEqual(len(audit["cross_split_links"]), 1)

    def test_repeats_stay_together_in_folds(self):
        data = dev_data(n_sources=7)
        groups = {"S0": "G0", "S1": "G0", "S5": "G2", "S6": "G2"}
        out, g = md.folds(data, groups)
        for _, held in out:
            for grp in ("G0", "G2"):
                inside = set(data["source_ids"][held]) & {"S0", "S1"} if grp == "G0" else \
                    set(data["source_ids"][held]) & {"S5", "S6"}
                self.assertIn(len(inside), (0, 2))
        diff = ds.fold_difference(data["source_ids"], groups)
        self.assertFalse(diff["identical_partition"])
        same = ds.fold_difference(data["source_ids"], {})
        self.assertTrue(same["identical_partition"] and same["folds_identical"])


class IdentityScript(unittest.TestCase):
    def test_records_with_stub_reader(self):
        from scripts import paper_final_identity as pfi
        with tempfile.TemporaryDirectory() as tmp:
            ms = Path(tmp) / "A" / "A.ms"
            ms.mkdir(parents=True)
            (ms.parent / "extraction_metadata.json").write_text(json.dumps(dict(gain_calibrator_name="X",
                                                                                 sdm_name="eb.123")))
            (Path(tmp) / "sources.json").write_text(json.dumps([
                dict(id="A", split="train", part="v2", ms=str(ms)),
                dict(id="B", split="val", part="v2", ms=str(Path(tmp) / "B.ms"))]))

            def reader(path):
                if path.name == "B.ms":
                    raise OSError("missing MS")
                return [dict(name="A", ra_deg=1., dec_deg=2.)], [dict(project="P", time_range_s=[0, 1])]
            recs = pfi.records(Path(tmp), reader)
        self.assertEqual((recs[0]["execution_key"], recs[0]["execution_id"]), ("sdm_name", "eb.123"))
        self.assertIn("missing MS", recs[1]["error"])


class Columns(unittest.TestCase):
    def test_permuted_or_missing_column_fails(self):
        names = [f"c{i}" for i in range(99)]
        md.check_names(list(names), names)
        with self.assertRaises(ValueError):
            md.check_names(names[1:] + names[:1], names)
        with self.assertRaises(ValueError):
            md.check_names(names[:-1], names)

    def test_only_control_statistics_may_change(self):
        X = np.arange(12.).reshape(4, 3)
        Y = X.copy(); Y[:, 0] += 1; Y[:, 2] += 1
        stat, other = md.compare_columns(["a.z", "b", "fft.C.excess_z.k1"], Y, X)
        self.assertEqual(stat, ["a.z", "fft.C.excess_z.k1"])
        stat, other = md.compare_columns(["a", "b", "c"], Y, X)
        self.assertEqual(other, ["a", "c"])

    def test_target_distribution_cannot_change_training_transforms(self):
        from scripts.dataset_v2_matched_extract import FEATURES
        from scripts.features import fourier_variants as fv
        rng = np.random.default_rng(0)
        n = 48
        tr = dict(X=rng.normal(size=(n, 22)), feature_names=np.asarray(FEATURES), mask=np.arange(n) % 8)
        T = {"fft": dict(train=dict(names=list(fv.NAMES), X=rng.normal(size=(n, len(fv.NAMES))), code_sha256="c"))}
        built = []
        for shift in (0., 1e3):
            va = dict(X=rng.normal(size=(n, 22)) + shift, feature_names=np.asarray(FEATURES), mask=np.arange(n) % 8)
            T["fft"]["val"] = dict(names=list(fv.NAMES), X=rng.normal(size=(n, len(fv.NAMES))) + shift, code_sha256="c")
            cat = fc.Catalogue(tr, va, T, ["fft:C0", "all22"], fc.unit_specs(), ["all22"])
            built.append(cat.build(cat.definition(cat.units())))
        np.testing.assert_array_equal(built[0][0]["X"], built[1][0]["X"])
        self.assertFalse(np.allclose(built[0][1]["X"], built[1][1]["X"]))
        self.assertTrue(any(n.endswith(".z") for n in built[0][0]["feature_names"]))

    def test_concat_tables_and_data(self):
        a = dict(names=["x"], X=np.ones((2, 1)), code_sha256="c", path=["a"], file_sha256=["1"],
                 info=dict(sampling_check=dict(passed=True, sources={}, failed={})))
        b = dict(a, X=np.zeros((3, 1)), path=["b"], file_sha256=["2"])
        t = md.concat_tables(a, b)
        self.assertEqual(t["X"].shape, (5, 1))
        self.assertEqual(t["path"], ["a", "b"])
        with self.assertRaises(SystemExit):
            md.concat_tables(a, dict(b, code_sha256="other"))
        d1, d2 = dev_data(3), dev_data(3, seed=1)
        d2["row_ids"] = np.asarray([r.replace("v2/", "ext62/") for r in d2["row_ids"]])
        self.assertEqual(len(md.concat_data(d1, d2)["X"]), 144)
        with self.assertRaises(ValueError):
            md.concat_data(d1, d1)


class Metrics(unittest.TestCase):
    def example(self):
        """Hand-checked rows: probabilities at exactly 0.5 are positive."""
        truth = dev_data(n_sources=3)
        n = len(truth["eC"])
        rng = np.random.default_rng(3)
        raw = rng.normal(size=(n, 11))
        raw[:4, 4] = 0.                                               # p = 0.5 exactly
        scale = mt.scales(truth)
        return truth, raw, mt.decode(raw, scale), scale

    def test_against_reference_implementations(self):
        from sklearn.metrics import average_precision_score, f1_score
        truth, raw, dec, scale = self.example()
        m = sc.per_seed(raw, dec, scale, truth, np.ones((1, len(dec))))
        self.assertAlmostEqual(m["J"][0], mt.raw_losses(raw, truth, scale)["J"], places=10)
        self.assertAlmostEqual(m["eC_rmse"][0], np.sqrt(np.mean((dec[:, 3] - truth["eC"]) ** 2)), places=12)
        ref = mt.task_metrics(dec, truth)
        for k, kind in enumerate(mt.KINDS):
            y, pos = truth["b"][:, k].astype(int), (dec[:, 4 + k] >= .5).astype(int)
            self.assertAlmostEqual(m[f"macro_f1_{kind}"][0], f1_score(y, pos, average="macro"), places=12)
            self.assertAlmostEqual(m[f"f1_{kind}"][0], f1_score(y, pos), places=12)
            self.assertAlmostEqual(m[f"ap_{kind}"][0], average_precision_score(y, dec[:, 4 + k]), places=12)
            self.assertAlmostEqual(m[f"macro_f1_{kind}"][0], ref[kind]["macro_f1"], places=12)
        self.assertTrue((dec[:4, 4] == .5).all())
        any_true, any_pos = truth["b"].any(1).astype(int), (dec[:, 4:7] >= .5).any(1).astype(int)
        self.assertAlmostEqual(m["macro_f1_any"][0], f1_score(any_true, any_pos, average="macro"), places=12)

    def test_threshold_exactly_half(self):
        truth = dict(dev_data(1), b=np.zeros((24, 3)))
        truth["b"][0, 0] = 1
        dec = np.zeros((24, 11)); dec[0, 4] = .5; dec[1, 4] = .4999999
        tp, fp, fn, tn = sc.confusion(np.ones((1, 24)), dec[:, 4] >= sc.THRESHOLD, truth["b"][:, 0])
        self.assertEqual((tp[0], fp[0], fn[0], tn[0]), (1, 0, 0, 23))

    def test_bootstrap_keeps_sources_and_seeds(self):
        truth, raw, dec, scale = self.example()
        names, counts = sc.source_draws(truth["source_ids"], 50, 7)
        W = sc.row_weights(counts, names, truth["source_ids"])
        for i, s in enumerate(names):
            rows = truth["source_ids"] == s
            self.assertTrue((W[:, rows] == counts[:, [i]]).all())
        fits = [(raw, dec, scale), (raw * 1.1, mt.decode(raw * 1.1, scale), scale), (raw, dec, scale)]
        res = sc.evaluate({"a": fits, "b": fits}, truth, names, counts)
        self.assertEqual(len(res["a"]["seeds"]["eC_rmse"]), 3)
        manual = np.mean([np.sqrt(W @ (f[1][:, 3] - truth["eC"]) ** 2 / W.sum(1)) for f in fits], 0)
        np.testing.assert_allclose(res["a"]["boot"]["eC_rmse"], manual)
        diff = sc.paired(res["a"], res["b"], "eC_rmse")
        self.assertEqual((diff["value"], diff["lo"], diff["hi"]), (0., 0., 0.))

    def test_undefined_metrics_are_unavailable(self):
        truth = dev_data(n_sources=1)
        truth["eC"] = truth["y_all"] = np.full(24, .3)
        truth["b"] = np.zeros((24, 3)); truth["mask"] = np.zeros(24, int)
        dec = np.zeros((24, 11)); dec[:, 3] = .2
        names, counts = sc.source_draws(truth["source_ids"], 20, 0)
        out = sc.summary(sc.evaluate({"m": [(dec, dec, np.ones(8))]}, truth, names, counts)["m"], 20)
        for key in ("eC_r2", "recall_amp", "precision_amp", "ap_amp", "f1_amp", "d_amp_rmse_active"):
            self.assertIsNone(out[key]["value"], key)
            self.assertEqual(out[key]["eligible"], 0)
        self.assertIn("unavailable", rp.cell(out["eC_r2"]))
        empty = sc.brief(sc.custom([dec[:, 3]], truth["source_ids"], names, counts,
                                   lambda d, W: sc.rmse(W, d, np.zeros(24, bool))))
        self.assertIsNone(empty["value"])

    def test_constant_baseline(self):
        dev = dev_data()
        scale = mt.scales(dev)
        raw, dec = sc.constant_prediction(dev, 5, scale)
        np.testing.assert_allclose(mt.decode(raw, scale), dec)
        np.testing.assert_allclose(dec[:, 3], dev["eC"].mean())


class Bundle(unittest.TestCase):
    def test_fit_reload_predict(self):
        dev = dev_data()
        params = dict(n_estimators=5, max_depth=2, learning_rate=.3)
        spec = dict(inputs=list(dev["feature_names"]), epochs={"45": 3, "46": 2, "47": 4},
                    hyperparameters=dict(xgb_independent=[params] * 11, xgb_shared=params))
        groups = {"S0": "G0", "S1": "G0"}
        with tempfile.TemporaryDirectory() as tmp:
            man = md.fit_final(dev, spec, groups, Path(tmp), jobs=1)
            self.assertEqual(man["combiner_inputs"], 5 + 22)
            bundle = md.load_bundle(tmp)
            raw = md.predict(bundle, dev["X"], dev["feature_names"])
            again = md.predict(md.load_bundle(tmp), dev["X"][:3])
            for s in (45, 46, 47):
                np.testing.assert_allclose(again[s], raw[s][:3], rtol=0, atol=1e-6)
            with np.load(Path(tmp) / "development.npz") as z:
                for grp in set(z["groups"]):
                    self.assertEqual(len(set(z["fold"][z["groups"] == grp])), 1)
            with self.assertRaises(ValueError):
                md.predict(bundle, dev["X"][:, ::-1], dev["feature_names"][::-1])
            with self.assertRaises(ValueError):
                md.predict(bundle, dev["X"][:, :4])

    def test_imputation_uses_fitting_rows(self):
        dev = dev_data()
        target = dict(dev, X=np.where(np.isnan(dev["X"]), np.nan, dev["X"] + 100.))
        fm = mt.fit_mlp(dev["X"], dev, target["X"], target, seed=45, fixed_epochs=1)
        np.testing.assert_allclose(fm["fill"][1], np.nanmean(dev["X"][:, 1]))


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def row(self, **kw):
        return dict(dict(case="c1", row_id="v2/S1:r00:m3:slot0", eC_before=.4, eC_after=.2, status=None,
                         reason=None, missing_products=[], record=None, source="S1", mask=3, recovery="solved",
                         application="applied"), **kw)

    def test_reused_changed_missing(self):
        rec = self.row()
        pl.classify(rec, dict(status="measured", evaluation_reused=True, reason="nothing applied",
                              before=dict(eC=.4), after=dict(eC=.4)), self.run / "cases/c1/B", self.run)
        self.assertEqual(rec["status"], "reused")
        rec = self.row()
        pl.classify(rec, dict(status="measured", evaluation_reused=True, before=dict(eC=.4), after=dict(eC=.3)),
                    self.run / "cases/c1/B", self.run)
        self.assertEqual(rec["status"], "excluded")
        cell = self.run / "cases/c1/B"
        cell.mkdir(parents=True)
        products = {k: f"cases/c1/B/{k}.fits" for k in pl.PRODUCTS}
        (cell / "record.json").write_text(json.dumps(dict(products=products)))
        for k in pl.PRODUCTS[:-1]:
            (self.run / products[k]).write_text("x")
        ev = dict(status="measured", after=dict(eC=.2, X=[0.] * 22, eD=.5), feature_names=["f"] * 22)
        rec = self.row()
        pl.classify(rec, ev, cell, self.run)
        self.assertEqual(rec["status"], "excluded")
        self.assertEqual(rec["missing_products"], [str(self.run / products["model"])])
        self.assertEqual(pl.coverage([rec])["missing_products"], rec["missing_products"])
        (self.run / products["model"]).write_text("x")
        rec = self.row()
        pl.classify(rec, ev, cell, self.run)
        self.assertEqual(rec["status"], "changed")
        self.assertTrue(all(Path(p).is_absolute() for p in rec["record"]["products"].values()))
        rec = self.row(eC_after=None)
        pl.classify(rec, dict(status="unavailable"), cell, self.run)
        self.assertEqual(rec["status"], "excluded")

    def test_shadow_dataset(self):
        from scripts.dataset_v2_matched_extract import FEATURES
        changed = [dict(case=f"c{i}", row_id=f"v2/S1:r00:m{i + 1}:slot0", mask=i + 1, eC_after=.1 * (i + 1),
                        source_run=str(self.run / "src"),
                        record=dict(products={"clean": "/abs/clean.fits"}, X=list(range(22)), names=list(FEATURES),
                                    eD=.3)) for i in range(2)]
        prepared = {c["case"]: dict(id="S1", reference_masks="sources/S1/recovery/reference_masks.npz",
                                    nominal_rms=1e-3) for c in changed}
        folder = pl.write_shadow(self.run / "shadow", changed, prepared)
        data = pl.shadow_data(folder)
        np.testing.assert_allclose(data["eC"], [.1, .2])
        self.assertEqual(list(data["row_ids"]), ["S1:r00:m1:slot0", "S1:r00:m2:slot0"])
        plan = json.loads((folder / "plan.json").read_text())
        self.assertTrue(Path(plan["prepared_sources"][0]["reference_masks"]).is_absolute())
        case = json.loads((folder / "cases/c0/case.json").read_text())
        self.assertEqual(case["products"]["clean"], "/abs/clean.fits")
        calls = []
        files = pl.extract(folder, ["fft"], 1, runner=lambda cmd, check: calls.append(cmd))
        self.assertIn("scripts.features.extract_fourier_variants", calls[0])
        self.assertEqual(files["fft"][0][1], str(folder))

    def test_precedence(self):
        rows = [dict(case="a", group="improvement_expected", eC_after=.149, reference=.1, recovery="solved"),
                dict(case="b", group="improvement_expected", eC_after=.15, reference=.1, recovery="similar"),
                dict(case="c", group="improvement_expected", eC_after=.2, reference=.1, recovery="similar")]
        self.assertEqual(pl.check_precedence(rows)["violations"], ["b"])


class Report(unittest.TestCase):
    def test_report_only_renders(self):
        truth = dev_data(n_sources=3)
        rng = np.random.default_rng(0)
        dec = np.stack([mt.decode(rng.normal(size=(72, 11)), mt.scales(truth)) for _ in range(3)])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "test").mkdir()
            pred = dict(truth=truth, decoded=dec, mask=truth["mask"], b=truth["b"], seeds=[45, 46, 47])
            bins = [dict(label="a", n=3, rmse=dict(value=.1, lo=.05, hi=.2)),
                    dict(label="b", n=0, rmse=dict(value=None, lo=None, hi=None))]
            rp.figure2(pred, dict(bins=bins), out / "test" / "figure2")
            rp.figure3(pred, {"|φ|": [dict(label="0–10", n=4, recall=dict(value=.5, lo=.2, hi=.8))]},
                       out / "test" / "figure3")
            pairs = dict(status=np.asarray(["changed", "reused"]), before_true=np.asarray([.2, .3]),
                         before_pred=np.asarray([.25, .3]), after_true=np.asarray([.1, .3]),
                         after_pred=np.asarray([.12, .3]))
            (out / "pipeline").mkdir()
            rp.figure4(pairs, out / "pipeline" / "figure4")
            page = rp.html_report(out).read_text()
            for f in ("test/figure2.png", "test/figure3.pdf", "pipeline/figure4.png", "figure2.caption.txt"):
                self.assertIn(f, page)


class Stages(unittest.TestCase):
    """Test scoring, Table 4 and report-only from saved files (synthetic predictions)."""

    def test_score_table4_report(self):
        import argparse
        from ml.paper_final import __main__ as main
        dev, test = dev_data(), dev_data(n_sources=4, seed=5)
        for d in (dev, test):
            n = len(d["eC"])
            d["params"] = np.column_stack([np.linspace(.5, 1.5, n), np.linspace(-90, 90, n), np.linspace(1, 9, n)])
            d["noise_ratio"] = d["params"][:, 2] / 10
        spec = dict(severity_bins=md.severity_edges(dev["eC"]), strength_bins=md.strength_edges(dev))
        rng = np.random.default_rng(2)
        scale = mt.scales(dev)
        raw = np.stack([rng.normal(size=(len(test["eC"]), 11)) for _ in range(3)])
        with tempfile.TemporaryDirectory() as tmp:
            a = argparse.Namespace(output=tmp, boots=40, boot_seed=3)
            (Path(tmp) / "test").mkdir()
            np.savez_compressed(Path(tmp) / "test" / "predictions.npz", row_ids=test["row_ids"],
                                source_ids=test["source_ids"], X=test["X"], feature_names=test["feature_names"],
                                seeds=np.asarray([45, 46, 47]), raw=raw,
                                decoded=np.stack([mt.decode(r, scale) for r in raw]), scales=np.stack([scale] * 3),
                                **{f"truth_{k}": test[k] for k in ("eC", "eD", "d", "p", "b", "o", "pi", "mask",
                                                                    "params", "noise_ratio")})
            main.score_test(a, spec, dev)
            t3 = json.loads((Path(tmp) / "test" / "table3.json").read_text())
            self.assertEqual(set(t3["models"]), {"xgb_mlp", "training_constant"})
            self.assertLess(t3["models"]["training_constant"]["eC_r2"]["value"], .1)
            self.assertEqual(len(json.loads((Path(tmp) / "test" / "severity.json").read_text())["bins"]), 12)
            rows = [dict(application="applied", recovery="solved", result="success")] * 3
            pairs = dict(source=np.asarray(["S0", "S1", "S2"]), status=np.asarray(["changed", "reused", "changed"]),
                         before_true=np.asarray([.5, .3, .8]), after_true=np.asarray([.1, .3, .4]),
                         before=np.asarray([[.4, .3, .7]] * 3), after=np.asarray([[.15, .3, .5]] * 3))
            t4 = main.table4(a, rows, pairs)
            self.assertAlmostEqual(t4["paired"]["observed_change"]["value"], np.mean([-.4, 0, -.4]))
            self.assertAlmostEqual(t4["subsets"]["reused (verified unchanged)"]["rmse"]["value"], 0.)
            same = dict(pairs, after=pairs["before"], after_true=pairs["before_true"])
            self.assertEqual(main.table4(a, rows, same)["paired"]["rmse_change"]["value"], 0.)
            main.stage_report(a)
            page = (Path(tmp) / "report.html").read_text()
            self.assertIn("test/table3.csv", page)
            self.assertTrue((Path(tmp) / "test" / "figure3.pdf").exists())


if __name__ == "__main__":
    unittest.main()
