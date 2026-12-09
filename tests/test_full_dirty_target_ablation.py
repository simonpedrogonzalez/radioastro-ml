"""docs/full_dirty_target_ablation.md: the seven-output scorer reproduces multitask's seven-output J and metrics, reads
only the seven shared outputs of an 11-output fit, and both fits run end to end on a synthetic catalogue."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml import full_dirty_target_ablation as fd
from ml import multitask as mt
from tests.test_feature_selection import data


def split(n, seed):
    d = data(n, seed, p=6)
    d["eC"] = d["y_all"] = d["y_all"] * 2          # rows above and below eC = 0.1 and 1
    d["source_ids"] = np.asarray([f"s{i % 9}" for i in range(n)])
    return d


class FakeCatalogue:
    def __init__(self, train, val):
        self.train, self.val = train, val

    def units(self):
        return ["u"]

    def definition(self, units):
        return dict(units=list(units))

    def columns(self, units):
        return list(range(self.train["X"].shape[1]))

    def build(self, definition):
        return dict(self.train), dict(self.val)


class Scorer(unittest.TestCase):
    def test_seven_output_scores_match_multitask(self):
        val = split(300, 3)
        raw = np.random.default_rng(4).normal(size=(300, 11))
        scale = mt.scales(val)
        seven = dict(val, with_dirty=False)
        r = fd.rows7(raw, scale, val)
        v = fd.values7(r, np.ones((1, 300)), dict(lt=val["eC"] < .1, gt=val["eC"] > 1))
        m = mt.task_metrics(mt.decode(raw[:, :7], scale[:4]), seven)
        self.assertAlmostEqual(v["J7"][0], mt.raw_losses(raw[:, :7], seven, scale[:4])["J"], places=12)
        self.assertAlmostEqual(v["eC"][0], m["y_all"]["rmse"], places=12)
        for k in mt.KINDS:
            self.assertAlmostEqual(v[f"d_{k}"][0], m[k]["damage_rmse"], places=12)
            self.assertAlmostEqual(v[f"f1_{k}"][0], m[k]["macro_f1"], places=12)
        changed = raw.copy()
        changed[:, 7:] += 5                                  # dirty outputs never enter the seven-output scores
        v2 = fd.values7(fd.rows7(changed, scale, val), np.ones((1, 300)), dict(lt=val["eC"] < .1, gt=val["eC"] > 1))
        for k in v:
            np.testing.assert_array_equal(v[k], v2[k])

    def test_identical_models_have_zero_change(self):
        val = split(120, 5)
        scale = mt.scales(val)
        raw = np.random.default_rng(6).normal(size=(120, 11))
        same = {s: (raw, scale) for s in fd.SEEDS}
        res = fd.compare({"FULL11": same, "FULL7": {s: (raw[:, :7], scale[:4]) for s in fd.SEEDS}}, val, 200)
        for k, _, _ in fd.METRICS:
            self.assertEqual(res["change"][k]["point"], 0)
            self.assertFalse(res["change"][k]["excludes_zero"])
        self.assertAlmostEqual(res["secondary_level"], 1 - .05 / len(fd.SECONDARY))


class EndToEnd(unittest.TestCase):
    """Both commands through main(); then the saved-fit checks and the reuse search on damaged copies."""

    @classmethod
    def setUpClass(cls):
        import shutil
        from unittest.mock import patch
        from ml import feature_catalogue as fc
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.cat = FakeCatalogue(split(90, 1), split(60, 2))
        cls.prov = dict(data="synthetic")
        cfg = dict(confirm_seeds=list(fd.SEEDS), data=dict(train="t", val="v"), margin=.01)
        old = mt.GRID
        mt.GRID = {"n_estimators": [5], "max_depth": [2], "learning_rate": [.3]}
        cls.out = cls.root / "run"
        try:
            with patch.object(fc, "load_config", return_value=cfg), \
                    patch.object(fc, "from_config", return_value=(cls.cat, cls.prov)), \
                    patch.object(fd, "REUSE", ()):
                args = ["--config", "synthetic.json", "--output", str(cls.out), "--jobs", "1", "--bootstrap", "50"]
                fd.main(args)
                (cls.out / "report.html").unlink()
                fd.main(args + ["--report-only"])
        finally:
            mt.GRID = old
        cls.fits = cls.out / "fits"
        cls.shutil = shutil

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_main_fits_and_reports(self):
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(summary["seed_ids"], fd.SEEDS)
        self.assertEqual(set(summary["seeds"]), {"FULL11", "FULL7"})         # per-seed scores kept
        self.assertIn("seven-output J", (self.out / "report.html").read_text())
        r7 = json.loads((self.fits / "configs" / "FULL7" / "seed45" / "results.json").read_text())
        self.assertEqual((r7["with_dirty"], r7["outputs"], r7["mlp_inputs"]), (False, list(mt.OUTPUTS), 6 + 14))
        self.assertEqual(summary["checks"]["expert_columns"], 14)

    def copy(self, name):
        dst = self.root / name / "fits"
        self.shutil.copytree(self.fits, dst, symlinks=True)
        return dst

    def test_wrong_width_seed_is_rejected(self):
        fits = self.copy("mixed")
        seven, eleven = fits / "configs" / "FULL7", fits / "configs" / "FULL11"
        for f in fd.SEED_FILES:                                  # seed 46 of FULL7 replaced by the 11-output fit
            self.shutil.copy(eleven / "seed46" / f, seven / "seed46" / f)
        with self.assertRaisesRegex(ValueError, "seed46: not the 7-output fit"):
            fd.load_raw(seven, self.cat.val, dirty=False)
        with self.assertRaisesRegex(ValueError, "not the 11-output fit"):
            fd.load_raw(seven, self.cat.val, dirty=True)

    def test_expert_width_must_be_exact(self):
        fits = self.copy("experts")
        preds = {m: fd.load_raw(fits / "configs" / m, self.cat.val, dirty=m == "FULL11") for m, _ in fd.MODELS}
        fd.checks(fits, self.cat.val, 6, preds)
        e = fits / "configs" / "FULL7" / "experts.npz"
        with np.load(e) as z:
            d = dict(z)
        d["val_experts"] = np.hstack([d["val_experts"], d["val_experts"][:, :1]])      # 15 columns
        np.savez_compressed(e, **d)
        with self.assertRaisesRegex(ValueError, "Fit checks failed"):
            fd.checks(fits, self.cat.val, 6, preds)

    def test_reuse_skips_incomplete_match(self):
        a, b = self.copy("reuse_a"), self.copy("reuse_b")
        (a / "configs" / "FULL11" / "seed46" / "predictions_val_xgb_mlp.npz").unlink()
        other = self.root / "other" / "fits"
        (other / "configs").mkdir(parents=True)
        definition = self.cat.definition(self.cat.units())
        with __import__("unittest.mock").mock.patch.object(fd, "REUSE", (str(a), str(b))):
            got = fd.ensure_full11(self.cat, self.prov, definition, other, 1, False)
            self.assertEqual(got, str((b / "configs" / "FULL11").resolve()))
            # a link that later loses a file is dropped and the search runs again
            (other / "configs" / "FULL11").unlink()
            (other / "configs" / "FULL11").symlink_to((a / "configs" / "FULL11").resolve())
            got = fd.ensure_full11(self.cat, self.prov, definition, other, 1, False)
            self.assertEqual(got, str((b / "configs" / "FULL11").resolve()))
        self.assertTrue((a / "configs" / "FULL11" / "seed45").exists())         # the other run is never touched


if __name__ == "__main__":
    unittest.main()
