"""§12 residual amplitude / phase-moment checks (docs/fft_ablation_plan.md §12.3); no CASA, no dataset files."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ml import fft_ablation as fa
from ml import image_feature_experiment as ife
from scripts.features import fourier_phase as fph, fourier_variants as fv
from scripts.features.extract_fourier_phase import ideal_rows
from tests import test_fft_ablation as tfa
from tests.test_fft_ablation import fake_data, header, planes

N = 32


def feats(img, centre=(N / 2, N / 2), omega=None):
    return fph.features(dict(R=img, omega=np.ones(img.shape, bool) if omega is None else omega, header=header(img.shape[0])),
                        centre)


def sinusoids(phases, freqs=((3, 5), (7, 2), (1, 9), (6, 11))):
    y, x = np.indices((N, N))
    return sum(np.cos(2 * np.pi * (fx * x + fy * y) / N + ph) for (fx, fy), ph in zip(freqs, phases))


class IdealRows(unittest.TestCase):
    def test_plan_table_and_analytic_example(self):
        m = lambda ph: fph.moments(np.exp(1j * np.asarray(ph)))
        np.testing.assert_allclose(list(m([0., np.pi]).values()), [1, 1], atol=1e-12)
        np.testing.assert_allclose(list(m([np.pi / 2, -np.pi / 2]).values()), [-1, 1], atol=1e-12)
        np.testing.assert_allclose(list(m([3 * np.pi / 4, -3 * np.pi / 4]).values()), [0, -1], atol=1e-12)
        np.testing.assert_allclose(list(m(np.linspace(-np.pi, np.pi, 360, endpoint=False)).values()), [0, 0], atol=1e-12)
        rows = {r[0][:6]: r[1:] for r in ideal_rows()}
        np.testing.assert_allclose(rows["analyt"], [np.cos(np.radians(210)), np.cos(np.radians(420))], atol=1e-12)
        np.testing.assert_allclose(rows["0° and"], [0, 1], atol=1e-12)

    def test_amplitude_weighting_and_zero_coefficients(self):
        z = np.array([2., 1j, 0.])                        # zero has no phase and no weight
        got = fph.moments(z)
        self.assertAlmostEqual(got[2], (2 * 1 + 1 * -1) / 3)
        self.assertTrue(all(np.isnan(v) for v in fph.moments(np.zeros(4)).values()))


class ImageLevel(unittest.TestCase):
    def test_equal_power_and_parity_but_different_m4(self):
        """±135° versus an equal mixture of real and imaginary directions: same powers, same M2, opposite M4."""
        a = feats(sinusoids([3 * np.pi / 4, -3 * np.pi / 4, 3 * np.pi / 4, -3 * np.pi / 4]), centre=(0, 0))
        b = feats(sinusoids([0., np.pi / 2, np.pi, -np.pi / 2]), centre=(0, 0))
        for n in fph.AMP:
            self.assertAlmostEqual(a[n], b[n], places=10)
        self.assertAlmostEqual(a["ph.R.M2"], 0., places=10)
        self.assertAlmostEqual(b["ph.R.M2"], 0., places=10)
        self.assertAlmostEqual(a["ph.R.M4"], -1., places=10)
        self.assertAlmostEqual(b["ph.R.M4"], 1., places=10)

    def test_scale_sign_translation_and_fractional_centre(self):
        img = np.random.default_rng(5).normal(size=(N, N))
        c = (13., 17.)
        base = feats(img, c)
        keys = [*fph.AMP, *fph.MOMENTS]
        for other in (feats(3.7 * img, c), feats(-img, c), feats(1e-300 * img, c),
                      feats(np.roll(img, (3, -5), axis=(0, 1)), (c[0] - 5, c[1] + 3))):   # centre follows the shift
            np.testing.assert_allclose([other[k] for k in keys], [base[k] for k in keys], atol=1e-10)
        fixed = feats(np.roll(img, (3, -5), axis=(0, 1)), c)                                # centre fixed: phases move
        np.testing.assert_allclose([fixed[k] for k in fph.AMP], [base[k] for k in fph.AMP], atol=1e-10)
        self.assertGreater(abs(fixed["ph.R.M2"] - base["ph.R.M2"]) + abs(fixed["ph.R.M4"] - base["ph.R.M4"]), 1e-3)
        frac = feats(img, (13.37, 16.81))
        np.testing.assert_allclose([frac[k] for k in fph.AMP], [base[k] for k in fph.AMP], atol=1e-10)
        self.assertGreater(base["ph.R.diag.nyquist_amp_frac"], 0)                             # even grid: recorded

    def test_zero_and_nonfinite(self):
        z = feats(np.zeros((N, N)))
        self.assertEqual(z["ph.R.zero"], 1.)
        self.assertTrue(all(np.isnan(z[n]) for n in (*fph.AMP, *fph.MOMENTS, *fph.DIAG)))
        bad = np.zeros((N, N)); bad[3, 4] = np.nan
        with self.assertRaises(ValueError):
            feats(bad)

    def test_same_cells_and_ranking_as_r0(self):
        pl = planes(N, seed=3)
        values = fv.variants(pl)
        got = fph.features(pl, (10.5, 20.25))
        for cut, _, _ in fph.CUTS:
            self.assertAlmostEqual(got[f"ph.R.diag.P.{cut}"], values[f"R.base.S.{cut}"], places=10)
        # Amplitude shares are flatter than power shares (A ≤ A²/max A): top-k amplitude share ≤ top-k power share.
        self.assertLessEqual(got["ph.R.A.k1"], got["ph.R.diag.P.k1"] + 1e-12)


def phase_tables(fft, seed):
    """Phase table consistent with a fake variant table: diag.P = R.base.S.*, amplitude shares and moments random."""
    rng = np.random.default_rng(seed)
    n = len(fft["X"])
    X = np.column_stack([rng.normal(size=n) for _ in fph.NAMES])
    col = list(fph.NAMES).index
    vcol = list(fv.NAMES).index
    for cut, _, _ in fph.CUTS:
        X[:, col(f"ph.R.diag.P.{cut}")] = fft["X"][:, vcol(f"R.base.S.{cut}")]
    X[:, col("ph.R.M2")], X[:, col("ph.R.M4")] = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)
    X[:, col("ph.R.zero")] = 0.
    return dict(names=list(fph.NAMES), X=X, code_sha256="phase-code")


class Runner(unittest.TestCase):
    tables = tfa.Builder.tables

    def setUp(self):
        self.train, self.val = fake_data(40, 0), fake_data(30, 1)
        self.fft = dict(train=self.tables(40, 2), val=self.tables(30, 3))
        self.ph = dict(train=phase_tables(self.fft["train"], 4), val=phase_tables(self.fft["val"], 5))

    def test_builder_columns(self):
        b = fa.Builder(self.train, self.val, self.fft, phase=self.ph)
        names, tr, va = b.fourier(["ph.R.A.k3", "ph.R.M2"])
        self.assertEqual(names, ["fft.ph.R.A.k3.z", "fft.ph.R.M2"])
        j = list(fph.NAMES).index("ph.R.A.k3")
        ref = self.ph["train"]["X"][self.train["mask"] == 0, j]
        med, mad = np.median(ref), 1.4826 * np.median(np.abs(ref - np.median(ref)))
        np.testing.assert_allclose(va[0], (self.ph["val"]["X"][:, j] - med) / mad)
        np.testing.assert_array_equal(tr[1], self.ph["train"]["X"][:, list(fph.NAMES).index("ph.R.M2")])
        for bad in ("ph.R.zero", "ph.R.diag.P.k1"):
            with self.assertRaises(ValueError):
                b.fourier([bad])
        # The refactored control z leaves the existing share columns unchanged.
        old = b.fourier(["R.base.S.k1"])[1][0]
        ctrl = self.fft["train"]["X"][self.train["mask"] == 0, list(fv.NAMES).index("R.base.S.k1")]
        med, mad = np.median(ctrl), 1.4826 * np.median(np.abs(ctrl - np.median(ctrl)))
        np.testing.assert_allclose(old, (self.fft["train"]["X"][:, list(fv.NAMES).index("R.base.S.k1")] - med) / mad)

    def test_table_gate(self):
        X = self.ph["train"]["X"].copy()
        fa.phase_table_checks(X, self.fft["train"])
        bad = X.copy(); bad[0, list(fph.NAMES).index("ph.R.diag.P.k10")] += 1e-6
        with self.assertRaises(ValueError):
            fa.phase_table_checks(bad, self.fft["train"])
        bad = X.copy(); bad[1, list(fph.NAMES).index("ph.R.M4")] = np.nan
        with self.assertRaises(ValueError):
            fa.phase_table_checks(bad, self.fft["train"])
        bad = X.copy(); bad[2, list(fph.NAMES).index("ph.R.M2")] = 1.5
        with self.assertRaises(ValueError):
            fa.phase_table_checks(bad, self.fft["train"])

    def test_stages_reuse_r0_and_select_phase_rows(self):
        recipes = fa.load_recipes()
        recipes["by_id"] = {c["id"]: c for c in recipes["configs"]}
        image = dict(train=dict(n=40), val=dict(n=30))
        b = fa.Builder(self.train, self.val, self.fft, image=image, phase=self.ph)
        fitted, score = [], {"R0+Ramp+M2": .9, "R0+Ramp+M4": .7, "R0+Ramp+M2+M4": .8}

        def fake_fit(tr, va, folder, seeds, jobs):
            fitted.append(folder.name)
            e = score.get(folder.name, 1.)
            for s in seeds:
                (folder / f"seed{s}").mkdir(parents=True, exist_ok=True)
                (folder / f"seed{s}" / "results.json").write_text(json.dumps(dict(
                    metrics=dict(y_all=dict(rmse=e)), losses=dict(J=.1 if folder.name == "R0+Ramp+M2" else e))))
                (folder / f"seed{s}" / "predictions_val_xgb_mlp.npz").write_bytes(b"")
            return 0.

        def fake_block(block, tr, va, control, ch):
            rng = np.random.default_rng(len(block))
            return [f"{block}.x"], rng.normal(size=(tr["n"], 1)), rng.normal(size=(va["n"], 1))
        old = ife.fit_set, ife.block_columns
        ife.fit_set, ife.block_columns = fake_fit, fake_block
        try:
            with tempfile.TemporaryDirectory() as tmp:
                runner = fa.Runner(Path(tmp), b, [42], 1, dict(x=1))
                runner.ensure("R0", dict(context=[], columns=recipes["by_id"]["R0"]["columns"]), dict(stage="A"))
                stages = {"PH": [], "PH-full": []}
                sel = {}
                fa.phase(recipes, runner, self.ph, image, stages, sel, [42], self.val)
                self.assertEqual(runner.registry["R0"]["stage"], "A")                 # reused, not relabelled
                self.assertEqual(stages["PH"], ["R0+Ramp", "R0+Ramp+M2", "R0+Ramp+M4", "R0+Ramp+M2+M4"])
                self.assertEqual((sel["phase eC"], sel["phase J"]), ("R0+Ramp+M4", "R0+Ramp+M2"))
                inc = "energy+radial + [C0+R0]"
                self.assertEqual(stages["PH-full"], [inc, f"{inc} + Ramp", f"{inc} + Ramp+M4", f"{inc} + Ramp+M2"])
                d = runner.registry[f"{inc} + Ramp+M4"]["definition"]
                self.assertEqual(d["context"], ["energy", "radial"])
                self.assertEqual(d["columns"], recipes["by_id"]["C0+R0"]["columns"] + [*fph.AMP, "ph.R.M4"])
                self.assertEqual(d["phase_code"], "phase-code")
                self.assertNotIn("phase_code", runner.registry[inc]["definition"])
                self.assertEqual(len(fitted), 1 + 4 + 4)                              # ceiling 9 incl. P
                # Resume fits nothing.
                again = fa.Runner(Path(tmp), b, [42], 1, dict(x=1))
                again.ensure("R0", dict(context=[], columns=recipes["by_id"]["R0"]["columns"]), dict(stage="A"))
                n = len(fitted)
                fa.phase(recipes, again, self.ph, image, {"PH": [], "PH-full": []}, {}, [42], self.val)
                self.assertEqual(len(fitted), n)
        finally:
            ife.fit_set, ife.block_columns = old

    def test_recipe_phase_section(self):
        doc = fa.load_recipes()["phase"]
        ids = [c["id"] for c in doc["configs"]]
        self.assertEqual(ids, ["R0+Ramp", "R0+Ramp+M2", "R0+Ramp+M4", "R0+Ramp+M2+M4"])
        self.assertTrue(set(doc["phase_rows"]) <= set(ids))
        for c in doc["configs"]:
            self.assertTrue(set(c["blocks"]) <= set(fph.BLOCKS))
            for cmp in c["compare"]:
                self.assertIn(cmp["vs"], ids + [doc["reference"]])


if __name__ == "__main__":
    unittest.main()
