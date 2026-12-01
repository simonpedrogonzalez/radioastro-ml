"""Checks for the radii / radial-Fourier ablations (docs/radii_ablation_plan.md §6, docs/radial_fourier_plan.md §4)."""
import copy
import math
import unittest

import numpy as np
from astropy.wcs import WCS

from ml import radial_ablation as ra
from scripts.clean_recovery_noise_sweep import geometry as reference_geometry
from scripts.features import extract_polar_features as xp, polar_geometry as pg, radial, radial_fourier as rf, radial_variants as rv
from scripts.report_fourier_toy import toy_header


def header(n, a=3., b=2., pa=30., rot=0.):
    h = toy_header(p0=(n / 2, n / 2))
    h["CDELT2"], h["RADESYS"], h["EQUINOX"] = .6 / 3600, "FK5", 2000.
    h["BMAJ"], h["BMIN"], h["BPA"] = a / 3600, b / 3600, pa
    if rot:
        c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        h["PC1_1"], h["PC1_2"], h["PC2_1"], h["PC2_2"] = c, -s, s, c
    return h


def geos(h, n, centre=None, valid=None, psf_centre=None):
    valid = np.ones((n, n), bool) if valid is None else valid
    centre = centre or (n / 2, n / 2)
    out = {g: pg.geometry(h, (n, n), centre, valid, g) for g in pg.GEOMETRIES}
    out.update({f"psf.{g}": pg.geometry(h, (n, n), psf_centre or centre, np.ones((n, n), bool), g) for g in pg.GEOMETRIES})
    return out


def planes(n=64, seed=0, h=None):
    rng = np.random.default_rng(seed)
    h = h or header(n)
    g = geos(h, n)
    return dict(C=rng.normal(size=(n, n)), R=rng.normal(size=(n, n)), omega=np.ones((n, n), bool), rho=g["beam"]["r"],
                header=h, s=2., psf=np.exp(-g["beam"]["r"] ** 2) + .01 * rng.normal(size=(n, n)), psf_header=h, eC=.5), g


class Geometry(unittest.TestCase):
    def test_reproduces_reference_rho_rotated_wcs_off_centre(self):
        n = 48
        h = header(n, 3., 1.5, 63., rot=25.)
        x0, y0 = 20.3, 27.6
        world = WCS(h).celestial.pixel_to_world(x0, y0)
        ra_, dec_ = world.ra.rad, world.dec.rad
        rho, _ = reference_geometry(h, (n, n), 1., ra_, dec_)
        p = dict(header=h, omega=np.ones((n, n), bool), rho=rho)
        g = pg.case_geometries(p, (ra_, dec_), dict(major_arcsec=3., minor_arcsec=1.5, position_angle_deg=63.))
        self.assertLess(np.max(np.abs(g["beam"]["r"] - rho) / (1 + rho)), 1e-5)   # tangent plane vs spherical
        self.assertEqual(np.unravel_index(np.argmin(g["circ"]["r"]), (n, n)), (round(y0), round(x0)))
        with self.assertRaises(ValueError):                    # a different reference beam is refused
            pg.case_geometries(p, (ra_, dec_), dict(major_arcsec=3.1, minor_arcsec=1.5, position_angle_deg=63.))

    def test_r_full_reserves_the_interpolation_footprint(self):
        n = 64
        h = header(n, 3., 3., 0.)
        valid = np.ones((n, n), bool)
        valid[32, 50] = False                                  # a hole 18 px from the centre
        g = pg.geometry(h, (n, n), (32, 32), valid, "beam")
        self.assertLess(g["r_full"], g["r"][32, 50])
        self.assertIsNotNone(rf.ring_profiles([np.ones((n, n))], g, 2, None))   # [2, r_full) fully supported
        g2 = dict(g, r_full=g["r"][32, 50] + 1)                # a ring crossing the hole has invalid donors
        self.assertIsNone(rf.ring_profiles([np.ones((n, n))], g2, 2, None))


class Cells(unittest.TestCase):
    def test_legacy_columns_and_cells_reconstruct_parent_rings(self):
        p, g = planes()
        v = rv.features(p, g)
        rv.legacy_check(v)
        self.assertEqual(set(v), set(rv.NAMES))
        legacy = radial.radial(p)
        self.assertTrue(all(v[k] == legacy[k] or (np.isnan(v[k]) and np.isnan(legacy[k])) for k in radial.NAMES))
        geo = g["beam"]
        for ch, x in (("C", p["C"]), ("R", p["R"])):
            for j, (lo, hi) in enumerate(rv.ANGULAR[ch]):
                if not v[f"polar_cell.beam.{ch}.a{j}.valid"]:
                    continue
                hi = geo["r_full"] if hi is None else hi
                m = (geo["r"] >= lo) & (geo["r"] < hi)
                for K in rv.KS:
                    sec = np.minimum((geo["theta"][m] // (2 * np.pi / K)).astype(int), K - 1)
                    n = np.bincount(sec, minlength=K)
                    for s in rv.CELL_STATS:
                        cells = [v[f"polar_cell.beam.{ch}.a{j}.{c}.{s}"] for c in rv.cell_names(K)]
                        self.assertAlmostEqual(np.dot(n, cells) / n.sum(), v[f"polar_cell.beam.{ch}.a{j}.all.{s}"], 12)

    def test_quarter_turn_permutes_sectors_and_radial_gradient_has_no_direction(self):
        n = 65
        h = header(n, 3., 3., 0.)
        g = pg.geometry(h, (n, n), (32, 32), np.ones((n, n), bool), "beam")
        x = np.where(g["r"] > 0, np.cos(g["theta"]) + 1.5, 0) * np.exp(-g["r"] / 10)
        a = rv.ring_cells(x, g, 2, 4)
        b = rv.ring_cells(np.rot90(x), g, 2, 4)
        self.assertEqual(a["valid"], 1.)
        ea, eb = (np.asarray([c[f"k8.{i}"][0] for i in range(8)]) for c in (a, b))
        self.assertTrue(any(np.allclose(np.roll(ea, k), eb, rtol=.06) for k in (2, -2)))
        grad = 1 + .02 * g["r"]
        c = rv.ring_cells(grad, g, 2, 4)
        e = np.asarray([c[f"k8.{i}"][0] for i in range(8)])
        self.assertLess(np.sum((e / e.sum()) ** 2), 1 / 8 + 1e-3)

    def test_features_ignore_labels(self):
        p, g = planes()
        q = dict(p, eC=123.)
        self.assertEqual(rv.features(p, g), rv.features(q, g))


class Harmonics(unittest.TestCase):
    n = 97

    def frame(self, pa=0.):
        h = header(self.n, 3., 3., pa)                          # circular beam, 5 px FWHM
        return h, pg.geometry(h, (self.n, self.n), (48, 48), np.ones((self.n, self.n), bool), "beam")

    def test_known_modes_order_amplitude_phase(self):
        _, g = self.frame()
        lo, hi = 4, 8
        radii, _, _ = rf.ring_plan(g, lo, hi)
        env = lambda r: np.exp(-((r - 6) / 2) ** 2)
        expect = np.dot(radii, env(radii)) / radii.sum()
        for m in (1, 2, 4, 6):
            for phi in (0., .7):
                x = env(g["r"]) * np.cos(m * g["theta"] + phi)
                f, *_ = rf.ring_profiles([x], g, lo, hi)
                mu, z = rf.coefficients(f[0, 0])
                self.assertAlmostEqual(abs(z[m - 1]) / expect, 1, delta=.01)
                self.assertAlmostEqual(np.angle(z[m - 1]), -phi, delta=.02)
                others = np.delete(np.abs(z), m - 1)
                self.assertLess(others.max(), .01 * expect)
                self.assertLess(abs(mu), .01 * expect)

    def test_fft_coefficients_equal_least_squares_fit(self):
        f = np.random.default_rng(1).normal(size=128)
        th = 2 * np.pi * np.arange(128) / 128
        basis = np.column_stack([np.ones(128)] + [g(m * th) for m in range(1, 7) for g in (np.cos, np.sin)])
        coef = np.linalg.lstsq(basis, f, rcond=None)[0]
        mu, z = rf.coefficients(f)
        self.assertAlmostEqual(mu, coef[0], 12)
        np.testing.assert_allclose(z.real, coef[1::2], atol=1e-12)
        np.testing.assert_allclose(z.imag, coef[2::2], atol=1e-12)

    def test_constant_and_beam_shaped_gaussian_have_no_directional_signal(self):
        n = 97
        h = header(n, 4., 2., 30.)                              # elliptical beam
        g = pg.geometry(h, (n, n), (48, 48), np.ones((n, n), bool), "beam")
        for x in (np.ones((n, n)), np.exp(-4 * math.log(2) * g["r"] ** 2 / 9)):
            out = rf.channel_features("t", "R", x, g)
            Q = out["t.R.Q"]
            amps = [abs(complex(out[f"t.R.r{j}.m{m}.a"], out[f"t.R.r{j}.m{m}.b"])) for j in range(rf.n_rings("R"))
                    for m in range(1, 7) if np.isfinite(out[f"t.R.r{j}.m{m}.a"])]
            self.assertLess(max(amps), rf.SAMPLING_TOL * Q)     # below the frozen near-zero tolerance

    def test_sign_identities_sign_reversal_zero_image(self):
        _, g = self.frame()
        x = np.random.default_rng(2).normal(size=(self.n, self.n))
        f, l1, _, _ = rf.ring_profiles([x], g, 2, 4)
        mu = f[0, 0].mean()
        self.assertAlmostEqual(f[0, 1].mean(), (l1[0] + mu) / 2, 12)
        self.assertAlmostEqual(f[0, 2].mean(), (l1[0] - mu) / 2, 12)
        a, b = rf.channel_features("t", "R", x, g), rf.channel_features("t", "R", -x, g)
        for k, v in a.items():
            if k.endswith((".a", ".b", ".mu")) and ".r" in k and "_pos" not in k and "_neg" not in k and np.isfinite(v):
                self.assertAlmostEqual(b[k], -v, 12)
        z = rf.channel_features("t", "R", np.zeros_like(x), g)
        self.assertEqual(z["t.R.Q"], 0.)
        self.assertEqual(z["t.R.zero"], 1.)
        self.assertEqual(z["t.R.r2.m2.a"], 0.)

    def test_joint_image_and_beam_rotation_preserves_amplitudes(self):
        n = self.n
        h1, h2 = header(n, 4., 2., 20.), header(n, 4., 2., 110.)
        g1 = pg.geometry(h1, (n, n), (48, 48), np.ones((n, n), bool), "beam")
        g2 = pg.geometry(h2, (n, n), (48, 48), np.ones((n, n), bool), "beam")
        x = np.random.default_rng(3).normal(size=(n, n))
        a = rf.channel_features("t", "R", x, g1)
        amp = lambda o, k: abs(complex(o[k + ".a"], o[k + ".b"]))
        keys = [f"t.R.r{j}.m{m}" for j in range(rf.n_rings("R")) for m in range(1, 7) if np.isfinite(a[f"t.R.r{j}.m{m}.a"])]
        for k in (1, -1):
            b = rf.channel_features("t", "R", np.rot90(x, k), g2)
            if all(math.isclose(amp(a, kk), amp(b, kk), rel_tol=1e-9, abs_tol=1e-12) for kk in keys):
                break
        else:
            self.fail("amplitudes changed under joint 90 degree rotation")

    def test_order_guard_and_sampling_check(self):
        _, g = self.frame()
        big = dict(g, smin=100.)
        self.assertEqual([rf.max_order(big, lo) for lo in (.5, 1, 2)], [1, 3, 6])
        p, gg = planes(64)
        self.assertTrue(rf.sampling_check(p, gg)["passed"])
        q = dict(p, eC=9.)
        self.assertEqual(rf.features(p, gg).keys(), rf.features(q, gg).keys())


class Recipes(unittest.TestCase):
    def setUp(self):
        self.radii = ra.load_family(ra.CONFIGS["radii"])
        self.harm = ra.load_family(ra.CONFIGS["harmonics"])

    def test_counts_settings_and_conflicts(self):
        self.assertEqual(len(self.radii["configs"]), 19)
        self.assertEqual(len(self.harm["configs"]), 16)
        for d in (self.radii, self.harm):
            for c in d["configs"]:
                self.assertIsNotNone(ra.settings(d, [c["id"]]), c["id"])
        self.assertIsNone(ra.settings(self.radii, ["C", "R-linear"]))          # R-linear requires R
        self.assertIsNone(ra.settings(self.radii, ["Cells-4", "Cells-8"]))     # alternatives of one setting
        self.assertIsNotNone(ra.settings(self.radii, ["Peaks", "R-level"]))   # same value, compatible
        self.assertIsNone(ra.settings(self.harm, ["H6", "H10"]))              # global pooling has no ring products
        self.assertIsNone(ra.settings(self.harm, ["H4", "H5"]))

    def test_selection_rule(self):
        class Stub:
            def __init__(self, eC, J):
                self.point = {c: dict(eC=eC[c], J=J[c]) for c in eC}

            def change(self, c, ref, k):
                return dict(point=self.point[c][k] / self.point[ref][k] - 1)

            def compare(self, c, ref):
                return dict(answer="Yes" if self.point[c]["eC"] < .95 * self.point[ref]["eC"] else "Inconclusive")
        ids = ["A", "C", "R-linear", "Circle", "AP", "R-level"]
        eC = {"A": 1., "C": .8, "R-linear": .9, "Circle": .85, "AP": .99, "R-level": .9}
        J = {"A": 1., "C": .95, "R-linear": .7, "Circle": .9, "AP": .8, "R-level": .99}
        total = {c: 50 for c in ids}
        pool, info = ra.select_edits(Stub(eC, J), self.radii, ids, total)
        self.assertEqual(pool[:2], ["C", "AP"])                # R-linear (best J) needs R: excluded, disclosed
        self.assertEqual(info["excluded"], ["R-linear"])
        self.assertEqual(pool[2], "Circle")                    # supported, compatible, largest reduction
        worse = {c: 1.1 for c in ids} | {"A": 1.}
        pool, info = ra.select_edits(Stub(worse, worse), self.radii, ids, total)
        self.assertEqual(len(pool), 2)
        self.assertIn("one pair", info["rule"])


class BuilderColumns(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4)
        names = list(xp.NAMES)
        X = np.abs(rng.normal(size=(30, len(names))))
        X[:, names.index("radial_fourier.beam.C.r0.m2.a")] = np.nan       # unsupported everywhere
        for k in ("radial_fourier.beam.R.r4.m1.a", "radial_fourier.beam.R.r4.m1.b", "radial_fourier.beam.R.r4.area"):
            X[:5, names.index(k)] = np.nan                                 # outer ring unavailable in some rows
        X[:3, names.index("radial_fourier.beam.R.Q")] = 0.
        X[0, names.index("radial_fourier.beam.R.r1.m1.a")] = np.nan       # unsupported coefficient, Q = 0
        X[3, names.index("radial_fourier.beam.R.Q")] = np.nan
        for r in range(rf.n_rings("R")):                                  # order 3 unsupported in every ring, row 6
            for c in "ab":
                X[6, names.index(f"radial_fourier.beam.R.r{r}.m3.{c}")] = np.nan
        tab = dict(names=names, X=X)
        base = dict(X=rng.normal(size=(30, 22)), feature_names=np.asarray([f"f{i}" for i in range(22)]),
                    mask=np.r_[np.zeros(5), np.ones(25)])
        self.b = ra.Builder(base, copy.deepcopy(base), dict(train=tab, val=copy.deepcopy(tab)))
        self.names, self.X = names, X
        self.radii = ra.load_family(ra.CONFIGS["radii"])
        self.harm = ra.load_family(ra.CONFIGS["harmonics"])

    def cols(self, d):
        tr, _ = self.b.build(d)
        return dict(zip(tr["feature_names"][22:], tr["X"][:, 22:].T))

    def test_legacy_names_contrast_and_drop(self):
        L = self.cols(dict(radii=ra.settings(self.radii, ["L"])))
        self.assertEqual(list(L), list(radial.NAMES))
        c = self.cols(dict(radii=ra.settings(self.radii, ["Circle"])))
        j = self.names.index
        np.testing.assert_array_equal(c["radial.circ.R.legacy.r1.pos_ms.contrast"],
                                      self.X[:, j("radial.circ.R.legacy.r1.pos_ms")] / self.X[:, j("radial.R.field_ms")])
        h = self.cols(dict(harmonic=ra.settings(self.harm, ["H3"])))
        self.assertNotIn("radial_fourier.beam.C.r0.m2.A", h)                # all-NaN training column dropped
        self.assertIn("radial_fourier.beam.R.r4.m1.A", h)

    def test_products_pooling_and_merge(self):
        h = self.cols(dict(harmonic=ra.settings(self.harm, ["H10"])))
        p = "radial_fourier.beam.R.r1-2.m2"
        np.testing.assert_allclose(np.hypot(h[p + ".re"], h[p + ".im"]), h[p + ".AA"], rtol=1e-12)
        g = self.cols(dict(harmonic=ra.settings(self.harm, ["H6"])))
        self.assertTrue(np.isfinite(g["radial_fourier.beam.R.pool.m1.A"]).all())   # NaN ring skipped, not propagated
        both = self.cols(dict(radii=ra.settings(self.radii, ["A"]), harmonic=ra.settings(self.harm, ["H0"])))
        self.assertEqual(list(both).count("energy.log10_s"), 1)
        q = self.cols(dict(radii=ra.settings(self.radii, ["Pooled-8"])))
        conc = q["polar_cell.beam.R.a0.k8.pos_ms.conc"]
        self.assertTrue(np.all((conc >= 1 / 8 - 1e-12) & (conc <= 1)))
        b = self.b                                             # same name, different values: refused
        b.radii = lambda s: [("x", (np.ones(30), np.ones(30)))]
        b.harmonic = lambda s: [("x", (np.zeros(30), np.ones(30)))]
        with self.assertRaises(ValueError):
            b.build(dict(radii={"any": 1}, harmonic={"any": 1}))

    def test_pooling_ignores_missing_rings(self):
        g = self.cols(dict(harmonic=ra.settings(self.harm, ["H6"])))
        j = self.names.index
        z = np.asarray([complex(self.X[1, j(f"radial_fourier.beam.R.r{r}.m1.a")], self.X[1, j(f"radial_fourier.beam.R.r{r}.m1.b")])
                        for r in range(4)])
        area = np.asarray([self.X[1, j(f"radial_fourier.beam.R.r{r}.area")] for r in range(4)])
        self.assertAlmostEqual(g["radial_fourier.beam.R.pool.m1.A"][1], abs(np.dot(area, z) / area.sum()), 12)

    def test_channel_normalization_keeps_missingness(self):
        h = self.cols(dict(harmonic=ra.settings(self.harm, ["H8"])))
        A = h["radial_fourier.beam.R.r1.m1.A_overQ"]
        self.assertTrue(np.isnan(A[0]))                       # unsupported coefficient stays missing although Q = 0
        self.assertEqual(A[1], 0.)                             # supported coefficient with Q = 0 -> 0
        self.assertTrue(np.isnan(A[3]))                        # missing Q -> missing
        self.assertTrue(np.isfinite(A[4:]).all())


    def test_orientation_keeps_both_components_missing(self):
        h = self.cols(dict(harmonic=ra.settings(self.harm, ["H8", "H9"])))
        self.assertNotIn("radial_fourier.beam.C.r0.m2.b_overQ", h)           # unsupported everywhere: dropped
        self.assertEqual(len(h), len(self.cols(dict(harmonic=ra.settings(self.harm, ["H9"])))))
        for c in ("A", "a", "b"):
            self.assertTrue(np.isnan(h[f"radial_fourier.beam.R.r1.m1.{c}_overQ"][0]))
        g = self.cols(dict(harmonic=ra.settings(self.harm, ["H6", "H9"])))
        for c in ("A", "a", "b"):                                         # order with no supported ring
            self.assertTrue(np.isnan(g[f"radial_fourier.beam.R.pool.m3.{c}"][6]), c)
            self.assertTrue(np.isfinite(g[f"radial_fourier.beam.R.pool.m3.{c}"][7]), c)


class SamplingCheck(unittest.TestCase):
    def test_fails_on_empty_aperture_missing_refinement_and_phase(self):
        p, g = planes(64)
        base = rf.features(p, g)
        self.assertTrue(rf.sampling_check(p, g, base)["passed"])
        k = "radial_fourier.beam.R.r2.m1"
        gone = dict(base, **{k + ".a": np.nan, k + ".b": np.nan})
        self.assertFalse(rf.sampling_check(p, g, gone)["passed"])           # finite at one sampling only
        z = complex(base[k + ".a"], base[k + ".b"]) * 1j                      # same amplitude, phase + 90 degrees
        turned = dict(base, **{k + ".a": z.real, k + ".b": z.imag})
        self.assertFalse(rf.sampling_check(p, g, turned)["passed"])
        small = np.zeros((64, 64), bool)
        small[30:35, 30:35] = True                                            # no complete ring at all
        g2 = dict(g, beam=pg.geometry(p["header"], (64, 64), (32, 32), small, "beam"))
        res = rf.sampling_check(dict(p, omega=small), g2)
        self.assertFalse(res["passed"])
        self.assertTrue(any("empty aperture" in f for f in res["failures"]))


class Provenance(unittest.TestCase):
    def test_hashes_cover_extractor_and_convolution(self):
        self.assertIn("scripts/features/extract_polar_features.py", xp.CODE_FILES)
        self.assertIn("scripts/clean_recovery_noise_sweep.py", xp.CODE_FILES)
        self.assertEqual(set(xp.code_sha256()), set(xp.CODE_FILES))


class PartialReport(unittest.TestCase):
    def test_report_with_only_B(self):
        import tempfile
        from pathlib import Path
        from ml import radial_ablation_report as rr
        from tests.test_fft_ablation import fake_data, fake_fit_folder
        val = fake_data(120, 6)
        val["source_ids"] = np.asarray([f"s{i % 6}" for i in range(120)])
        val["eC"] = val["y_all"]
        docs = {k: ra.load_family(v) for k, v in ra.CONFIGS.items()}
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            fake_fit_folder(out, "B", val, .3, [42], np.random.default_rng(0))
            registry = {"B": dict(stage="radii", alias_of=None, n_features=22, change="all22")}
            empty = dict(names=[], X=np.zeros((120, 0)), info=None, path=str(out / "t.npz"))
            an = rr.Lazy(out, registry, [42], val, 50, .01)
            rr.write(out, docs, registry, {"radii": ["B"]}, {}, {}, [42], val, dict(train=empty, val=empty), an)
            self.assertIn("Leaderboard", (out / "report.html").read_text())


class Gate(unittest.TestCase):
    def test_refuses_failed_sampling_check_and_stale_code(self):
        info = dict(sampling_check=dict(passed=True, sources={}))
        code = __import__("json").dumps(xp.code_sha256(), sort_keys=True)
        ok = dict(train=dict(code_sha256=code, info=info), val=dict(code_sha256=code, info=info))
        ra.check_prerequisites(ok)
        with self.assertRaises(SystemExit):
            ra.check_prerequisites(dict(ok, val=dict(code_sha256=code, info=dict(sampling_check=dict(passed=False, sources={})))))
        stale = __import__("json").dumps(dict(xp.code_sha256(), **{"scripts/features/radial.py": "0"}), sort_keys=True)
        with self.assertRaises(SystemExit):
            ra.check_prerequisites(dict(train=dict(code_sha256=stale, info=info), val=dict(code_sha256=stale, info=info)))


if __name__ == "__main__":
    unittest.main()
