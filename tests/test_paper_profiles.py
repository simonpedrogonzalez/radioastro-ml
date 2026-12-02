"""Checks for the paper-style profiles and profile PCA (docs/radial_fourier_plan.md §8)."""
import copy
import json
import math
import unittest

import numpy as np

from ml import fft_ablation as fa
from ml import multitask as mt
from ml import profile_pca as ppca
from ml import radial_ablation as ra
from scripts.features import extract_paper_profiles as xpp, extract_polar_features as xp, paper_profiles as pp
from scripts.features import polar_geometry as pg
from tests.test_radial_ablation import header

N = 97


def frame():
    h = header(N, 3., 3., 0.)                                     # circular beam, 5 px FWHM
    return pg.geometry(h, (N, N), (48, 48), np.ones((N, N), bool), "beam")


def values(C, R=None):
    g = frame()
    return pp.features(dict(C=C, R=np.zeros_like(C) if R is None else R), g), g


def col(v, ch, m, k, js):
    return np.asarray([v[f"paper.{ch}.r{j}.m{m}.{k}"] for j in js])


class Profiles(unittest.TestCase):
    def test_names_and_bins(self):
        self.assertEqual(len(pp.NAMES), len(set(pp.NAMES)))
        v, g = values(np.ones((N, N)))
        self.assertAlmostEqual(v["paper.width"], (g["r_full"] - .5) / 17)
        self.assertEqual(sum(v[f"paper.C.r{j}.valid"] for j in range(17)), 17)
        keep = [max(m for m in range(1, 6) if np.isfinite(v[f"paper.C.r{j}.m{m}.u"])) for j in range(17)]
        self.assertEqual(keep, [min(5, int(math.floor(math.pi * lo + 1e-12))) for lo in pp.edges(g["r_full"])[:-1]])

    def test_nonnegative_rings_reproduce_the_paper_ratio(self):
        g = frame()
        theta0 = .4
        v, _ = values(1 + .5 * np.cos(2 * (g["theta"] - theta0)))
        js = range(3, 17)
        for j in js:                                              # L1 = mean for nonnegative images: paper's |z|/mu
            self.assertAlmostEqual(v[f"paper.C.r{j}.L1"], v[f"paper.C.r{j}.mu"], places=12)
        np.testing.assert_allclose(col(v, "C", 2, "u", js), .5, atol=.02)
        np.testing.assert_allclose(col(v, "C", 1, "u", js), 0, atol=.02)
        np.testing.assert_allclose(col(v, "C", 2, "cos", js), math.cos(2 * theta0), atol=.03)
        np.testing.assert_allclose(col(v, "C", 2, "sin", js), math.sin(2 * theta0), atol=.03)
        self.assertTrue((col(v, "C", 2, "ok", js) == 1).all())

    def test_signed_zero_mean_ring_stays_defined(self):
        g = frame()
        v, _ = values(np.cos(3 * g["theta"]))
        js = range(3, 17)
        mu, L1 = np.asarray([v[f"paper.C.r{j}.mu"] for j in js]), np.asarray([v[f"paper.C.r{j}.L1"] for j in js])
        self.assertLess(np.abs(mu).max(), .02)                    # the paper's mean denominator would explode
        np.testing.assert_allclose(L1, 2 / math.pi, atol=.02)
        np.testing.assert_allclose(col(v, "C", 3, "u", js), math.pi / 2, atol=.04)

    def test_amplitude_bound_on_signed_noise(self):
        rng = np.random.default_rng(1)
        v, _ = values(rng.normal(size=(N, N)), rng.normal(size=(N, N)))
        u = np.asarray([v[n] for n in pp.NAMES if n.endswith(".u")])
        self.assertTrue(np.nanmin(u) >= 0 and np.nanmax(u) <= 2)
        flat = rng.normal(size=(N, N)) * 0 + np.where(frame()["theta"] < 1e-3, 1., 0.)   # spike on one ray
        v, _ = values(flat)
        self.assertLessEqual(np.nanmax([v[n] for n in pp.NAMES if n.endswith(".u")]), 2)

    def test_zero_image(self):
        v, _ = values(np.zeros((N, N)))
        self.assertEqual((v["paper.C.Q"], v["paper.C.zero"]), (0., 1.))
        self.assertEqual(v["paper.C.r5.L1"], 0.)
        self.assertEqual(v["paper.C.r5.m2.u"], 0.)
        self.assertTrue(np.isnan(v["paper.C.r5.m2.cos"]) and v["paper.C.r5.m2.ok"] == 0.)
        self.assertTrue(np.isnan(v["paper.C.r0.m2.u"]) and np.isnan(v["paper.C.r0.m2.ok"]))   # unsupported order

    def test_phase_wrap_is_continuous(self):
        g = frame()
        js = range(3, 17)
        out = []
        for psi in (math.pi - .01, -math.pi + .01):
            v, _ = values(1 + .5 * np.cos(g["theta"] - psi))
            out.append(np.column_stack([col(v, "C", 1, "cos", js), col(v, "C", 1, "sin", js)]))
        self.assertLess(np.abs(out[0] - out[1]).max(), .05)       # atan2 itself jumps by ~2 pi

    def test_phase_varies_across_radius(self):
        g = frame()
        v, _ = values(1 + .5 * np.cos(2 * g["theta"] - .4 * g["r"]))
        e = pp.edges(g["r_full"])
        js = list(range(3, 16))
        psi = np.arctan2(col(v, "C", 2, "sin", js), col(v, "C", 2, "cos", js))
        expect = .4 * (e[js] + e[np.asarray(js) + 1]) / 2
        np.testing.assert_allclose(np.angle(np.exp(1j * (psi - expect))), 0, atol=.06)

    def test_weak_phase_floor(self):
        g = frame()
        for amp, ok in ((.001, 0.), (.5, 1.)):
            v, _ = values(np.ones((N, N)), 1 + amp * np.cos(g["theta"]))
            self.assertEqual(v["paper.R.r8.m1.ok"], ok)
            self.assertEqual(np.isnan(v["paper.R.r8.m1.cos"]), not ok)
            self.assertAlmostEqual(v["paper.R.r8.m1.u"], amp, delta=.01)

    def test_faint_ring_is_not_a_feature(self):
        g = frame()
        core = np.exp(-g["r"] ** 2 / .5)                                     # compact model, Q set by the core
        e = pp.edges(g["r_full"])
        ring = (g["r"] >= e[12]) & (g["r"] < e[13])
        for scale, faint in ((2e-18, True), (1e-3, False)):
            C = np.where(ring, scale * (1 + .7 * np.cos(2 * g["theta"])), core)
            v, _ = values(C)
            self.assertGreater(v["paper.C.r12.L1"], 0)                       # the control keeps the brightness
            if faint:
                self.assertLess(v["paper.C.r12.L1"], pp.RING_FLOOR * v["paper.C.Q"])
                self.assertEqual(v["paper.C.r12.m2.u"], 0.)
                self.assertEqual(v["paper.C.r12.m2.ok"], 0.)
                self.assertTrue(np.isnan(v["paper.C.r12.m2.cos"]))
            else:                                                            # weak relative to Q, phase still kept
                t = np.linspace(0, 2 * math.pi, 4096, endpoint=False)
                self.assertAlmostEqual(v["paper.C.r12.m2.u"], .7 / np.abs(1 + .7 * np.cos(2 * t)).mean(), delta=.02)
                self.assertLess(v["paper.C.r12.m2.u"] * v["paper.C.r12.L1"], pp.PHASE_FLOOR * v["paper.C.Q"])
                self.assertEqual(v["paper.C.r12.m2.ok"], 1.)

    def test_faint_ring_is_stable_under_round_off(self):
        g = frame()
        core = np.exp(-g["r"] ** 2 / .5)
        far = g["r"] > pp.edges(g["r_full"])[10]
        rng = np.random.default_rng(0)
        a, b = (values(np.where(far, 1e-18 * rng.normal(size=(N, N)), core))[0] for _ in range(2))
        for j in range(10, pp.N_BINS):
            for m in range(1, pp.ORDERS + 1):
                if np.isfinite(a[f"paper.C.r{j}.m{m}.u"]):
                    self.assertEqual(a[f"paper.C.r{j}.m{m}.u"], b[f"paper.C.r{j}.m{m}.u"])

    def test_preview_ring_levels_small_aperture(self):
        levels = xpp.ring_levels([1, 2, 4, 8, 16, None], 9.52)
        self.assertEqual(levels, [1., 2., 4., 8., 9.52])
        self.assertEqual(xpp.ring_levels([1, 2, 4], 4.), [1., 2., 4.])
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        g = frame()
        fig, ax = plt.subplots()
        ax.contour(g["r"], levels=xpp.ring_levels([1, 2, 16], g["r_full"]))
        plt.close(fig)

    def test_sampling_check_on_the_17_bin_grid(self):
        g = frame()
        smooth = np.exp(-(g["r"] / 3) ** 2) * (1 + .3 * np.cos(2 * g["theta"]))
        self.assertTrue(pp.sampling_check(dict(C=smooth, R=smooth[::-1]), g)["passed"])
        empty = dict(g, r_full=.4)
        res = pp.sampling_check(dict(C=smooth, R=smooth), empty)
        self.assertFalse(res["passed"])
        self.assertIn("empty aperture", res["failures"][0])

    def test_reconstruction_matches_the_image(self):
        g = frame()
        x = 1 + .5 * np.cos(2 * (g["theta"] - .4))
        v, _ = values(x)
        rec = pp.reconstruct(v, g, "C")
        inner = np.isfinite(rec) & (g["r"] > 2)
        self.assertLess(np.abs(rec - x)[inner].max(), .05)

    def test_provenance_hashes_cover_the_new_and_shared_code(self):
        self.assertIn("scripts/features/paper_profiles.py", xpp.CODE_FILES)
        self.assertIn("scripts/features/radial_fourier.py", xpp.CODE_FILES)
        self.assertNotIn("scripts/features/paper_profiles.py", xp.CODE_FILES)   # polar tables stay valid


class GroupPCA(unittest.TestCase):
    def data(self, n=40, seed=0):
        rng = np.random.default_rng(seed)
        latent = rng.normal(size=(n, 2))
        prof = latent @ rng.normal(size=(2, 6))                          # rank 2 group
        X = np.column_stack([rng.normal(size=(n, 2)), prof, np.full(n, np.nan), rng.normal(size=n)])
        return X, [("g", [2, 3, 4, 5, 6, 7, 8])]

    def test_components_rank_and_missing_columns(self):
        X, groups = self.data()
        b = ppca.GroupPCA(groups).fit(X)
        s = b.summary()[0]
        self.assertEqual((s["dropped_all_missing"], s["rank"], s["components"]), (1, 2, 2))
        self.assertAlmostEqual(s["retained_variance"], 1, places=12)
        Z = b.transform(X)
        self.assertEqual(Z.shape, (40, 3 + 2))                             # 3 passed-through + 2 scores
        np.testing.assert_array_equal(Z[:, :3], X[:, [0, 1, 9]])
        self.assertEqual(list(b.names([f"c{i}" for i in range(10)])), ["c0", "c1", "c9", "g.pc1", "g.pc2"])
        self.assertEqual(ppca.GroupPCA(groups).fit(X[:2]).summary()[0]["components"], 1)   # n_rows - 1 cap

    def test_train_only_imputation_and_row_independence(self):
        X, groups = self.data()
        b = ppca.GroupPCA(groups).fit(X)
        V = copy.deepcopy(X[:5])
        V[0, 3] = np.nan
        Z = b.transform(V)
        filled = V.copy()
        filled[0, 3] = np.nanmedian(X[:, 3])                              # the TRAINING median
        np.testing.assert_allclose(Z, b.transform(filled))
        np.testing.assert_allclose(b.transform(V[1:3]), Z[1:3])           # rows are transformed independently
        b2 = ppca.GroupPCA(groups).fit(X)
        np.testing.assert_array_equal(b.bases[0]["V"], b2.bases[0]["V"])  # deterministic, sign fixed
        self.assertTrue((b.bases[0]["V"][np.arange(2), np.abs(b.bases[0]["V"]).argmax(1)] > 0).all())

    def test_groups_must_not_overlap(self):
        with self.assertRaises(ValueError):
            ppca.GroupPCA([("a", [0, 1]), ("b", [1, 2])])


class FoldLocal(unittest.TestCase):
    """The PCA fit path: OOF bases are fitted on fold-training rows only; with no PCA columns it reproduces
    multitask.expert_stage exactly."""

    @classmethod
    def setUpClass(cls):
        d = mt.load_split("runs/dataset-v2-matched-smoke-20261105", "train", "combined8", dirty=True)
        d["source_ids"] = np.asarray([f"s{i % 5}" for i in range(len(d["X"]))])
        rng = np.random.default_rng(0)
        d["X"] = np.column_stack([d["X"], rng.normal(size=(len(d["X"]), 2)) @ rng.normal(size=(2, 5))])
        cls.d = d
        p = dict(learning_rate=.1, max_depth=2, n_estimators=5)
        n_out = len(mt.outputs(True))
        cls.fitted = {"xgb_independent": dict(params=[p] * n_out), "xgb_shared": dict(params=p)}

    def finish(self, tr):
        out = {}
        for name, shared in (("xgb_independent", False), ("xgb_shared", True)):
            sc = mt.scales(tr)
            out[name] = dict(self.fitted[name], model=mt.fit_xgb(tr["X"], tr, self.fitted[name]["params"], sc,
                                                                  shared=shared, jobs=1), scale=sc)
        return out

    def test_no_groups_equals_expert_stage(self):
        d = self.d
        fitted = self.finish(d)
        a = mt.expert_stage(d, d, fitted, 1)
        b = ppca.fold_local_stage(d, d, d, fitted, 1, [], [])
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x["X"] if isinstance(x, dict) else x, y["X"] if isinstance(y, dict) else y)

    def test_fold_bases_use_fold_training_rows_only(self):
        d = dict(self.d, pca_groups=[("g", list(range(8, 13)))])
        full, raw, tr, va = ppca.transformed(d, d, d["pca_groups"])
        self.assertEqual(tr["X"].shape[1], 8 + 2)                         # rank-2 group -> 2 scores
        fitted = self.finish(tr)
        sizes, record = [], []
        original = ppca.GroupPCA.fit

        def spy(self_, X):
            sizes.append(len(X))
            return original(self_, X)
        ppca.GroupPCA.fit = spy
        try:
            st, sv, oof = ppca.fold_local_stage(raw, tr, va, fitted, 1, d["pca_groups"], record)
        finally:
            ppca.GroupPCA.fit = original
        from sklearn.model_selection import GroupKFold
        folds = list(GroupKFold(n_splits=3).split(d["X"], groups=d["source_ids"]))
        self.assertEqual(sizes, [len(a) for a, _ in folds])
        self.assertEqual(len(record), 3)
        self.assertTrue(np.isfinite(oof).all())
        np.testing.assert_array_equal(st["X"][:, :10], tr["X"])            # MLP sees the full-train basis


class Driver(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        n = 30
        polar = dict(names=list(xp.NAMES), X=np.abs(rng.normal(size=(n, len(xp.NAMES)))))
        X = rng.normal(size=(n, len(pp.NAMES)))
        names = list(pp.NAMES)
        for m in range(2, pp.ORDERS + 1):                                  # unsupported orders in the inner bin
            for ch in pp.CHANNELS:
                for k in ("u", "cos", "sin", "ok"):
                    X[:, names.index(f"paper.{ch}.r0.m{m}.{k}")] = np.nan
        paper = dict(names=names, X=X, code_sha256=json.dumps({"x": 1}))
        base = dict(X=rng.normal(size=(n, 22)), feature_names=np.asarray([f"f{i}" for i in range(22)]),
                    mask=np.r_[np.zeros(5), np.ones(n - 5)])
        self.b = ra.Builder(base, copy.deepcopy(base), dict(train=polar, val=copy.deepcopy(polar)),
                            paper=dict(train=paper, val=copy.deepcopy(paper)))
        self.paper = dict(train=paper, val=paper)

    def test_arms_columns_groups_and_hash(self):
        built = {a: self.b.build(dict(paper=dict(arm=a))) for a in ("P0", "raw", "amp", "paper")}
        names = {a: list(tr["feature_names"][22:]) for a, (tr, _) in built.items()}
        self.assertEqual(names["P0"], ["energy.log10_s"] + pp.controls())
        self.assertFalse(any(n.endswith((".u", ".cos", ".sin", ".ok")) for n in names["P0"]))
        for a in ("raw", "amp", "paper"):                                   # same phase flags in all three arms
            self.assertEqual([n for n in names[a] if n.endswith(".ok")], [n for n in pp.phase_flags() if n in names[a]])
            self.assertTrue(any(n.endswith(".ok") for n in names[a]))
        self.assertFalse(any(n.endswith((".cos", ".sin")) for n in names["amp"]))
        self.assertNotIn("pca_groups", built["raw"][0])
        g_amp, g_pap = built["amp"][0]["pca_groups"], built["paper"][0]["pca_groups"]
        self.assertEqual(len(g_amp), 10)
        self.assertEqual(len(g_pap), 20)
        self.assertEqual(len(g_pap[0][1]), 17)                              # C m1 amplitude: all 17 bins
        self.assertEqual(len([g for g in g_pap if g[0] == "paper.C.m2.amp"][0][1]), 16)   # bin 0 unsupported: dropped
        tr_raw, va_raw = built["raw"]
        tr_pap, va_pap = built["paper"]
        np.testing.assert_array_equal(tr_raw["X"], tr_pap["X"])            # identical raw matrices ...
        self.assertNotEqual(fa.matrix_hash(tr_raw, va_raw), fa.matrix_hash(tr_pap, va_pap))   # ... never aliased
        self.assertLess(tr_pap["n_model_inputs"], tr_pap["X"].shape[1])
        for tr, va in (built["amp"], built["paper"]):
            self.assertEqual(tr["n_model_inputs"], ppca.transformed(tr, va, tr["pca_groups"])[2]["X"].shape[1])

    def test_input_count_uses_the_fitted_rank(self):
        names = list(pp.NAMES)
        for ch in pp.CHANNELS:                                              # rank-1 and rank-0 amplitude profiles
            for j in range(pp.N_BINS):
                self.paper["train"]["X"][:, names.index(f"paper.{ch}.r{j}.m1.u")] = np.arange(30) * (j + 1)
                self.paper["train"]["X"][:, names.index(f"paper.{ch}.r{j}.m3.u")] = .5
        tr, va = self.b.build(dict(paper=dict(arm="amp")))
        fitted = ppca.transformed(tr, va, tr["pca_groups"])[2]["X"].shape[1]
        cap = tr["X"].shape[1] - sum(len(i) for _, i in tr["pca_groups"]) + 3 * len(tr["pca_groups"])
        self.assertEqual(tr["n_model_inputs"], fitted)
        self.assertEqual(cap - fitted, 2 * (2 + 3))                         # m1: 1 PC not 3; m3: 0 PCs not 3
        with self.assertRaises(ValueError):
            ppca.fit_set(dict(tr, n_model_inputs=cap), va, None, [42], 1)

    def test_definitions_and_alternative_rule(self):
        d = ra.paper_definition("paper", self.paper)
        self.assertEqual(d["pca"]["code"], ppca.code_hash())
        self.assertNotIn("pca", ra.paper_definition("raw", self.paper))

        class Stub:
            def __init__(self, eC, J):
                self.point = {c: dict(eC=eC[c], J=J[c]) for c in eC}
        total = {"P17-raw": 600, "P17-amp": 300, "P17-paper": 330}
        alt, _ = ra.paper_alternative(Stub({"P17-raw": .9, "P17-amp": .95, "P17-paper": 1}, {c: 1 for c in total}), total)
        self.assertEqual(alt, "P17-raw")                                    # lower eC wins
        alt, _ = ra.paper_alternative(Stub({c: 1 for c in total}, {"P17-raw": .9, "P17-amp": .9, "P17-paper": 1}), total)
        self.assertEqual(alt, "P17-amp")                                    # no eC gain; J tie -> fewer inputs
        alt, why = ra.paper_alternative(Stub({c: 1 for c in total}, {c: 1 for c in total}), total)
        self.assertIsNone(alt)
        self.assertIn("skipped", why)

    def test_config_comparisons_name_known_ids(self):
        doc = ra.load_family(ra.CONFIGS["harmonics"])["paper"]
        ids = {c["id"] for c in doc["configs"]}
        self.assertEqual(ids, {"P0", "P17-raw", "P17-amp", "P17-paper"})
        for c in doc["comparisons"]:
            self.assertIn(c["candidate"], ids)
            self.assertTrue(c["vs"] in ids or c["vs"] in ("H3", "AP"))
        self.assertEqual(doc["complete_model"]["mandatory"], ["P0", "P17-paper"])


def sidecar(version, faint=True):
    """Minimal extraction sidecar as written by extract_paper_profiles (faint_rings only from version 2 on)."""
    info = dict(feature_version=version, rows=85, bin_width_quantiles=dict(min=1., median=1.02, max=1.1),
                sampling_check=dict(passed=True, sources=dict(s0=dict(passed=True, worst_fraction_of_tolerance=.015))),
                phase={"C.m1": dict(supported_cells=1445, kept=200, suppressed=1245, u_max=1.2)})
    if faint:
        info["faint_rings"] = dict(C=dict(available=1445, faint=1122, floor_fraction_of_Q=pp.RING_FLOOR),
                                   R=dict(available=1445, faint=0, floor_fraction_of_Q=pp.RING_FLOOR))
    return info


class Report(unittest.TestCase):
    """Report §7 states the rules of the version the tables were extracted with (ml/radial_ablation_report.py)."""

    def section(self, train, val, stages=None):
        from ml import radial_ablation_report as rr
        pi = dict(comparisons=[], selection=None, pca={}, figure=False,
                  tables=None if train is val is None else dict(train=train, val=val))
        return rr.paper_section(pi, None, {}, {"paper": ["P0"]} if stages is None else stages)

    def test_version_2_rules_and_faint_counts(self):
        h = self.section(sidecar(2), sidecar(2))
        self.assertIn("Feature version 2", h)
        self.assertIn("at most one millionth of the channel RMS", h)
        self.assertIn("|z| &gt; 0.05 L1", h)
        self.assertIn("5% of that ring's mean absolute brightness", h)
        self.assertIn("Not kept (faint ring, or u ≤ 0.05)", h)
        self.assertIn("<td class=''>1122 (78%)</td>", h)
        self.assertIn("L1 ≤ 1e-06 Q", h)
        self.assertNotIn("Phase kept (|z| &gt; 5% Q)", h)
        for why in ("<b>geometry</b>", "<b>faint ring</b>", "<b>weak harmonic</b>", "not statistically calibrated"):
            self.assertIn(why, h)

    def test_version_1_keeps_its_original_rule(self):
        h = self.section(sidecar(1, faint=False), sidecar(1, faint=False))
        self.assertIn("Feature version 1", h)
        self.assertIn("exceeds 5% of the channel RMS: |z| &gt; 0.05 Q", h)
        self.assertIn("no faint-ring cutoff", h)
        self.assertIn("Phase kept (|z| &gt; 5% Q)", h)
        self.assertNotIn("one millionth", h)
        self.assertNotIn("Faint rings (", h)

    def test_mismatched_versions_are_not_merged(self):
        h = self.section(sidecar(1, faint=False), sidecar(2))
        self.assertIn("different feature versions", h)
        self.assertIn("<li>train: <b>Feature version 1:</b>", h)
        self.assertIn("<li>val: <b>Feature version 2:</b>", h)

    def test_missing_diagnostics_and_partial_tables(self):
        info = sidecar(2, faint=False)
        del info["phase"]
        h = self.section(info, None)                              # no validation sidecar, no faint/phase counts
        self.assertIn("Feature version 2", h)
        self.assertIn("(train table)", h)
        self.assertNotIn("Faint rings (", h)
        h = self.section(None, None)                              # paper stage registered, no tables at all
        self.assertIn("feature version not recorded", h)
        h = self.section(None, None, stages={})
        self.assertIn("Not run", h)

    def test_full_report_renders_the_paper_section(self):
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
            paper = {s: dict(info=sidecar(2), path=str(out / f"paper_{s}.npz")) for s in ("train", "val")}
            an = rr.Lazy(out, registry, [42], val, 50, .01)
            rr.write(out, docs, registry, {"radii": ["B"]}, {}, {}, [42], val, dict(train=empty, val=empty), an,
                     paper=paper)
            h = (out / "report.html").read_text()
        self.assertIn("Feature version 2", h)
        self.assertIn("<td class=''>1122 (78%)</td>", h)
        self.assertNotIn("5% of the channel Q", h)


def cause_table(floor=pp.RING_FLOOR):
    """One row, channel C order 1: bin 0 kept, bin 1 faint, bin 2 weak, bin 3 unavailable; R order 1: bin 0 weak.
    Returns the loaded-table dict and a matching sidecar."""
    col = {n: j for j, n in enumerate(pp.NAMES)}
    x = np.full(len(pp.NAMES), np.nan)
    for ch in pp.CHANNELS:
        x[col[f"paper.{ch}.Q"]] = 1.
    for ch, j, L1, u, ok in (("C", 0, 1., .5, 1.), ("C", 1, 1e-9, 0., 0.), ("C", 2, 1., .01, 0.), ("C", 3, np.nan, np.nan, 0.),
                             ("R", 0, 1., .02, 0.)):
        x[col[f"paper.{ch}.r{j}.L1"]], x[col[f"paper.{ch}.r{j}.m1.u"]], x[col[f"paper.{ch}.r{j}.m1.ok"]] = L1, u, ok
    info = sidecar(2)
    info["faint_rings"] = {ch: dict(available=1, faint=0, floor_fraction_of_Q=floor) for ch in pp.CHANNELS}
    info["phase"] = {"C.m1": dict(supported_cells=3, kept=1, suppressed=2, u_max=.5),
                     "R.m1": dict(supported_cells=1, kept=0, suppressed=1, u_max=.02)}
    return dict(names=list(pp.NAMES), X=x[None], info=info, feature_version=2), info


class PhaseCauses(unittest.TestCase):
    """Version-2 phase suppression split by cause from the loaded table (ml/radial_ablation_report.phase_causes)."""

    def test_partition_and_sidecar_totals(self):
        from ml import radial_ablation_report as rr
        table, info = cause_table()
        c = rr.phase_causes(table, info)
        self.assertEqual(c["C.m1"], dict(supported=3, faint=1, weak=1, kept=1))   # unavailable bin 3 excluded
        self.assertEqual(c["R.m1"], dict(supported=1, faint=0, weak=1, kept=0))
        self.assertEqual(c["C.m2"], dict(supported=0, faint=0, weak=0, kept=0))   # no supported cells
        info["phase"]["C.m1"]["kept"] = 2                                         # sidecar from other rows
        with self.assertRaises(ValueError):
            rr.phase_causes(table, info)

    def test_faint_ring_with_kept_phase_is_rejected(self):
        from ml import radial_ablation_report as rr
        table, info = cause_table()
        col = {n: j for j, n in enumerate(pp.NAMES)}
        table["X"][0, col["paper.C.r1.m1.ok"]] = 1.
        del info["phase"]
        with self.assertRaises(ValueError):
            rr.phase_causes(table, info)

    def test_rendered_breakdown_and_fallback(self):
        from ml import radial_ablation_report as rr
        table, info = cause_table()
        render = lambda t: rr.paper_section(dict(comparisons=[], selection=None, pca={}, figure=False,
                                                 tables=dict(train=rr.paper_table_info(t), val=None)), None, {}, {"paper": ["P0"]})
        h = render(table)
        self.assertIn("Omitted: faint ring", h)
        self.assertIn("<td class='l'>C.m1</td><td class=''>3</td><td class=''>1 (33%)</td><td class=''>1 (33%)</td>"
                      "<td class=''>1 (33%)</td>", h)
        del info["faint_rings"]                                                   # no recorded floor
        h = render(table)
        self.assertNotIn("Omitted: faint ring", h)
        self.assertIn("breakdown is unavailable", h)
        self.assertIn("Not kept (faint ring, or u ≤ 0.05)", h)
        v1 = dict(info=sidecar(1, faint=False), feature_version=1, names=table["names"], X=table["X"])
        h = render(v1)                                                            # version 1: no breakdown, own rule
        self.assertIn("Phase kept (|z| &gt; 5% Q)", h)
        self.assertNotIn("breakdown", h)


class LoadPaper(unittest.TestCase):
    """load_paper: the NPZ's feature version is authoritative and its sidecar must come from the same extraction."""

    def write(self, tmp, side_version=pp.FEATURE_VERSION, side_code=None):
        from pathlib import Path
        from scripts.features.extract import file_sha256
        tmp = Path(tmp)
        np.savez(tmp / "train.npz", x=np.zeros(1))
        (tmp / "plan.json").write_text("{}")
        code = xpp.code_sha256()
        np.savez(tmp / "paper_train.npz", case_ids=np.asarray(["a", "b"]), row_ids=np.asarray(["ra", "rb"]),
                 names=np.asarray(pp.NAMES), X=np.zeros((2, len(pp.NAMES))),
                 split_npz_sha256=np.asarray(file_sha256(tmp / "train.npz")),
                 plan_sha256=np.asarray(file_sha256(tmp / "plan.json")),
                 code_sha256=np.asarray(json.dumps(code, sort_keys=True)), feature_version=np.asarray(pp.FEATURE_VERSION))
        if side_version is not None:
            info = sidecar(side_version)
            info["code_sha256"] = code if side_code is None else side_code
            (tmp / "paper_train.npz.json").write_text(json.dumps(info))
        return tmp / "paper_train.npz", tmp, dict(case_ids=np.asarray(["b", "a"]), row_ids=np.asarray(["rb", "ra"]))

    def test_matching_sidecar_and_authoritative_version(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            t = ra.load_paper(*self.write(tmp), "train")
        self.assertEqual(t["feature_version"], pp.FEATURE_VERSION)
        self.assertEqual(t["info"]["feature_version"], pp.FEATURE_VERSION)

    def test_stale_sidecar_is_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "sidecar feature version 1"):
                ra.load_paper(*self.write(tmp, side_version=1), "train")       # v2 table + old v1 sidecar
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "sidecar code hashes"):
                ra.load_paper(*self.write(tmp, side_code={"scripts/features/paper_profiles.py": "old"}), "train")

    def test_missing_sidecar_keeps_npz_version_for_the_report(self):
        import tempfile
        from ml import radial_ablation_report as rr
        with tempfile.TemporaryDirectory() as tmp:
            t = ra.load_paper(*self.write(tmp, side_version=None), "train")
        self.assertIsNone(t["info"])
        self.assertTrue(any("sidecar .json missing" in p for p in ra.paper_problems(dict(train=t, val=t))))
        info = rr.paper_table_info(t)
        self.assertEqual(info["feature_version"], pp.FEATURE_VERSION)
        self.assertIsNone(info["phase_causes"])
        self.assertIn(f"Feature version {pp.FEATURE_VERSION}:", rr.paper_rules(dict(train=info, val=info)))


if __name__ == "__main__":
    unittest.main()
