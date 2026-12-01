import tempfile
import unittest
from pathlib import Path

from scripts import source_identity as si


def _ms(root, sid):
    ms = Path(root) / sid / sid / f"{sid}.ms"
    ms.mkdir(parents=True)
    return ms


class SourceIdentityTest(unittest.TestCase):
    def test_parse_sexagesimal(self):
        self.assertAlmostEqual(si.parse_ra("05h03m21.197177s"), 75.83832157, places=7)
        self.assertAlmostEqual(si.parse_dec("02d03'04.676380\""), 2.05129899, places=7)
        self.assertAlmostEqual(si.parse_dec("-26d12'00.0\""), -26.2, places=9)
        self.assertAlmostEqual(si.parse_dec("-00d30'00\""), -0.5, places=9)
        with self.assertRaises(ValueError):
            si.parse_ra("5:03:21")

    def test_catalog_positions(self):
        cat = si.load_catalog()
        # same position as the fetcher's field check for this source (extraction_metadata.json)
        self.assertLess(si.separation_arcsec(*cat["0503+020"], 75.8383215709892, 2.0512989946791036), 0.01)

    def test_separation(self):
        self.assertAlmostEqual(si.separation_arcsec(10, 0, 10, 1), 3600, places=6)
        self.assertAlmostEqual(si.separation_arcsec(359.999, 0, 0.001, 0), 7.2, places=4)

    def test_check_sources(self):
        cat = {"A": (10.0, 20.0), "B": (40.0, -5.0), "C": (100.0, 0.0)}
        fields = {
            "A": [("JA", 10.0 + 1 / 3600, 20.0)],          # 0.94 arcsec: correct
            "B": [("JC", 100.0, 0.0)],                    # another catalog calibrator
            "C": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            for sid in fields:
                _ms(tmp, sid)
            res = {r["id"]: r for r in si.check_sources(
                ["A", "B", "C", "D", "X"], tmp, catalog={**cat, "D": (0, 0)},
                reader=lambda ms: fields[ms.name[:-3]])}
        self.assertTrue(res["A"]["ok"])
        self.assertFalse(res["B"]["ok"])
        self.assertEqual(res["B"]["nearest"][0], "C")
        self.assertIn("no fields", res["C"]["reason"])
        self.assertIn("no MS", res["D"]["reason"])
        self.assertIn("not in calibrator catalog", res["X"]["reason"])

    def test_require_identities_raises_on_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            _ms(tmp, "A")
            with self.assertRaises(SystemExit):
                si.require_identities(["A"], tmp, catalog={"A": (0, 0), "B": (5, 5)},
                                      reader=lambda ms: [("JB", 5, 5)])
            ok = si.require_identities(["A"], tmp, catalog={"A": (0, 0)},
                                       reader=lambda ms: [("JA", 0, 0)])
        self.assertTrue(ok[0]["ok"])


if __name__ == "__main__":
    unittest.main()
