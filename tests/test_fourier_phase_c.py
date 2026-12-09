"""CLEAN-model (C) phase table: same arithmetic as the residual table, ideal symmetric case, zero spectrum."""
import unittest

import numpy as np

from scripts.features import fourier, fourier_phase as fph, fourier_phase_c as fpc


def gaussian(shape, centre, sigma=(3., 3.)):
    y, x = np.indices(shape, float)
    return np.exp(-.5 * (((x - centre[0]) / sigma[0]) ** 2 + ((y - centre[1]) / sigma[1]) ** 2))


class FourierPhaseC(unittest.TestCase):
    shape = (64, 64)

    def coeffs(self, img):
        z = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(img)))     # phase origin at the centre pixel
        return z, fourier.independent_cells(z.shape)

    def test_names_are_the_residual_names_with_c_prefix(self):
        self.assertEqual(len(fpc.NAMES), len(fph.NAMES))
        self.assertTrue(all(n.startswith("ph.C.") for n in fpc.NAMES))
        self.assertEqual(fpc.INPUTS, (*fpc.AMP, *fpc.MOMENTS))
        self.assertEqual(len(fpc.AMP), 6)

    def test_same_values_as_residual_arithmetic(self):
        rng = np.random.default_rng(0)
        z, keep = self.coeffs(rng.normal(size=self.shape))
        r, c = fph.from_coefficients(z, keep), fpc.from_coefficients(z, keep)
        for n in fph.NAMES:
            np.testing.assert_equal(c["ph.C." + n[len("ph.R."):]], r[n])

    def test_centred_symmetric_source_has_unit_moments(self):
        c = (self.shape[1] // 2, self.shape[0] // 2)
        z, keep = self.coeffs(gaussian(self.shape, c))
        v = fpc.from_coefficients(z, keep)
        self.assertAlmostEqual(v["ph.C.M2"], 1., places=10)
        self.assertAlmostEqual(v["ph.C.M4"], 1., places=10)

    def test_offset_source_lowers_moments(self):
        c = (self.shape[1] // 2 + 2.5, self.shape[0] // 2)
        z, keep = self.coeffs(gaussian(self.shape, c))
        v = fpc.from_coefficients(z, keep)
        self.assertLess(v["ph.C.M2"], .99)

    def test_zero_spectrum_is_missing_and_flagged(self):
        z, keep = self.coeffs(np.zeros(self.shape))
        v = fpc.from_coefficients(z, keep)
        self.assertEqual(v["ph.C.zero"], 1.)
        self.assertTrue(all(np.isnan(v[n]) for n in fpc.INPUTS))


if __name__ == "__main__":
    unittest.main()
