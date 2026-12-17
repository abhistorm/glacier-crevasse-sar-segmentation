import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import filters
from src.scene import generate_dataset, generate_scene


class TestFilters(unittest.TestCase):
    def test_convolve_identity(self):
        img = np.arange(25.0).reshape(5, 5)
        k = np.zeros((3, 3)); k[1, 1] = 1.0
        np.testing.assert_allclose(filters.convolve2d(img, k), img)

    def test_convolve_fft_path_matches_direct(self):
        rng = np.random.default_rng(0)
        img = rng.standard_normal((24, 22))
        k = rng.standard_normal((11, 9))   # > 81 elements -> FFT path
        kh, kw = k.shape
        padded = np.pad(img, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="reflect")
        flipped = k[::-1, ::-1]
        direct = np.zeros_like(img)
        for i in range(kh):
            for j in range(kw):
                direct += flipped[i, j] * padded[i:i + 24, j:j + 22]
        np.testing.assert_allclose(filters.convolve2d(img, k), direct, atol=1e-9)

    def test_box_filter_constant(self):
        img = np.full((10, 12), 3.5)
        np.testing.assert_allclose(filters.box_filter(img, 5), 3.5)

    def test_box_filter_rejects_even(self):
        with self.assertRaises(ValueError):
            filters.box_filter(np.zeros((5, 5)), 4)

    def test_local_std_zero_on_constant(self):
        mean, std = filters.local_mean_std(np.full((9, 9), 2.0), 5)
        np.testing.assert_allclose(std, 0.0)
        np.testing.assert_allclose(mean, 2.0)

    def test_gaussian_kernel_normalised(self):
        self.assertAlmostEqual(filters.gaussian_kernel(1.7).sum(), 1.0, places=12)

    def test_gaussian_blur_preserves_constant(self):
        np.testing.assert_allclose(filters.gaussian_blur(np.full((15, 15), 4.0), 2.0), 4.0)

    def test_median_removes_impulse(self):
        img = np.zeros((7, 7)); img[3, 3] = 100.0
        self.assertEqual(filters.median_filter(img, 3)[3, 3], 0.0)

    def test_lee_reduces_speckle_variance(self):
        rng = np.random.default_rng(1)
        speckled = 0.6 * rng.gamma(shape=4.0, scale=0.25, size=(64, 64))
        filtered = filters.lee_filter(speckled, size=5, looks=4.0)
        self.assertLess(filtered.var(), speckled.var())
        self.assertAlmostEqual(filtered.mean(), speckled.mean(), delta=0.05)

    def test_sobel_step_edge(self):
        img = np.zeros((9, 9)); img[:, 5:] = 1.0
        gx, gy = filters.sobel_gradients(img)
        self.assertGreater(np.abs(gx[:, 4]).max(), 0.1)
        np.testing.assert_allclose(gy, 0.0, atol=1e-12)

    def test_grey_morphology_ordering(self):
        rng = np.random.default_rng(2)
        img = rng.random((20, 20))
        self.assertTrue(np.all(filters.grey_erode(img) <= img + 1e-12))
        self.assertTrue(np.all(filters.grey_dilate(img) >= img - 1e-12))
        self.assertTrue(np.all(filters.grey_opening(img) <= img + 1e-12))
        self.assertTrue(np.all(filters.grey_closing(img) >= img - 1e-12))

    def test_blackhat_responds_to_dark_spot(self):
        img = np.ones((15, 15)); img[7, 7] = 0.1
        bh = filters.blackhat(img, size=5)
        self.assertGreater(bh[7, 7], 0.5)
        self.assertAlmostEqual(bh[0, 0], 0.0, places=9)


class TestScene(unittest.TestCase):
    def test_shapes_and_dtypes(self):
        s = generate_scene(42, size=64)
        self.assertEqual(s.intensity.shape, (64, 64))
        self.assertEqual(s.crevasse_mask.dtype, bool)
        self.assertTrue(np.all(s.intensity > 0))

    def test_deterministic(self):
        a, b = generate_scene(7), generate_scene(7)
        np.testing.assert_array_equal(a.intensity, b.intensity)
        np.testing.assert_array_equal(a.crevasse_mask, b.crevasse_mask)

    def test_different_seeds_differ(self):
        a, b = generate_scene(7), generate_scene(8)
        self.assertFalse(np.array_equal(a.crevasse_mask, b.crevasse_mask))

    def test_crevasse_fraction_reasonable(self):
        scenes = generate_dataset(range(3000, 3016))
        fracs = [s.crevasse_fraction for s in scenes]
        self.assertTrue(all(0.01 < f < 0.20 for f in fracs))
        self.assertTrue(0.02 < float(np.mean(fracs)) < 0.15)

    def test_masks_disjoint_from_crevasse(self):
        s = generate_scene(11)
        self.assertFalse(np.any(s.pond_mask & s.crevasse_mask))
        self.assertFalse(np.any(s.debris_mask & s.crevasse_mask))

    def test_crevasses_darker_than_ice_on_clean(self):
        s = generate_scene(13)
        ice = ~s.crevasse_mask & ~s.pond_mask & ~s.debris_mask
        self.assertLess(s.clean[s.crevasse_mask].mean(), s.clean[ice].mean())

    def test_speckle_mean_near_clean(self):
        s = generate_scene(17, looks=4.0)
        self.assertAlmostEqual(float(s.intensity.mean()), float(s.clean.mean()),
                               delta=0.15 * float(s.clean.mean()))

    def test_more_looks_less_speckle(self):
        lo = generate_scene(19, looks=1.0)
        hi = generate_scene(19, looks=16.0)
        # Same geometry/clean image, less multiplicative noise at 16 looks.
        np.testing.assert_array_equal(lo.crevasse_mask, hi.crevasse_mask)
        ratio_lo = np.std(lo.intensity / lo.clean)
        ratio_hi = np.std(hi.intensity / hi.clean)
        self.assertLess(ratio_hi, ratio_lo)


if __name__ == "__main__":
    unittest.main()
