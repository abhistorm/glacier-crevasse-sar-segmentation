import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import features as feat
from src import filters
from src.model import MLPClassifier, sigmoid
from src.scene import generate_scene


class TestFeatures(unittest.TestCase):
    def test_feature_stack_shape_and_finite(self):
        s = generate_scene(21, size=64)
        f = feat.extract_features(s.intensity)
        self.assertEqual(f.shape, (64, 64, len(feat.FEATURE_NAMES)))
        self.assertTrue(np.all(np.isfinite(f)))

    def test_ridge_kernel_zero_mean(self):
        k = feat.ridge_kernel(0.7, 1.1)
        self.assertAlmostEqual(float(k.mean()), 0.0, places=10)

    def test_ridge_responds_to_dark_line_not_blob(self):
        line = np.ones((41, 41)); line[:, 19:22] = 0.15       # vertical trough
        blob = np.ones((41, 41)); blob[16:25, 16:25] = 0.15   # dark blob
        k = feat.ridge_kernel(np.pi / 2, 1.1)                  # vertical line
        r_line = filters.convolve2d(np.log(line), k)[20, 20]
        r_blob = filters.convolve2d(np.log(blob), k)[20, 20]
        self.assertGreater(r_line, 0.0)
        self.assertGreater(r_line, r_blob)

    def test_ridge_orientation_selectivity(self):
        line = np.ones((41, 41)); line[:, 19:22] = 0.15       # vertical
        matched = filters.convolve2d(np.log(line), feat.ridge_kernel(np.pi / 2, 1.1))[20, 20]
        crossed = filters.convolve2d(np.log(line), feat.ridge_kernel(0.0, 1.1))[20, 20]
        self.assertGreater(matched, crossed)

    def test_coherence_in_range_and_high_on_edge(self):
        img = np.zeros((32, 32)); img[:, 16:] = 1.0
        coherence, anisotropy, _ = feat.structure_tensor(filters.gaussian_blur(img, 1.0))
        self.assertTrue(np.all((coherence >= 0) & (coherence <= 1.0001)))
        self.assertGreater(coherence[:, 15:17].mean(), 0.8)

    def test_sample_pixels_counts_and_balance(self):
        s = generate_scene(23, size=64)
        f = feat.extract_features(s.intensity)
        rng = np.random.default_rng(0)
        x, y = feat.sample_pixels(f, s.crevasse_mask, rng, n_pos=200, n_neg=600)
        self.assertEqual(x.shape, (800, len(feat.FEATURE_NAMES)))
        self.assertEqual(int(y.sum()), 200)


class TestModel(unittest.TestCase):
    def test_sigmoid_values(self):
        self.assertAlmostEqual(float(sigmoid(np.array([0.0]))[0]), 0.5)
        self.assertGreater(float(sigmoid(np.array([10.0]))[0]), 0.999)
        self.assertLess(float(sigmoid(np.array([-10.0]))[0]), 0.001)

    def _toy_data(self, n=1200, seed=0):
        rng = np.random.default_rng(seed)
        x0 = rng.standard_normal((n // 2, 4)) - 1.2
        x1 = rng.standard_normal((n // 2, 4)) + 1.2
        x = np.vstack([x0, x1])
        y = np.array([0.0] * (n // 2) + [1.0] * (n // 2))
        return x, y

    def test_mlp_learns_separable_data(self):
        x, y = self._toy_data()
        model = MLPClassifier(4, hidden=(16, 8), seed=0).fit(x, y, epochs=40)
        pred = model.predict_proba(x) >= 0.5
        self.assertGreater(float(np.mean(pred == (y > 0.5))), 0.95)

    def test_mlp_loss_decreases(self):
        x, y = self._toy_data()
        model = MLPClassifier(4, hidden=(16, 8), seed=0).fit(x, y, epochs=40)
        self.assertLess(model.history[-1]["loss"], model.history[0]["loss"])

    def test_predict_proba_range(self):
        x, y = self._toy_data()
        model = MLPClassifier(4, hidden=(8,), seed=0).fit(x, y, epochs=5)
        p = model.predict_proba(x)
        self.assertTrue(np.all((p >= 0) & (p <= 1)))

    def test_predict_image_shape(self):
        s = generate_scene(29, size=48)
        f = feat.extract_features(s.intensity)
        rng = np.random.default_rng(0)
        x, y = feat.sample_pixels(f, s.crevasse_mask, rng, 200, 600)
        model = MLPClassifier(x.shape[1], hidden=(16, 8), seed=0).fit(x, y, epochs=10)
        prob = model.predict_image(f)
        self.assertEqual(prob.shape, (48, 48))

    def test_end_to_end_small_scene_beats_chance(self):
        # Train on 4 scenes, test on a held-out scene: AUC must be well
        # above chance even at this tiny scale.
        from src import metrics
        rng = np.random.default_rng(0)
        xs, ys = [], []
        for seed in range(100, 104):
            s = generate_scene(seed, size=96)
            f = feat.extract_features(s.intensity)
            x, y = feat.sample_pixels(f, s.crevasse_mask, rng, 500, 1500)
            xs.append(x); ys.append(y)
        model = MLPClassifier(xs[0].shape[1], hidden=(32, 16), seed=0)
        model.fit(np.concatenate(xs), np.concatenate(ys), epochs=30)
        s = generate_scene(999, size=96)
        prob = model.predict_image(feat.extract_features(s.intensity))
        auc = metrics.roc_auc(prob.reshape(-1), s.crevasse_mask.reshape(-1))
        self.assertGreater(auc, 0.85)


if __name__ == "__main__":
    unittest.main()
