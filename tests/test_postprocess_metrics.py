import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import baseline, metrics, postprocess


class TestPostprocess(unittest.TestCase):
    def test_erode_shrinks_dilate_grows(self):
        mask = np.zeros((11, 11), dtype=bool); mask[3:8, 3:8] = True
        self.assertLess(postprocess.binary_erode(mask).sum(), mask.sum())
        self.assertGreater(postprocess.binary_dilate(mask).sum(), mask.sum())

    def test_opening_removes_single_pixel(self):
        mask = np.zeros((9, 9), dtype=bool); mask[4, 4] = True
        self.assertFalse(postprocess.binary_opening(mask).any())

    def test_closing_fills_single_hole(self):
        mask = np.ones((9, 9), dtype=bool); mask[4, 4] = False
        self.assertTrue(postprocess.binary_closing(mask)[4, 4])

    def test_label_components_counts(self):
        mask = np.zeros((12, 12), dtype=bool)
        mask[1:3, 1:3] = True
        mask[8:11, 8:10] = True
        labels, sizes = postprocess.label_components(mask)
        self.assertEqual(sorted(sizes), [4, 6])
        self.assertEqual(labels.max(), 2)

    def test_remove_small_components(self):
        mask = np.zeros((20, 20), dtype=bool)
        mask[2, 2] = True                       # speck
        mask[10, 2:18] = True                   # line
        cleaned = postprocess.remove_small_components(mask, min_size=5)
        self.assertFalse(cleaned[2, 2])
        self.assertTrue(cleaned[10, 10])

    def test_clean_prediction_keeps_line(self):
        mask = np.zeros((30, 30), dtype=bool)
        mask[15, 2:28] = True
        mask[3, 3] = True
        cleaned = postprocess.clean_prediction(mask, min_size=12)
        self.assertEqual(int(cleaned.sum()), 26)

    def test_thinning_line_length(self):
        mask = np.zeros((20, 40), dtype=bool)
        mask[9:12, 5:35] = True                 # 30-long, 3-wide bar
        length = postprocess.estimate_length_px(mask)
        self.assertTrue(24 <= length <= 34)

    def test_thinning_empty(self):
        self.assertEqual(postprocess.estimate_length_px(np.zeros((10, 10), bool)), 0)


class TestMetrics(unittest.TestCase):
    def test_dice_perfect_and_empty(self):
        mask = np.zeros((8, 8), dtype=bool); mask[2:5, 2:5] = True
        self.assertEqual(metrics.dice_iou_precision_recall(mask, mask)["dice"], 1.0)
        self.assertEqual(metrics.dice_iou_precision_recall(~mask, mask)["dice"], 0.0)

    def test_dice_iou_known_values(self):
        truth = np.array([[1, 1, 0, 0]], dtype=bool)
        pred = np.array([[1, 0, 1, 0]], dtype=bool)   # tp=fp=fn=1
        m = metrics.dice_iou_precision_recall(pred, truth)
        self.assertAlmostEqual(m["dice"], 0.5)
        self.assertAlmostEqual(m["iou"], 1 / 3)
        self.assertAlmostEqual(m["precision"], 0.5)
        self.assertAlmostEqual(m["recall"], 0.5)

    def test_roc_auc_perfect_reversed_chance(self):
        labels = np.array([0, 0, 1, 1])
        self.assertEqual(metrics.roc_auc(np.array([0.1, 0.2, 0.8, 0.9]), labels), 1.0)
        self.assertEqual(metrics.roc_auc(np.array([0.9, 0.8, 0.2, 0.1]), labels), 0.0)
        self.assertAlmostEqual(metrics.roc_auc(np.ones(4), labels), 0.5)

    def test_average_precision_perfect(self):
        labels = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(
            metrics.average_precision(np.array([0.1, 0.2, 0.8, 0.9]), labels), 1.0)

    def test_roc_curve_endpoints(self):
        rng = np.random.default_rng(0)
        scores = rng.random(500)
        labels = scores + rng.normal(0, 0.3, 500) > 0.6
        fpr, tpr = metrics.roc_curve(scores, labels)
        self.assertEqual((fpr[0], tpr[0]), (0.0, 0.0))
        self.assertEqual((fpr[-1], tpr[-1]), (1.0, 1.0))

    def test_best_threshold_recovers_separation(self):
        prob = np.zeros((10, 10)); prob[2:5, 2:5] = 0.9
        mask = np.zeros((10, 10), dtype=bool); mask[2:5, 2:5] = True
        threshold, dice = metrics.best_threshold_dice([prob], [mask])
        self.assertEqual(dice, 1.0)
        self.assertTrue(0.0 < threshold <= 0.9)


class TestBaseline(unittest.TestCase):
    def test_otsu_threshold_between_modes(self):
        rng = np.random.default_rng(0)
        values = np.concatenate([rng.normal(0.0, 0.1, 500),
                                 rng.normal(3.0, 0.1, 500)])
        threshold = baseline.otsu_threshold(values)
        # Any threshold in the empty valley is optimal; Otsu returns its edge.
        self.assertTrue(0.25 < threshold < 2.75)
        self.assertGreater(float(np.mean((values > threshold) == (values > 1.5))), 0.99)

    def test_otsu_segment_finds_dark_blob(self):
        img = np.ones((40, 40)) * 0.7
        img[15:25, 15:25] = 0.1
        mask = baseline.otsu_segment(img, looks=4.0)
        self.assertEqual(mask.dtype, bool)
        self.assertTrue(mask[20, 20])
        self.assertFalse(mask[2, 2])


if __name__ == "__main__":
    unittest.main()
