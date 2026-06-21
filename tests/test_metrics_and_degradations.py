import unittest

import numpy as np

from geolast.degradations import get_degradation
from geolast.metrics import binary_metrics, fp_outside_gt, ncr_auc


class MetricsAndDegradationsTest(unittest.TestCase):
    def test_degradation_keeps_shape(self):
        image = (np.random.rand(32, 32, 3) * 255).astype(np.uint8)
        degraded = get_degradation("motion_blur", "len9_angle45")(image)
        self.assertEqual(degraded.shape, image.shape)
        self.assertEqual(degraded.dtype, np.uint8)

    def test_metrics_are_bounded(self):
        prob = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
        auc = ncr_auc(prob, thresholds=[0.2, 0.5, 0.8])
        self.assertGreaterEqual(auc, 0.0)
        self.assertLessEqual(auc, 1.0)

        label = np.zeros((8, 8), dtype=np.uint8)
        label[2:4, 2:4] = 1
        pred = prob > 0.5
        metrics = binary_metrics(pred, label)
        self.assertIn("f1", metrics)
        self.assertGreaterEqual(fp_outside_gt(pred, label, ignore_radius=1), 0.0)


if __name__ == "__main__":
    unittest.main()
