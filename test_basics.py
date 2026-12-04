import unittest
import numpy as np
from step_03_preprocess_lightcurves import detrend
from step_04_search_period_bls import events
from step_05_fold_lightcurves import median_bins, fold_views
from config import GLOBAL_N, LOCAL_N

class Tests(unittest.TestCase):

    def test_segments(self):
        t = np.r_[np.arange(100) * 0.02, 10 + np.arange(100) * 0.02]
        q = np.r_[np.zeros(100), np.ones(100)]
        y = np.r_[np.ones(100) * 2, np.ones(100) * 10]
        np.testing.assert_allclose(detrend(t, y, q), 0)

    def test_empty_bins(self):
        b = median_bins(np.array([0.1, 0.2]), np.array([2.0, 4.0]), 0, 1, 4)
        np.testing.assert_array_equal(b[:, 1], [1, 0, 0, 0])
        self.assertEqual(b[0, 0], 3.0)

    def test_fold(self):
        t = np.arange(0, 30, 0.02)
        p = 3.0
        d = 0.2
        t0 = 1.0
        delta = (t - t0 + p / 2) % p - p / 2
        y = np.where(abs(delta) < d / 2, -0.01, 0.0)
        g, l = fold_views(t, y, p, d, t0)
        self.assertEqual(g.shape, (GLOBAL_N, 2))
        self.assertEqual(l.shape, (LOCAL_N, 2))
        self.assertAlmostEqual(float(l[LOCAL_N // 2, 0]), -0.01, places=6)
        self.assertEqual(events(t, p, d, t0), 10)
if __name__ == '__main__':
    unittest.main()
