import unittest
import numpy as np

from adaptive_operator_drift import (
    AdaptiveOperator,
    frobenius_norm,
    monitor_drift,
)


class TestAdaptiveOperatorDrift(unittest.TestCase):

    def test_frobenius_norm_basic(self):
        mat = np.array([[3.0, 4.0], [0.0, 0.0]])
        # Frobenius norm = sqrt(3^2 + 4^2) = 5
        self.assertAlmostEqual(frobenius_norm(mat), 5.0, places=6)

    def test_step_increases_norm_for_nonzero_input(self):
        W = np.zeros((2, 2))
        op = AdaptiveOperator(W=W.copy(), lr=0.1, rng_seed=42)
        x = np.array([1.0, 2.0])
        norm_before = frobenius_norm(W)
        norm_after = op.step(x)
        self.assertGreater(norm_after, norm_before)

    def test_monitor_drift_detects_threshold(self):
        d = 2
        W0 = np.zeros((d, d))
        # use large inputs to force the norm to grow quickly
        inputs = [np.array([10.0, 10.0]) for _ in range(10)]
        norms, exceeded, step = monitor_drift(W0, inputs, steps=10, threshold=1.0, lr=0.1, rng_seed=1)
        self.assertTrue(exceeded)
        self.assertIsInstance(step, int)
        self.assertLessEqual(step, 10)
        self.assertEqual(len(norms), 10)

    def test_monitor_drift_no_exceed_for_zero_inputs(self):
        d = 3
        W0 = np.zeros((d, d))
        inputs = [np.zeros((d,)) for _ in range(5)]
        norms, exceeded, step = monitor_drift(W0, inputs, steps=5, threshold=0.5, lr=0.01, rng_seed=2)
        self.assertFalse(exceeded)
        self.assertIsNone(step)
        for n in norms:
            self.assertAlmostEqual(n, 0.0, places=6)

    def test_insufficient_inputs_raises(self):
        d = 2
        W0 = np.zeros((d, d))
        inputs = [np.array([1.0, 1.0])]
        with self.assertRaises(ValueError):
            monitor_drift(W0, inputs, steps=3, threshold=10.0)

    def test_shape_mismatch_raises(self):
        W0 = np.zeros((3, 3))
        inputs = [np.array([1.0, 2.0]) for _ in range(3)]
        with self.assertRaises(ValueError):
            monitor_drift(W0, inputs, steps=3, threshold=1.0)


if __name__ == "__main__":
    unittest.main()
