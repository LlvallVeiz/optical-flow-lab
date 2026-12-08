"""Tests for endpoint/angular error evaluation."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optical_flow_lab import evaluate as ev  # noqa: E402


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        self.gt = np.zeros((10, 12, 2))
        self.gt[..., 0] = 3.0
        self.gt[..., 1] = 4.0  # speed 5 everywhere

    def test_perfect_flow_has_zero_error(self):
        epe = ev.endpoint_error_map(self.gt, self.gt)
        np.testing.assert_array_equal(epe, np.zeros((10, 12)))
        ang = ev.angular_error_map(self.gt, self.gt)
        np.testing.assert_allclose(ang, 0.0, atol=1e-9)

    def test_zero_flow_error_equals_speed(self):
        baseline = ev.zero_flow_baseline(self.gt)
        self.assertAlmostEqual(baseline["epe_all"]["mean"], 5.0, places=12)
        self.assertAlmostEqual(baseline["epe_all"]["median"], 5.0, places=12)

    def test_endpoint_error_known_value(self):
        est = self.gt.copy()
        est[..., 0] += 0.6
        est[..., 1] += 0.8  # offset (0.6, 0.8) -> EPE 1.0
        epe = ev.endpoint_error_map(est, self.gt)
        np.testing.assert_allclose(epe, 1.0, atol=1e-12)

    def test_angular_error_opposite_flow(self):
        # (u,v,1) vs (-u,-v,1) with (3,4): cos = (-9-16+1)/26 = -24/26.
        est = -self.gt
        ang = ev.angular_error_map(est, self.gt)
        expected = float(np.degrees(np.arccos(-24.0 / 26.0)))
        np.testing.assert_allclose(ang, expected, atol=1e-9)

    def test_masked_summary(self):
        mask = np.zeros((10, 12), dtype=bool)
        mask[:5, :] = True
        result = ev.evaluate_dense(np.zeros_like(self.gt), self.gt, mask)
        self.assertEqual(result["epe_masked"]["n"], 60)
        self.assertAlmostEqual(result["epe_masked"]["mean"], 5.0)

    def test_sparse_evaluation_respects_status(self):
        points = np.array([[1.0, 1.0], [5.0, 5.0], [9.0, 8.0]])
        flows = np.array([[3.0, 4.0], [0.0, 0.0], [3.0, 4.0]])
        status = np.array([True, False, True])  # middle point rejected
        stats = ev.evaluate_sparse(flows, self.gt, points, status)
        self.assertEqual(stats["tracked"], 2)
        self.assertEqual(stats["total"], 3)
        self.assertAlmostEqual(stats["mean"], 0.0)

    def test_sparse_evaluation_no_tracked_points(self):
        points = np.array([[1.0, 1.0]])
        stats = ev.evaluate_sparse(
            np.zeros((1, 2)), self.gt, points, np.array([False])
        )
        self.assertEqual(stats["tracked"], 0)
        self.assertTrue(np.isnan(stats["mean"]))


if __name__ == "__main__":
    unittest.main()
