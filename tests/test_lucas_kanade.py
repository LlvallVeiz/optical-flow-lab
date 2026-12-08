"""Tests for sparse Lucas-Kanade and Shi-Tomasi corner selection."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optical_flow_lab import evaluate as ev  # noqa: E402
from optical_flow_lab import lucas_kanade as lk  # noqa: E402
from optical_flow_lab import synth  # noqa: E402


def object_points(mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Boolean selector: points whose centre pixel lies on the object."""
    xs = np.clip(np.round(points[:, 0]).astype(int), 0, mask.shape[1] - 1)
    ys = np.clip(np.round(points[:, 1]).astype(int), 0, mask.shape[0] - 1)
    return mask[ys, xs]


class TestLucasKanade(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seq = synth.generate_sequence(n_frames=10, vx=2.0, vy=1.0, seed=42)
        cls.f0, cls.f1 = cls.seq.frames[0], cls.seq.frames[1]
        cls.gt, cls.mask = cls.seq.flows[0], cls.seq.masks[0]
        cls.points = lk.shi_tomasi_corners(cls.f0, max_corners=100)

    def test_corners_found_on_textured_object(self):
        self.assertGreater(len(self.points), 10)
        self.assertGreater(int(object_points(self.mask, self.points).sum()), 5)

    def test_recovers_known_translation(self):
        """Required: (2.0, 1.0) px recovered with mean EPE < 0.3 px."""
        flows, status, _lam = lk.lucas_kanade(self.f0, self.f1, self.points)
        on_object = object_points(self.mask, self.points)
        stats = ev.evaluate_sparse(flows, self.gt, self.points, status & on_object)
        self.assertGreater(stats["tracked"], 5)
        self.assertLess(stats["mean"], 0.3)

    def test_recovers_negative_translation(self):
        seq = synth.generate_sequence(n_frames=3, vx=-1.5, vy=2.5, seed=11)
        pts = lk.shi_tomasi_corners(seq.frames[0], max_corners=100)
        flows, status, _ = lk.lucas_kanade(seq.frames[0], seq.frames[1], pts)
        on_object = object_points(seq.masks[0], pts)
        stats = ev.evaluate_sparse(flows, seq.flows[0], pts, status & on_object)
        self.assertLess(stats["mean"], 0.5)

    def test_subpixel_translation(self):
        seq = synth.generate_sequence(n_frames=3, vx=0.6, vy=-0.4, shape="rect", seed=3)
        pts = lk.shi_tomasi_corners(seq.frames[0], max_corners=100)
        flows, status, _ = lk.lucas_kanade(seq.frames[0], seq.frames[1], pts)
        on_object = object_points(seq.masks[0], pts)
        stats = ev.evaluate_sparse(flows, seq.flows[0], pts, status & on_object)
        # Sub-pixel motion carries a small bilinear-interpolation bias;
        # 0.35 px is a honest bound for a 0.72 px displacement.
        self.assertLess(stats["mean"], 0.35)
        mean_flow = flows[status & on_object].mean(axis=0)
        np.testing.assert_allclose(mean_flow, [0.6, -0.4], atol=0.35)

    def test_rotation_flow_tracked(self):
        seq = synth.generate_sequence(n_frames=3, vx=1.0, vy=0.5, omega=0.03, seed=7)
        pts = lk.shi_tomasi_corners(seq.frames[0], max_corners=100)
        flows, status, _ = lk.lucas_kanade(seq.frames[0], seq.frames[1], pts)
        on_object = object_points(seq.masks[0], pts)
        stats = ev.evaluate_sparse(flows, seq.flows[0], pts, status & on_object)
        # Flow varies across the window under rotation, so allow more.
        self.assertLess(stats["mean"], 0.6)

    def test_flat_region_has_no_corners(self):
        flat = np.full((64, 64), 0.5)
        corners = lk.shi_tomasi_corners(flat)
        self.assertEqual(len(corners), 0)

    def test_flat_point_is_rejected(self):
        flat = np.full((64, 64), 0.5)
        flows, status, lam = lk.lucas_kanade(flat, flat, np.array([[32.0, 32.0]]))
        self.assertFalse(bool(status[0]))
        self.assertAlmostEqual(float(lam[0]), 0.0)
        np.testing.assert_array_equal(flows[0], [0.0, 0.0])

    def test_straight_edge_is_rejected(self):
        # A vertical step edge: Iy = 0 everywhere, so lambda_min = 0
        # (aperture problem) and no corner may be selected.
        img = np.zeros((64, 64))
        img[:, 32:] = 1.0
        self.assertEqual(len(lk.shi_tomasi_corners(img)), 0)
        response = lk.min_eigenvalue_map(img)
        self.assertLess(float(response.max()), lk.DEFAULT_MIN_EIGENVALUE)

    def test_min_eigenvalue_positive_on_texture(self):
        response = lk.min_eigenvalue_map(self.f0)
        self.assertGreater(float(response[self.mask].max()), lk.DEFAULT_MIN_EIGENVALUE)

    def test_zero_motion_gives_zero_flow(self):
        flows, status, _ = lk.lucas_kanade(self.f0, self.f0.copy(), self.points)
        self.assertTrue(bool(status.any()))
        np.testing.assert_allclose(flows[status], 0.0, atol=1e-9)

    def test_empty_points(self):
        flows, status, lam = lk.lucas_kanade(self.f0, self.f1, np.empty((0, 2)))
        self.assertEqual(flows.shape, (0, 2))
        self.assertEqual(status.shape, (0,))
        self.assertEqual(lam.shape, (0,))


if __name__ == "__main__":
    unittest.main()
