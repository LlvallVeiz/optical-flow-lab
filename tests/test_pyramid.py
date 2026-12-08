"""Tests for the Gaussian pyramid and pyramidal Lucas-Kanade."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optical_flow_lab import evaluate as ev  # noqa: E402
from optical_flow_lab import lucas_kanade as lk  # noqa: E402
from optical_flow_lab import pyramid as pyr  # noqa: E402
from optical_flow_lab import synth  # noqa: E402


def object_points(mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Boolean selector: points whose centre pixel lies on the object."""
    xs = np.clip(np.round(points[:, 0]).astype(int), 0, mask.shape[1] - 1)
    ys = np.clip(np.round(points[:, 1]).astype(int), 0, mask.shape[0] - 1)
    return mask[ys, xs]


class TestPyramid(unittest.TestCase):
    def test_pyramid_shapes_halve(self):
        img = np.zeros((128, 128))
        pyramid = pyr.build_pyramid(img, levels=4)
        self.assertEqual([p.shape for p in pyramid], [(128, 128), (64, 64), (32, 32), (16, 16)])

    def test_pyramid_first_level_is_original(self):
        rng = np.random.default_rng(0)
        img = rng.random((64, 64))
        pyramid = pyr.build_pyramid(img, levels=3)
        np.testing.assert_array_equal(pyramid[0], img)

    def test_pyramid_blur_reduces_variance(self):
        rng = np.random.default_rng(0)
        img = rng.random((64, 64))
        pyramid = pyr.build_pyramid(img, levels=3)
        self.assertLess(float(pyramid[1].var()), float(pyramid[0].var()))

    def test_pyramid_rejects_bad_levels(self):
        with self.assertRaises(ValueError):
            pyr.build_pyramid(np.zeros((32, 32)), levels=0)

    def test_large_shift_pyramid_beats_single_scale(self):
        """Required: 12 px shift — pyramid error < single-scale and < 1 px."""
        seq = synth.generate_sequence(n_frames=3, vx=12.0, vy=0.0, seed=42)
        f0, f1, gt, mask = seq.frames[0], seq.frames[1], seq.flows[0], seq.masks[0]
        points = lk.shi_tomasi_corners(f0, max_corners=100)
        on_object = object_points(mask, points)
        self.assertGreater(int(on_object.sum()), 5)

        single_flows, single_status, _ = lk.lucas_kanade(f0, f1, points)
        single = ev.evaluate_sparse(single_flows, gt, points, single_status & on_object)

        pyr_flows, pyr_status = pyr.pyramidal_lucas_kanade(f0, f1, points, levels=4)
        pyramidal = ev.evaluate_sparse(pyr_flows, gt, points, pyr_status & on_object)

        # Single-scale LK cannot linearise a 12 px displacement.
        self.assertGreater(single["mean"], 3.0)
        self.assertLess(pyramidal["mean"], single["mean"])
        self.assertLess(pyramidal["mean"], 1.0)

    def test_pyramid_also_handles_small_shift(self):
        seq = synth.generate_sequence(n_frames=3, vx=2.0, vy=1.0, seed=42)
        f0, f1, gt, mask = seq.frames[0], seq.frames[1], seq.flows[0], seq.masks[0]
        points = lk.shi_tomasi_corners(f0, max_corners=100)
        on_object = object_points(mask, points)
        flows, status = pyr.pyramidal_lucas_kanade(f0, f1, points, levels=4)
        stats = ev.evaluate_sparse(flows, gt, points, status & on_object)
        self.assertLess(stats["mean"], 0.3)

    def test_pyramid_diagonal_large_shift(self):
        seq = synth.generate_sequence(n_frames=3, vx=9.0, vy=-7.0, seed=23)
        f0, f1, gt, mask = seq.frames[0], seq.frames[1], seq.flows[0], seq.masks[0]
        points = lk.shi_tomasi_corners(f0, max_corners=100)
        on_object = object_points(mask, points)
        flows, status = pyr.pyramidal_lucas_kanade(f0, f1, points, levels=4)
        stats = ev.evaluate_sparse(flows, gt, points, status & on_object)
        self.assertLess(stats["mean"], 1.0)

    def test_pyramid_noninteger_large_shift(self):
        # Non-integer shifts avoid the near-exact recovery that
        # integer shifts get from bilinear rendering; the pyramid
        # must still land well under 1 px.
        seq = synth.generate_sequence(n_frames=3, vx=11.3, vy=4.6, seed=42)
        f0, f1, gt, mask = seq.frames[0], seq.frames[1], seq.flows[0], seq.masks[0]
        points = lk.shi_tomasi_corners(f0, max_corners=100)
        on_object = object_points(mask, points)
        single_flows, single_status, _ = lk.lucas_kanade(f0, f1, points)
        single = ev.evaluate_sparse(single_flows, gt, points, single_status & on_object)
        flows, status = pyr.pyramidal_lucas_kanade(f0, f1, points, levels=4)
        stats = ev.evaluate_sparse(flows, gt, points, status & on_object)
        self.assertLess(stats["mean"], 1.0)
        self.assertLess(stats["mean"], single["mean"])

    def test_single_level_matches_plain_lk(self):
        seq = synth.generate_sequence(n_frames=3, vx=2.0, vy=1.0, seed=42)
        f0, f1 = seq.frames[0], seq.frames[1]
        points = lk.shi_tomasi_corners(f0, max_corners=50)
        plain, plain_status, _ = lk.lucas_kanade(f0, f1, points)
        one_level, one_status = pyr.pyramidal_lucas_kanade(f0, f1, points, levels=1)
        np.testing.assert_array_equal(one_status, plain_status)
        np.testing.assert_allclose(one_level[plain_status], plain[plain_status], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
