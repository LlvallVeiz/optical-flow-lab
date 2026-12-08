"""Tests for frame differencing and centroid tracking."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optical_flow_lab import synth, tracking  # noqa: E402


class TestTracking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seq = synth.generate_sequence(n_frames=10, vx=2.0, vy=1.0, seed=42)
        cls.track = tracking.track_sequence(cls.seq.frames)

    def test_centroid_of_known_mask(self):
        mask = np.zeros((10, 10), dtype=bool)
        mask[2:5, 3:6] = True  # rows 2..4, cols 3..5 -> centre (4, 3)
        self.assertEqual(tracking.centroid(mask), (4.0, 3.0))

    def test_centroid_of_empty_mask(self):
        self.assertIsNone(tracking.centroid(np.zeros((5, 5), dtype=bool)))

    def test_largest_component_picks_biggest_blob(self):
        mask = np.zeros((12, 12), dtype=bool)
        mask[1:3, 1:3] = True  # 4 px
        mask[6:10, 6:10] = True  # 16 px
        kept = tracking.largest_component(mask)
        self.assertEqual(int(kept.sum()), 16)
        self.assertFalse(bool(kept[1, 1]))

    def test_frame_difference_detects_motion(self):
        diff = tracking.frame_difference(self.seq.frames[0], self.seq.frames[1])
        self.assertGreater(int(diff.sum()), 100)
        still = tracking.frame_difference(self.seq.frames[0], self.seq.frames[0])
        self.assertEqual(int(still.sum()), 0)

    def test_background_intensity(self):
        self.assertAlmostEqual(
            tracking.background_intensity(self.seq.frames[0]),
            synth.BACKGROUND_INTENSITY,
        )

    def test_segmentation_matches_true_mask(self):
        seg = tracking.segment_object(self.seq.frames[0])
        truth = self.seq.masks[0]
        overlap = int((seg & truth).sum())
        union = int((seg | truth).sum())
        self.assertGreater(overlap / union, 0.98)  # IoU

    def test_track_follows_object(self):
        """Required: centroid track stays close to the true centres."""
        errors = tracking.track_errors(self.track, self.seq.centers)
        self.assertEqual(errors["n"], 10)
        self.assertLess(errors["mean"], 0.5)
        self.assertLess(errors["max"], 1.0)

    def test_track_velocity_matches_ground_truth(self):
        mean_velocity = self.track["velocities"].mean(axis=0)
        np.testing.assert_allclose(mean_velocity, [2.0, 1.0], atol=0.05)

    def test_track_with_rotation_and_rect(self):
        seq = synth.generate_sequence(
            n_frames=8, vx=-1.5, vy=1.5, omega=0.04, shape="rect", seed=9
        )
        track = tracking.track_sequence(seq.frames)
        errors = tracking.track_errors(track, seq.centers)
        self.assertLess(errors["mean"], 0.5)
        self.assertLess(errors["max"], 1.0)

    def test_motion_pixels_positive_while_moving(self):
        self.assertTrue(bool((self.track["motion_pixels"] > 0).all()))


if __name__ == "__main__":
    unittest.main()
