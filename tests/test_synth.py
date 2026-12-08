"""Tests for the synthetic sequence generator."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optical_flow_lab import synth  # noqa: E402


class TestSynth(unittest.TestCase):
    def test_shapes_and_ranges(self):
        seq = synth.generate_sequence(n_frames=5, width=96, height=80, seed=1)
        self.assertEqual(seq.frames.shape, (5, 80, 96))
        self.assertEqual(seq.flows.shape, (4, 80, 96, 2))
        self.assertEqual(seq.masks.shape, (5, 80, 96))
        self.assertEqual(seq.centers.shape, (5, 2))
        self.assertGreaterEqual(float(seq.frames.min()), 0.0)
        self.assertLessEqual(float(seq.frames.max()), 1.0)

    def test_seeded_generation_is_deterministic(self):
        a = synth.generate_sequence(n_frames=4, vx=1.5, vy=-0.5, seed=99)
        b = synth.generate_sequence(n_frames=4, vx=1.5, vy=-0.5, seed=99)
        np.testing.assert_array_equal(a.frames, b.frames)
        np.testing.assert_array_equal(a.flows, b.flows)
        np.testing.assert_array_equal(a.centers, b.centers)

    def test_different_seed_gives_different_texture(self):
        a = synth.generate_sequence(n_frames=2, seed=1)
        b = synth.generate_sequence(n_frames=2, seed=2)
        self.assertFalse(np.array_equal(a.frames, b.frames))

    def test_translation_ground_truth_flow(self):
        seq = synth.generate_sequence(n_frames=3, vx=2.0, vy=1.0, seed=42)
        gt = seq.flows[0]
        mask = seq.masks[0]
        # Object pixels carry exactly (vx, vy); background exactly 0.
        np.testing.assert_allclose(gt[mask], np.tile([2.0, 1.0], (int(mask.sum()), 1)))
        np.testing.assert_array_equal(gt[~mask], np.zeros((int((~mask).sum()), 2)))

    def test_centers_follow_velocity(self):
        seq = synth.generate_sequence(n_frames=6, vx=3.0, vy=-1.0, seed=5)
        steps = np.diff(seq.centers, axis=0)
        np.testing.assert_allclose(steps, np.tile([3.0, -1.0], (5, 1)))

    def test_disc_area_matches_geometry(self):
        seq = synth.generate_sequence(n_frames=2, radius=20.0, seed=5)
        area = int(seq.masks[0].sum())
        expected = np.pi * 20.0**2
        # Pixel-counted area of a digitised disc is within a few %.
        self.assertAlmostEqual(area, expected, delta=0.05 * expected)

    def test_rotation_flow_at_center_equals_translation(self):
        seq = synth.generate_sequence(n_frames=3, vx=1.0, vy=0.5, omega=0.05, seed=7)
        cx, cy = seq.centers[0]
        flow_at_center = seq.flows[0][int(round(cy)), int(round(cx))]
        # Rotation contributes ~0 at the centre (r ~= 0).
        np.testing.assert_allclose(flow_at_center, [1.0, 0.5], atol=0.1)

    def test_rotation_flow_varies_across_object(self):
        seq = synth.generate_sequence(n_frames=3, vx=0.0, vy=0.0, omega=0.05, seed=7)
        gt = seq.flows[0][seq.masks[0]]
        # Pure rotation: flow is not constant over the object.
        self.assertGreater(float(gt[:, 0].std()), 0.1)
        self.assertGreater(float(gt[:, 1].std()), 0.1)

    def test_rect_shape(self):
        seq = synth.generate_sequence(n_frames=2, shape="rect", rect_w=40, rect_h=30, seed=3)
        area = int(seq.masks[0].sum())
        self.assertAlmostEqual(area, 40 * 30, delta=80)

    def test_invalid_shape_rejected(self):
        with self.assertRaises(ValueError):
            synth.generate_sequence(shape="triangle")

    def test_save_load_roundtrip(self):
        import tempfile

        seq = synth.generate_sequence(n_frames=3, vx=1.0, vy=2.0, seed=17)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "seq.npz")
            synth.save_sequence(seq, path)
            loaded = synth.load_sequence(path)
        np.testing.assert_array_equal(loaded.frames, seq.frames)
        np.testing.assert_array_equal(loaded.flows, seq.flows)
        self.assertEqual(loaded.params["seed"], 17)


if __name__ == "__main__":
    unittest.main()
