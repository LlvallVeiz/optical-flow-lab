"""Tests for dense Horn-Schunck flow."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optical_flow_lab import evaluate as ev  # noqa: E402
from optical_flow_lab import horn_schunck as hs  # noqa: E402
from optical_flow_lab import synth  # noqa: E402


class TestHornSchunck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seq = synth.generate_sequence(n_frames=3, vx=2.0, vy=1.0, seed=42)
        cls.f0, cls.f1 = cls.seq.frames[0], cls.seq.frames[1]
        cls.gt, cls.mask = cls.seq.flows[0], cls.seq.masks[0]
        cls.flow = hs.horn_schunck(cls.f0, cls.f1)

    def test_output_shape(self):
        self.assertEqual(self.flow.shape, (128, 128, 2))

    def test_beats_zero_flow_baseline_everywhere(self):
        """Required: HS mean EPE < zero-flow baseline error."""
        hs_epe = ev.evaluate_dense(self.flow, self.gt, self.mask)
        zero_epe = ev.zero_flow_baseline(self.gt, self.mask)
        self.assertLess(hs_epe["epe_all"]["mean"], zero_epe["epe_all"]["mean"])

    def test_beats_zero_flow_baseline_on_object(self):
        hs_epe = ev.evaluate_dense(self.flow, self.gt, self.mask)
        zero_epe = ev.zero_flow_baseline(self.gt, self.mask)
        self.assertLess(hs_epe["epe_masked"]["mean"], zero_epe["epe_masked"]["mean"])
        # Zero-flow error on the object is exactly the object speed.
        self.assertAlmostEqual(zero_epe["epe_masked"]["mean"], float(np.hypot(2.0, 1.0)), places=9)
        # HS should recover a substantial part of the motion.
        self.assertLess(hs_epe["epe_masked"]["mean"], 1.0)

    def test_object_flow_direction(self):
        mean_flow = self.flow[self.mask].mean(axis=0)
        # Direction roughly (2, 1); magnitude shrunk by smoothness.
        self.assertGreater(float(mean_flow[0]), 0.8)
        self.assertGreater(float(mean_flow[1]), 0.3)
        ratio = float(mean_flow[1] / mean_flow[0])
        self.assertAlmostEqual(ratio, 0.5, delta=0.25)

    def test_zero_motion_stays_zero(self):
        flow = hs.horn_schunck(self.f0, self.f0.copy(), iterations=50)
        np.testing.assert_array_equal(flow, np.zeros_like(flow))

    def test_zero_iterations_returns_initial(self):
        flow = hs.horn_schunck(self.f0, self.f1, iterations=0)
        np.testing.assert_array_equal(flow, np.zeros_like(flow))

    def test_more_iterations_improve_object_error(self):
        few = hs.horn_schunck(self.f0, self.f1, iterations=20)
        many = hs.horn_schunck(self.f0, self.f1, iterations=300)
        epe_few = ev.evaluate_dense(few, self.gt, self.mask)["epe_masked"]["mean"]
        epe_many = ev.evaluate_dense(many, self.gt, self.mask)["epe_masked"]["mean"]
        self.assertLess(epe_many, epe_few)

    def test_invalid_alpha_rejected(self):
        with self.assertRaises(ValueError):
            hs.horn_schunck(self.f0, self.f1, alpha=0.0)

    def test_shape_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            hs.horn_schunck(self.f0, self.f1[:64, :])


if __name__ == "__main__":
    unittest.main()
