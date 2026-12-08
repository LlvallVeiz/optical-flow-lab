"""Tests for gradients, blur, bilinear sampling and box sums."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from optical_flow_lab import gradients  # noqa: E402


class TestGradients(unittest.TestCase):
    def test_central_difference_on_ramp(self):
        # I(x, y) = 0.01 x + 0.02 y  ->  Ix = 0.01, Iy = 0.02 inside.
        yy, xx = np.mgrid[0:20, 0:30]
        img = 0.01 * xx + 0.02 * yy
        ix, iy = gradients.spatial_gradients(img)
        np.testing.assert_allclose(ix[1:-1, 1:-1], 0.01, atol=1e-12)
        np.testing.assert_allclose(iy[1:-1, 1:-1], 0.02, atol=1e-12)

    def test_gradient_of_constant_is_zero(self):
        ix, iy = gradients.spatial_gradients(np.full((10, 10), 0.7))
        np.testing.assert_array_equal(ix, np.zeros((10, 10)))
        np.testing.assert_array_equal(iy, np.zeros((10, 10)))

    def test_temporal_gradient(self):
        a = np.zeros((4, 4))
        b = np.full((4, 4), 0.3)
        np.testing.assert_allclose(gradients.temporal_gradient(a, b), 0.3)

    def test_blur_preserves_constant_image(self):
        img = np.full((15, 15), 0.42)
        np.testing.assert_allclose(gradients.gaussian_blur(img), img, atol=1e-12)

    def test_blur_kernel_sums_to_one(self):
        self.assertAlmostEqual(float(gradients.GAUSSIAN_KERNEL_5.sum()), 1.0, places=12)

    def test_blur_reduces_impulse_peak(self):
        img = np.zeros((21, 21))
        img[10, 10] = 1.0
        blurred = gradients.gaussian_blur(img)
        self.assertLess(float(blurred.max()), 1.0)
        self.assertAlmostEqual(float(blurred.sum()), 1.0, places=9)

    def test_bilinear_exact_at_integer_coords(self):
        img = np.arange(12, dtype=float).reshape(3, 4)
        xs = np.array([0.0, 3.0, 1.0])
        ys = np.array([0.0, 2.0, 1.0])
        np.testing.assert_array_equal(gradients.bilinear_sample(img, xs, ys), [0.0, 11.0, 5.0])

    def test_bilinear_midpoint_is_average(self):
        img = np.array([[0.0, 2.0], [4.0, 6.0]])
        val = gradients.bilinear_sample(img, np.array([0.5]), np.array([0.5]))
        self.assertAlmostEqual(float(val[0]), 3.0)

    def test_bilinear_clamps_outside(self):
        img = np.array([[1.0, 2.0], [3.0, 4.0]])
        val = gradients.bilinear_sample(img, np.array([-5.0]), np.array([99.0]))
        self.assertAlmostEqual(float(val[0]), 3.0)  # clamped to (0, 1) corner

    def test_warp_by_zero_flow_is_identity(self):
        rng = np.random.default_rng(0)
        img = rng.random((12, 12))
        zeros = np.zeros_like(img)
        np.testing.assert_allclose(gradients.warp_image(img, zeros, zeros), img)

    def test_warp_by_integer_shift(self):
        img = np.zeros((10, 10))
        img[5, 5] = 1.0
        u = np.full_like(img, 2.0)
        v = np.full_like(img, -1.0)
        warped = gradients.warp_image(img, u, v)
        # Iw(x, y) = I(x+2, y-1): the impulse moves to (3, 6).
        self.assertAlmostEqual(float(warped[6, 3]), 1.0)
        self.assertAlmostEqual(float(warped.sum()), 1.0)

    def test_box_sum_matches_brute_force(self):
        rng = np.random.default_rng(1)
        img = rng.random((9, 11))
        radius = 2
        summed = gradients.box_sum(img, radius)
        y, x = 4, 5
        brute = img[y - radius : y + radius + 1, x - radius : x + radius + 1].sum()
        self.assertAlmostEqual(float(summed[y, x]), float(brute), places=9)


if __name__ == "__main__":
    unittest.main()
