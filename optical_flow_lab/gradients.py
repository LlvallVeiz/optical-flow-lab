"""Image derivatives, smoothing and sampling helpers.

Everything here is implemented from scratch with NumPy only (no OpenCV,
no SciPy).

Derivative choice
-----------------
Spatial derivatives use *central differences*::

    Ix(x, y) = (I(x+1, y) - I(x-1, y)) / 2
    Iy(x, y) = (I(x, y+1) - I(x, y-1)) / 2

Central differences are second-order accurate and, unlike a Sobel
operator, do not mix in an extra smoothing factor across the
perpendicular axis.  For the smooth synthetic textures used in this
lab that keeps the derivative scale honest, which matters because the
Lucas-Kanade normal equations and the Horn-Schunck smoothness weight
``alpha`` are both expressed in intensity-per-pixel units.  Image
borders use one-sided differences (equivalently: edge-replicated
padding before the central difference), so the output has the same
shape as the input.

The temporal derivative between two frames is the plain difference
``It = I1 - I0`` (the frames are one time step apart, so no division
by ``dt`` is needed).
"""

from __future__ import annotations

import numpy as np

# Binomial kernel [1, 4, 6, 4, 1] / 16.  This is the 5-tap kernel
# obtained by convolving [1, 2, 1] / 4 with itself; it approximates a
# Gaussian with sigma ~= 1 pixel and is the standard smoothing kernel
# for Burt-Adelson style pyramids.  It is separable, so a 2-D blur is
# one horizontal pass followed by one vertical pass.
GAUSSIAN_KERNEL_5 = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0


def _convolve1d_axis(image: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Convolve ``image`` with a 1-D ``kernel`` along ``axis``.

    Edge handling is replicate (nearest) padding, implemented with
    ``np.pad(..., mode="edge")`` so borders do not darken.
    """
    radius = len(kernel) // 2
    pad_width = [(0, 0), (0, 0)]
    pad_width[axis] = (radius, radius)
    padded = np.pad(image, pad_width, mode="edge")
    out = np.zeros_like(image, dtype=np.float64)
    # Accumulate shifted copies of the padded image.  This is a direct
    # (naive) convolution: O(H * W * K), fine for lab-sized images.
    slices_base = [slice(None), slice(None)]
    for k, weight in enumerate(kernel):
        slices = list(slices_base)
        slices[axis] = slice(k, k + image.shape[axis])
        out += weight * padded[tuple(slices)]
    return out


def gaussian_blur(image: np.ndarray, kernel: np.ndarray = GAUSSIAN_KERNEL_5) -> np.ndarray:
    """Blur a grayscale image with a separable Gaussian-like kernel.

    Parameters
    ----------
    image : (H, W) array
        Grayscale image (any float range; the lab uses [0, 1]).
    kernel : (K,) array
        1-D smoothing kernel, applied horizontally then vertically.
        Defaults to ``GAUSSIAN_KERNEL_5`` = [1, 4, 6, 4, 1] / 16.
    """
    img = np.asarray(image, dtype=np.float64)
    blurred = _convolve1d_axis(img, kernel, axis=1)
    blurred = _convolve1d_axis(blurred, kernel, axis=0)
    return blurred


def spatial_gradients(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(Ix, Iy)`` central-difference gradients of ``image``.

    ``Ix`` is the derivative along columns (x), ``Iy`` along rows (y).
    Both have the same shape as the input.
    """
    img = np.asarray(image, dtype=np.float64)
    padded = np.pad(img, 1, mode="edge")
    ix = 0.5 * (padded[1:-1, 2:] - padded[1:-1, :-2])
    iy = 0.5 * (padded[2:, 1:-1] - padded[:-2, 1:-1])
    return ix, iy


def temporal_gradient(frame0: np.ndarray, frame1: np.ndarray) -> np.ndarray:
    """Return ``It = frame1 - frame0`` (frames are one step apart)."""
    return np.asarray(frame1, dtype=np.float64) - np.asarray(frame0, dtype=np.float64)


def bilinear_sample(image: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Sample ``image`` at floating point coordinates ``(xs, ys)``.

    Bilinear interpolation implemented from scratch: each sample is a
    weighted average of the four nearest pixels.  Coordinates outside
    the image are clamped to the border (replicate), which keeps
    warping well defined everywhere.

    Parameters
    ----------
    image : (H, W) array
    xs, ys : arrays of identical shape with x (column) and y (row)
        coordinates.

    Returns
    -------
    Array with the shape of ``xs`` containing interpolated intensities.
    """
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    xs = np.clip(np.asarray(xs, dtype=np.float64), 0.0, w - 1.0)
    ys = np.clip(np.asarray(ys, dtype=np.float64), 0.0, h - 1.0)

    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)

    wx = xs - x0
    wy = ys - y0

    top_left = img[y0, x0]
    top_right = img[y0, x1]
    bottom_left = img[y1, x0]
    bottom_right = img[y1, x1]

    top = top_left * (1.0 - wx) + top_right * wx
    bottom = bottom_left * (1.0 - wx) + bottom_right * wx
    return top * (1.0 - wy) + bottom * wy


def warp_image(image: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Warp ``image`` by a dense flow field ``(u, v)``.

    The warped image is ``Iw(x, y) = I(x + u(x, y), y + v(x, y))``
    sampled with bilinear interpolation.  Warping the second frame by
    the current flow estimate is the key step of iterative
    Lucas-Kanade: it re-linearises the brightness-constancy equation
    around the current estimate instead of around zero motion.
    """
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    return bilinear_sample(img, xx + u, yy + v)


def box_sum(image: np.ndarray, radius: int) -> np.ndarray:
    """Sum of ``image`` over a ``(2*radius+1)`` square window per pixel.

    Implemented with an integral image (summed-area table) built from
    scratch with ``np.cumsum``.  Windows are clipped at the borders,
    so border pixels sum over a smaller window; callers that need a
    fixed window size should ignore a ``radius``-wide border band.
    """
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    # Integral image with a zero row/column prepended:
    # S[i+1, j+1] = sum of img[0..i, 0..j].
    integral = np.zeros((h + 1, w + 1), dtype=np.float64)
    integral[1:, 1:] = np.cumsum(np.cumsum(img, axis=0), axis=1)

    ys = np.arange(h)
    xs = np.arange(w)
    y0 = np.clip(ys - radius, 0, h)
    y1 = np.clip(ys + radius + 1, 0, h)
    x0 = np.clip(xs - radius, 0, w)
    x1 = np.clip(xs + radius + 1, 0, w)

    # Sum over [y0, y1) x [x0, x1) via inclusion-exclusion.
    total = (
        integral[np.ix_(y1, x1)]
        - integral[np.ix_(y0, x1)]
        - integral[np.ix_(y1, x0)]
        + integral[np.ix_(y0, x0)]
    )
    return total
