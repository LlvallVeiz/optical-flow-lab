"""Gaussian pyramid and pyramidal (coarse-to-fine) Lucas-Kanade.

Why a pyramid?
--------------
Single-scale Lucas-Kanade linearises brightness constancy around
zero motion, so it only works when the displacement is small
compared with the texture's correlation length (a few pixels).
A 12 px displacement breaks the linearisation completely.

The pyramidal scheme (Bouguet's formulation of the classic
coarse-to-fine idea) fixes this:

1. Build a Gaussian pyramid of both frames: each level is the
   previous level blurred with the binomial kernel
   [1, 4, 6, 4, 1] / 16 and subsampled by a factor 2.  Blurring is
   essential — without it, subsampling would alias high frequencies
   into false low-frequency structure.
2. At the coarsest level the displacement is divided by
   ``2^(levels-1)`` (12 px becomes 1.5 px at level 3), small enough
   for plain Lucas-Kanade.
3. The coarse flow is scaled by 2 and used to warp the next finer
   level's second frame; Lucas-Kanade then only has to estimate the
   small residual.  Repeat down to full resolution.

Warping uses bilinear interpolation (:func:`.gradients.bilinear_sample`)
implemented from scratch.

Point coordinates and flows are scaled by ``1 / 2^level`` at each
level; flows are scaled back up (x2 per level) as they propagate to
finer levels, so the returned flow is in full-resolution pixels.
"""

from __future__ import annotations

import numpy as np

from .gradients import gaussian_blur
from .lucas_kanade import DEFAULT_MIN_EIGENVALUE, DEFAULT_WINDOW_RADIUS, lucas_kanade

DEFAULT_LEVELS = 4
DEFAULT_LEVEL_ITERATIONS = 5


def build_pyramid(image: np.ndarray, levels: int = DEFAULT_LEVELS) -> list[np.ndarray]:
    """Gaussian pyramid of ``image``; ``pyramid[0]`` is the original.

    Each next level is the previous level blurred with the binomial
    kernel [1, 4, 6, 4, 1] / 16 (see :mod:`.gradients`) and
    subsampled by taking every second pixel in both axes.  Levels
    stop being added when the image would become smaller than 8 px
    on a side, so the returned list may be shorter than ``levels``
    for tiny inputs.
    """
    if levels < 1:
        raise ValueError("levels must be >= 1")
    pyramid = [np.asarray(image, dtype=np.float64)]
    for _ in range(levels - 1):
        prev = pyramid[-1]
        if min(prev.shape) < 16:
            break
        blurred = gaussian_blur(prev)
        pyramid.append(blurred[::2, ::2])
    return pyramid


def pyramidal_lucas_kanade(
    frame0: np.ndarray,
    frame1: np.ndarray,
    points: np.ndarray,
    levels: int = DEFAULT_LEVELS,
    radius: int = DEFAULT_WINDOW_RADIUS,
    min_eigenvalue: float = DEFAULT_MIN_EIGENVALUE,
    iterations: int = DEFAULT_LEVEL_ITERATIONS,
) -> tuple[np.ndarray, np.ndarray]:
    """Coarse-to-fine Lucas-Kanade flow at ``points``.

    Parameters
    ----------
    frame0, frame1 : (H, W) grayscale frames
    points : (N, 2) ``(x, y)`` locations in frame0 (full resolution)
    levels : number of pyramid levels (1 = plain single-scale LK)
    radius : Lucas-Kanade window radius, in pixels of the current
        level
    min_eigenvalue : structure-tensor rejection threshold; scaled
        down by ``4^-level`` at coarse levels because blurred,
        subsampled gradients are weaker (eigenvalues of sums of
        squared gradients scale with the square of the gradient
        scale, and the window covers 4x fewer full-res pixels per
        level).  Without this scaling, coarse levels would reject
        every point.
    iterations : warp-and-resolve iterations per level

    Returns
    -------
    flows : (N, 2) full-resolution ``(u, v)`` estimates
    status : (N,) bool, True where tracked at the finest level
    """
    f0 = np.asarray(frame0, dtype=np.float64)
    f1 = np.asarray(frame1, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = pts.shape[0]
    if n == 0:
        return np.empty((0, 2)), np.empty((0,), dtype=bool)

    pyr0 = build_pyramid(f0, levels)
    pyr1 = build_pyramid(f1, levels)
    n_levels = min(len(pyr0), len(pyr1))

    flows = np.zeros((n, 2), dtype=np.float64)
    status = np.zeros(n, dtype=bool)

    # Coarse -> fine.  `flows` always holds the estimate in the
    # *current* level's pixel units.
    for level in range(n_levels - 1, -1, -1):
        scale = 0.5**level
        level_points = pts * scale
        level_min_eig = min_eigenvalue * (0.25**level)
        flows, status, _ = lucas_kanade(
            pyr0[level],
            pyr1[level],
            level_points,
            radius=radius,
            min_eigenvalue=level_min_eig,
            iterations=iterations,
            initial_flow=flows,
        )
        if level > 0:
            # Propagate to the next finer level: displacements double
            # when the resolution doubles.
            flows = flows * 2.0

    return flows, status
