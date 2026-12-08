"""Dense Horn-Schunck optical flow.

Horn and Schunck (1981) estimate a flow vector at *every* pixel by
minimising a global energy with two terms:

    E(u, v) = integral [ (Ix u + Iy v + It)^2
                          + alpha^2 ( |grad u|^2 + |grad v|^2 ) ] dx dy.

The first term is the squared brightness-constancy residual; the
second penalises spatial variation of the flow (smoothness), with
weight ``alpha``.  Setting the variational derivative to zero gives
two coupled equations whose standard fixed-point iteration is

    u^{k+1} = ubar^k - Ix (Ix ubar^k + Iy vbar^k + It)
                       / (alpha^2 + Ix^2 + Iy^2)
    v^{k+1} = vbar^k - Iy (Ix ubar^k + Iy vbar^k + It)
                       / (alpha^2 + Ix^2 + Iy^2)

where ``ubar`` / ``vbar`` are local averages of the current flow over
the 3x3 neighbourhood, using the Horn-Schunck averaging kernel

    (1/12) [[1, 2, 1],
            [2, 0, 2],
            [1, 2, 1]]

(edge neighbours weight 2/12, diagonal neighbours 1/12, centre 0).

Units matter for ``alpha``: image intensities here live in [0, 1], so
gradients are of order 0.01-0.3 intensity/px and ``Ix^2 + Iy^2`` is
of order 1e-3 to 1e-1.  The default ``alpha = 0.2`` (so
``alpha^2 = 0.04``) sits in the middle of that range: strong enough
to fill in flow across the flat background and the object's interior,
weak enough not to shrink the object's motion toward zero.  On a
0-255 intensity scale the equivalent alpha would be 255x larger.

The iteration starts from zero flow and is run for a configurable
number of iterations (default 200).  Convergence is slow in flat
regions because information propagates roughly one pixel per
iteration through the averaging step; a few hundred iterations are
typical for lab-sized images.
"""

from __future__ import annotations

import numpy as np

from .gradients import spatial_gradients, temporal_gradient

DEFAULT_ALPHA = 0.2  # smoothness weight, for intensities in [0, 1]
DEFAULT_ITERATIONS = 200

# Horn-Schunck 3x3 averaging kernel (weights sum to 1).
_AVG_KERNEL = np.array(
    [[1.0, 2.0, 1.0], [2.0, 0.0, 2.0], [1.0, 2.0, 1.0]]
) / 12.0


def _local_average(field: np.ndarray) -> np.ndarray:
    """3x3 Horn-Schunck local average with edge-replicated borders."""
    padded = np.pad(field, 1, mode="edge")
    out = np.zeros_like(field)
    h, w = field.shape
    for dy in range(3):
        for dx in range(3):
            weight = _AVG_KERNEL[dy, dx]
            if weight == 0.0:
                continue
            out += weight * padded[dy : dy + h, dx : dx + w]
    return out


def horn_schunck(
    frame0: np.ndarray,
    frame1: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    iterations: int = DEFAULT_ITERATIONS,
    initial: np.ndarray | None = None,
) -> np.ndarray:
    """Dense Horn-Schunck flow from frame0 to frame1.

    Parameters
    ----------
    frame0, frame1 : (H, W) grayscale frames with intensities in [0, 1]
    alpha : smoothness weight (see module docstring for scale)
    iterations : number of fixed-point iterations
    initial : optional (H, W, 2) starting flow; defaults to zero

    Returns
    -------
    (H, W, 2) float array of ``(u, v)`` flow vectors.
    """
    f0 = np.asarray(frame0, dtype=np.float64)
    f1 = np.asarray(frame1, dtype=np.float64)
    if f0.shape != f1.shape:
        raise ValueError(f"frame shapes differ: {f0.shape} vs {f1.shape}")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if iterations < 0:
        raise ValueError("iterations must be >= 0")

    # Gradients are averaged over the two frames (the standard
    # Horn-Schunck choice: derivatives estimated at the midpoint
    # between the frames, which centres the linearisation).
    ix0, iy0 = spatial_gradients(f0)
    ix1, iy1 = spatial_gradients(f1)
    ix = 0.5 * (ix0 + ix1)
    iy = 0.5 * (iy0 + iy1)
    it = temporal_gradient(f0, f1)

    if initial is None:
        u = np.zeros_like(f0)
        v = np.zeros_like(f0)
    else:
        init = np.asarray(initial, dtype=np.float64)
        u = init[..., 0].copy()
        v = init[..., 1].copy()

    denom = alpha * alpha + ix * ix + iy * iy
    for _ in range(iterations):
        u_bar = _local_average(u)
        v_bar = _local_average(v)
        # Brightness-constancy residual of the averaged flow.
        residual = ix * u_bar + iy * v_bar + it
        u = u_bar - ix * residual / denom
        v = v_bar - iy * residual / denom

    return np.stack([u, v], axis=-1)
