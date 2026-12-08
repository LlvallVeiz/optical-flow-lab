"""Sparse Lucas-Kanade optical flow and Shi-Tomasi corner selection.

Theory
------
Optical flow rests on the brightness-constancy assumption: a point
keeps its intensity as it moves,

    I(x + u, y + v, t + 1) = I(x, y, t).

Linearising with a first-order Taylor expansion gives the optical
flow constraint equation, one equation per pixel:

    Ix * u + Iy * v + It = 0.

One equation cannot determine two unknowns (the aperture problem), so
Lucas-Kanade assumes the flow ``(u, v)`` is constant inside a small
window ``W`` around the point and solves the overdetermined system in
the least-squares sense.  With ``A`` the stacked gradients
``[Ix, Iy]`` over the window and ``b = -It``, the solution satisfies
the 2x2 normal equations

    (A^T A) [u, v]^T = A^T b,

where ``A^T A`` is the *structure tensor*

    S = [[sum Ix^2,   sum Ix Iy],
         [sum Ix Iy,  sum Iy^2 ]].

The system is only solvable when ``S`` is well conditioned, i.e. when
the window contains gradients in at least two different directions
(a corner / textured patch).  Shi-Tomasi corner selection scores
every pixel by the smaller eigenvalue ``lambda_min`` of ``S`` and
keeps local maxima above a threshold; flat regions have
``lambda_min ~= 0`` and straight edges have one small eigenvalue, so
both are rejected.

Iterative refinement
--------------------
A single linearisation is only accurate for sub-pixel motion.  This
implementation therefore re-linearises around the current estimate:
warp frame 1 by the current flow, solve for the residual ``delta``,
and add it (``u <- u + delta``).  A few iterations (default 5) make
the estimate accurate for displacements of a few pixels.  Large
displacements still need the pyramid in :mod:`.pyramid`.

The spatial gradients used in each iteration are the average of
frame 0's gradients and the warped frame 1's gradients.  Averaging
centres the linearisation at the midpoint between the two frames
(the same choice Horn-Schunck makes) and measurably reduces the
sub-pixel bias that one-sided gradients produce.

Coordinates: points are ``(x, y)`` = (column, row); flow vectors are
``(u, v) = (dx, dy)``.
"""

from __future__ import annotations

import numpy as np

from .gradients import bilinear_sample, box_sum, spatial_gradients

# Default parameters (also documented in the README).
DEFAULT_WINDOW_RADIUS = 7  # window is (2*7+1) = 15x15 pixels
DEFAULT_MIN_EIGENVALUE = 1e-4  # reject points with lambda_min below this
DEFAULT_ITERATIONS = 5  # warp-and-resolve refinement iterations


def structure_tensor_map(
    image: np.ndarray, radius: int = DEFAULT_WINDOW_RADIUS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-pixel structure-tensor sums ``(Sxx, Sxy, Syy)`` over a window.

    ``Sxx(x, y) = sum of Ix^2`` over the ``(2*radius+1)`` square
    centred at ``(x, y)`` (likewise ``Sxy`` with ``Ix*Iy`` and
    ``Syy`` with ``Iy^2``).  Window sums use an integral image, so
    the whole map costs O(H*W).
    """
    ix, iy = spatial_gradients(image)
    sxx = box_sum(ix * ix, radius)
    sxy = box_sum(ix * iy, radius)
    syy = box_sum(iy * iy, radius)
    return sxx, sxy, syy


def min_eigenvalue_map(
    image: np.ndarray, radius: int = DEFAULT_WINDOW_RADIUS
) -> np.ndarray:
    """Shi-Tomasi response: smaller eigenvalue of the structure tensor.

    For a 2x2 symmetric matrix with trace ``T`` and determinant ``D``
    the eigenvalues are ``(T +/- sqrt(T^2 - 4D)) / 2``; the smaller
    one is the corner response.
    """
    sxx, sxy, syy = structure_tensor_map(image, radius)
    trace = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = np.sqrt(np.maximum(trace * trace - 4.0 * det, 0.0))
    return 0.5 * (trace - disc)


def shi_tomasi_corners(
    image: np.ndarray,
    max_corners: int = 100,
    quality: float = 0.01,
    min_distance: float = 8.0,
    radius: int = DEFAULT_WINDOW_RADIUS,
    min_eigenvalue: float = DEFAULT_MIN_EIGENVALUE,
    border: int | None = None,
) -> np.ndarray:
    """Select Shi-Tomasi corners, best first.

    Parameters
    ----------
    image : (H, W) grayscale image
    max_corners : maximum number of corners to return
    quality : keep corners whose response is at least
        ``quality * max_response`` (relative threshold, Shi-Tomasi
        style)
    min_distance : minimum Euclidean distance (px) between kept
        corners (greedy non-maximum suppression in response order)
    radius : structure-tensor window radius
    min_eigenvalue : absolute floor on ``lambda_min``; pixels below
        it are never corners (flat / edge regions)
    border : exclude a border band of this width; defaults to
        ``radius + 1`` so full windows fit inside the image.

    Returns
    -------
    (N, 2) float array of ``(x, y)`` corner locations (pixel centres).
    """
    img = np.asarray(image, dtype=np.float64)
    h, w = img.shape
    if border is None:
        border = radius + 1
    response = min_eigenvalue_map(img, radius)
    if border > 0:
        response[:border, :] = 0.0
        response[-border:, :] = 0.0
        response[:, :border] = 0.0
        response[:, -border:] = 0.0

    max_response = float(response.max()) if response.size else 0.0
    threshold = max(min_eigenvalue, quality * max_response)
    ys, xs = np.nonzero(response >= threshold)
    if xs.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    scores = response[ys, xs]
    order = np.argsort(-scores)
    kept: list[tuple[float, float]] = []
    min_dist2 = float(min_distance) ** 2
    for idx in order:
        x, y = float(xs[idx]), float(ys[idx])
        if all((x - kx) ** 2 + (y - ky) ** 2 >= min_dist2 for kx, ky in kept):
            kept.append((x, y))
            if len(kept) >= max_corners:
                break
    return np.array(kept, dtype=np.float64).reshape(-1, 2)


def _solve_window(
    ix_win: np.ndarray,
    iy_win: np.ndarray,
    it_win: np.ndarray,
    min_eigenvalue: float,
) -> tuple[np.ndarray, float] | None:
    """Solve the LK normal equations for one window.

    ``ix_win``, ``iy_win``, ``it_win`` are the gradient patches of a
    single window (all the same shape).  Returns
    ``(delta, lambda_min)`` with ``delta`` the least-squares
    displacement solving ``S delta = (-sum Ix It, -sum Iy It)``, or
    ``None`` when the point is rejected because ``lambda_min`` is
    below the threshold (singular / flat structure tensor).
    """
    wx = np.asarray(ix_win, dtype=np.float64).ravel()
    wy = np.asarray(iy_win, dtype=np.float64).ravel()
    wt = np.asarray(it_win, dtype=np.float64).ravel()
    s = np.array(
        [
            [float(wx @ wx), float(wx @ wy)],
            [float(wx @ wy), float(wy @ wy)],
        ]
    )
    rhs = np.array([-float(wx @ wt), -float(wy @ wt)])
    eigenvalues = np.linalg.eigvalsh(s)  # ascending order
    lambda_min = float(eigenvalues[0])
    if lambda_min < min_eigenvalue:
        return None
    delta = np.linalg.solve(s, rhs)
    return delta, lambda_min


def lucas_kanade(
    frame0: np.ndarray,
    frame1: np.ndarray,
    points: np.ndarray,
    radius: int = DEFAULT_WINDOW_RADIUS,
    min_eigenvalue: float = DEFAULT_MIN_EIGENVALUE,
    iterations: int = DEFAULT_ITERATIONS,
    initial_flow: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sparse Lucas-Kanade flow at ``points`` from frame0 to frame1.

    The estimate is refined iteratively: frame1 is warped by the
    current flow (bilinear sampling), the residual displacement is
    solved from the normal equations, and added.  ``It`` is
    ``warped_frame1 - frame0``; the spatial gradients are the average
    of frame0's gradients and the warped frame1's gradients (midpoint
    linearisation, see module docstring).

    Parameters
    ----------
    frame0, frame1 : (H, W) grayscale frames
    points : (N, 2) array of ``(x, y)`` locations in frame0
    radius : window radius (window side = ``2*radius + 1``)
    min_eigenvalue : reject points whose structure-tensor
        ``lambda_min`` is below this (singular / flat windows)
    iterations : warp-and-resolve refinement iterations
    initial_flow : optional (N, 2) starting flow (used by the pyramid
        to warm-start each level)

    Returns
    -------
    flows : (N, 2) estimated ``(u, v)`` per point (0 for rejected)
    status : (N,) bool, True where the point was tracked
    lambda_min : (N,) smaller structure-tensor eigenvalue per point
    """
    f0 = np.asarray(frame0, dtype=np.float64)
    f1 = np.asarray(frame1, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    n = pts.shape[0]
    flows = np.zeros((n, 2), dtype=np.float64)
    if initial_flow is not None:
        flows = np.asarray(initial_flow, dtype=np.float64).reshape(-1, 2).copy()
    status = np.zeros(n, dtype=bool)
    lambda_min = np.zeros(n, dtype=np.float64)
    if n == 0:
        return flows, status, lambda_min

    ix, iy = spatial_gradients(f0)
    h, w = f0.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    for i in range(n):
        x, y = float(pts[i, 0]), float(pts[i, 1])
        u, v = float(flows[i, 0]), float(flows[i, 1])
        ok = False
        lam = 0.0
        for _ in range(max(iterations, 1)):
            # Warp frame1 by the current flow, sampled per window
            # pixel: Iw(p) = I1(p + (u, v)) for p in the window.
            cx, cy = int(round(x)), int(round(y))
            x0, x1 = cx - radius, cx + radius + 1
            y0, y1 = cy - radius, cy + radius + 1
            if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
                ok = False
                break
            win_x = xx[y0:y1, x0:x1] + u
            win_y = yy[y0:y1, x0:x1] + v
            warped = bilinear_sample(f1, win_x, win_y)
            it = warped - f0[y0:y1, x0:x1]
            # Midpoint gradients: average of frame0 gradients and the
            # warped frame1 patch gradients.  spatial_gradients pads
            # the patch borders by edge replication, which is harmless
            # for the outermost window ring.
            ix_w, iy_w = spatial_gradients(warped)
            ix_avg = 0.5 * (ix[y0:y1, x0:x1] + ix_w)
            iy_avg = 0.5 * (iy[y0:y1, x0:x1] + iy_w)
            solved = _solve_window(ix_avg, iy_avg, it, min_eigenvalue)
            if solved is None:
                ok = False
                break
            delta, lam = solved
            u += float(delta[0])
            v += float(delta[1])
            ok = True
            if abs(delta[0]) < 1e-3 and abs(delta[1]) < 1e-3:
                break
        flows[i] = (u, v) if ok else (0.0, 0.0)
        status[i] = ok
        lambda_min[i] = lam
    return flows, status, lambda_min
