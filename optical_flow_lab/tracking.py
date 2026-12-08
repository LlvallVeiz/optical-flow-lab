"""Blob tracking by frame differencing + centroid.

Pipeline per frame:

1. Estimate the background intensity as the median of the frame's
   border pixels (the object never touches the border in these
   synthetic sequences, so the border is pure background).
2. Segment the object with a threshold on ``|I - background|``.
   This is background subtraction — a frame difference against a
   background model rather than against the previous frame.
   Differencing against the *previous* frame instead yields two
   blobs (where the object was and where it is), whose centroid sits
   halfway between the two positions; the background-model version
   gives the object's actual position, which is what tracking needs.
   The plain consecutive-frame difference is still provided
   (:func:`frame_difference`) and used as a motion sanity check.
3. Keep the largest connected component (4-connectivity flood fill
   implemented from scratch) to reject stray pixels.
4. The track position is the component's centroid
   ``(mean x, mean y)``.  For a symmetric shape (disc, rectangle)
   the centroid equals the true centre up to pixel discretisation,
   and rotation about the centre does not move it.

Velocity between frames is the difference of successive centroids.
"""

from __future__ import annotations

from collections import deque

import numpy as np

DEFAULT_THRESHOLD = 0.1  # |I - background| above this counts as object


def frame_difference(
    frame0: np.ndarray, frame1: np.ndarray, threshold: float = DEFAULT_THRESHOLD
) -> np.ndarray:
    """Boolean mask of pixels that changed between two frames.

    ``|frame1 - frame0| > threshold``.  For a translating object this
    marks the union of the old and new silhouettes (minus overlap).
    """
    diff = np.abs(
        np.asarray(frame1, dtype=np.float64) - np.asarray(frame0, dtype=np.float64)
    )
    return diff > threshold


def background_intensity(frame: np.ndarray) -> float:
    """Median intensity of the frame's border pixels."""
    f = np.asarray(frame, dtype=np.float64)
    border = np.concatenate([f[0, :], f[-1, :], f[:, 0], f[:, -1]])
    return float(np.median(border))


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest 4-connected component of a boolean mask.

    Breadth-first flood fill from scratch.  Returns an all-False mask
    when the input has no True pixels.
    """
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    visited = np.zeros_like(m)
    best: list[tuple[int, int]] = []
    ys, xs = np.nonzero(m)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        component: list[tuple[int, int]] = []
        queue: deque[tuple[int, int]] = deque([(y0, x0)])
        visited[y0, x0] = True
        while queue:
            y, x = queue.popleft()
            component.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))
        if len(component) > len(best):
            best = component
    out = np.zeros_like(m)
    for y, x in best:
        out[y, x] = True
    return out


def centroid(mask: np.ndarray) -> tuple[float, float] | None:
    """Centroid ``(x, y)`` of a boolean mask, or None if empty."""
    ys, xs = np.nonzero(np.asarray(mask, dtype=bool))
    if xs.size == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def segment_object(frame: np.ndarray, threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Object mask for one frame: threshold vs background, largest blob."""
    f = np.asarray(frame, dtype=np.float64)
    mask = np.abs(f - background_intensity(f)) > threshold
    return largest_component(mask)


def track_sequence(
    frames: np.ndarray, threshold: float = DEFAULT_THRESHOLD
) -> dict:
    """Track the moving blob through a sequence.

    Returns a dict with:

    * ``positions``: (T, 2) centroids ``(x, y)`` (NaN where the
      object was not found);
    * ``velocities``: (T-1, 2) centroid differences per frame;
    * ``areas``: (T,) object-mask pixel counts;
    * ``motion_pixels``: (T-1,) consecutive frame-difference counts
      (motion sanity check: > 0 while the object moves).
    """
    seq = np.asarray(frames, dtype=np.float64)
    t_count = seq.shape[0]
    positions = np.full((t_count, 2), np.nan)
    areas = np.zeros(t_count, dtype=int)
    for t in range(t_count):
        mask = segment_object(seq[t], threshold)
        areas[t] = int(mask.sum())
        c = centroid(mask)
        if c is not None:
            positions[t] = c
    velocities = np.diff(positions, axis=0) if t_count > 1 else np.empty((0, 2))
    motion = np.array(
        [
            int(frame_difference(seq[t], seq[t + 1], threshold).sum())
            for t in range(t_count - 1)
        ],
        dtype=int,
    )
    return {
        "positions": positions,
        "velocities": velocities,
        "areas": areas,
        "motion_pixels": motion,
    }


def track_errors(track: dict, true_centers: np.ndarray) -> dict[str, float]:
    """Distance between tracked centroids and true centres."""
    positions = np.asarray(track["positions"], dtype=np.float64)
    truth = np.asarray(true_centers, dtype=np.float64)
    diff = positions - truth
    dist = np.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2)
    finite = dist[np.isfinite(dist)]
    if finite.size == 0:
        return {"mean": float("nan"), "max": float("nan"), "n": 0}
    return {"mean": float(finite.mean()), "max": float(finite.max()), "n": int(finite.size)}
