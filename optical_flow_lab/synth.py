"""Synthetic frame-sequence generator with known ground-truth flow.

The generator renders a single textured shape (disc or rectangle)
moving over a flat background.  Because the motion is chosen by us,
the exact optical flow between consecutive frames is known for every
pixel:

* background pixels have flow ``(0, 0)``;
* object pixels have flow equal to the rigid-body displacement of
  that pixel between the two frames.

Motion model
------------
At time ``t`` the object centre is ``c_t = c_0 + t * (vx, vy)`` and
the object orientation is ``theta_t = t * omega`` (``omega`` in
radians per frame, 0 by default).  A pixel at position ``p`` that
belongs to the object at time ``t`` sits at object-relative
coordinates ``r = R(-theta_t) (p - c_t)``.  One frame later the same
material point is at ``p' = c_{t+1} + R(theta_{t+1}) r``, so the
ground-truth flow is ``p' - p``.  For pure translation this reduces
to the constant ``(vx, vy)`` on the object; with rotation the flow
varies across the object as ``R(omega) r - r + (vx, vy)``.

Texture
-------
The object is filled with a smooth random texture: white noise from a
seeded RNG, low-pass filtered with the binomial kernel
[1, 4, 6, 4, 1] / 16 (two passes), then rescaled into
``[texture_min, texture_max]``.  Smoothing matters: white noise has
almost all its energy at the Nyquist frequency, where the
linearised brightness-constancy equation breaks down even for
sub-pixel motion.  The blurred texture has a correlation length of a
few pixels, so gradients exist in all directions (the structure
tensor is well conditioned) while the linearisation stays usable.

The texture lives on a square canvas in object coordinates and is
sampled with bilinear interpolation, so sub-pixel translations and
rotations render correctly.

Determinism: all randomness comes from ``numpy.random.default_rng``
seeded with the ``seed`` parameter, so the same seed always produces
bit-identical frames.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .gradients import bilinear_sample, gaussian_blur

# Default rendering constants.  Intensities are in [0, 1].  The
# background is deliberately well separated from the texture range so
# that simple thresholding (used by the tracker) can segment the
# object, while the texture itself spans a wide range so gradients
# are strong.
BACKGROUND_INTENSITY = 0.15
TEXTURE_MIN = 0.45
TEXTURE_MAX = 0.95
TEXTURE_CANVAS = 160  # side length (px) of the square texture canvas
TEXTURE_BLUR_PASSES = 2  # binomial blur passes applied to the noise


@dataclass
class Sequence:
    """A generated sequence plus its ground truth.

    Attributes
    ----------
    frames : (T, H, W) float array in [0, 1]
    flows : (T-1, H, W, 2) float array; ``flows[t]`` is the
        ground-truth flow from frame ``t`` to frame ``t+1`` as
        ``(u, v) = (dx, dy)`` per pixel.
    masks : (T, H, W) bool array; object mask per frame.
    centers : (T, 2) float array of true object centres ``(x, y)``.
    params : dict with the generation parameters actually used.
    """

    frames: np.ndarray
    flows: np.ndarray
    masks: np.ndarray
    centers: np.ndarray
    params: dict


def make_texture(seed: int, size: int = TEXTURE_CANVAS) -> np.ndarray:
    """Create the smooth random object texture for ``seed``.

    White noise is blurred ``TEXTURE_BLUR_PASSES`` times with the
    binomial kernel and linearly rescaled into
    ``[TEXTURE_MIN, TEXTURE_MAX]``.
    """
    rng = np.random.default_rng(seed)
    texture = rng.random((size, size))
    for _ in range(TEXTURE_BLUR_PASSES):
        texture = gaussian_blur(texture)
    lo, hi = float(texture.min()), float(texture.max())
    if hi - lo < 1e-12:  # pragma: no cover - cannot happen for noise
        return np.full((size, size), 0.5 * (TEXTURE_MIN + TEXTURE_MAX))
    texture = TEXTURE_MIN + (texture - lo) * (TEXTURE_MAX - TEXTURE_MIN) / (hi - lo)
    return texture


def _rotation(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def generate_sequence(
    n_frames: int = 10,
    width: int = 128,
    height: int = 128,
    vx: float = 2.0,
    vy: float = 1.0,
    omega: float = 0.0,
    shape: str = "disc",
    radius: float = 22.0,
    rect_w: float = 46.0,
    rect_h: float = 34.0,
    seed: int = 42,
    center0: tuple[float, float] | None = None,
    background: float = BACKGROUND_INTENSITY,
) -> Sequence:
    """Generate a synthetic sequence with ground-truth flow.

    Parameters
    ----------
    n_frames : number of frames (>= 2 to have at least one flow field)
    width, height : frame size in pixels
    vx, vy : object translation per frame, in pixels
    omega : object rotation per frame, in radians (0 = no rotation)
    shape : ``"disc"`` or ``"rect"``
    radius : disc radius in pixels
    rect_w, rect_h : rectangle size in pixels
    seed : RNG seed for the texture (fully deterministic)
    center0 : initial object centre ``(x, y)``; defaults to a position
        that keeps the object inside the frame for the whole sequence
        when possible (frame centre shifted back by half the total
        travel).
    background : constant background intensity

    Returns
    -------
    Sequence with frames, per-pair ground-truth flows, object masks
    and true centres.
    """
    if n_frames < 1:
        raise ValueError("n_frames must be >= 1")
    if shape not in ("disc", "rect"):
        raise ValueError(f"shape must be 'disc' or 'rect', got {shape!r}")

    texture = make_texture(seed)
    tex_c = TEXTURE_CANVAS / 2.0

    if center0 is None:
        # Start half the total travel before the frame centre so the
        # object stays in view for typical velocities.
        travel_x = vx * (n_frames - 1)
        travel_y = vy * (n_frames - 1)
        center0 = (width / 2.0 - travel_x / 2.0, height / 2.0 - travel_y / 2.0)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    frames = np.empty((n_frames, height, width), dtype=np.float64)
    masks = np.zeros((n_frames, height, width), dtype=bool)
    centers = np.empty((n_frames, 2), dtype=np.float64)
    # Object-relative coordinates per frame, kept to build exact flows.
    rel_coords = np.empty((n_frames, height, width, 2), dtype=np.float64)

    for t in range(n_frames):
        cx = center0[0] + vx * t
        cy = center0[1] + vy * t
        centers[t] = (cx, cy)
        theta = omega * t
        rot_inv = _rotation(-theta)
        # r = R(-theta) (p - c)
        dx = xx - cx
        dy = yy - cy
        rx = rot_inv[0, 0] * dx + rot_inv[0, 1] * dy
        ry = rot_inv[1, 0] * dx + rot_inv[1, 1] * dy
        rel_coords[t, ..., 0] = rx
        rel_coords[t, ..., 1] = ry

        if shape == "disc":
            mask = rx * rx + ry * ry <= radius * radius
        else:
            mask = (np.abs(rx) <= rect_w / 2.0) & (np.abs(ry) <= rect_h / 2.0)
        masks[t] = mask

        sampled = bilinear_sample(texture, rx + tex_c, ry + tex_c)
        frames[t] = np.where(mask, sampled, background)

    flows = np.zeros((max(n_frames - 1, 0), height, width, 2), dtype=np.float64)
    for t in range(n_frames - 1):
        # Material point at p (frame t) moves to
        # p' = c_{t+1} + R(theta_{t+1}) r, with r from frame t.
        rot_next = _rotation(omega * (t + 1))
        rx = rel_coords[t, ..., 0]
        ry = rel_coords[t, ..., 1]
        px = centers[t + 1, 0] + rot_next[0, 0] * rx + rot_next[0, 1] * ry
        py = centers[t + 1, 1] + rot_next[1, 0] * rx + rot_next[1, 1] * ry
        flow = np.stack([px - xx, py - yy], axis=-1)
        # Only pixels that are object in frame t carry the object flow.
        flows[t] = np.where(masks[t][..., None], flow, 0.0)

    params = {
        "n_frames": n_frames,
        "width": width,
        "height": height,
        "vx": vx,
        "vy": vy,
        "omega": omega,
        "shape": shape,
        "radius": radius,
        "rect_w": rect_w,
        "rect_h": rect_h,
        "seed": seed,
        "center0": tuple(center0),
        "background": background,
    }
    return Sequence(frames=frames, flows=flows, masks=masks, centers=centers, params=params)


def save_sequence(seq: Sequence, path: str) -> None:
    """Save a sequence to a ``.npz`` file (frames, flows, masks, centres)."""
    np.savez_compressed(
        path,
        frames=seq.frames,
        flows=seq.flows,
        masks=seq.masks,
        centers=seq.centers,
        params=np.array([seq.params], dtype=object),
    )


def load_sequence(path: str) -> Sequence:
    """Load a sequence saved with :func:`save_sequence`."""
    data = np.load(path, allow_pickle=True)
    params = {}
    if "params" in data:
        stored = data["params"]
        if stored.size:
            params = dict(stored.flat[0])
    return Sequence(
        frames=data["frames"],
        flows=data["flows"],
        masks=data["masks"],
        centers=data["centers"],
        params=params,
    )
