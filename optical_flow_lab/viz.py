"""Matplotlib visualisations (Agg backend, PNG output).

Three figures:

* quiver overlay — flow vectors drawn over the first frame;
* endpoint-error bar chart — mean EPE per method vs the zero-flow
  baseline;
* track overlay — tracked centroids and true centres over a frame.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_quiver(
    frame: np.ndarray,
    flow: np.ndarray,
    path: str,
    step: int = 8,
    title: str = "Optical flow",
) -> str:
    """Quiver overlay of a dense ``(H, W, 2)`` flow field on ``frame``.

    Vectors are drawn every ``step`` pixels.  Note the y-axis: image
    row 0 is at the top, so the plot inverts the y axis and the
    quiver ``v`` component is negated to point the right way.
    """
    h, w = frame.shape
    ys, xs = np.mgrid[0:h:step, 0:w:step]
    u = flow[::step, ::step, 0]
    v = flow[::step, ::step, 1]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(frame, cmap="gray", vmin=0.0, vmax=1.0)
    ax.quiver(xs, ys, u, -v, color="red", angles="xy", scale_units="xy", scale=1.0)
    ax.set_title(title)
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_sparse_flow(
    frame: np.ndarray,
    points: np.ndarray,
    flows: np.ndarray,
    status: np.ndarray,
    path: str,
    title: str = "Sparse Lucas-Kanade flow",
) -> str:
    """Quiver overlay of sparse flow vectors at tracked points."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    fl = np.asarray(flows, dtype=np.float64).reshape(-1, 2)
    ok = np.asarray(status, dtype=bool)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(frame, cmap="gray", vmin=0.0, vmax=1.0)
    if ok.any():
        ax.quiver(
            pts[ok, 0],
            pts[ok, 1],
            fl[ok, 0],
            -fl[ok, 1],
            color="red",
            angles="xy",
            scale_units="xy",
            scale=1.0,
        )
        ax.plot(pts[ok, 0], pts[ok, 1], "c.", markersize=3)
    if (~ok).any():
        ax.plot(pts[~ok, 0], pts[~ok, 1], "yx", markersize=5, label="rejected")
        ax.legend(loc="lower right")
    ax.set_title(title)
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_epe_bars(results: dict[str, float], path: str, title: str = "Mean endpoint error") -> str:
    """Bar chart of mean endpoint error per method (pixels)."""
    names = list(results.keys())
    values = [results[name] for name in names]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, values, color=["gray" if n == "zero-flow" else "steelblue" for n in names])
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylabel("mean endpoint error (px)")
    ax.set_title(title)
    for label in ax.get_xticklabels():
        label.set_rotation(15)
        label.set_ha("right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_track(
    frame: np.ndarray,
    positions: np.ndarray,
    true_centers: np.ndarray | None,
    path: str,
    title: str = "Blob track vs ground truth",
) -> str:
    """Tracked centroids (circles) and true centres (crosses) on a frame."""
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(frame, cmap="gray", vmin=0.0, vmax=1.0)
    pos = np.asarray(positions, dtype=np.float64)
    ax.plot(pos[:, 0], pos[:, 1], "ro-", markersize=4, linewidth=1.2, label="tracked")
    if true_centers is not None:
        truth = np.asarray(true_centers, dtype=np.float64)
        ax.plot(truth[:, 0], truth[:, 1], "cx--", markersize=6, linewidth=1.0, label="true")
    ax.legend(loc="lower right")
    ax.set_title(title)
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
