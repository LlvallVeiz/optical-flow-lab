"""Flow evaluation against ground truth.

Metrics
-------
Endpoint error (EPE) is the Euclidean distance between the estimated
and true flow vectors at a pixel,

    EPE = sqrt( (u - u_gt)^2 + (v - v_gt)^2 )   [pixels].

Angular error (Barron et al.) measures the angle between the
3-D vectors ``(u, v, 1)`` and ``(u_gt, v_gt, 1)``:

    cos(theta) = (u u_gt + v v_gt + 1)
                 / ( sqrt(u^2 + v^2 + 1) sqrt(u_gt^2 + v_gt^2 + 1) ).

The zero-flow baseline (predicting ``(0, 0)`` everywhere) is reported
alongside every result: a method that cannot beat it has learned
nothing.  For the synthetic sequences in this lab the zero-flow mean
EPE equals the object-area fraction times the object speed, which
makes it a meaningful yardstick.

Summaries report mean and median EPE (the median is robust to the
handful of border pixels where any method struggles), optionally
restricted to a mask (e.g. the object mask).
"""

from __future__ import annotations

import numpy as np


def endpoint_error_map(flow: np.ndarray, gt_flow: np.ndarray) -> np.ndarray:
    """Per-pixel endpoint error ``|flow - gt_flow|`` for dense fields."""
    est = np.asarray(flow, dtype=np.float64)
    gt = np.asarray(gt_flow, dtype=np.float64)
    diff = est - gt
    return np.sqrt(diff[..., 0] ** 2 + diff[..., 1] ** 2)


def angular_error_map(flow: np.ndarray, gt_flow: np.ndarray) -> np.ndarray:
    """Per-pixel angular error in degrees (Barron's (u, v, 1) angle)."""
    est = np.asarray(flow, dtype=np.float64)
    gt = np.asarray(gt_flow, dtype=np.float64)
    num = est[..., 0] * gt[..., 0] + est[..., 1] * gt[..., 1] + 1.0
    den = np.sqrt(est[..., 0] ** 2 + est[..., 1] ** 2 + 1.0) * np.sqrt(
        gt[..., 0] ** 2 + gt[..., 1] ** 2 + 1.0
    )
    cosang = np.clip(num / den, -1.0, 1.0)
    return np.degrees(np.arccos(cosang))


def summarize_errors(
    errors: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, float]:
    """Mean / median / max of an error map, optionally within ``mask``."""
    err = np.asarray(errors, dtype=np.float64)
    if mask is not None:
        err = err[np.asarray(mask, dtype=bool)]
    if err.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "max": float("nan"), "n": 0}
    return {
        "mean": float(err.mean()),
        "median": float(np.median(err)),
        "max": float(err.max()),
        "n": int(err.size),
    }


def evaluate_dense(
    flow: np.ndarray, gt_flow: np.ndarray, mask: np.ndarray | None = None
) -> dict[str, dict[str, float]]:
    """Endpoint + angular error summaries for a dense flow field."""
    epe = endpoint_error_map(flow, gt_flow)
    ang = angular_error_map(flow, gt_flow)
    result = {
        "epe_all": summarize_errors(epe),
        "angular_all_deg": summarize_errors(ang),
    }
    if mask is not None:
        result["epe_masked"] = summarize_errors(epe, mask)
        result["angular_masked_deg"] = summarize_errors(ang, mask)
    return result


def zero_flow_baseline(gt_flow: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Error of predicting zero flow everywhere (the baseline to beat)."""
    gt = np.asarray(gt_flow, dtype=np.float64)
    zero = np.zeros_like(gt)
    return evaluate_dense(zero, gt, mask)


def sample_gt_flow(gt_flow: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Ground-truth flow at sparse ``points`` (nearest pixel)."""
    gt = np.asarray(gt_flow, dtype=np.float64)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    h, w = gt.shape[:2]
    xs = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    ys = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return gt[ys, xs]


def evaluate_sparse(
    flows: np.ndarray,
    gt_flow: np.ndarray,
    points: np.ndarray,
    status: np.ndarray | None = None,
) -> dict[str, float]:
    """Endpoint-error summary for sparse flow estimates.

    Only points with ``status == True`` are scored (rejected points
    have no estimate).  ``tracked`` reports how many points were
    scored out of ``total``.
    """
    est = np.asarray(flows, dtype=np.float64).reshape(-1, 2)
    gt_at_points = sample_gt_flow(gt_flow, points)
    diff = est - gt_at_points
    epe = np.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2)
    total = int(epe.size)
    if status is not None:
        keep = np.asarray(status, dtype=bool)
        epe = epe[keep]
    if epe.size == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "max": float("nan"),
            "tracked": 0,
            "total": total,
        }
    return {
        "mean": float(epe.mean()),
        "median": float(np.median(epe)),
        "max": float(epe.max()),
        "tracked": int(epe.size),
        "total": total,
    }
