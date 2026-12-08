"""End-to-end demo: generate -> LK / HS / pyramid / track -> numbers.

Run from the project root:

    python3 examples/demo.py

Prints the headline measurements from the README and writes no files.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from optical_flow_lab import evaluate as ev  # noqa: E402
from optical_flow_lab import horn_schunck as hs  # noqa: E402
from optical_flow_lab import lucas_kanade as lk  # noqa: E402
from optical_flow_lab import pyramid as pyr  # noqa: E402
from optical_flow_lab import synth, tracking  # noqa: E402


def object_points(mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    xs = np.clip(np.round(points[:, 0]).astype(int), 0, mask.shape[1] - 1)
    ys = np.clip(np.round(points[:, 1]).astype(int), 0, mask.shape[0] - 1)
    return mask[ys, xs]


def main() -> int:
    print("=== optical-flow-lab demo ===\n")

    seq = synth.generate_sequence(n_frames=10, vx=2.0, vy=1.0, seed=42)
    f0, f1, gt, mask = seq.frames[0], seq.frames[1], seq.flows[0], seq.masks[0]
    points = lk.shi_tomasi_corners(f0, max_corners=100)
    on_object = object_points(mask, points)

    flows, status, _ = lk.lucas_kanade(f0, f1, points)
    lk_stats = ev.evaluate_sparse(flows, gt, points, status & on_object)
    print(f"[LK]  translation (2.0, 1.0) px, {lk_stats['tracked']} object points")
    print(f"      mean EPE = {lk_stats['mean']:.4f} px  (median {lk_stats['median']:.4f})")

    hs_flow = hs.horn_schunck(f0, f1, alpha=0.2, iterations=200)
    hs_stats = ev.evaluate_dense(hs_flow, gt, mask)
    zero = ev.zero_flow_baseline(gt, mask)
    print("[HS]  dense flow, alpha=0.2, 200 iterations")
    print(
        f"      mean EPE all pixels = {hs_stats['epe_all']['mean']:.3f} px "
        f"(zero-flow {zero['epe_all']['mean']:.3f})"
    )
    print(
        f"      mean EPE on object  = {hs_stats['epe_masked']['mean']:.3f} px "
        f"(zero-flow {zero['epe_masked']['mean']:.3f})"
    )

    fast = synth.generate_sequence(n_frames=3, vx=12.0, vy=0.0, seed=42)
    g0, g1, gt2, mask2 = fast.frames[0], fast.frames[1], fast.flows[0], fast.masks[0]
    pts2 = lk.shi_tomasi_corners(g0, max_corners=100)
    on_obj2 = object_points(mask2, pts2)
    single, s_status, _ = lk.lucas_kanade(g0, g1, pts2)
    pyramidal, p_status = pyr.pyramidal_lucas_kanade(g0, g1, pts2, levels=4)
    s_stats = ev.evaluate_sparse(single, gt2, pts2, s_status & on_obj2)
    p_stats = ev.evaluate_sparse(pyramidal, gt2, pts2, p_status & on_obj2)
    print("[PYR] 12 px shift, object points")
    print(f"      single-scale LK mean EPE = {s_stats['mean']:.3f} px")
    print(f"      pyramidal LK    mean EPE = {p_stats['mean']:.6f} px")

    track = tracking.track_sequence(seq.frames)
    errors = tracking.track_errors(track, seq.centers)
    velocity = track["velocities"].mean(axis=0)
    print("[TRK] centroid tracking, 10 frames")
    print(f"      mean centre error = {errors['mean']:.3f} px, max = {errors['max']:.3f} px")
    print(f"      recovered velocity = ({velocity[0]:.2f}, {velocity[1]:.2f}) px/frame (true (2.00, 1.00))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
