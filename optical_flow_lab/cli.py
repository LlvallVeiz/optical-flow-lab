"""Command-line interface: ``python3 -m optical_flow_lab <command>``.

Subcommands
-----------
generate   create a synthetic sequence (.npz) with ground-truth flow
lk         sparse Lucas-Kanade on one frame pair; prints EPE stats
hs         dense Horn-Schunck on one frame pair; prints EPE stats
track      centroid tracking over the whole sequence
evaluate   LK vs pyramidal LK vs Horn-Schunck vs zero-flow baseline
plot       save a PNG (quiver / sparse flow / EPE bars / track)

All numeric output is printed as JSON so it can be piped into other
tools.  ``main()`` returns a process exit code (0 = success).
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import evaluate as ev
from . import horn_schunck as hs_mod
from . import lucas_kanade as lk_mod
from . import pyramid as pyr_mod
from . import synth, tracking, viz


def _pair(seq: synth.Sequence, pair: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if pair < 0 or pair >= len(seq.frames) - 1:
        raise SystemExit(f"--pair must be in [0, {len(seq.frames) - 2}], got {pair}")
    return seq.frames[pair], seq.frames[pair + 1], seq.flows[pair], seq.masks[pair]


def _corners(frame: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    return lk_mod.shi_tomasi_corners(
        frame,
        max_corners=args.max_corners,
        quality=args.quality,
        min_distance=args.min_distance,
        radius=args.window,
    )


def cmd_generate(args: argparse.Namespace) -> int:
    seq = synth.generate_sequence(
        n_frames=args.frames,
        width=args.width,
        height=args.height,
        vx=args.vx,
        vy=args.vy,
        omega=args.omega,
        shape=args.shape,
        radius=args.radius,
        seed=args.seed,
    )
    synth.save_sequence(seq, args.out)
    print(
        json.dumps(
            {
                "out": args.out,
                "frames": int(seq.frames.shape[0]),
                "shape": [int(seq.frames.shape[1]), int(seq.frames.shape[2])],
                "vx": args.vx,
                "vy": args.vy,
                "omega": args.omega,
                "seed": args.seed,
                "object_pixels_frame0": int(seq.masks[0].sum()),
            },
            indent=2,
        )
    )
    return 0


def _object_selector(mask: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Boolean selector: points whose centre pixel lies on the object."""
    if len(points) == 0:
        return np.empty((0,), dtype=bool)
    xs = np.clip(np.round(points[:, 0]).astype(int), 0, mask.shape[1] - 1)
    ys = np.clip(np.round(points[:, 1]).astype(int), 0, mask.shape[0] - 1)
    return mask[ys, xs]


def cmd_lk(args: argparse.Namespace) -> int:
    seq = synth.load_sequence(args.input)
    f0, f1, gt, mask = _pair(seq, args.pair)
    points = _corners(f0, args)
    if args.pyramid:
        flows, status = pyr_mod.pyramidal_lucas_kanade(
            f0, f1, points, levels=args.levels, radius=args.window
        )
        method = f"pyramidal-lk(levels={args.levels})"
    else:
        flows, status, _lam = lk_mod.lucas_kanade(f0, f1, points, radius=args.window)
        method = "lucas-kanade"
    stats = ev.evaluate_sparse(flows, gt, points, status)
    # Boundary points (centre on background, window straddling the
    # object edge) see mixed motion; report object points separately.
    object_stats = ev.evaluate_sparse(flows, gt, points, status & _object_selector(mask, points))
    print(
        json.dumps(
            {"method": method, "pair": args.pair, **stats, "object_points": object_stats},
            indent=2,
        )
    )
    if args.out:
        np.savez_compressed(args.out, points=points, flows=flows, status=status)
        print(f"saved sparse flow to {args.out}", file=sys.stderr)
    return 0


def cmd_hs(args: argparse.Namespace) -> int:
    seq = synth.load_sequence(args.input)
    f0, f1, gt, mask = _pair(seq, args.pair)
    flow = hs_mod.horn_schunck(f0, f1, alpha=args.alpha, iterations=args.iterations)
    stats = ev.evaluate_dense(flow, gt, mask)
    baseline = ev.zero_flow_baseline(gt, mask)
    print(
        json.dumps(
            {
                "method": "horn-schunck",
                "alpha": args.alpha,
                "iterations": args.iterations,
                "pair": args.pair,
                "epe_all": stats["epe_all"],
                "epe_object": stats["epe_masked"],
                "zero_flow_epe_all_mean": baseline["epe_all"]["mean"],
                "zero_flow_epe_object_mean": baseline["epe_masked"]["mean"],
            },
            indent=2,
        )
    )
    if args.out:
        np.savez_compressed(args.out, flow=flow)
        print(f"saved dense flow to {args.out}", file=sys.stderr)
    return 0


def cmd_track(args: argparse.Namespace) -> int:
    seq = synth.load_sequence(args.input)
    track = tracking.track_sequence(seq.frames, threshold=args.threshold)
    errors = tracking.track_errors(track, seq.centers)
    print(
        json.dumps(
            {
                "method": "frame-difference centroid tracking",
                "threshold": args.threshold,
                "track_error_px": errors,
                "positions": [[round(float(x), 2), round(float(y), 2)] for x, y in track["positions"]],
                "true_centers": [[round(float(x), 2), round(float(y), 2)] for x, y in seq.centers],
                "mean_velocity": [
                    round(float(track["velocities"][:, 0].mean()), 3),
                    round(float(track["velocities"][:, 1].mean()), 3),
                ]
                if len(track["velocities"])
                else None,
            },
            indent=2,
        )
    )
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    seq = synth.load_sequence(args.input)
    f0, f1, gt, mask = _pair(seq, args.pair)
    points = _corners(f0, args)

    on_object = _object_selector(mask, points)

    lk_flows, lk_status, _ = lk_mod.lucas_kanade(f0, f1, points, radius=args.window)
    lk_stats = ev.evaluate_sparse(lk_flows, gt, points, lk_status)
    lk_object = ev.evaluate_sparse(lk_flows, gt, points, lk_status & on_object)

    pyr_flows, pyr_status = pyr_mod.pyramidal_lucas_kanade(
        f0, f1, points, levels=args.levels, radius=args.window
    )
    pyr_stats = ev.evaluate_sparse(pyr_flows, gt, points, pyr_status)
    pyr_object = ev.evaluate_sparse(pyr_flows, gt, points, pyr_status & on_object)

    hs_flow = hs_mod.horn_schunck(f0, f1, alpha=args.alpha, iterations=args.iterations)
    hs_stats = ev.evaluate_dense(hs_flow, gt, mask)

    baseline = ev.zero_flow_baseline(gt, mask)
    zero_sparse = ev.evaluate_sparse(np.zeros_like(lk_flows), gt, points, lk_status)

    report = {
        "pair": args.pair,
        "corners": int(len(points)),
        "lucas_kanade": lk_stats,
        "lucas_kanade_object_points": lk_object,
        "pyramidal_lucas_kanade": pyr_stats,
        "pyramidal_lucas_kanade_object_points": pyr_object,
        "horn_schunck": {
            "epe_all": hs_stats["epe_all"],
            "epe_object": hs_stats["epe_masked"],
            "angular_object_deg": hs_stats["angular_masked_deg"],
        },
        "zero_flow_baseline": {
            "dense_epe_all_mean": baseline["epe_all"]["mean"],
            "dense_epe_object_mean": baseline["epe_masked"]["mean"],
            "sparse_epe_mean_at_corners": zero_sparse["mean"],
        },
    }
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"saved report to {args.out}", file=sys.stderr)
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    seq = synth.load_sequence(args.input)
    f0, f1, gt, mask = _pair(seq, args.pair)
    if args.kind == "hs":
        flow = hs_mod.horn_schunck(f0, f1, alpha=args.alpha, iterations=args.iterations)
        viz.plot_quiver(f0, flow, args.out, step=args.step, title=f"Horn-Schunck flow (pair {args.pair})")
    elif args.kind == "lk":
        points = _corners(f0, args)
        flows, status, _ = lk_mod.lucas_kanade(f0, f1, points, radius=args.window)
        viz.plot_sparse_flow(f0, points, flows, status, args.out, title=f"Lucas-Kanade flow (pair {args.pair})")
    elif args.kind == "pyramid":
        points = _corners(f0, args)
        flows, status = pyr_mod.pyramidal_lucas_kanade(
            f0, f1, points, levels=args.levels, radius=args.window
        )
        viz.plot_sparse_flow(
            f0, points, flows, status, args.out, title=f"Pyramidal LK flow (pair {args.pair})"
        )
    elif args.kind == "epe":
        points = _corners(f0, args)
        lk_flows, lk_status, _ = lk_mod.lucas_kanade(f0, f1, points, radius=args.window)
        pyr_flows, pyr_status = pyr_mod.pyramidal_lucas_kanade(
            f0, f1, points, levels=args.levels, radius=args.window
        )
        hs_flow = hs_mod.horn_schunck(f0, f1, alpha=args.alpha, iterations=args.iterations)
        on_object = _object_selector(mask, points)
        results = {
            "zero-flow": ev.zero_flow_baseline(gt, mask)["epe_masked"]["mean"],
            "LK (object pts)": ev.evaluate_sparse(lk_flows, gt, points, lk_status & on_object)["mean"],
            "Pyramidal LK (object pts)": ev.evaluate_sparse(pyr_flows, gt, points, pyr_status & on_object)["mean"],
            "Horn-Schunck (object)": ev.evaluate_dense(hs_flow, gt, mask)["epe_masked"]["mean"],
        }
        viz.plot_epe_bars(results, args.out, title=f"Mean endpoint error, pair {args.pair}")
    elif args.kind == "track":
        track = tracking.track_sequence(seq.frames, threshold=args.threshold)
        viz.plot_track(f0, track["positions"], seq.centers, args.out)
    else:  # pragma: no cover - argparse restricts choices
        raise SystemExit(f"unknown plot kind {args.kind!r}")
    print(json.dumps({"out": args.out, "kind": args.kind, "pair": args.pair}, indent=2))
    return 0


def _add_pair_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="sequence .npz from `generate`")
    parser.add_argument("--pair", type=int, default=0, help="frame pair index (default 0)")


def _add_corner_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--max-corners", type=int, default=100, help="max Shi-Tomasi corners (default 100)")
    parser.add_argument("--quality", type=float, default=0.01, help="corner quality threshold (default 0.01)")
    parser.add_argument("--min-distance", type=float, default=8.0, help="min corner spacing px (default 8)")
    parser.add_argument("--window", type=int, default=lk_mod.DEFAULT_WINDOW_RADIUS, help="LK window radius (default 7)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="optical_flow_lab",
        description="Optical-flow + motion-tracking lab (Lucas-Kanade, Horn-Schunck, pyramid, tracking).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("generate", help="generate a synthetic sequence with ground-truth flow")
    p.add_argument("--out", default="sequence.npz", help="output .npz (default sequence.npz)")
    p.add_argument("--frames", type=int, default=10, help="number of frames (default 10)")
    p.add_argument("--width", type=int, default=128, help="frame width px (default 128)")
    p.add_argument("--height", type=int, default=128, help="frame height px (default 128)")
    p.add_argument("--vx", type=float, default=2.0, help="x velocity px/frame (default 2.0)")
    p.add_argument("--vy", type=float, default=1.0, help="y velocity px/frame (default 1.0)")
    p.add_argument("--omega", type=float, default=0.0, help="rotation rad/frame (default 0)")
    p.add_argument("--shape", choices=["disc", "rect"], default="disc", help="object shape (default disc)")
    p.add_argument("--radius", type=float, default=22.0, help="disc radius px (default 22)")
    p.add_argument("--seed", type=int, default=42, help="RNG seed (default 42)")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("lk", help="sparse Lucas-Kanade on one frame pair")
    _add_pair_args(p)
    _add_corner_args(p)
    p.add_argument("--pyramid", action="store_true", help="use pyramidal LK instead of single-scale")
    p.add_argument("--levels", type=int, default=pyr_mod.DEFAULT_LEVELS, help="pyramid levels (default 4)")
    p.add_argument("--out", default=None, help="optional .npz for points/flows/status")
    p.set_defaults(func=cmd_lk)

    p = sub.add_parser("hs", help="dense Horn-Schunck on one frame pair")
    _add_pair_args(p)
    p.add_argument("--alpha", type=float, default=hs_mod.DEFAULT_ALPHA, help="smoothness weight (default 0.2)")
    p.add_argument("--iterations", type=int, default=hs_mod.DEFAULT_ITERATIONS, help="iterations (default 200)")
    p.add_argument("--out", default=None, help="optional .npz for the dense flow")
    p.set_defaults(func=cmd_hs)

    p = sub.add_parser("track", help="centroid tracking over the whole sequence")
    p.add_argument("--input", required=True, help="sequence .npz from `generate`")
    p.add_argument("--threshold", type=float, default=tracking.DEFAULT_THRESHOLD, help="segmentation threshold (default 0.1)")
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("evaluate", help="compare LK, pyramidal LK, Horn-Schunck and zero-flow")
    _add_pair_args(p)
    _add_corner_args(p)
    p.add_argument("--levels", type=int, default=pyr_mod.DEFAULT_LEVELS, help="pyramid levels (default 4)")
    p.add_argument("--alpha", type=float, default=hs_mod.DEFAULT_ALPHA, help="Horn-Schunck alpha (default 0.2)")
    p.add_argument("--iterations", type=int, default=hs_mod.DEFAULT_ITERATIONS, help="Horn-Schunck iterations (default 200)")
    p.add_argument("--out", default=None, help="optional JSON report path")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("plot", help="save a PNG visualisation")
    _add_pair_args(p)
    _add_corner_args(p)
    p.add_argument("--kind", choices=["hs", "lk", "pyramid", "epe", "track"], default="hs", help="plot kind (default hs)")
    p.add_argument("--out", default="flow.png", help="output PNG (default flow.png)")
    p.add_argument("--step", type=int, default=8, help="quiver stride px (default 8)")
    p.add_argument("--levels", type=int, default=pyr_mod.DEFAULT_LEVELS, help="pyramid levels (default 4)")
    p.add_argument("--alpha", type=float, default=hs_mod.DEFAULT_ALPHA, help="Horn-Schunck alpha (default 0.2)")
    p.add_argument("--iterations", type=int, default=hs_mod.DEFAULT_ITERATIONS, help="Horn-Schunck iterations (default 200)")
    p.add_argument("--threshold", type=float, default=tracking.DEFAULT_THRESHOLD, help="tracking threshold (default 0.1)")
    p.set_defaults(func=cmd_plot)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
