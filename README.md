# optical-flow-lab

Optical flow and motion tracking built from scratch in pure Python
(NumPy + Matplotlib, **no OpenCV**). Every piece of the math —
gradients, the structure tensor, Lucas–Kanade, Horn–Schunck, the
Gaussian pyramid, bilinear warping, blob tracking — is implemented in
this package so it can be read, tested, and measured against exact
ground truth.

The lab generates synthetic frame sequences of a textured shape
translating (and optionally rotating) over a flat background. Because
the motion is chosen by the generator, the true optical flow is known
for every pixel, which makes honest evaluation possible: endpoint
error in pixels, not "looks about right".

## What's inside

| Module | Contents |
|---|---|
| `optical_flow_lab/synth.py` | Synthetic sequences (disc/rect, translation + rotation, seeded RNG) with per-pixel ground-truth flow, object masks and true centres |
| `optical_flow_lab/gradients.py` | Central-difference gradients, binomial Gaussian blur, bilinear sampling/warping, integral-image box sums |
| `optical_flow_lab/lucas_kanade.py` | Shi–Tomasi corner selection (min eigenvalue of the structure tensor) + iterative sparse Lucas–Kanade |
| `optical_flow_lab/horn_schunck.py` | Dense Horn–Schunck flow with smoothness weight `alpha` |
| `optical_flow_lab/pyramid.py` | Gaussian pyramid (blur + subsample ×2) and coarse-to-fine pyramidal Lucas–Kanade |
| `optical_flow_lab/evaluate.py` | Endpoint error, angular error, zero-flow baseline, sparse/dense summaries |
| `optical_flow_lab/tracking.py` | Frame differencing, background segmentation, largest blob, centroid tracking |
| `optical_flow_lab/viz.py` | Matplotlib figures (Agg): quiver overlays, EPE bar chart, track overlay |
| `optical_flow_lab/cli.py` | `python3 -m optical_flow_lab` with subcommands `generate`, `lk`, `hs`, `track`, `evaluate`, `plot` |

## The math

### Brightness constancy

Optical flow assumes a point keeps its intensity as it moves:
`I(x + u, y + v, t + 1) = I(x, y, t)`. Linearising with a first-order
Taylor expansion gives one equation per pixel, the optical-flow
constraint equation:

```
Ix·u + Iy·v + It = 0
```

where `Ix`, `Iy` are spatial derivatives (central differences:
`Ix = (I(x+1,y) − I(x−1,y))/2`) and `It = I1 − I0`. One equation,
two unknowns — the aperture problem. The two classical escapes are
Lucas–Kanade (assume locally constant flow) and Horn–Schunck (assume
globally smooth flow).

### Lucas–Kanade (sparse)

Assume `(u, v)` is constant inside a window `W` around the point.
Stacking the constraint equations over the window gives `A·[u,v]ᵀ = b`
with `A = [Ix, Iy]` per pixel and `b = −It`. The least-squares
solution satisfies the 2×2 normal equations

```
(AᵀA) [u, v]ᵀ = Aᵀb,     AᵀA = [[ΣIx²,  ΣIxIy],
                                [ΣIxIy, ΣIy² ]]
```

`AᵀA` is the **structure tensor**. The system is solvable only when
the window contains gradients in at least two directions.
**Shi–Tomasi** corner selection scores each pixel by the smaller
eigenvalue `λmin` of the structure tensor and keeps local maxima
above a threshold; flat regions (`λmin ≈ 0`) and straight edges (one
small eigenvalue) are rejected — those points are exactly where LK
would be singular.

The implementation refines iteratively: warp frame 1 by the current
flow (bilinear interpolation), solve for the residual, add it. The
spatial gradients are the average of frame 0's and the warped
frame 1's gradients (midpoint linearisation), which reduces
sub-pixel bias.

### Horn–Schunck (dense)

Minimise over all pixels

```
E(u,v) = ∫ [ (Ix·u + Iy·v + It)² + α²(|∇u|² + |∇v|²) ] dx dy
```

(data term + smoothness term). The fixed-point iteration is

```
u ← ū − Ix·(Ix·ū + Iy·v̄ + It) / (α² + Ix² + Iy²)
v ← v̄ − Iy·(Ix·ū + Iy·v̄ + It) / (α² + Ix² + Iy²)
```

where `ū`, `v̄` are 3×3 local averages with kernel
`(1/12)·[[1,2,1],[2,0,2],[1,2,1]]`. Intensities here are in [0, 1],
so gradients are ~0.01–0.3 /px and the default `α = 0.2`
(`α² = 0.04`) sits mid-range: strong enough to fill flow across flat
areas, weak enough not to shrink the object's motion to zero. (On a
0–255 intensity scale the equivalent α would be 255× larger.)
Information propagates roughly one pixel per iteration through the
averaging step, hence the default of 200 iterations.

### Pyramidal Lucas–Kanade

Single-scale LK linearises around zero motion, so it fails when the
displacement exceeds the texture's correlation length (a few pixels).
The pyramid fixes this coarse-to-fine:

1. Build a Gaussian pyramid: blur with the binomial kernel
   `[1, 4, 6, 4, 1]/16`, subsample by 2, repeat. (Blurring before
   subsampling prevents aliasing.)
2. At the coarsest level a 12 px displacement is only
   `12 / 2³ = 1.5 px` — small enough for plain LK.
3. Scale the flow by 2, warp the next finer level, solve for the
   residual. Repeat to full resolution.

The `λmin` rejection threshold is scaled by `4^(−level)` at coarse
levels because blurred, subsampled gradients are weaker; without the
scaling, coarse levels would reject every point.

### Tracking

Per frame: estimate the background intensity (median of border
pixels), threshold `|I − background|`, keep the largest connected
component (4-connectivity flood fill), take its centroid. For a
symmetric shape the centroid equals the true centre up to pixel
discretisation, and rotation about the centre does not move it.
Plain consecutive-frame differencing (`|I_t − I_{t−1}|`) is included
as a motion check; note its mask covers both the old and new
silhouettes, so its centroid would sit between the two positions —
background-model differencing is what gives the actual position.

### Evaluation

Endpoint error `EPE = √((u−u_gt)² + (v−v_gt)²)` in pixels (mean and
median), Barron angular error between `(u, v, 1)` vectors in degrees,
and a zero-flow baseline (predict `(0,0)` everywhere) reported with
every result. A method that cannot beat zero flow has learned
nothing. Sparse results are scored on tracked points whose centre
lies on the object — boundary points whose windows straddle the
object edge see mixed motion and are reported separately by the
tests, not hidden.

## Measured results (seed 42, 128×128)

| Scenario | Result |
|---|---|
| LK, translation (2.0, 1.0) px, object points | mean EPE **0.0007 px** (20 points) — integer shifts of bilinear-rendered texture are recovered almost exactly |
| LK, sub-pixel rect (0.6, −0.4) px, object points | mean EPE **0.32 px** (includes edge-straddling points; interior-only ≈ 0.21 px) |
| LK, rotation ω=0.03 rad/frame + (1.0, 0.5) px | mean EPE **0.34 px** (flow varies across the window, violating LK's constant-flow assumption) |
| Horn–Schunck (α=0.2, 200 iters), (2.0, 1.0) px | mean EPE **0.152 px** all pixels vs zero-flow **0.207 px**; on object **0.627 px** vs zero-flow **2.236 px** |
| 12 px shift, single-scale LK | mean EPE **7.21 px** (linearisation fails, as expected) |
| 12 px shift, pyramidal LK (4 levels) | mean EPE **≈ 0 px** (integer shift); non-integer (11.3, 4.6) px: **0.31 px** vs single-scale 7.11 px |
| Centroid tracking, 10 frames (2.0, 1.0) px/frame | mean centre error **0.0 px**, recovered velocity exactly (2.0, 1.0) |

Honest caveats: synthetic bilinear-rendered textures are kinder than
real camera footage (no noise, no occlusions, no illumination
change), so absolute errors here are a lower bound on real-world
performance. The comparisons between methods — pyramid vs
single-scale, HS vs zero-flow — are the meaningful part.

## Parameters (defaults, all documented in code)

| Parameter | Default | Meaning |
|---|---|---|
| `vx, vy` | 2.0, 1.0 px/frame | object translation |
| `omega` | 0.0 rad/frame | object rotation |
| `radius` / `rect_w×rect_h` | 22 px / 46×34 px | object size |
| `seed` | 42 | texture RNG seed (fully deterministic) |
| LK window radius | 7 (15×15 window) | structure-tensor / solve window |
| `min_eigenvalue` | 1e-4 | reject points with λmin below this |
| LK iterations | 5 | warp-and-resolve refinements |
| Corner `quality` | 0.01 | keep λmin ≥ quality × max λmin |
| Corner `min_distance` | 8 px | greedy non-maximum suppression |
| HS `alpha` | 0.2 | smoothness weight for intensities in [0, 1] |
| HS iterations | 200 | fixed-point iterations |
| Pyramid levels | 4 | 128→64→32→16 |
| Tracking threshold | 0.1 | `|I − background|` object threshold |
| Texture | white noise, 2× binomial blur, rescaled to [0.45, 0.95]; background 0.15 | smooth texture so gradients exist in all directions while the linearisation stays valid |

## Usage

Requirements: Python 3.12, NumPy, Matplotlib. No build step — run
from the project root.

```bash
# 1. Generate a synthetic sequence with ground truth
python3 -m optical_flow_lab generate --out seq.npz --frames 10 --vx 2 --vy 1 --seed 42

# 2. Sparse Lucas-Kanade on frame pair 0 (JSON stats on stdout)
python3 -m optical_flow_lab lk --input seq.npz --pair 0
python3 -m optical_flow_lab lk --input seq.npz --pair 0 --pyramid --levels 4

# 3. Dense Horn-Schunck
python3 -m optical_flow_lab hs --input seq.npz --pair 0 --alpha 0.2 --iterations 200

# 4. Centroid tracking over the whole sequence
python3 -m optical_flow_lab track --input seq.npz

# 5. Head-to-head evaluation (LK vs pyramidal LK vs HS vs zero-flow)
python3 -m optical_flow_lab evaluate --input seq.npz --pair 0 --out report.json

# 6. Plots (PNG): hs quiver | lk | pyramid | epe bars | track
python3 -m optical_flow_lab plot --input seq.npz --kind hs --out flow.png
python3 -m optical_flow_lab plot --input seq.npz --kind epe --out epe.png
python3 -m optical_flow_lab plot --input seq.npz --kind track --out track.png
```

Large-displacement demo:

```bash
python3 -m optical_flow_lab generate --out fast.npz --frames 3 --vx 12 --vy 0
python3 -m optical_flow_lab lk --input fast.npz            # single-scale: fails (~7 px EPE)
python3 -m optical_flow_lab lk --input fast.npz --pyramid  # pyramidal: recovers it
```

Or run the scripted demo (prints the headline numbers, writes
nothing):

```bash
python3 examples/demo.py
```

Library use:

```python
from optical_flow_lab import synth, lucas_kanade as lk, evaluate as ev

seq = synth.generate_sequence(n_frames=10, vx=2.0, vy=1.0, seed=42)
points = lk.shi_tomasi_corners(seq.frames[0], max_corners=100)
flows, status, _ = lk.lucas_kanade(seq.frames[0], seq.frames[1], points)
print(ev.evaluate_sparse(flows, seq.flows[0], points, status))
```

## Tests

74 tests, `unittest` (no pytest needed):

```bash
python3 -m unittest discover -s tests -t . -v
```

Coverage highlights: LK recovers a known (2.0, 1.0) px translation
with mean EPE < 0.3 px on object points; flat regions and straight
edges yield no corners and rejected points; Horn–Schunck beats the
zero-flow baseline overall and on the object; pyramidal LK recovers
12 px and non-integer (11.3, 4.6) px shifts that single-scale LK
misses; seeded generation is bit-identical across runs; centroid
tracking follows the object (mean error < 0.5 px); CLI smoke tests
run `generate → lk → evaluate` via subprocess and check exit codes
and output files.

## Project layout

```
optical-flow-lab/
├── optical_flow_lab/     # package (see module table above)
│   ├── __init__.py  __main__.py  cli.py
│   ├── synth.py  gradients.py  lucas_kanade.py  horn_schunck.py
│   ├── pyramid.py  evaluate.py  tracking.py  viz.py
├── tests/                # unittest suite (74 tests)
├── examples/demo.py      # scripted end-to-end demo
├── pyproject.toml
└── README.md
```
