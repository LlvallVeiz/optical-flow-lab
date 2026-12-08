"""optical_flow_lab — optical flow and motion tracking from scratch.

Pure NumPy (+ Matplotlib for plots).  No OpenCV: gradients, the
structure tensor, Lucas-Kanade, Horn-Schunck, the Gaussian pyramid,
bilinear warping and blob tracking are all implemented in this
package so the math stays visible.

Modules
-------
synth          synthetic sequences with exact ground-truth flow
gradients      central differences, binomial blur, bilinear sampling
lucas_kanade   sparse Lucas-Kanade + Shi-Tomasi corners
horn_schunck   dense Horn-Schunck flow
pyramid        Gaussian pyramid + coarse-to-fine Lucas-Kanade
evaluate       endpoint / angular error vs ground truth
tracking       frame differencing + centroid blob tracking
viz            Matplotlib figures (quiver, EPE bars, tracks)
cli            ``python3 -m optical_flow_lab`` command line
"""

from . import evaluate, gradients, horn_schunck, lucas_kanade, pyramid, synth, tracking
from .lucas_kanade import shi_tomasi_corners
from .pyramid import pyramidal_lucas_kanade
from .synth import generate_sequence

__version__ = "1.0.0"

__all__ = [
    "evaluate",
    "gradients",
    "horn_schunck",
    "lucas_kanade",
    "pyramid",
    "synth",
    "tracking",
    "generate_sequence",
    "shi_tomasi_corners",
    "pyramidal_lucas_kanade",
    "__version__",
]
