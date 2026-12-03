"""nagatapatch: improved Nagata-patch interpolation for machining simulation.

Reference implementation accompanying:

    K. Terada and A. Beaucamp, "Enhanced Nagata patches and their
    application to simulation of surface machining" (submitted).

The package provides:

* the original quadratic Nagata edge curve and triangular patch
  (T. Nagata, Comput. Aided Geom. Des. 22 (2005) 327-347);
* the improved edge curve with midpoint-passing condition (diagonal
  parameter q) and exponent-controlled bump function (alpha1, alpha2);
* the improved triangular patch with interior centroid correction based
  on an analytic Poisson solution mapped by skew coordinates;
* voxel / dexel / Nagata-patch ball-end milling simulations with a
  common error metric and data-volume accounting;
* an adaptively sampled distance field (ADF) baseline (octree with
  trilinear interpolation and surface-localised refinement).
"""

from .edge import (
    normalize,
    curvature_vector,
    nagata_edge,
    bump,
    bump_batch,
    improved_edge,
    improved_edge_batch,
    edge_curvature,
    edge_curvature_batch,
    diag_q_from_midpoint,
)
from .patch import (
    skewed_poisson,
    poisson_weight,
    nagata_tri_patch,
    improved_tri_patch,
    sample_tri_domain,
    tri_faces,
)
from .optimize import fit_alphas, search_alphas
from .adf import ADFMilledSurface
from . import targets, metrics, milling, adf

__all__ = [
    "normalize",
    "curvature_vector",
    "nagata_edge",
    "bump",
    "improved_edge",
    "edge_curvature",
    "diag_q_from_midpoint",
    "skewed_poisson",
    "poisson_weight",
    "nagata_tri_patch",
    "improved_tri_patch",
    "sample_tri_domain",
    "tri_faces",
    "fit_alphas",
    "search_alphas",
    "ADFMilledSurface",
    "targets",
    "metrics",
    "milling",
    "adf",
]

__version__ = "1.0.0"
