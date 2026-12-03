# enhanced-nagata-patch

Enhanced Nagata patches and their application to simulation of surface
machining — reference implementation.

Reference implementation accompanying:

> K. Terada, A. Beaucamp, *Enhanced Nagata patches and their application
> to simulation of surface machining*,
> submitted to Computer Methods in Applied Mechanics and Engineering.

The Nagata patch (T. Nagata, *Comput. Aided Geom. Des.* 22 (2005)
327–347) interpolates a surface mesh by local quadratic patches built
from vertex positions and normals only. This library implements three
enrichments for applications where the target surface is known (as in
machining simulation, where it is defined by the tool geometry and
path):

1. **Midpoint-passing condition** — a diagonal parameter matrix `Q`
   makes each edge curve pass through a prescribed target midpoint
   while provably preserving the end tangents (and therefore the
   normal-orthogonality construction of the curvature vector).
2. **Exponent-controlled bump functions** — two exponents per edge
   reshape the correction and are fitted against a position or
   curvature residual as a small nonlinear least-squares problem
   (vectorised coarse scan plus damped Gauss–Newton).
3. **Poisson-weighted centroid correction** — the patch interior is
   displaced so that its parametric centroid lands on the target
   surface, weighted by the analytic solution of a Poisson problem
   (Volkov 1999) mapped onto the parametric triangle by a
   skew-coordinate transformation; the weight vanishes on the patch
   boundary, so shared edge curves and inter-patch continuity are
   preserved.

It also contains voxel, dexel, adaptively-sampled-distance-field (ADF)
and Nagata-patch ball-end milling simulations with a common error
metric and data-volume accounting, used for the comparisons in the
paper.

## Installation

```bash
pip install numpy matplotlib        # runtime deps
pip install -e .                    # this package (from the repo root)
```

Python ≥ 3.9. Only `numpy` is required by the library itself;
`matplotlib` is needed for the example scripts.

## Quick start

```python
import numpy as np
from nagatapatch import (curvature_vector, improved_edge,
                         diag_q_from_midpoint)

X0, X1 = np.array([0., 1., 0.]), np.array([1., 0., 0.])
n0, n1 = np.array([0., 1., 0.]), np.array([1., 0., 0.])
M = np.array([2**-0.5, 2**-0.5, 0.])          # target midpoint

c = curvature_vector(X1 - X0, n0, n1)         # original Nagata
q = diag_q_from_midpoint(X0, X1, c, M)        # midpoint condition
pts = improved_edge(np.linspace(0, 1, 100), X0, X1, c, q)
```

## Reproducing the paper

| Script | Produces |
|---|---|
| `tests/validate_thesis.py` | reproduction report of every number in the paper |
| `examples/fig1_schematics.py` | Fig. 1 (method schematics) |
| `examples/sampling_study.py` | Sect. 3.1 sampling study (minimum stable fitting N) |
| `examples/fig2to5_edges.py` | Figs. 2–5, Supplementary Tables S1–S4 |
| `examples/fig6to8_patches.py` | Figs. 6–8, Supplementary Tables S5–S7 |
| `examples/fig9_milling.py` | Fig. 9, Tables 2–3 |
| `examples/equal_data_study.py` | data for Fig. 10 (both normal modes, incl. ADF) |
| `examples/fig10_frontier.py` | Fig. 10 (accuracy vs data volume) |
| `examples/fig11_inflection.py` | Fig. 11 (inflection test) |
| `examples/scallop_study.py` | Fig. 12, two-pass scallop benchmark |
| `examples/ripple_study.py` | rippled-groove study (repository extra) |

Figures land in `out/figures/`, data in `out/`. Run everything:

```bash
python tests/validate_thesis.py
python examples/equal_data_study.py
for f in examples/fig*.py; do python "$f"; done
```

## Package layout

```
nagatapatch/
  edge.py       original + improved edge curves, curvature vector
  patch.py      original + improved triangular patches, Poisson weight
  optimize.py   least-squares fit of the bump exponents (scan +
                Gauss–Newton, batched across all edges of a model);
                legacy grid search kept for thesis reproduction
  targets.py    benchmark geometries (circle, ellipse, sphere,
                ellipsoid, cylinder) and centroid targets
  metrics.py    error metrics (implicit residuals, radial errors)
  milling.py    voxel / dexel / Nagata milling simulations,
                data-volume accounting, unified groove metric
  adf.py        adaptively sampled distance field baseline
                (octree, trilinear, surface-localised refinement),
                incl. a full-3-D reference octree build for timing
                and accounting verification
```

## Notes on fidelity

The library reproduces the computations of K. Terada's graduation
thesis (Keio University, 2025) and extends them; the original research
notebooks are kept separately. Two deliberate deviations: a
derivative-sign bug in a helper of the original notebooks (unused by
any published result) is fixed, and all error metrics are stated and
implemented explicitly (`metrics.py`).

## License

MIT — see [LICENSE](LICENSE).
