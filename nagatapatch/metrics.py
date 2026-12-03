"""Error metrics used in the paper.

Two families of metrics are used and always stated explicitly:

* implicit residuals -- e.g. f = x^2 + y^2 + z^2 - 1 for the unit
  circle/sphere, f = (x/a)^2 + (y/b)^2 - 1 for the ellipse.  These are
  algebraic residuals of the target's implicit equation, not geometric
  distances (for the unit circle f ~ 2 * geometric distance near the
  curve);
* geometric (signed) distances -- e.g. the radial error R - 1 for the
  unit sphere or rho - R for a cylinder.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "rmse",
    "circle_residual",
    "ellipse_residual",
    "sphere_radial_error",
    "ellipsoid_residual",
    "cylinder_radial_error",
    "curvature_rmse",
]


def rmse(err):
    err = np.asarray(err, dtype=float)
    return float(np.sqrt(np.mean(err**2)))


def circle_residual(pts, r: float = 1.0):
    """f = x^2 + y^2 + z^2 - r^2 (thesis/paper 'position' residual)."""
    pts = np.asarray(pts, dtype=float)
    return (pts**2).sum(axis=1) - r * r


def ellipse_residual(pts, a: float = 2.0, b: float = 1.0):
    """f = (x/a)^2 + (y/b)^2 - 1 for a planar ellipse in the x-y plane."""
    pts = np.asarray(pts, dtype=float)
    return (pts[:, 0] / a) ** 2 + (pts[:, 1] / b) ** 2 - 1.0


def sphere_radial_error(pts, r: float = 1.0):
    """Signed geometric radial error |X| - r."""
    pts = np.asarray(pts, dtype=float)
    return np.linalg.norm(pts, axis=1) - r


def ellipsoid_residual(pts, axes=(1.0, 1.0, 2.0)):
    """f = (x/a)^2 + (y/b)^2 + (z/c)^2 - 1."""
    pts = np.asarray(pts, dtype=float)
    a, b, c = axes
    return ((pts[:, 0] / a) ** 2 + (pts[:, 1] / b) ** 2
            + (pts[:, 2] / c) ** 2 - 1.0)


def cylinder_radial_error(pts, axis_point=(0.0, 0.0, 0.0),
                          axis_dir=(0.0, 0.0, 1.0), r: float = 1.0):
    """Signed radial error rho - r to a cylinder of radius r."""
    pts = np.asarray(pts, dtype=float)
    p0 = np.asarray(axis_point, dtype=float)
    u = np.asarray(axis_dir, dtype=float)
    u = u / np.linalg.norm(u)
    rel = pts - p0[None, :]
    axial = rel @ u
    radial = rel - axial[:, None] * u[None, :]
    return np.linalg.norm(radial, axis=1) - r


def curvature_rmse(kappa, kappa_target, xi=None, xi_range=(0.01, 0.99)):
    """RMSE of a curvature distribution, optionally range-restricted.

    The end points are excluded (default xi in [0.01, 0.99]) because the
    curvature of the improved curve is evaluated through clipped bump
    exponents and the target mapping theta(xi) is only pointwise.
    """
    kappa = np.asarray(kappa, dtype=float)
    kappa_target = np.asarray(kappa_target, dtype=float)
    if xi is not None:
        xi = np.asarray(xi, dtype=float)
        m = (xi >= xi_range[0]) & (xi <= xi_range[1])
        kappa, kappa_target = kappa[m], kappa_target[m]
    return rmse(kappa - kappa_target)
