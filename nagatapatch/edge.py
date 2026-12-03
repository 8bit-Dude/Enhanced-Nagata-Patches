"""Edge curves: original Nagata interpolation and the improved curve.

Notation follows the paper. The original Nagata edge curve is

    X(xi) = X0 + (X1 - X0) xi - c (1 - xi) xi ,            0 <= xi <= 1,

where the curvature parameter ``c`` is the minimum-norm solution of the
end-point orthogonality conditions (Nagata 2005, Eqs. (5)-(7)).

The improved curve multiplies the curvature term by an exponent-controlled
bump function

    X(xi) = X0 + (X1 - X0) xi
            - c (1 - xi) xi { 1 + q * B(xi; a1, a2) },
    B(xi; a1, a2) = ((1 - xi)/0.5)^a1 * (xi/0.5)^a2,

with ``q`` a diagonal (per-component) parameter chosen so that the curve
passes through a prescribed target midpoint M (for a1 = a2 = 1 the value
B(1/2) = 1, so the midpoint condition is independent of the exponents).
Because B and (1-xi)xi both vanish at the end points with finite slope,
the end tangents, and therefore the normal-orthogonality conditions that
define ``c``, are unchanged.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "normalize",
    "curvature_vector",
    "nagata_edge",
    "bump",
    "bump_batch",
    "improved_edge",
    "improved_edge_batch",
    "edge_curvature",
    "edge_curvature_batch",
    "diag_q_from_midpoint",
]


def normalize(v, eps: float = 1e-12):
    """Return v / |v| (guarded against zero length)."""
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / (n + eps)


def curvature_vector(d, n0, n1, eps: float = 1e-9):
    """Minimum-norm Nagata curvature parameter ``c`` for one edge.

    Implements the decomposed form of Nagata (2005), Eq. (15):

        nu  = (n0 + n1)/2,  dnu = (n0 - n1)/2,
        c   = (d . dnu)/(1 - n0 . dnu) * nu  +  (d . nu)/(n0 . dnu) * dnu,

    with each term dropped near its singularity (nearly parallel or
    nearly anti-parallel end normals), which reproduces the linear-edge
    limit c -> 0 when both normals are parallel.

    Parameters
    ----------
    d : (3,) array -- chord vector X1 - X0.
    n0, n1 : (3,) arrays -- unit surface normals at the end points.
    """
    n0 = normalize(n0)
    n1 = normalize(n1)
    nu = 0.5 * (n0 + n1)
    dnu = 0.5 * (n0 - n1)
    d = np.asarray(d, dtype=float)

    d_bar = float(d @ nu)
    d_tilde = float(d @ dnu)
    c_tilde = float(n0 @ dnu)

    c = np.zeros(3)
    if (1.0 - c_tilde) > eps:
        c = c + (d_tilde / (1.0 - c_tilde)) * nu
    if abs(c_tilde) > eps:
        c = c + (d_bar / c_tilde) * dnu
    return c


def nagata_edge(xi, X0, X1, c):
    """Original Nagata edge curve X(xi), vectorised over xi."""
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    X0 = np.asarray(X0, dtype=float)
    X1 = np.asarray(X1, dtype=float)
    c = np.asarray(c, dtype=float)
    d = X1 - X0
    h = (1.0 - xi) * xi
    return X0[None, :] + xi[:, None] * d[None, :] - h[:, None] * c[None, :]


def bump(xi, a1: float = 1.0, a2: float = 1.0, eps: float = 1e-12):
    """Bump function B(xi) = ((1-xi)/0.5)^a1 (xi/0.5)^a2 and derivatives.

    Returns (B, B', B'').  xi is clipped to (eps, 1-eps) so that the
    logarithmic-derivative form stays finite; B itself vanishes at the
    end points for a1, a2 > 0.
    """
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    t = np.clip(xi, eps, 1.0 - eps)
    B = ((1.0 - t) / 0.5) ** a1 * (t / 0.5) ** a2
    h = a2 / t - a1 / (1.0 - t)
    hp = -a2 / t**2 - a1 / (1.0 - t) ** 2
    Bp = B * h
    Bpp = B * (h * h + hp)
    return B, Bp, Bpp


def bump_batch(xi, a1, a2, eps: float = 1e-12):
    """Bump function and derivatives for a batch of exponent pairs.

    ``a1``, ``a2`` are (G,) arrays; returns (B, B', B'') with shape
    (G, xi.size).  Same formulas as :func:`bump`, broadcast over the
    exponent axis.
    """
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    a1 = np.atleast_1d(np.asarray(a1, dtype=float))[:, None]
    a2 = np.atleast_1d(np.asarray(a2, dtype=float))[:, None]
    t = np.clip(xi, eps, 1.0 - eps)[None, :]
    B = ((1.0 - t) / 0.5) ** a1 * (t / 0.5) ** a2
    h = a2 / t - a1 / (1.0 - t)
    hp = -a2 / t**2 - a1 / (1.0 - t) ** 2
    return B, B * h, B * (h * h + hp)


def improved_edge_batch(xi, X0, X1, c, q, a1, a2):
    """Improved edge curve for a batch of exponent pairs.

    ``a1``, ``a2`` are (G,) arrays; returns points of shape
    (G, xi.size, 3).  Identical to :func:`improved_edge` for each pair.
    """
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    X0 = np.asarray(X0, dtype=float)
    X1 = np.asarray(X1, dtype=float)
    c = np.asarray(c, dtype=float)
    q = np.asarray(q, dtype=float)
    B, _, _ = bump_batch(xi, a1, a2)
    h = ((1.0 - xi) * xi)[None, :, None]
    base = X0[None, None, :] + xi[None, :, None] * (X1 - X0)[None, None, :]
    g = (1.0 + B[:, :, None] * q[None, None, :]) * c[None, None, :]
    return base - h * g


def edge_curvature_batch(xi, X0, X1, c, q, a1, a2, eps: float = 1e-12):
    """Curvature kappa(xi) of the improved curve for a batch of exponent
    pairs; returns shape (G, xi.size)."""
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    X0 = np.asarray(X0, dtype=float)
    X1 = np.asarray(X1, dtype=float)
    c = np.asarray(c, dtype=float)
    q = np.asarray(q, dtype=float)
    d = (X1 - X0)[None, None, :]
    h = ((1.0 - xi) * xi)[None, :, None]
    hp = (1.0 - 2.0 * xi)[None, :, None]
    B, Bp, Bpp = bump_batch(xi, a1, a2)
    qc = q[None, None, :] * c[None, None, :]
    g = c[None, None, :] + B[:, :, None] * qc
    gp = Bp[:, :, None] * qc
    gpp = Bpp[:, :, None] * qc
    rp = d - hp * g - h * gp
    rpp = 2.0 * g - 2.0 * hp * gp - h * gpp
    cross = np.cross(rp, rpp)
    num = np.linalg.norm(cross, axis=2)
    den = np.linalg.norm(rp, axis=2) ** 3 + eps
    return num / den


def improved_edge(xi, X0, X1, c, q, a1: float = 1.0, a2: float = 1.0):
    """Improved edge curve with midpoint condition and bump exponents.

    X(xi) = X0 + d xi - [c o (1 + q B(xi))] (1-xi) xi, with ``o`` the
    component-wise (Hadamard) product; ``q`` is the diagonal of the
    parameter matrix Q.
    """
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    X0 = np.asarray(X0, dtype=float)
    X1 = np.asarray(X1, dtype=float)
    c = np.asarray(c, dtype=float)
    q = np.asarray(q, dtype=float)
    d = X1 - X0
    h = (1.0 - xi) * xi
    B, _, _ = bump(xi, a1, a2)
    g = (1.0 + B[:, None] * q[None, :]) * c[None, :]
    return X0[None, :] + xi[:, None] * d[None, :] - h[:, None] * g


def edge_curvature(xi, X0, X1, c, q=None, a1: float = 1.0, a2: float = 1.0,
                   eps: float = 1e-12):
    """Curvature kappa(xi) = |X' x X''| / |X'|^3 of an edge curve.

    With ``q=None`` the original Nagata curve is used; otherwise the
    improved curve with diagonal parameter ``q`` and exponents a1, a2.
    """
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    X0 = np.asarray(X0, dtype=float)
    X1 = np.asarray(X1, dtype=float)
    c = np.asarray(c, dtype=float)
    d = (X1 - X0)[None, :]

    h = (1.0 - xi) * xi
    hp = 1.0 - 2.0 * xi
    hpp = -2.0

    if q is None:
        g = np.broadcast_to(c[None, :], (xi.size, 3))
        gp = np.zeros_like(g)
        gpp = np.zeros_like(g)
    else:
        q = np.asarray(q, dtype=float)
        B, Bp, Bpp = bump(xi, a1, a2)
        g = (1.0 + B[:, None] * q[None, :]) * c[None, :]
        gp = (Bp[:, None] * q[None, :]) * c[None, :]
        gpp = (Bpp[:, None] * q[None, :]) * c[None, :]

    rp = d - hp[:, None] * g - h[:, None] * gp
    rpp = -hpp * g - 2.0 * hp[:, None] * gp - h[:, None] * gpp

    cross = np.cross(rp, rpp)
    num = np.linalg.norm(cross, axis=1)
    den = np.linalg.norm(rp, axis=1) ** 3 + eps
    return num / den


def diag_q_from_midpoint(X0, X1, c, M, eps: float = 1e-12, tol: float = 1e-9):
    """Diagonal parameter q enforcing the midpoint condition.

    The curve midpoint is X(1/2) = (X0+X1)/2 - c o (1+q)/4, so component-wise

        q_k = 4 (mid_k - M_k) / c_k - 1        (c_k != 0).

    Components with c_k = 0 cannot be displaced by q; q_k is set to 0 and
    the midpoint condition is checked to already hold in that component.
    """
    X0 = np.asarray(X0, dtype=float)
    X1 = np.asarray(X1, dtype=float)
    c = np.asarray(c, dtype=float)
    M = np.asarray(M, dtype=float)
    mid = 0.5 * (X0 + X1)
    q = np.zeros(3)
    for k in range(3):
        if abs(c[k]) < eps:
            if abs(mid[k] - M[k]) > tol:
                raise ValueError(
                    f"component {k}: c=0 but chord midpoint {mid[k]} != "
                    f"target {M[k]}; a diagonal q cannot satisfy the condition"
                )
            q[k] = 0.0
        else:
            q[k] = 4.0 * (mid[k] - M[k]) / c[k] - 1.0
    return q
