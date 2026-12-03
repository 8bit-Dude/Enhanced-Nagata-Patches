"""Triangular patches: original Nagata patch and the improved patch.

The original Nagata triangular patch over the parameter domain
0 <= zeta <= eta <= 1 (Nagata 2005, Eq. (44)) is

    X(eta, zeta) = X00 (1-eta) + X10 (eta-zeta) + X11 zeta
                   - c1 (1-eta)(eta-zeta) - c2 (eta-zeta) zeta
                   - c3 (1-eta) zeta.

The improved patch replaces each curvature term by its bump-modified
counterpart (so that the three boundary curves are the improved edge
curves) and adds an interior-only centroid correction

    + dm * w(eta, zeta),

where w is the analytic solution of the Poisson problem on an
equilateral triangle with homogeneous Dirichlet data (Volkov 1999),
mapped onto the parametric right triangle by a skew-coordinate
transformation and normalised to 1 at the parametric centroid
(eta, zeta) = (2/3, 1/3).  Since w vanishes on the whole boundary, the
correction displaces the interior while leaving the three edge curves
(and hence inter-patch C0 continuity) untouched.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "skewed_poisson",
    "poisson_weight",
    "nagata_tri_patch",
    "nagata_tri_patch_many",
    "improved_tri_patch",
    "improved_tri_patch_many",
    "sample_tri_domain",
    "tri_faces",
]

#: parametric centroid of the triangular domain
_CENTROID = (2.0 / 3.0, 1.0 / 3.0)


def skewed_poisson(eta, zeta):
    """Analytic Poisson solution mapped to the parametric triangle.

    Volkov's solution on the equilateral triangle, u(x, y) =
    (3x^2 - y^2)/4 - (3x^2 y - y^3)/(4h) with h = 1, evaluated at the
    skew-transformed coordinates x = 2 zeta/sqrt(3) - eta/sqrt(3),
    y = eta.  It vanishes on the three edges of the parametric domain
    0 <= zeta <= eta <= 1.
    """
    eta = np.asarray(eta, dtype=float)
    zeta = np.asarray(zeta, dtype=float)
    s = (2.0 * zeta - eta) / np.sqrt(3.0)
    return 0.25 * (3.0 * s**2 - eta**2) - 0.25 * (3.0 * s**2 * eta - eta**3)


def poisson_weight(eta, zeta):
    """Skewed Poisson solution normalised to 1 at the parametric centroid."""
    base = skewed_poisson(*_CENTROID)
    return skewed_poisson(eta, zeta) / (base + 1e-15)


def nagata_tri_patch(eta, zeta, X00, X10, X11, c1, c2, c3):
    """Original Nagata triangular patch, vectorised over (eta, zeta)."""
    eta = np.atleast_1d(np.asarray(eta, dtype=float))
    zeta = np.atleast_1d(np.asarray(zeta, dtype=float))
    X00 = np.asarray(X00, dtype=float)
    X10 = np.asarray(X10, dtype=float)
    X11 = np.asarray(X11, dtype=float)
    c1 = np.asarray(c1, dtype=float)
    c2 = np.asarray(c2, dtype=float)
    c3 = np.asarray(c3, dtype=float)

    u = (1.0 - eta)[:, None]
    v = (eta - zeta)[:, None]
    w = zeta[:, None]
    return (X00[None, :] * u + X10[None, :] * v + X11[None, :] * w
            - c1[None, :] * u * v - c2[None, :] * v * w - c3[None, :] * u * w)


def _bump_term(t, q, a1, a2, eps=1e-12):
    """(1 + q o B(t; a1, a2)) with t already in [0, 1]^n, shape (n, 3)."""
    t = np.clip(t, eps, 1.0 - eps)
    B = ((1.0 - t) / 0.5) ** a1 * (t / 0.5) ** a2
    return 1.0 + B[:, None] * np.asarray(q, dtype=float)[None, :]


def improved_tri_patch(eta, zeta, X00, X10, X11, c1, c2, c3,
                       q1, q2, q3,
                       a11=1.0, a12=1.0, a21=1.0, a22=1.0, a31=1.0, a32=1.0,
                       dm=None):
    """Improved triangular patch (edge bumps + centroid correction).

    Edge 1 joins X00-X10 (zeta = 0), edge 2 joins X10-X11 (eta = 1),
    edge 3 joins X00-X11 (eta = zeta).  ``q1..q3`` are the diagonal
    midpoint parameters of the three edges, ``a11..a32`` the bump
    exponents (edge i uses a_i1, a_i2), and ``dm`` the centroid
    correction vector (None or zeros gives "improved version 1").

    On each boundary edge the two off-edge curvature terms and the
    Poisson weight vanish, so the patch boundary consists exactly of the
    three improved edge curves; adjacent patches built from the same
    edge data therefore remain C0-continuous.
    """
    eta = np.atleast_1d(np.asarray(eta, dtype=float))
    zeta = np.atleast_1d(np.asarray(zeta, dtype=float))
    X00 = np.asarray(X00, dtype=float)
    X10 = np.asarray(X10, dtype=float)
    X11 = np.asarray(X11, dtype=float)
    c1 = np.asarray(c1, dtype=float)
    c2 = np.asarray(c2, dtype=float)
    c3 = np.asarray(c3, dtype=float)

    u = 1.0 - eta          # vanishes at eta = 1
    v = eta - zeta         # vanishes on edge 3
    w = zeta               # vanishes on edge 1

    # Bump factors; the "coordinate along the edge" arguments follow the
    # paper: edge 1 uses (1-eta, eta-zeta), edge 2 (eta-zeta, zeta),
    # edge 3 (1-eta, zeta).
    s1 = _bump_term_pair(u, v, q1, a11, a12)
    s2 = _bump_term_pair(v, w, q2, a21, a22)
    s3 = _bump_term_pair(u, w, q3, a31, a32)

    base = (X00[None, :] * u[:, None]
            + X10[None, :] * v[:, None]
            + X11[None, :] * w[:, None]
            - c1[None, :] * (u * v)[:, None] * s1
            - c2[None, :] * (v * w)[:, None] * s2
            - c3[None, :] * (u * w)[:, None] * s3)

    if dm is not None:
        dm = np.asarray(dm, dtype=float)
        if np.any(dm != 0.0):
            base = base + dm[None, :] * poisson_weight(eta, zeta)[:, None]
    return base


def _bump_term_pair(p, r, q, a1, a2, eps=1e-12):
    """(1 + q o (p/0.5)^a1 (r/0.5)^a2), shapes (n,) -> (n, 3)."""
    p = np.clip(np.asarray(p, dtype=float), eps, None)
    r = np.clip(np.asarray(r, dtype=float), eps, None)
    B = (p / 0.5) ** a1 * (r / 0.5) ** a2
    return 1.0 + B[:, None] * np.asarray(q, dtype=float)[None, :]


def nagata_tri_patch_many(eta, zeta, X00, X10, X11, c1, c2, c3):
    """Original Nagata patch for a batch of triangles.

    Parameter arrays have shape (P,); per-triangle data (T, 3).
    Returns (T, P, 3); equal to :func:`nagata_tri_patch` per row (up to
    rounding of the single-GEMM evaluation order).
    """
    eta = np.atleast_1d(np.asarray(eta, dtype=float))
    zeta = np.atleast_1d(np.asarray(zeta, dtype=float))
    u = 1.0 - eta
    v = eta - zeta
    w = zeta
    F = np.stack([u, v, w, -u * v, -v * w, -u * w], axis=1)   # (P, 6)
    C = np.stack([np.asarray(X00, float), np.asarray(X10, float),
                  np.asarray(X11, float), np.asarray(c1, float),
                  np.asarray(c2, float), np.asarray(c3, float)],
                 axis=1)                                      # (T, 6, 3)
    # (P,6) x (T,6,3) -> (T,P,3) with one GEMM
    return np.tensordot(F, C, axes=([1], [1])).transpose(1, 0, 2)


def _bump_many(p, r, a1, a2, eps=1e-12):
    """B = (p/0.5)^a1 (r/0.5)^a2 for (P,) coordinates and (T,) exponents."""
    p = np.clip(np.asarray(p, dtype=float), eps, None)
    r = np.clip(np.asarray(r, dtype=float), eps, None)
    return ((p / 0.5)[None, :] ** np.asarray(a1, float)[:, None]
            * (r / 0.5)[None, :] ** np.asarray(a2, float)[:, None])


def improved_tri_patch_many(eta, zeta, X00, X10, X11, c1, c2, c3,
                            q1, q2, q3, alphas, dm=None, eps=1e-12):
    """Improved patch for a batch of triangles.

    Parameter arrays have shape (P,); per-triangle data (T, 3);
    ``alphas`` has shape (T, 3, 2) (edge i uses alphas[:, i-1]); ``dm``
    is (T, 3) or None.  Returns (T, P, 3); equal per row to
    :func:`improved_tri_patch` (up to floating-point rounding of the
    reorganised, allocation-light evaluation order).

    The patch is accumulated as rank-1 updates
    X = sum_k X_k (x) phi_k - sum_i [c_i (x) h_i + (c_i o q_i) (x) h_i B_i]
    with scalar fields phi, h, h B of shape (P,), which avoids the large
    (T, P, 3) intermediates of the naive broadcast.
    """
    eta = np.atleast_1d(np.asarray(eta, dtype=float))
    zeta = np.atleast_1d(np.asarray(zeta, dtype=float))
    alphas = np.asarray(alphas, dtype=float)
    u = 1.0 - eta
    v = eta - zeta
    w = zeta
    hs = (u * v, v * w, u * w)

    out = nagata_tri_patch_many(eta, zeta, X00, X10, X11, c1, c2, c3)

    pairs = ((u, v), (v, w), (u, w))
    qcs = (np.asarray(c1, float) * np.asarray(q1, float),
           np.asarray(c2, float) * np.asarray(q2, float),
           np.asarray(c3, float) * np.asarray(q3, float))
    for i in range(3):
        p, r = pairs[i]
        L1 = np.log(np.clip(p, eps, None) / 0.5)
        L2 = np.log(np.clip(r, eps, None) / 0.5)
        hB = hs[i][None, :] * np.exp(
            alphas[:, i, 0][:, None] * L1[None, :]
            + alphas[:, i, 1][:, None] * L2[None, :])        # (T, P)
        out -= qcs[i][:, None, :] * hB[:, :, None]
    if dm is not None:
        dm = np.asarray(dm, dtype=float)
        out += dm[:, None, :] * poisson_weight(eta, zeta)[None, :, None]
    return out


def sample_tri_domain(n: int = 121):
    """Triangular lattice of the parameter domain 0 <= zeta <= eta <= 1.

    Returns (eta, zeta) flattened arrays with n rows (row i holds i+1
    points), matching the sampling used in the paper.
    """
    etas, zetas = [], []
    for i in range(n):
        eta = i / (n - 1)
        z = np.linspace(0.0, eta, i + 1)
        etas.append(np.full_like(z, eta))
        zetas.append(z)
    return np.concatenate(etas), np.concatenate(zetas)


def tri_faces(n: int = 121):
    """Triangle connectivity for the lattice from :func:`sample_tri_domain`."""
    faces = []
    row_start = 0
    for i in range(1, n):
        prev_len = i
        prev_start = row_start
        curr_start = row_start + prev_len
        for j in range(prev_len - 1):
            faces.append([prev_start + j, curr_start + j, curr_start + j + 1])
            faces.append([prev_start + j, curr_start + j + 1, prev_start + j + 1])
        faces.append([prev_start + prev_len - 1,
                      curr_start + prev_len - 1,
                      curr_start + prev_len])
        row_start += prev_len
    return np.asarray(faces, dtype=int)
