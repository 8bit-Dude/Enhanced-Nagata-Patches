"""Benchmark target geometries used in the paper.

Each ``*_case()`` function returns a dict with the patch/edge input data
(vertices, unit normals, target edge midpoints) plus callables for the
error metrics and centroid targets of that geometry.  The numerical
values reproduce the test cases of the paper exactly.
"""

from __future__ import annotations

import numpy as np

from .edge import normalize, curvature_vector, diag_q_from_midpoint
from .patch import improved_tri_patch

__all__ = [
    "quarter_circle_case",
    "quarter_ellipse_case",
    "sphere_octant_case",
    "ellipsoid_octant_case",
    "cylinder_patch_case",
    "ellipse_curvature",
    "centroid_target_sphere",
    "centroid_target_ellipsoid",
    "centroid_target_cylinder",
    "compute_dm",
    "edge_alpha_objectives",
    "edge_alpha_residuals",
]

RT2 = np.sqrt(2.0)


def ellipse_curvature(theta, a=1.0, b=1.0):
    """Curvature of the ellipse x = a cos(theta), y = b sin(theta)."""
    theta = np.asarray(theta, dtype=float)
    return (a * b) / ((a**2 * np.sin(theta) ** 2
                       + b**2 * np.cos(theta) ** 2) ** 1.5)


# ----------------------------------------------------------------- curves
def quarter_circle_case():
    """Unit quarter circle in the x-y plane (paper Sect. 3.1)."""
    return {
        "X0": np.array([0.0, 1.0, 0.0]),
        "X1": np.array([1.0, 0.0, 0.0]),
        "n0": np.array([0.0, 1.0, 0.0]),
        "n1": np.array([1.0, 0.0, 0.0]),
        "M": np.array([RT2 / 2.0, RT2 / 2.0, 0.0]),
        "a": 1.0,
        "b": 1.0,
        # xi -> theta mapping used for curvature comparison
        "theta": lambda xi: (1.0 - np.asarray(xi, float)) * np.pi / 2.0,
        "curve": lambda th: np.stack(
            [np.cos(th), np.sin(th), np.zeros_like(th)], axis=1),
    }


def quarter_ellipse_case(a: float = 2.0, b: float = 1.0):
    """Quarter ellipse with semi-axes (a, b) in the x-y plane."""
    return {
        "X0": np.array([0.0, b, 0.0]),
        "X1": np.array([a, 0.0, 0.0]),
        "n0": np.array([0.0, 1.0, 0.0]),
        "n1": np.array([1.0, 0.0, 0.0]),
        "M": np.array([a / RT2, b / RT2, 0.0]),
        "a": a,
        "b": b,
        "theta": lambda xi: (1.0 - np.asarray(xi, float)) * np.pi / 2.0,
        "curve": lambda th: np.stack(
            [a * np.cos(th), b * np.sin(th), np.zeros_like(th)], axis=1),
    }


# ---------------------------------------------------------------- patches
def _octant_vertices():
    P0 = np.array([1.0, 0.0, 0.0])
    P1 = np.array([0.0, 1.0, 0.0])
    P2 = np.array([0.0, 0.0, 1.0])
    return P0, P1, P2


def sphere_octant_case():
    """One-eighth unit sphere interpolated by a single triangular patch."""
    P0, P1, P2 = _octant_vertices()
    return {
        "P": (P0, P1, P2),
        "n": (normalize(P0), normalize(P1), normalize(P2)),
        "M": (np.array([RT2 / 2, RT2 / 2, 0.0]),
              np.array([0.0, RT2 / 2, RT2 / 2]),
              np.array([RT2 / 2, 0.0, RT2 / 2])),
        "centroid_target": centroid_target_sphere,
        # per-edge (plane kept fixed) implicit-ellipse first-order distance
        "edge_axes": ((0, 1, 1.0, 1.0), (1, 2, 1.0, 1.0), (0, 2, 1.0, 1.0)),
    }


def ellipsoid_octant_case(axes=(1.0, 1.0, 2.0)):
    """One-eighth ellipsoid with semi-axes ``axes``, single patch."""
    a, b, c = axes
    P0 = np.array([a, 0.0, 0.0])
    P1 = np.array([0.0, b, 0.0])
    P2 = np.array([0.0, 0.0, c])
    th = np.pi / 4.0
    return {
        "P": (P0, P1, P2),
        "n": (np.array([1.0, 0.0, 0.0]),
              np.array([0.0, 1.0, 0.0]),
              np.array([0.0, 0.0, 1.0])),
        "M": (np.array([a * np.cos(th), b * np.sin(th), 0.0]),
              np.array([0.0, b * np.cos(th), c * np.sin(th)]),
              np.array([a * np.cos(th), 0.0, c * np.sin(th)])),
        "axes": axes,
        "centroid_target": lambda P: centroid_target_ellipsoid(P, axes),
        "edge_axes": ((0, 1, a, b), (1, 2, b, c), (0, 2, a, c)),
    }


def cylinder_patch_case(radius: float = 1.0):
    """Portion of a vertical unit cylinder (axis = z) spanned by one patch.

    The edge P0-P2 is a straight generator of the cylinder: its end
    normals are parallel, so c3 = 0 and the edge remains the exact
    straight segment through (1, 0, 1); the midpoint condition is
    inactive there (q3 = 0).
    """
    P0 = np.array([1.0, 0.0, 0.0])
    P1 = np.array([0.0, 1.0, 0.0])
    P2 = np.array([1.0, 0.0, 2.0])
    return {
        "P": (P0, P1, P2),
        "n": (np.array([1.0, 0.0, 0.0]),
              np.array([0.0, 1.0, 0.0]),
              np.array([1.0, 0.0, 0.0])),
        "M": (np.array([RT2 / 2, RT2 / 2, 0.0]),
              np.array([RT2 / 2, RT2 / 2, 1.0]),
              np.array([1.0, 0.0, 1.0])),
        "radius": radius,
        "centroid_target": lambda P: centroid_target_cylinder(P, radius),
    }


# ------------------------------------------------------- centroid targets
def centroid_target_sphere(P):
    """Radial projection of the vertex-centroid direction onto the unit sphere."""
    G = (P[0] + P[1] + P[2]) / 3.0
    return G / np.linalg.norm(G)


def centroid_target_ellipsoid(P, axes=(1.0, 1.0, 2.0)):
    """Radial scaling of the vertex centroid onto the ellipsoid."""
    a, b, c = axes
    G = (P[0] + P[1] + P[2]) / 3.0
    denom = (G[0] / a) ** 2 + (G[1] / b) ** 2 + (G[2] / c) ** 2
    return G / np.sqrt(denom)


def centroid_target_cylinder(P, radius: float = 1.0, eps: float = 1e-12):
    """Intersection of the centroid face-normal line with the cylinder.

    The line G + t n (n = unit face normal of the vertex triangle) is
    intersected with x^2 + y^2 = radius^2 and the intersection closest
    to G is returned.
    """
    P0, P1, P2 = (np.asarray(p, dtype=float) for p in P)
    G = (P0 + P1 + P2) / 3.0
    n = np.cross(P1 - P0, P2 - P0)
    n = n / (np.linalg.norm(n) + eps)
    a = n[0] ** 2 + n[1] ** 2
    b = 2.0 * (G[0] * n[0] + G[1] * n[1])
    c = G[0] ** 2 + G[1] ** 2 - radius**2
    if a < eps:
        if abs(c) < eps:
            return G.copy()
        raise ValueError("normal parallel to cylinder axis; no intersection")
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        raise ValueError("line does not intersect the cylinder")
    t1 = (-b + np.sqrt(disc)) / (2.0 * a)
    t2 = (-b - np.sqrt(disc)) / (2.0 * a)
    t = t1 if abs(t1) <= abs(t2) else t2
    return G + t * n


# ------------------------------------------------------------ assembling
def compute_dm(case, c_vecs, q_vecs, alphas):
    """Centroid correction vector dm = X_target - X(2/3, 1/3; dm=0)."""
    P0, P1, P2 = case["P"]
    (a11, a12), (a21, a22), (a31, a32) = alphas
    Xm = improved_tri_patch(
        2.0 / 3.0, 1.0 / 3.0, P0, P1, P2, *c_vecs, *q_vecs,
        a11, a12, a21, a22, a31, a32, dm=None)[0]
    X_target = case["centroid_target"](case["P"])
    return X_target - Xm


def patch_parameters(case):
    """Curvature vectors c and midpoint parameters q for a patch case."""
    P0, P1, P2 = case["P"]
    n0, n1, n2 = case["n"]
    M1, M2, M3 = case["M"]
    c1 = curvature_vector(P1 - P0, n0, n1)
    c2 = curvature_vector(P2 - P1, n1, n2)
    c3 = curvature_vector(P2 - P0, n0, n2)
    q1 = diag_q_from_midpoint(P0, P1, c1, M1)
    q2 = diag_q_from_midpoint(P1, P2, c2, M2)
    q3 = diag_q_from_midpoint(P0, P2, c3, M3)
    return (c1, c2, c3), (q1, q2, q3)


# ----------------------------------------------- edge exponent objectives
def _plane_ellipse_distance(pts, i, j, a, b):
    """First-order distance |F|/|grad F| to (p_i/a)^2 + (p_j/b)^2 = 1."""
    u, v = pts[:, i], pts[:, j]
    F = (u / a) ** 2 + (v / b) ** 2 - 1.0
    denom = np.sqrt((2.0 * u / a**2) ** 2 + (2.0 * v / b**2) ** 2) + 1e-15
    return F / denom


def edge_alpha_objectives(case, c_vecs, q_vecs, n_ts: int = None):
    """Objectives f(a1, a2) for the three edges of a patch case.

    Sphere/ellipsoid: each edge lies in a coordinate plane; the
    first-order distance to the corresponding plane ellipse is minimised.
    Cylinder: edge 1 lies on the base circle, edge 2 is compared with the
    unwrapped geodesic on the cylinder, edge 3 with the straight
    generator line (its objective is constant because c3 = 0).

    ``n_ts`` is the fitting sampling (default
    :data:`nagatapatch.optimize.DEFAULT_FIT_SAMPLES`, see the sampling
    study of the paper, Sect. 3.1).
    """
    from .edge import improved_edge
    from .optimize import DEFAULT_FIT_SAMPLES

    if n_ts is None:
        n_ts = DEFAULT_FIT_SAMPLES
    ts = np.linspace(0.0, 1.0, n_ts)
    P = case["P"]
    edges = [(0, 1), (1, 2), (0, 2)]

    if "edge_axes" in case:  # sphere / ellipsoid
        planes = {(0, 1): (0, 1), (1, 2): (1, 2), (0, 2): (0, 2)}
        objs = []
        for k, (ia, ib) in enumerate(edges):
            _, _, a, b = case["edge_axes"][k]
            i, j = planes[(ia, ib)]

            def obj(a1, a2, k=k, ia=ia, ib=ib, i=i, j=j, a=a, b=b):
                pts = improved_edge(ts, P[ia], P[ib], c_vecs[k], q_vecs[k],
                                    a1, a2)
                d = _plane_ellipse_distance(pts, i, j, a, b)
                return float(np.sqrt(np.mean(d * d)))

            objs.append(obj)
        return objs

    # cylinder case
    radius = case["radius"]

    def obj1(a1, a2):
        pts = improved_edge(ts, P[0], P[1], c_vecs[0], q_vecs[0], a1, a2)
        d = _plane_ellipse_distance(pts, 0, 1, radius, radius)
        return float(np.sqrt(np.mean(d * d)))

    def obj2(a1, a2):
        pts = improved_edge(ts, P[1], P[2], c_vecs[1], q_vecs[1], a1, a2)
        theta = np.arctan2(pts[:, 1], pts[:, 0])
        a_, b_, c_ = 4.0 / np.pi, 1.0, -2.0
        F = a_ * theta + b_ * pts[:, 2] + c_
        return float(np.sqrt(np.mean((F / np.sqrt(a_**2 + b_**2)) ** 2)))

    def obj3(a1, a2):
        pts = improved_edge(ts, P[0], P[2], c_vecs[2], q_vecs[2], a1, a2)
        F = pts[:, 0] - radius
        return float(np.sqrt(np.mean(F * F)))

    return [obj1, obj2, obj3]


def _plane_ellipse_distance_nd(pts, i, j, a, b):
    """First-order distance, any leading shape; pts (..., 3)."""
    u, v = pts[..., i], pts[..., j]
    F = (u / a) ** 2 + (v / b) ** 2 - 1.0
    denom = np.sqrt((2.0 * u / a**2) ** 2 + (2.0 * v / b**2) ** 2) + 1e-15
    return F / denom


def edge_alpha_residuals(case, c_vecs, q_vecs, n_ts: int = None):
    """Batched residual vectors r(a1, a2) for the three edges of a patch
    case, for the least-squares fit :func:`nagatapatch.optimize.fit_alphas`.

    Same residuals as :func:`edge_alpha_objectives` (whose RMS they
    reproduce), evaluated for arrays of exponent pairs: each returned
    callable maps (A1, A2) of shape (G,) to residuals of shape (G, n_ts).
    """
    from .edge import improved_edge_batch
    from .optimize import DEFAULT_FIT_SAMPLES

    if n_ts is None:
        n_ts = DEFAULT_FIT_SAMPLES
    ts = np.linspace(0.0, 1.0, n_ts)
    P = case["P"]
    edges = [(0, 1), (1, 2), (0, 2)]

    if "edge_axes" in case:  # sphere / ellipsoid
        planes = {(0, 1): (0, 1), (1, 2): (1, 2), (0, 2): (0, 2)}
        out = []
        for k, (ia, ib) in enumerate(edges):
            _, _, a, b = case["edge_axes"][k]
            i, j = planes[(ia, ib)]

            def res(A1, A2, k=k, ia=ia, ib=ib, i=i, j=j, a=a, b=b):
                pts = improved_edge_batch(ts, P[ia], P[ib], c_vecs[k],
                                          q_vecs[k], A1, A2)
                return _plane_ellipse_distance_nd(pts, i, j, a, b)

            out.append(res)
        return out

    # cylinder case
    radius = case["radius"]

    def res1(A1, A2):
        pts = improved_edge_batch(ts, P[0], P[1], c_vecs[0], q_vecs[0],
                                  A1, A2)
        return _plane_ellipse_distance_nd(pts, 0, 1, radius, radius)

    def res2(A1, A2):
        pts = improved_edge_batch(ts, P[1], P[2], c_vecs[1], q_vecs[1],
                                  A1, A2)
        theta = np.arctan2(pts[..., 1], pts[..., 0])
        a_, b_, c_ = 4.0 / np.pi, 1.0, -2.0
        return (a_ * theta + b_ * pts[..., 2] + c_) / np.sqrt(a_**2 + b_**2)

    def res3(A1, A2):
        pts = improved_edge_batch(ts, P[0], P[2], c_vecs[2], q_vecs[2],
                                  A1, A2)
        return pts[..., 0] - radius

    return [res1, res2, res3]
