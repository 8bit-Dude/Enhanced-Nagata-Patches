"""Fast unit tests (pytest) for the core properties of the method."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from nagatapatch import (curvature_vector, nagata_edge, improved_edge,
                         diag_q_from_midpoint, nagata_tri_patch,
                         improved_tri_patch, sample_tri_domain)
from nagatapatch.patch import poisson_weight

RT2 = np.sqrt(2.0)
X0 = np.array([0.0, 1.0, 0.0]); X1 = np.array([1.0, 0.0, 0.0])
N0 = np.array([0.0, 1.0, 0.0]); N1 = np.array([1.0, 0.0, 0.0])
M = np.array([RT2 / 2, RT2 / 2, 0.0])


def test_c_vector_quarter_circle():
    c = curvature_vector(X1 - X0, N0, N1)
    assert np.allclose(c, [-1.0, -1.0, 0.0])


def test_c_vector_parallel_normals_vanishes():
    c = curvature_vector(np.array([1.0, 0, 0]),
                         np.array([0, 0, 1.0]), np.array([0, 0, 1.0]))
    assert np.allclose(c, 0.0)


def test_edge_interpolates_endpoints():
    c = curvature_vector(X1 - X0, N0, N1)
    q = diag_q_from_midpoint(X0, X1, c, M)
    pts = improved_edge(np.array([0.0, 1.0]), X0, X1, c, q, 0.7, 0.8)
    assert np.allclose(pts[0], X0, atol=1e-9)
    assert np.allclose(pts[1], X1, atol=1e-9)


def test_midpoint_condition_hit():
    c = curvature_vector(X1 - X0, N0, N1)
    q = diag_q_from_midpoint(X0, X1, c, M)
    mid = improved_edge(np.array([0.5]), X0, X1, c, q)[0]
    assert np.allclose(mid, M, atol=1e-12)


def test_end_tangents_preserved():
    """Improved-curve end tangents equal d -/+ c for any q, alpha, beta."""
    c = curvature_vector(X1 - X0, N0, N1)
    q = diag_q_from_midpoint(X0, X1, c, M)
    d = X1 - X0
    eps = 1e-7
    for a1, a2 in [(1.0, 1.0), (0.74, 0.76), (1.6, 0.9)]:
        t0 = (improved_edge(np.array([eps]), X0, X1, c, q, a1, a2)[0]
              - improved_edge(np.array([0.0]), X0, X1, c, q, a1, a2)[0]) / eps
        t1 = (improved_edge(np.array([1.0]), X0, X1, c, q, a1, a2)[0]
              - improved_edge(np.array([1.0 - eps]), X0, X1, c, q, a1, a2)[0]) / eps
        # orthogonality to the end normals (the defining property of c)
        assert abs(t0 @ N0) < 5e-4 * np.linalg.norm(t0)
        assert abs(t1 @ N1) < 5e-4 * np.linalg.norm(t1)
        assert np.allclose(t0, d - c, atol=2e-4)
        assert np.allclose(t1, d + c, atol=2e-4)


def test_poisson_weight_boundary_and_centroid():
    eta = np.array([0.3, 1.0, 0.55, 2.0 / 3.0])
    zeta = np.array([0.0, 0.4, 0.55, 1.0 / 3.0])
    w = poisson_weight(eta, zeta)
    assert abs(w[0]) < 1e-12          # zeta = 0 edge
    assert abs(w[1]) < 1e-12          # eta = 1 edge
    assert abs(w[2]) < 1e-12          # zeta = eta edge
    assert abs(w[3] - 1.0) < 1e-12    # parametric centroid


def test_patch_boundary_is_edge_curve():
    """Improved patch restricted to zeta = 0 equals the improved edge."""
    P0 = np.array([1.0, 0.0, 0.0])
    P1 = np.array([0.0, 1.0, 0.0])
    P2 = np.array([0.0, 0.0, 1.0])
    n0, n1, n2 = (np.array(v, float) for v in
                  ([1, 0, 0], [0, 1, 0], [0, 0, 1]))
    c1 = curvature_vector(P1 - P0, n0, n1)
    c2 = curvature_vector(P2 - P1, n1, n2)
    c3 = curvature_vector(P2 - P0, n0, n2)
    M1 = np.array([RT2 / 2, RT2 / 2, 0.0])
    M2 = np.array([0.0, RT2 / 2, RT2 / 2])
    M3 = np.array([RT2 / 2, 0.0, RT2 / 2])
    q1 = diag_q_from_midpoint(P0, P1, c1, M1)
    q2 = diag_q_from_midpoint(P1, P2, c2, M2)
    q3 = diag_q_from_midpoint(P0, P2, c3, M3)
    eta = np.linspace(1e-9, 1.0 - 1e-9, 25)
    zeta = np.zeros_like(eta)
    dm = np.array([0.03, 0.02, 0.05])
    patch = improved_tri_patch(eta, zeta, P0, P1, P2, c1, c2, c3,
                               q1, q2, q3, 0.8, 0.9, 1.1, 0.7, 1.0, 1.2,
                               dm=dm)
    edge = improved_edge(eta, P0, P1, c1, q1, 0.8, 0.9)
    assert np.allclose(patch, edge, atol=1e-6)


def test_original_patch_vertices():
    P0 = np.array([1.0, 0.0, 0.0])
    P1 = np.array([0.0, 1.0, 0.0])
    P2 = np.array([0.0, 0.0, 1.0])
    c = np.array([0.1, -0.2, 0.05])
    pts = nagata_tri_patch(np.array([0.0, 1.0, 1.0]),
                           np.array([0.0, 0.0, 1.0]),
                           P0, P1, P2, c, c, c)
    assert np.allclose(pts[0], P0)
    assert np.allclose(pts[1], P1)
    assert np.allclose(pts[2], P2)


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-q"]))


def test_adf_exact_flats_and_convergence():
    """ADF: flats reconstructed exactly; error falls with the tolerance."""
    from nagatapatch.adf import ADFMilledSurface
    from nagatapatch import milling
    coarse = ADFMilledSurface(1e-3, max_depth=11)
    fine = ADFMilledSurface(2.5e-4, max_depth=11)
    assert abs(coarse.height_column(0.2) - 1.0) < 1e-12
    assert abs(coarse.height_column(0.5) - 0.9) < 2e-3
    r_coarse = milling.unified_groove_rmse(coarse.height_fn)
    r_fine = milling.unified_groove_rmse(fine.height_fn)
    assert r_fine < r_coarse
    assert fine.data_bits > coarse.data_bits
    assert r_fine < 1e-4


def test_fit_alphas_matches_grid_search():
    """LS fitter finds an optimum at least as good as the grid search."""
    import numpy as np
    from nagatapatch import (curvature_vector, improved_edge,
                             diag_q_from_midpoint, fit_alphas,
                             search_alphas, targets, metrics)
    from nagatapatch.edge import improved_edge_batch
    case = targets.quarter_circle_case()
    X0, X1 = case["X0"], case["X1"]
    c = curvature_vector(X1 - X0, case["n0"], case["n1"])
    q = diag_q_from_midpoint(X0, X1, c, case["M"])
    xi = np.linspace(0.0, 1.0, 9)

    def res(A1, A2):
        pts = improved_edge_batch(xi, X0, X1, c, q, A1, A2)
        return pts[..., 0] ** 2 + pts[..., 1] ** 2 - 1.0

    def obj(a1, a2):
        return metrics.rmse(metrics.ellipse_residual(
            improved_edge(xi, X0, X1, c, q, a1, a2), 1.0, 1.0))

    ls = fit_alphas(res)
    grid = search_alphas(obj)
    assert ls["value"] <= grid["value"] * (1.0 + 1e-12)
    assert abs(ls["alpha1"] - grid["alpha1"]) < 0.05
    # batch evaluation agrees with the scalar path
    p1 = improved_edge_batch(xi, X0, X1, c, q,
                             np.array([0.77]), np.array([0.81]))[0]
    p2 = improved_edge(xi, X0, X1, c, q, 0.77, 0.81)
    assert np.allclose(p1, p2, atol=1e-14)


def test_octree_reference_matches_accounting():
    """Full 3-D octree build reproduces the x-replicated accounting."""
    from nagatapatch.adf import ADFMilledSurface, build_octree_reference
    a = ADFMilledSurface(3e-3, max_depth=11)
    ref = build_octree_reference(3e-3, max_depth=11)
    assert ref["data_bits"] == a.data_bits
    assert ref["nodes"] == a.n_octree_nodes
    assert ref["vertices"] == a.n_unique_vertices
