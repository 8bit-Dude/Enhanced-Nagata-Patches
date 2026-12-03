"""Optimisation of the bump exponents (alpha1, alpha2).

Two optimisers are provided.  :func:`fit_alphas` is the one used by the
library and the paper: the fit is posed as the small nonlinear
least-squares problem it is, and solved by one vectorised coarse scan of
the bounds (global) followed by a damped Gauss--Newton iteration on the
residual vector.  :func:`search_alphas`, the hierarchical grid search of
the original thesis experiments, is kept for reproduction
(tests/validate_thesis.py); it returns exponents quantised to its grid.
"""

from __future__ import annotations

import numpy as np

__all__ = ["fit_alphas", "fit_alphas_many", "search_alphas",
           "DEFAULT_FIT_SAMPLES", "CURV_FIT_SAMPLES"]

#: Number of parameter samples of the fitting objectives (paper Sect. 3.1).
#: Established by examples/sampling_study.py: POSITION objectives -- the
#: only functional used by the patch/milling constructions -- coincide
#: with the dense-grid reference exactly from N = 9 on, so N = 9 is the
#: library default.  The curvature functional, used only in the
#: comparative edge study of the paper (Sect. 3.1-3.2), is stable to
#: three significant digits from N = 41 and is fitted with that sampling
#: in the corresponding scripts.  Assessment grids are separate and
#: always dense.
DEFAULT_FIT_SAMPLES = 9

#: Fitting sampling for curvature-functional fits (comparative edge study).
CURV_FIT_SAMPLES = 41


def fit_alphas(residuals, a1_bounds=(1e-6, 3.0), a2_bounds=(1e-6, 3.0),
               scan: int = 25, iters: int = 30, fd_step: float = 1e-6,
               step_tol: float = 1e-10):
    """Least-squares fit of the bump exponents.

    ``residuals(A1, A2)`` must accept arrays ``A1``, ``A2`` of equal
    shape (G,) and return the residual vectors, shape (G, M), evaluated
    for each exponent pair (vectorised; see
    :func:`nagatapatch.edge.improved_edge_batch`).  The function being
    minimised is the RMS of the residual vector.

    Stage 1 evaluates a ``scan x scan`` lattice of the bounds in one
    vectorised call and keeps the best point (a global safeguard against
    multimodality).  Stage 2 refines it by a damped Gauss--Newton
    iteration with forward-difference Jacobians (one batched residual
    call per iteration), clipped to the bounds.  Deterministic.

    The admissible box is 0 < alpha, beta <= 3 (lower bound 1e-6
    numerically; end-point properties hold for any positive exponent).
    The open lower bound matters: for unreliable end normals the
    position fit drives the exponents toward zero, where the bump
    degenerates to a uniform rescaling of the curvature vector and the
    curve to the quadratic through the end points and the target
    midpoint -- the fit then discards tangent information it cannot
    trust (paper, Sect. 4.3).

    Returns dict with keys ``alpha1``, ``alpha2``, ``value`` (RMS).
    """
    def res_many(A1, A2):
        return np.asarray(residuals(A1[0], A2[0]), dtype=float)[None]

    out = fit_alphas_many(res_many, 1, a1_bounds=a1_bounds,
                          a2_bounds=a2_bounds, scan=scan, iters=iters,
                          fd_step=fd_step, step_tol=step_tol)
    return {"alpha1": float(out["alpha1"][0]),
            "alpha2": float(out["alpha2"][0]),
            "value": float(out["value"][0])}


def fit_alphas_many(residuals, n_edges, a1_bounds=(1e-6, 3.0),
                    a2_bounds=(1e-6, 3.0), scan: int = 25, iters: int = 30,
                    fd_step: float = 1e-6, step_tol: float = 1e-10):
    """Batched least-squares fit of the bump exponents of many edges.

    Identical mathematics to :func:`fit_alphas`, applied to ``n_edges``
    independent fits in lockstep so that each stage is one vectorised
    call: ``residuals(A1, A2)`` takes arrays of shape (E, G) and returns
    residual vectors of shape (E, G, M).  Each edge keeps its own
    Levenberg damping and acceptance state; edges that converge are
    frozen while the rest continue.  Returns dict of arrays ``alpha1``,
    ``alpha2``, ``value`` with shape (E,).
    """
    E = int(n_edges)
    G1, G2 = np.meshgrid(np.linspace(*a1_bounds, scan),
                         np.linspace(*a2_bounds, scan), indexing="ij")
    g1f, g2f = G1.ravel(), G2.ravel()
    R = np.asarray(residuals(np.broadcast_to(g1f, (E, g1f.size)),
                             np.broadcast_to(g2f, (E, g2f.size))),
                   dtype=float)
    rms = np.sqrt(np.mean(R * R, axis=2))                    # (E, G)
    k = np.argmin(rms, axis=1)
    idx = np.arange(E)
    a1 = g1f[k].astype(float)
    a2 = g2f[k].astype(float)
    best = rms[idx, k].astype(float)

    lam = np.full(E, 1e-3)
    active = np.ones(E, dtype=bool)
    for _ in range(iters):
        if not active.any():
            break
        h1 = fd_step * np.maximum(1.0, np.abs(a1))
        h2 = fd_step * np.maximum(1.0, np.abs(a2))
        A1b = np.stack([a1, a1 + h1, a1], axis=1)            # (E, 3)
        A2b = np.stack([a2, a2, a2 + h2], axis=1)
        Rb = np.asarray(residuals(A1b, A2b), dtype=float)    # (E, 3, M)
        r0 = Rb[:, 0]
        J1 = (Rb[:, 1] - r0) / h1[:, None]
        J2 = (Rb[:, 2] - r0) / h2[:, None]
        gv1 = np.einsum("em,em->e", J1, r0)
        gv2 = np.einsum("em,em->e", J2, r0)
        H11 = np.einsum("em,em->e", J1, J1)
        H22 = np.einsum("em,em->e", J2, J2)
        H12 = np.einsum("em,em->e", J1, J2)
        finite = (np.isfinite(H11) & np.isfinite(H22) & np.isfinite(H12)
                  & ((H11 + H22) >= 1e-30))
        active &= finite                 # residuals insensitive: freeze
        moved = np.zeros(E, dtype=bool)
        d1 = np.zeros(E)
        d2 = np.zeros(E)
        pending = active.copy()
        for _ in range(10):
            if not pending.any():
                break
            M11 = H11 * (1.0 + lam) + 1e-30
            M22 = H22 * (1.0 + lam) + 1e-30
            det = M11 * M22 - H12 * H12
            ok = pending & (det != 0.0) & np.isfinite(det)
            lam = np.where(pending & ~ok, lam * 10.0, lam)
            t1 = np.where(ok, (-gv1 * M22 + gv2 * H12) / np.where(ok, det, 1.0), 0.0)
            t2 = np.where(ok, (gv1 * H12 - gv2 * M11) / np.where(ok, det, 1.0), 0.0)
            na1 = np.clip(a1 + t1, a1_bounds[0], a1_bounds[1])
            na2 = np.clip(a2 + t2, a2_bounds[0], a2_bounds[1])
            rn = np.asarray(residuals(na1[:, None], na2[:, None]),
                            dtype=float)[:, 0]
            val = np.sqrt(np.mean(rn * rn, axis=1))
            acc = ok & (val < best)
            a1 = np.where(acc, na1, a1)
            a2 = np.where(acc, na2, a2)
            best = np.where(acc, val, best)
            d1 = np.where(acc, t1, d1)
            d2 = np.where(acc, t2, d2)
            lam = np.where(acc, np.maximum(lam * 0.3, 1e-12),
                           np.where(ok, lam * 10.0, lam))
            moved |= acc
            pending = ok & ~acc
        active &= moved & (np.hypot(d1, d2) >= step_tol)
    return {"alpha1": a1, "alpha2": a2, "value": best}


def search_alphas(objective, a1_bounds=(0.2, 3.0), a2_bounds=(0.2, 3.0),
                  levels: int = 3, grid: int = 25, shrink: float = 0.35,
                  verbose: bool = False):
    """Minimise ``objective(a1, a2)`` by a hierarchical grid search.

    At each level the current bounds are sampled on a ``grid x grid``
    lattice; the bounds are then shrunk around the best point by the
    factor ``shrink`` and the search repeated.  This reproduces the
    optimisation of the original thesis experiments (kept for
    tests/validate_thesis.py; the library itself fits with
    :func:`fit_alphas`).  Note that the level shrinking may move the
    window below the initial lower bound, down to a floor of 1e-6 --
    the thesis results for estimated normals rely on this reach into
    the near-zero exponent range.

    Returns dict with keys ``alpha1``, ``alpha2``, ``value``.
    """
    a1_min, a1_max = a1_bounds
    a2_min, a2_max = a2_bounds
    best = {"alpha1": None, "alpha2": None, "value": np.inf}

    for lv in range(levels):
        for a1 in np.linspace(a1_min, a1_max, grid):
            for a2 in np.linspace(a2_min, a2_max, grid):
                val = objective(a1, a2)
                if val < best["value"]:
                    best = {"alpha1": a1, "alpha2": a2, "value": val}
        if verbose:
            print(f"[level {lv + 1}/{levels}] alpha1={best['alpha1']:.4f} "
                  f"alpha2={best['alpha2']:.4f} value={best['value']:.6e}")
        span1 = (a1_max - a1_min) * shrink
        span2 = (a2_max - a2_min) * shrink
        a1_min = max(1e-6, best["alpha1"] - 0.5 * span1)
        a1_max = best["alpha1"] + 0.5 * span1
        a2_min = max(1e-6, best["alpha2"] - 0.5 * span2)
        a2_max = best["alpha2"] + 0.5 * span2

    return best
