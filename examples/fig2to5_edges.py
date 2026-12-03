"""Figures 2-5: edge-curve results for the quarter circle and quarter ellipse.

Fig. 2 / Fig. 4 : interpolated curves vs target (circle / ellipse)
    (a) original Nagata  (b) midpoint condition
    (c) curvature-optimised exponents  (d) position-optimised exponents
Fig. 3 / Fig. 5 : corresponding curvature distributions.

Also prints the values of supplementary Tables S1-S4.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt

from _style import save, panel_label, C_MODEL, C_TARGET
from nagatapatch import (curvature_vector, nagata_edge, improved_edge,
                         edge_curvature, diag_q_from_midpoint,
                         fit_alphas, targets, metrics)
from nagatapatch.edge import improved_edge_batch, edge_curvature_batch
from nagatapatch.optimize import DEFAULT_FIT_SAMPLES, CURV_FIT_SAMPLES

# fitting samplings (paper Sect. 3.1 sampling study: N = 9 suffices for
# the position functional, N = 41 for the curvature functional) and the
# dense, fitting-independent assessment/plotting grid
XI_FIT = np.linspace(0.0, 1.0, DEFAULT_FIT_SAMPLES)
XI_FIT_CURV = np.linspace(0.0, 1.0, CURV_FIT_SAMPLES)
XI = np.linspace(0.0, 1.0, 2001)


def build_variants(case):
    """Return [(label, pts, kappa, (alpha1, alpha2))] for the four variants."""
    X0, X1, a, b = case["X0"], case["X1"], case["a"], case["b"]
    c = curvature_vector(X1 - X0, case["n0"], case["n1"])
    q = diag_q_from_midpoint(X0, X1, c, case["M"])
    kt = targets.ellipse_curvature(case["theta"](XI), a, b)
    kt_fit = targets.ellipse_curvature(case["theta"](XI_FIT_CURV), a, b)
    mask_fit = (XI_FIT_CURV >= 0.01) & (XI_FIT_CURV <= 0.99)

    def res_pos(A1, A2):
        pts = improved_edge_batch(XI_FIT, X0, X1, c, q, A1, A2)
        return (pts[..., 0] / a) ** 2 + (pts[..., 1] / b) ** 2 - 1.0

    def res_curv(A1, A2):
        kap = edge_curvature_batch(XI_FIT_CURV, X0, X1, c, q, A1, A2)
        return (kap - kt_fit[None, :])[:, mask_fit]

    bc = fit_alphas(res_curv)
    bp = fit_alphas(res_pos)

    out = [
        ("Original Nagata", nagata_edge(XI, X0, X1, c),
         edge_curvature(XI, X0, X1, c), None),
        ("Midpoint condition", improved_edge(XI, X0, X1, c, q),
         edge_curvature(XI, X0, X1, c, q), (1.0, 1.0)),
        ("Curvature-optimised", improved_edge(XI, X0, X1, c, q,
                                              bc["alpha1"], bc["alpha2"]),
         edge_curvature(XI, X0, X1, c, q, bc["alpha1"], bc["alpha2"]),
         (bc["alpha1"], bc["alpha2"])),
        ("Position-optimised", improved_edge(XI, X0, X1, c, q,
                                             bp["alpha1"], bp["alpha2"]),
         edge_curvature(XI, X0, X1, c, q, bp["alpha1"], bp["alpha2"]),
         (bp["alpha1"], bp["alpha2"])),
    ]
    return out, c, q, kt


def curve_fig(case, variants, name, target_label):
    th = np.linspace(0.0, np.pi / 2.0, 400)
    tgt = case["curve"](th)
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 6.8))
    for ax, (label, pts, _, al), letter in zip(
            axes.ravel(), variants, "abcd"):
        ax.plot(pts[:, 0], pts[:, 1], color=C_MODEL, label=label)
        ax.plot(tgt[:, 0], tgt[:, 1], "--", color=C_TARGET,
                label=target_label)
        ax.scatter([case["X0"][0], case["X1"][0]],
                   [case["X0"][1], case["X1"][1]], s=22, color=C_MODEL,
                   zorder=3)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend(loc="lower left")
        panel_label(ax, letter, y=-0.21)
    fig.tight_layout()
    save(fig, name)
    plt.close(fig)


def curvature_fig(case, variants, kt, name, target_label):
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.4))
    for ax, (label, _, kap, al), letter in zip(
            axes.ravel(), variants, "abcd"):
        ax.plot(XI, kap, color=C_MODEL, label=label)
        ax.plot(XI, kt, "--", color=C_TARGET, label=target_label)
        ax.set_xlabel(r"$\xi$")
        ax.set_ylabel(r"curvature $\kappa(\xi)$")
        lo = min(0.0, kt.min() - 0.2)
        ax.set_ylim(lo, max(2.0 * kt.max(), kap[(XI > 0.02) & (XI < 0.98)].max() * 1.2))
        ax.grid(True)
        ax.legend(loc="upper right")
        panel_label(ax, letter, y=-0.24)
    fig.tight_layout()
    save(fig, name)
    plt.close(fig)


def table(case, variants, kt, title):
    print(f"--- {title} ---")
    a, b = case["a"], case["b"]
    for label, pts, kap, al in variants:
        f = metrics.ellipse_residual(pts, a, b)
        pos = metrics.rmse(f)
        mx = float(np.max(np.abs(f)))
        k_full = metrics.rmse(kap - kt)
        k_restr = metrics.curvature_rmse(kap, kt, XI)
        al_s = "-" if al is None else f"({al[0]:.4f}, {al[1]:.4f})"
        print(f"  {label:22s} alpha={al_s:20s} posRMSE={pos:.3e} "
              f"max={mx:.3e} curvRMSE(full)={k_full:.3e} "
              f"curvRMSE[0.01,0.99]={k_restr:.3e}")


circle = targets.quarter_circle_case()
vc, c, q, ktc = build_variants(circle)
curve_fig(circle, vc, "fig2", "Quarter circle (R = 1)")
curvature_fig(circle, vc, ktc, "fig3", r"Circle ($\kappa = 1$)")
table(circle, vc, ktc, "Quarter circle (Tables S1/S3)")

ellipse = targets.quarter_ellipse_case()
ve, c, q, kte = build_variants(ellipse)
curve_fig(ellipse, ve, "fig4", "Quarter ellipse (a = 2, b = 1)")
curvature_fig(ellipse, ve, kte, "fig5", "Quarter ellipse")
table(ellipse, ve, kte, "Quarter ellipse (Tables S2/S4)")
