"""Figures 6-8: patch interpolation of sphere / ellipsoid / cylinder.

Each figure: (a) original Nagata patch, (b) improved patch, edge
modification only ("improved 1"), (c) improved patch with centroid
correction ("improved 2"); surface coloured by the signed error.
Prints the values of supplementary Tables S5-S7.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt

from _style import save, FIGDIR
from nagatapatch import (nagata_tri_patch, improved_tri_patch,
                         sample_tri_domain, tri_faces, fit_alphas,
                         targets, metrics)

ETA, ZETA = sample_tri_domain(121)
FACES = tri_faces(121)


def build(case, mode):
    (c1, c2, c3), (q1, q2, q3) = targets.patch_parameters(case)
    P0, P1, P2 = case["P"]
    if mode == "original":
        return nagata_tri_patch(ETA, ZETA, P0, P1, P2, c1, c2, c3)
    res = targets.edge_alpha_residuals(case, (c1, c2, c3), (q1, q2, q3))
    al = [fit_alphas(r) for r in res]
    alphas = [(b["alpha1"], b["alpha2"]) for b in al]
    dm = (targets.compute_dm(case, (c1, c2, c3), (q1, q2, q3), alphas)
          if mode == "improved2" else None)
    return improved_tri_patch(
        ETA, ZETA, P0, P1, P2, c1, c2, c3, q1, q2, q3,
        alphas[0][0], alphas[0][1], alphas[1][0], alphas[1][1],
        alphas[2][0], alphas[2][1], dm=dm)


def patch_fig(case, err_fn, err_label, vlim, name, view=(20, 45), table=None):
    labels = ["Original Nagata", "Enhanced (edges only)",
              "Enhanced (edges + centroid)"]
    fig = plt.figure(figsize=(9.6, 3.4))
    print(f"--- {name} ({table}) ---")
    for k, (mode, label, letter) in enumerate(zip(
            ["original", "improved1", "improved2"], labels, "abc")):
        XYZ = build(case, mode)
        err = err_fn(XYZ)
        print(f"  {label:28s} RMSE={metrics.rmse(err):.3e} "
              f"max|err|={np.max(np.abs(err)):.3e}")
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        surf = ax.plot_trisurf(XYZ[:, 0], XYZ[:, 1], XYZ[:, 2],
                               triangles=FACES, cmap="viridis",
                               linewidth=0.05, antialiased=True, alpha=0.95,
                               shade=False)
        surf.set_array(err[FACES].mean(axis=1))
        surf.set_clim(-vlim, vlim)
        pts = np.vstack([XYZ] + [np.asarray(p)[None, :] for p in case["P"]])
        mins, maxs = pts.min(axis=0), pts.max(axis=0)
        cent, half = 0.5 * (mins + maxs), 0.5 * max(maxs - mins) + 1e-9
        ax.set_xlim(cent[0] - half, cent[0] + half)
        ax.set_ylim(cent[1] - half, cent[1] + half)
        ax.set_zlim(cent[2] - half, cent[2] + half)
        ax.set_box_aspect([1, 1, 1])
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        ax.view_init(elev=view[0], azim=view[1])
        ax.set_title(f"({letter}) {label}", fontsize=9, pad=0)
    cbar = fig.colorbar(surf, ax=fig.axes, shrink=0.65, pad=0.02)
    cbar.set_label(err_label)
    save(fig, name)
    plt.close(fig)


patch_fig(targets.sphere_octant_case(),
          lambda p: metrics.sphere_radial_error(p),
          "radial error  $|\\mathbf{X}| - 1$", 0.04, "fig6",
          table="Table S5, 1/8 unit sphere")

patch_fig(targets.ellipsoid_octant_case(),
          lambda p: metrics.ellipsoid_residual(p),
          "implicit residual  $f$", 0.08, "fig7", view=(18, 40),
          table="Table S6, 1/8 ellipsoid a=b=1, c=2")

patch_fig(targets.cylinder_patch_case(),
          lambda p: metrics.cylinder_radial_error(p, r=1.0),
          "radial error  $\\rho - 1$", 0.04, "fig8", view=(18, 40),
          table="Table S7, cylinder portion")
