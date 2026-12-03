"""Figure 11: inflection capability of the improved edge curve.

Target: y = sin(x) on [0, 4.5] (one inflection, non-parallel end
normals).  The original Nagata curve is a single quadratic and cannot
change curvature sign; the midpoint condition restores the inflection.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt

from _style import save, panel_label, C_MODEL, C_TARGET, C_AUX
from nagatapatch import (curvature_vector, nagata_edge, improved_edge,
                         diag_q_from_midpoint)

x0, x1 = 0.0, 4.5
X0 = np.array([x0, np.sin(x0), 0.0])
X1 = np.array([x1, np.sin(x1), 0.0])


def nrm(x):
    n = np.array([-np.cos(x), 1.0, 0.0])
    return n / np.linalg.norm(n)


c = curvature_vector(X1 - X0, nrm(x0), nrm(x1))
xm = 0.5 * (x0 + x1)
M = np.array([xm, np.sin(xm), 0.0])
q = diag_q_from_midpoint(X0, X1, c, M)

xi = np.linspace(0, 1, 800)
orig = nagata_edge(xi, X0, X1, c)
impr = improved_edge(xi, X0, X1, c, q)
xx = np.linspace(x0, x1, 400)

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
ax = axes[0]
ax.plot(xx, np.sin(xx), "--", color=C_TARGET, label=r"target $y=\sin x$")
ax.plot(orig[:, 0], orig[:, 1], color=C_AUX, label="original Nagata")
ax.plot(impr[:, 0], impr[:, 1], color=C_MODEL, label="midpoint condition")
ax.scatter([x0, x1, xm], [np.sin(x0), np.sin(x1), np.sin(xm)], s=20,
           color="k", zorder=3)
ax.annotate("M", (xm, np.sin(xm)), textcoords="offset points",
            xytext=(4, 6), fontsize=9)
ax.set_xlabel("x"); ax.set_ylabel("y")
ax.grid(True); ax.legend(loc="lower left", fontsize=7.5)
panel_label(ax, "a", y=-0.24)

ax = axes[1]
err_o = orig[:, 1] - np.sin(orig[:, 0])
err_i = impr[:, 1] - np.sin(impr[:, 0])
ax.plot(orig[:, 0], err_o, color=C_AUX, label="original Nagata")
ax.plot(impr[:, 0], err_i, color=C_MODEL, label="midpoint condition")
ax.axhline(0.0, color="k", lw=0.7)
ax.set_xlabel("x"); ax.set_ylabel(r"error $y - \sin x$")
ax.grid(True); ax.legend(fontsize=7.5)
panel_label(ax, "b", y=-0.24)

fig.tight_layout()
save(fig, "fig11")
print(f"original RMSE {np.sqrt(np.mean(err_o**2)):.4f}  "
      f"improved RMSE {np.sqrt(np.mean(err_i**2)):.4f}")
