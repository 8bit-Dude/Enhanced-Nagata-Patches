"""Figure 1: method schematics.

(a) centroid correction vector dm on a triangular patch (exaggerated),
(b) parametric domain of the triangular patch,
(c) skew-transformed equilateral domain of the Poisson solution,
(d) normalised Poisson weight w(eta, zeta).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt

from _style import save
from nagatapatch import nagata_tri_patch, sample_tri_domain, tri_faces
from nagatapatch.patch import poisson_weight

fig = plt.figure(figsize=(10.8, 3.1))

# ---------------------------------------------------------------- (a)
ax = fig.add_subplot(1, 4, 1, projection="3d")
# stylised patch (curvature exaggerated for clarity)
P0 = np.array([0.0, 0.1, 0.55])
P1 = np.array([1.0, 0.0, 0.45])
P2 = np.array([0.75, 0.95, 0.65])
cc = np.array([0.0, 0.05, -0.22])
eta, zeta = sample_tri_domain(31)
XYZ = nagata_tri_patch(eta, zeta, P0, P1, P2, cc, cc, cc)
ax.plot_trisurf(XYZ[:, 0], XYZ[:, 1], XYZ[:, 2], triangles=tri_faces(31),
                color="lightsteelblue", alpha=0.65, linewidth=0,
                shade=False)
O = np.array([0.6, 0.5, -0.55])
normals = [np.array([-0.25, -0.15, 0.95]), np.array([0.3, -0.2, 0.95]),
           np.array([0.15, 0.35, 0.9])]
vlab = [r"$\mathbf{X}_{00}$", r"$\mathbf{X}_{10}$", r"$\mathbf{X}_{11}$"]
nlab = [r"$\mathbf{n}_{00}$", r"$\mathbf{n}_{10}$", r"$\mathbf{n}_{11}$"]
voff = [np.array([-0.18, -0.1, -0.12]), np.array([0.1, -0.12, -0.1]),
        np.array([0.1, 0.05, -0.05])]
noff = [np.array([-0.3, 0.0, 0.03]), np.array([0.14, -0.1, -0.08]),
        np.array([0.08, 0.0, 0.06])]
for P, nn, lv, ln, dv, dn in zip([P0, P1, P2], normals, vlab, nlab,
                                 voff, noff):
    nn = 0.45 * nn / np.linalg.norm(nn)
    ax.plot([O[0], P[0]], [O[1], P[1]], [O[2], P[2]], color="gray", lw=0.9)
    ax.quiver(*P, *nn, color="k", lw=1.3, arrow_length_ratio=0.22)
    ax.text(*(P + nn + dn), ln, fontsize=8)
    ax.text(*(P + dv), lv, fontsize=8)
    ax.scatter(*P, color="k", s=10)
ax.scatter(*O, color="k", s=12)
ax.text(*(O + np.array([0.03, 0.0, -0.1])), "O", fontsize=9)

Xm = nagata_tri_patch(np.array([2 / 3]), np.array([1 / 3]),
                      P0, P1, P2, cc, cc, cc)[0]
Xt = Xm + np.array([0.0, 0.0, 0.33])          # exaggerated target
ax.scatter(*Xm, color="tab:red", s=16, zorder=5)
ax.scatter(*Xt, color="tab:green", s=16, zorder=5)
ax.quiver(*Xm, *(Xt - Xm), color="tab:red", lw=1.8, arrow_length_ratio=0.18)
ax.text(*(0.5 * (Xm + Xt) + np.array([0.06, 0.0, 0.0])),
        r"$\Delta\mathbf{m}$", fontsize=10, color="tab:red")
ax.text(*(Xm + np.array([-0.08, 0.15, -0.16])), "patch centroid",
        fontsize=7)
ax.text(*(Xt + np.array([-0.25, 0.0, 0.14])), "target centroid",
        fontsize=7)
ax.set_axis_off()
ax.set_xlim(-0.2, 1.15); ax.set_ylim(-0.2, 1.15); ax.set_zlim(-0.6, 1.2)
ax.set_box_aspect([1, 1, 1.1])
ax.view_init(elev=16, azim=-75)

# ---------------------------------------------------------------- (b)
ax = fig.add_subplot(1, 4, 2)
tri = np.array([[0, 0], [1, 0], [1, 1], [0, 0]])
ax.fill(tri[:, 0], tri[:, 1], color="lightgray", alpha=0.85)
ax.plot(tri[:, 0], tri[:, 1], "k-", lw=1.2)
ax.plot([0, 1], [1, 1], "k--", lw=0.7)
ax.plot([0, 0], [-0.05, 1.25], "k-", lw=1.0)
ax.plot([-0.05, 1.3], [0, 0], "k-", lw=1.0)
ax.annotate("", xy=(1.38, 0), xytext=(1.25, 0),
            arrowprops=dict(arrowstyle="-|>", color="k"))
ax.annotate("", xy=(0, 1.33), xytext=(0, 1.2),
            arrowprops=dict(arrowstyle="-|>", color="k"))
for p, s, dx, dy in [((0, 0), r"$v_1$", 0.06, 0.1),
                     ((1, 0), r"$v_2$", 0.06, 0.08),
                     ((1, 1), r"$v_3$", 0.06, 0.02)]:
    ax.scatter(*p, color="k", s=14, zorder=4)
    ax.text(p[0] + dx, p[1] + dy, s, fontsize=10)
ax.text(1.33, -0.17, r"$\eta$", fontsize=11)
ax.text(-0.17, 1.25, r"$\zeta$", fontsize=11)
ax.text(0.98, -0.16, "1", fontsize=9)
ax.text(-0.12, 0.96, "1", fontsize=9)
ax.set_xlim(-0.28, 1.5); ax.set_ylim(-0.28, 1.42)
ax.set_aspect("equal"); ax.set_axis_off()

# ---------------------------------------------------------------- (c)
ax = fig.add_subplot(1, 4, 3)
s3 = 1.0 / np.sqrt(3.0)
tri = np.array([[0, 0], [-s3, 1], [s3, 1], [0, 0]])
ax.fill(tri[:, 0], tri[:, 1], color="lightgray", alpha=0.85)
ax.plot(tri[:, 0], tri[:, 1], "k-", lw=1.2)
ax.plot([0, 0], [-0.12, 1.3], "k-", lw=1.0)
ax.plot([-0.9, 0.9], [0, 0], "k-", lw=1.0)
ax.annotate("", xy=(1.0, 0), xytext=(0.86, 0),
            arrowprops=dict(arrowstyle="-|>", color="k"))
ax.annotate("", xy=(0, 1.44), xytext=(0, 1.3),
            arrowprops=dict(arrowstyle="-|>", color="k"))
ax.text(0.97, -0.18, r"$x$", fontsize=11)
ax.text(-0.22, 1.36, r"$y$", fontsize=11)
ax.text(0.05, 1.05, r"$y = 1$", fontsize=8)
ax.text(-0.92, 0.5, r"$y = -\sqrt{3}x$", fontsize=8)
ax.text(0.37, 0.5, r"$y = \sqrt{3}x$", fontsize=8)
ax.set_xlim(-1.05, 1.15); ax.set_ylim(-0.33, 1.55)
ax.set_aspect("equal"); ax.set_axis_off()

# ---------------------------------------------------------------- (d)
ax = fig.add_subplot(1, 4, 4, projection="3d")
eta, zeta = sample_tri_domain(81)
w = poisson_weight(eta, zeta)
ax.plot_trisurf(eta, zeta, w, triangles=tri_faces(81), cmap="viridis",
                linewidth=0, antialiased=True)
ax.set_xlabel(r"$\eta$", labelpad=-2)
ax.set_ylabel(r"$\zeta$", labelpad=-2)
ax.set_zlabel(r"$w(\eta,\zeta)$", labelpad=-4)
ax.tick_params(pad=-1, labelsize=7)
ax.view_init(elev=24, azim=-120)

for i, letter in enumerate("abcd"):
    fig.text(0.125 + i * 0.25, 0.015, f"({letter})", ha="center",
             fontsize=10, fontweight="bold")
fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.1,
                    wspace=0.12)
save(fig, "fig1")
plt.close(fig)
