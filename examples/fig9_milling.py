"""Figure 9: ball-end milling simulations (discussion section).

(a) Nagata vertex grid and patch layout, (b) voxel model,
(c) dexel model, (d) improved Nagata patch model.
Prints Tables 2 and 3 of the paper (data volumes, RMSE, timing).
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from _style import save
from nagatapatch import milling, metrics
from nagatapatch.patch import sample_tri_domain

fig = plt.figure(figsize=(9.8, 8.6))


def style_ax(ax, elev=28, azim=-60):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0, 1)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.view_init(elev=elev, azim=azim)


# (a) vertex grid / patch layout -----------------------------------------
t0 = time.perf_counter()
nag = milling.NagataMilledSurface(14, improved=True)
clouds = nag.patch_clouds()
t_nag = time.perf_counter() - t0

ax = fig.add_subplot(2, 2, 1, projection="3d")
tris = nag.triangles
V = nag.V
ax.plot_trisurf(V[:, 0], V[:, 1], V[:, 2], triangles=tris,
                color="lightsteelblue", edgecolor="k", linewidth=0.25,
                alpha=0.55, shade=False)
ax.scatter(V[:, 0], V[:, 1], V[:, 2], s=7, color="crimson",
           depthshade=False)
style_ax(ax)
ax.set_title("(a) Vertex grid and facet layout", fontsize=9)

# (b) voxel ----------------------------------------------------------------
t0 = time.perf_counter()
Hv = milling.voxel_milling(60, 60)
t_vox = time.perf_counter() - t0
ax = fig.add_subplot(2, 2, 2, projection="3d")
n = Hv.shape[0]
d = 1.0 / n
xs = (np.arange(n) + 0.5) * d
X, Y = np.meshgrid(xs, xs, indexing="ij")
# draw voxel top surface as quantised steps
ax.plot_surface(X, Y, Hv, rcount=120, ccount=120, cmap="Blues",
                vmin=0.5, vmax=1.15, linewidth=0, antialiased=False)
style_ax(ax)
ax.set_title("(b) Voxel model (n = 60)", fontsize=9)

# (c) dexel ----------------------------------------------------------------
t0 = time.perf_counter()
Hd = milling.dexel_milling(82, 100)
t_dex = time.perf_counter() - t0
ax = fig.add_subplot(2, 2, 3, projection="3d")
n = Hd.shape[0]
d = 1.0 / n
xs = (np.arange(n) + 0.5) * d
X, Y = np.meshgrid(xs, xs, indexing="ij")
ax.plot_surface(X, Y, Hd, rcount=120, ccount=120, cmap="Blues",
                vmin=0.5, vmax=1.15, linewidth=0, antialiased=False)
style_ax(ax)
ax.set_title("(c) Dexel model (n = 82)", fontsize=9)

# (d) improved Nagata ------------------------------------------------------
ax = fig.add_subplot(2, 2, 4, projection="3d")
eta, zeta = sample_tri_domain(nag.n_sample)
TRI = mtri.Triangulation(eta, zeta)
for tri, machined, XYZ in clouds:
    ax.plot_trisurf(XYZ[:, 0], XYZ[:, 1], XYZ[:, 2],
                    triangles=TRI.triangles,
                    color=("tab:blue" if machined else "lightgray"),
                    linewidth=0.0, alpha=(0.9 if machined else 0.25),
                    shade=False)
style_ax(ax)
ax.set_title("(d) Enhanced Nagata patches (n = 14)", fontsize=9)

fig.tight_layout()
save(fig, "fig9")
plt.close(fig)

# ------------------------------------------------------------- tables 2/3
from nagatapatch.adf import ADFMilledSurface, build_octree_reference

adf = ADFMilledSurface(3e-3, max_depth=11)       # sweep point at the budget
u_adf = milling.unified_groove_rmse(adf.height_fn)
build_octree_reference(3e-3)                     # warm-up
t0 = time.perf_counter()
ref = build_octree_reference(3e-3)               # honest full 3-D build
t_adf = time.perf_counter() - t0
assert ref["data_bits"] == adf.data_bits         # accounting cross-check

gp = nag.groove_points()
print("\n=== Table 2: data volumes [bit] ===")
print("voxel  ", milling.voxel_data_bits(60))
print("dexel  ", milling.dexel_data_bits(82))
print("adf    ", adf.data_bits, "(eps = 3e-3)")
print("nagata ", milling.improved_nagata_data_bits(nag.n_vertices,
                                                   len(nag.triangles)))

print("\n=== Table 3: accuracy and construction time ===")
zv = milling.z_rmse_dense(lambda x, y: milling.bilinear_height(x, y, Hv), 300)
zd = milling.z_rmse_dense(lambda x, y: milling.bilinear_height(x, y, Hd), 200)
rn = metrics.rmse(milling.radial_error(gp))
uv = milling.unified_groove_rmse(lambda x, y: milling.bilinear_height(x, y, Hv))
ud = milling.unified_groove_rmse(lambda x, y: milling.bilinear_height(x, y, Hd))
un = milling.unified_groove_rmse(gp)
print(f"voxel : z-RMSE(full) {zv:.3e}   groove radial RMSE {uv:.3e}   t={t_vox:.3f}s")
print(f"dexel : z-RMSE(full) {zd:.3e}   groove radial RMSE {ud:.3e}   t={t_dex:.3f}s")
print(f"adf   : groove radial RMSE {u_adf:.3e}   t={t_adf:.3f}s "
      f"(full 3-D octree build from the analytic envelope)")
print(f"nagata: groove radial RMSE {rn:.3e} (unified {un:.3e})   t={t_nag:.3f}s")
