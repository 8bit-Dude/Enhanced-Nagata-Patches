"""Two-pass scallop benchmark (second milling case of the paper).

Two parallel ball-end passes (R = 0.1, depth 0.1) at y = 0.42 and
y = 0.58 leave a scallop ridge at y = 0.5 (cusp height 0.04 above the
groove bottoms).  The machined band is 0.32 <= y <= 0.68 and the
nominal surface is the lower envelope of the two tool cylinders -- a
surface with a tangent discontinuity, which exercises the enhancement
on a feature the single-pass benchmark does not contain.

The vertex grid is feature-aligned: each pass's arc is sampled at
``n_arc`` angles from the groove entry to the ridge, the ridge line is
shared, and the flat regions receive the remaining lines.  The ridge is
a sharp edge: a vertex on it carries one normal per side, and each edge
or patch uses the normal of the pass it belongs to (all patches lie
entirely on one side of the ridge, so no patch straddles the cusp).

Error metric: RMS of the signed radial distance of each machined
patch's sample points to its own pass's cylinder (the true local
surface), pooled over the band; voxel and dexel surfaces use the same
metric with the owning pass decided by y <= 0.5.

Run:  python examples/scallop_study.py
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from _style import save, panel_label, C_MODEL, C_TARGET, C_AUX
from nagatapatch import (curvature_vector, diag_q_from_midpoint,
                         improved_tri_patch, nagata_tri_patch,
                         sample_tri_domain, search_alphas, milling)
from nagatapatch.edge import improved_edge, improved_edge_batch, normalize
from nagatapatch.optimize import fit_alphas

R, ZC, L = 0.1, 1.0, 1.0
Y1, Y2 = 0.42, 0.58                 # pass centres (stepover 0.16)
Y_RIDGE = 0.5 * (Y1 + Y2)
U_RIDGE = np.arccos((Y_RIDGE - Y1) / R)      # 36.87 deg on pass 1


def centre(owner):
    return Y1 if owner == 0 else Y2


def envelope_z(y):
    """Nominal machined height z(y) after both passes."""
    y = np.asarray(y, dtype=float)
    z = np.full(y.shape, L)
    for yc in (Y1, Y2):
        r2 = (y - yc) ** 2
        m = r2 <= R**2
        z[m] = np.minimum(z[m], ZC - np.sqrt(R**2 - r2[m]))
    return z


def owner_of_y(y):
    return np.where(np.asarray(y) <= Y_RIDGE, 0, 1)


def radial_err_owner(pts, owner):
    yc = centre(owner)
    rho = np.sqrt((pts[:, 1] - yc) ** 2 + (pts[:, 2] - ZC) ** 2)
    return rho - R


class ScallopSurface:
    """Feature-aligned Nagata model of the two-pass surface."""

    def __init__(self, n_arc: int = 5, nx: int = 14, n_flat_side: int = 3,
                 improved: bool = True, n_sample: int = 61):
        self.improved = improved
        self.n_sample = n_sample

        # vertex y-lines: flat left | pass-1 arc (entry..ridge) |
        # pass-2 arc (ridge..exit, ridge shared) | flat right
        u1 = np.linspace(np.pi, U_RIDGE, n_arc)         # pass 1 angles
        u2 = np.linspace(U_RIDGE, np.pi, n_arc)         # pass 2 (mirrored)
        y_arc1 = Y1 + R * np.cos(u1)
        y_arc2 = Y2 - R * np.cos(u2)
        yl = np.linspace(0.0, Y1 - R, n_flat_side + 1)[:-1]
        yr = np.linspace(Y2 + R, L, n_flat_side + 1)[1:]
        # columns: (y, machined?, owner, arc angle u on owner)
        cols = ([(y, False, -1, None) for y in yl]
                + [(y, True, 0, u) for y, u in zip(y_arc1, u1)]
                + [(y, True, 1, u) for y, u in zip(y_arc2[1:], u2[1:])]
                + [(y, False, -1, None) for y in yr])
        self.cols = cols
        self.ny = len(cols)
        self.nx = nx
        xs = np.linspace(0.0, L, nx)

        V = np.zeros((nx, self.ny, 3))
        for i, x in enumerate(xs):
            for j, (y, machined, owner, u) in enumerate(cols):
                z = (ZC - np.sqrt(max(R**2 - (y - centre(owner)) ** 2, 0.0))
                     if machined else L)
                V[i, j] = (x, y, z)
        self.V = V.reshape(-1, 3)

        def vid(i, j):
            return i * self.ny + j

        tris, owners = [], []
        ridge_j = n_flat_side + n_arc - 1          # index of the ridge line
        for i in range(nx - 1):
            for j in range(self.ny - 1):
                a, b = vid(i, j), vid(i + 1, j)
                c, d = vid(i, j + 1), vid(i + 1, j + 1)
                machined = cols[j][1] and cols[j + 1][1]
                owner = (-1 if not machined
                         else (0 if j < ridge_j else 1))
                tris += [(a, b, c), (b, d, c)]
                owners += [owner, owner]
        self.triangles = np.asarray(tris, int)
        self.owners = np.asarray(owners, int)
        self._col_of = lambda k: cols[k % self.ny]
        self._edge_db = {}
        from nagatapatch.optimize import DEFAULT_FIT_SAMPLES
        self._ts = np.linspace(0.0, 1.0, DEFAULT_FIT_SAMPLES)

    # ------------------------------------------------------------- normals
    def _normal(self, k, owner):
        """Vertex normal toward the owning pass's axis (per-side at ridge)."""
        y, machined, _, _ = self._col_of(k)
        if not machined:
            return np.array([0.0, 0.0, 1.0])
        p = self.V[k]
        c = np.array([p[0], centre(owner), ZC])
        return normalize(c - p)

    # ------------------------------------------------------------- edges
    def _arc_midpoint(self, Pa, Pb, owner):
        yc = centre(owner)
        th1 = np.arctan2(Pa[2] - ZC, Pa[1] - yc)
        th2 = np.arctan2(Pb[2] - ZC, Pb[1] - yc)
        dth = (th2 - th1 + np.pi) % (2 * np.pi) - np.pi
        thm = th1 + 0.5 * dth
        return np.array([0.5 * (Pa[0] + Pb[0]),
                         yc + R * np.cos(thm), ZC + R * np.sin(thm)])

    def _edge_params(self, ia, ib, owner):
        key = (frozenset((ia, ib)), owner)
        if key in self._edge_db:
            return self._edge_db[key]
        Pa, Pb = self.V[ia], self.V[ib]
        na, nb = self._normal(ia, owner), self._normal(ib, owner)
        c = curvature_vector(Pb - Pa, na, nb)
        machined = self._col_of(ia)[1] and self._col_of(ib)[1]
        if not self.improved or not machined:
            out = (c, np.zeros(3), 1.0, 1.0)
        elif abs(Pa[1] - Pb[1]) < 1e-12 and abs(Pa[2] - Pb[2]) < 1e-12:
            q = diag_q_from_midpoint(Pa, Pb, c, 0.5 * (Pa + Pb))
            out = (c, q, 1.0, 1.0)
        else:
            M = self._arc_midpoint(Pa, Pb, owner)
            q = diag_q_from_midpoint(Pa, Pb, c, M)
            yc = centre(owner)

            def res(A1, A2):
                pts = improved_edge_batch(self._ts, Pa, Pb, c, q, A1, A2)
                rho = np.sqrt((pts[..., 1] - yc) ** 2
                              + (pts[..., 2] - ZC) ** 2)
                return rho - R

            best = fit_alphas(res)
            out = (c, q, best["alpha1"], best["alpha2"])
        self._edge_db[key] = out
        return out

    def _centroid_target(self, A, B, C, owner, eps=1e-12):
        yc = centre(owner)
        G = (A + B + C) / 3.0
        n = np.cross(B - A, C - A)
        n = n / (np.linalg.norm(n) + eps)
        a = n[1] ** 2 + n[2] ** 2
        b = 2.0 * ((G[1] - yc) * n[1] + (G[2] - ZC) * n[2])
        c0 = (G[1] - yc) ** 2 + (G[2] - ZC) ** 2 - R**2
        if a < eps:
            return G.copy()
        disc = b * b - 4.0 * a * c0
        if disc < 0.0:
            return G.copy()
        t1 = (-b + np.sqrt(disc)) / (2.0 * a)
        t2 = (-b - np.sqrt(disc)) / (2.0 * a)
        return G + (t1 if abs(t1) <= abs(t2) else t2) * n

    # ------------------------------------------------------------ surface
    def machined_clouds(self):
        eta, zeta = sample_tri_domain(self.n_sample)
        out = []
        for tri, owner in zip(self.triangles, self.owners):
            if owner < 0:
                continue
            A, B, C = self.V[tri[0]], self.V[tri[1]], self.V[tri[2]]
            c1, q1, a11, a12 = self._edge_params(tri[0], tri[1], owner)
            c2, q2, a21, a22 = self._edge_params(tri[1], tri[2], owner)
            c3, q3, a31, a32 = self._edge_params(tri[0], tri[2], owner)
            if not self.improved:
                XYZ = nagata_tri_patch(eta, zeta, A, B, C, c1, c2, c3)
            else:
                Xm = improved_tri_patch(2 / 3, 1 / 3, A, B, C, c1, c2, c3,
                                        q1, q2, q3, a11, a12, a21, a22,
                                        a31, a32, dm=None)[0]
                dm = self._centroid_target(A, B, C, owner) - Xm
                XYZ = improved_tri_patch(eta, zeta, A, B, C, c1, c2, c3,
                                         q1, q2, q3, a11, a12, a21, a22,
                                         a31, a32, dm=dm)
            out.append((owner, XYZ))
        return out

    def rmse(self):
        errs = [radial_err_owner(XYZ, o) for o, XYZ in self.machined_clouds()]
        e = np.concatenate(errs)
        return float(np.sqrt(np.mean(e**2))), float(np.max(np.abs(e)))

    @property
    def n_vertices(self):
        return self.V.shape[0]

    @property
    def data_bits(self):
        if self.improved:
            return milling.improved_nagata_data_bits(self.n_vertices,
                                                     len(self.triangles))
        return milling.nagata_data_bits(self.n_vertices)


# ------------------------------------------------- voxel / dexel baselines
def two_pass_heights(kind, n, n_path):
    """Voxel or dexel height grid after the two passes."""
    case = milling.MillingCase()
    if kind == "voxel":
        H = None
        d = L / n
        centres = (np.arange(n) + 0.5) * d
        X, Y, Z = np.meshgrid(centres, centres, centres, indexing="ij")
        work = np.ones((n, n, n), dtype=bool)
        for yc in (Y1, Y2):
            for cx in np.linspace(0.0, L, n_path):
                i0 = max(0, int(np.floor((cx - R) / d)))
                i1 = min(n - 1, int(np.floor((cx + R) / d)))
                j0 = max(0, int(np.floor((yc - R) / d)))
                j1 = min(n - 1, int(np.floor((yc + R) / d)))
                k0 = max(0, int(np.floor((ZC - R) / d)))
                k1 = min(n - 1, int(np.floor((ZC + R) / d)))
                Xs = X[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1]
                Ys = Y[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1]
                Zs = Z[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1]
                hit = (((Xs - cx) ** 2 + (Ys - yc) ** 2
                        + (Zs - ZC) ** 2 <= R**2) & (Zs <= ZC))
                local = work[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1]
                local[hit] = False
                work[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1] = local
        ks = np.arange(n)[None, None, :] + 1
        H = (np.where(work, ks, 0).max(axis=2)).astype(float) * d
        return H
    # dexel
    d = L / n
    centres = (np.arange(n) + 0.5) * d
    X, Y = np.meshgrid(centres, centres, indexing="ij")
    H = np.full((n, n), L)
    for yc in (Y1, Y2):
        for cx in np.linspace(0.0, L, n_path):
            r2 = (X - cx) ** 2 + (Y - yc) ** 2
            m = r2 <= R**2
            if np.any(m):
                H[m] = np.minimum(H[m], ZC - np.sqrt(R**2 - r2[m]))
    return H


def grid_band_rmse(H, ns=200):
    """Owner-wise radial RMSE of a height grid over the machined band."""
    xs = np.linspace(0.0, L, ns)
    ys = np.linspace(Y1 - R, Y2 + R, ns)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = milling.bilinear_height(X, Y, H)
    own = owner_of_y(Y)
    yc = np.where(own == 0, Y1, Y2)
    rho = np.sqrt((Y - yc) ** 2 + (Z - ZC) ** 2)
    return float(np.sqrt(np.mean((rho - R) ** 2)))


if __name__ == "__main__":
    print("two-pass scallop benchmark: passes at y = 0.42 / 0.58, "
          f"ridge at y = {Y_RIDGE}, cusp height "
          f"{envelope_z(np.array([Y_RIDGE]))[0] - 0.9:.3f}\n")

    results = {}
    for improved in (False, True):
        t0 = time.perf_counter()
        s = ScallopSurface(n_arc=5, nx=14, improved=improved)
        r, mx = s.rmse()
        dt = time.perf_counter() - t0
        name = "enhanced" if improved else "original"
        results[name] = (s, r, mx, dt)
        print(f"{name:9s} Nagata  n_arc=5/pass, grid {s.nx}x{s.ny}, "
              f"bits={s.data_bits}  RMSE={r:.4e}  max={mx:.4e}  ({dt:.1f}s)")

    t0 = time.perf_counter()
    Hv = two_pass_heights("voxel", 60, 60)
    rv = grid_band_rmse(Hv)
    print(f"voxel     n=60  bits={milling.voxel_data_bits(60)}  "
          f"RMSE={rv:.4e}  ({time.perf_counter()-t0:.1f}s)")
    t0 = time.perf_counter()
    Hd = two_pass_heights("dexel", 82, 100)
    rd = grid_band_rmse(Hd)
    print(f"dexel     n=82  bits={milling.dexel_data_bits(82)}  "
          f"RMSE={rd:.4e}  ({time.perf_counter()-t0:.1f}s)")

    # --------------------------------------------------------------- figure
    fig = plt.figure(figsize=(12.6, 3.5))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    eta, zeta = sample_tri_domain(31)
    TRI = mtri.Triangulation(eta, zeta)
    s = results["enhanced"][0]
    s31 = ScallopSurface(n_arc=5, nx=14, improved=True, n_sample=31)
    for owner, XYZ in s31.machined_clouds():
        ax.plot_trisurf(XYZ[:, 0], XYZ[:, 1], XYZ[:, 2],
                        triangles=TRI.triangles,
                        color=("tab:blue" if owner == 0 else "tab:cyan"),
                        linewidth=0.0, alpha=0.85, shade=False)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_zlim(0.75, 1.05)
    ax.set_box_aspect((1, 1, 0.45))
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.view_init(elev=22, azim=-62)
    ax.set_title("(a) Enhanced-patch model of the two-pass surface",
                 fontsize=9)

    ax = fig.add_subplot(1, 3, 2)
    yy = np.linspace(0.30, 0.70, 800)
    ax.plot(yy, envelope_z(yy), "--", color=C_TARGET, lw=1.6,
            label="nominal envelope")
    x_cut = 0.5
    for name, color in (("original", C_AUX), ("enhanced", C_MODEL)):
        sgrid = results[name][0]
        pts = np.vstack([XYZ for _, XYZ in sgrid.machined_clouds()])
        m = np.abs(pts[:, 0] - x_cut) < 0.004
        sel = pts[m]
        o = np.argsort(sel[:, 1])
        ax.plot(sel[o, 1], sel[o, 2], ".", ms=1.6, color=color,
                label=f"{name} Nagata (section)")
    ax.axvline(Y_RIDGE, color="k", lw=0.6, ls=":")
    ax.annotate("scallop ridge", (Y_RIDGE, envelope_z(np.array([Y_RIDGE]))[0]),
                textcoords="offset points", xytext=(8, 10), fontsize=8)
    ax.set_xlabel("y"); ax.set_ylabel("z")
    ax.set_ylim(0.885, 1.01)
    ax.grid(True)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.set_title("(b) Cross-section at x = 0.5", fontsize=9)

    ax = fig.add_subplot(1, 3, 3)
    for name, color in (("original", C_AUX), ("enhanced", C_MODEL)):
        sgrid = results[name][0]
        ys_, es_ = [], []
        for owner, XYZ in sgrid.machined_clouds():
            e = radial_err_owner(XYZ, owner)
            ys_.append(XYZ[:, 1]); es_.append(e)
        ys_ = np.concatenate(ys_); es_ = np.concatenate(es_)
        o = np.argsort(ys_)
        ax.plot(ys_[o], es_[o] * 1e4, ".", ms=0.8, color=color,
                label=f"{name} Nagata")
    ax.axvline(Y_RIDGE, color="k", lw=0.6, ls=":")
    ax.axhline(0.0, color="k", lw=0.6)
    ax.set_xlabel("y")
    ax.set_ylabel(r"radial error $\times 10^{-4}$")
    ax.set_xlim(0.30, 0.70)
    ax.grid(True)
    ax.legend(fontsize=7.5, loc="upper right", markerscale=8)
    ax.set_title("(c) Signed radial error", fontsize=9)
    fig.tight_layout()
    save(fig, "fig12")
