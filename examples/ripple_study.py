"""Rippled-groove study: a case where the improved patch must win.

The machined groove of the milling benchmark carries a mid-spatial-
frequency ripple (tool-mark / chatter waviness): in terms of the arc
angle u in [0, pi] along the groove cross-section, the surface radius is

    rho(u) = R + A sin^2(2u),      A = 0.02 R,

i.e. two ripple periods across the groove, with zero slope at
u = 0, 45, 90, 135, 180 deg.  On the reference grid (five arc lines at
exactly those angles) every vertex position and vertex normal coincides
with data of a SMOOTH cylinder of radius R or R+A: the vertex data do
not see the ripple.  The original Nagata patch therefore cannot
represent it, no matter how its parameters are chosen, while the
improved patch captures it through the midpoint and centroid targets.
Refining the original mesh does see the ripple, but each ripple period
must be resolved from scratch; the study sweeps both families and
reports the RMS radial error against stored data volume.

Run: python examples/ripple_study.py
"""
import sys, os, csv, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from nagatapatch import (curvature_vector, diag_q_from_midpoint,
                         improved_tri_patch, nagata_tri_patch,
                         sample_tri_domain, search_alphas, milling)
from nagatapatch.edge import improved_edge, improved_edge_batch, normalize
from nagatapatch.optimize import fit_alphas

R, A_RIP, K_RIP = 0.1, 0.002, 2.0     # ripple amplitude 2% of R, 2 periods
YC, ZC, L = 0.5, 1.0, 1.0


def rho_true(u):
    return R + A_RIP * np.sin(K_RIP * np.asarray(u, float)) ** 2


def drho_du(u):
    u = np.asarray(u, float)
    return A_RIP * K_RIP * np.sin(2.0 * K_RIP * u)


def surf_point(u, x):
    """Point on the rippled groove at arc angle u (0..pi) and position x."""
    r = rho_true(u)
    return np.array([x, YC + r * np.cos(np.pi - u), ZC - r * np.sin(np.pi - u)])
    # u = 0 -> y = yc + r (exit side), u = pi -> y = yc - r (entry side)


def surf_normal(u):
    """Exact inward unit normal of the rippled cross-section at angle u."""
    # cross-section curve: p(u) = (yc + r cos(pi-u), zc - r sin(pi-u))
    e_r = np.array([np.cos(np.pi - u), -np.sin(np.pi - u)])
    e_t = np.array([np.sin(np.pi - u), np.cos(np.pi - u)])   # d e_r / du
    t = drho_du(u) * e_r + rho_true(u) * e_t
    n2 = np.array([t[1], -t[0]])
    n2 = n2 / np.linalg.norm(n2)
    if n2 @ e_r > 0:            # orient toward the axis (inward)
        n2 = -n2
    return np.array([0.0, n2[0], n2[1]])


def angle_of(pts):
    """Arc angle u of sampled points (from their y-z position)."""
    dy = pts[:, 1] - YC
    dz = pts[:, 2] - ZC
    return np.pi - np.arctan2(-dz, -dy * 1.0) * 0 - np.arccos(
        np.clip(dy / np.sqrt(dy**2 + dz**2), -1.0, 1.0))
    # arccos(dy/rho) in [0, pi]; lower half assumed (dz <= 0)


def radial_residuals(pts):
    """Signed radial residual to the rippled cross-section, any shape (...,3)."""
    dy = pts[..., 1] - YC
    dz = pts[..., 2] - ZC
    rho = np.sqrt(dy**2 + dz**2)
    u = np.arccos(np.clip(dy / np.maximum(rho, 1e-15), -1.0, 1.0))
    return rho - rho_true(u)


def radial_rmse(pts):
    return float(np.sqrt(np.mean(radial_residuals(pts) ** 2)))


class RippledGroove:
    """Groove band modelled with original or improved Nagata patches."""

    def __init__(self, n_arc: int, nx: int = 5, improved: bool = True,
                 n_sample: int = 61):
        self.improved = improved
        self.n_arc = n_arc
        us = np.linspace(np.pi, 0.0, n_arc)       # vertex arc angles
        xs = np.linspace(0.0, L, nx)
        V, N, UU = [], [], []
        for x in xs:
            for u in us:
                V.append(surf_point(u, x))
                N.append(surf_normal(u))
                UU.append(u)
        self.V = np.asarray(V)
        self.N = np.asarray(N)
        self.U = np.asarray(UU)
        self.nx, self.ny = nx, n_arc

        def vid(i, j):
            return i * n_arc + j

        tris = []
        for i in range(nx - 1):
            for j in range(n_arc - 1):
                a, b = vid(i, j), vid(i + 1, j)
                c, d = vid(i, j + 1), vid(i + 1, j + 1)
                tris.append((a, b, c))
                tris.append((b, d, c))
        self.triangles = np.asarray(tris, int)
        self._edge_db = {}
        self._geom_db = {}
        from nagatapatch.optimize import DEFAULT_FIT_SAMPLES
        self._ts = np.linspace(0.0, 1.0, DEFAULT_FIT_SAMPLES)

    # -- edge parameters ---------------------------------------------------
    def _edge_params(self, ia, ib):
        key = frozenset((ia, ib))
        if key in self._edge_db:
            return self._edge_db[key]
        Pa, Pb = self.V[ia], self.V[ib]
        gkey = tuple(np.round(np.concatenate([Pb - Pa, Pa[1:], Pb[1:]]), 12))
        if gkey in self._geom_db:
            self._edge_db[key] = self._geom_db[gkey]
            return self._edge_db[key]
        na, nb = self.N[ia], self.N[ib]
        c = curvature_vector(Pb - Pa, na, nb)
        if not self.improved:
            out = (c, np.zeros(3), 1.0, 1.0)
        else:
            ua, ub = self.U[ia], self.U[ib]
            if abs(ua - ub) > 1e-12:              # arc or diagonal edge
                um = 0.5 * (ua + ub)
                M = surf_point(um, 0.5 * (Pa[0] + Pb[0]))
                q = diag_q_from_midpoint(Pa, Pb, c, M)

                def res(A1, A2):
                    pts = improved_edge_batch(self._ts, Pa, Pb, c, q, A1, A2)
                    return radial_residuals(pts)

                best = fit_alphas(res)
                out = (c, q, best["alpha1"], best["alpha2"])
            else:                                  # straight x-edge
                q = diag_q_from_midpoint(Pa, Pb, c, 0.5 * (Pa + Pb))
                out = (c, q, 1.0, 1.0)
        self._edge_db[key] = out
        self._geom_db[gkey] = out
        return out

    def _centroid_target(self, A, B, C):
        G = (A + B + C) / 3.0
        dy, dz = G[1] - YC, G[2] - ZC
        rho = np.sqrt(dy**2 + dz**2)
        u = np.arccos(np.clip(dy / rho, -1.0, 1.0))
        r = rho_true(u)
        return np.array([G[0], YC + dy / rho * r, ZC + dz / rho * r])

    def groove_points(self, n_sample: int = 61):
        eta, zeta = sample_tri_domain(n_sample)
        pts = []
        for tri in self.triangles:
            Av, Bv, Cv = self.V[tri[0]], self.V[tri[1]], self.V[tri[2]]
            if not self.improved:
                c1, _, _, _ = self._edge_params(tri[0], tri[1])
                c2, _, _, _ = self._edge_params(tri[1], tri[2])
                c3, _, _, _ = self._edge_params(tri[0], tri[2])
                XYZ = nagata_tri_patch(eta, zeta, Av, Bv, Cv, c1, c2, c3)
            else:
                c1, q1, a11, a12 = self._edge_params(tri[0], tri[1])
                c2, q2, a21, a22 = self._edge_params(tri[1], tri[2])
                c3, q3, a31, a32 = self._edge_params(tri[0], tri[2])
                Xm = improved_tri_patch(2 / 3, 1 / 3, Av, Bv, Cv,
                                        c1, c2, c3, q1, q2, q3,
                                        a11, a12, a21, a22, a31, a32,
                                        dm=None)[0]
                dm = self._centroid_target(Av, Bv, Cv) - Xm
                XYZ = improved_tri_patch(eta, zeta, Av, Bv, Cv, c1, c2, c3,
                                         q1, q2, q3, a11, a12, a21, a22,
                                         a31, a32, dm=dm)
            pts.append(XYZ)
        return np.vstack(pts)


def bits_original(n_arc):
    """Equivalent full-grid accounting of the milling study (n x n grid,
    arc fraction 5/14): vertex count n^2 with n = n_arc * 14 / 5."""
    n = n_arc * 14.0 / 5.0
    return 32 * 6 * n * n


def bits_improved(n_arc):
    n = n_arc * 14.0 / 5.0
    return 32 * (6 * n * n + 36 * (n - 1) ** 2)


print(f"ripple: A = {A_RIP} (= {A_RIP/R:.0%} of R), two periods across "
      f"the groove\n")
rows = []
print("--- fixed reference grid (n_arc = 5, as in the milling study) ---")
for improved in (False, True):
    g = RippledGroove(5, improved=improved)
    r = radial_rmse(g.groove_points())
    rows.append(("improved" if improved else "original", 5,
                 bits_improved(5) if improved else bits_original(5), r))
    print(f"  {'improved' if improved else 'original':9s} n_arc=5   "
          f"RMSE = {r:.4e}")

print("\n--- sweep: RMSE vs data volume ---")
for n_arc in (5, 7, 9, 13, 19, 27, 37):
    g = RippledGroove(n_arc, improved=False)
    r = radial_rmse(g.groove_points())
    rows.append(("original", n_arc, bits_original(n_arc), r))
    print(f"  original  n_arc={n_arc:3d}  bits={bits_original(n_arc):9.0f}  "
          f"RMSE = {r:.4e}")
for n_arc in (5, 7, 9, 13):
    g = RippledGroove(n_arc, improved=True)
    r = radial_rmse(g.groove_points())
    rows.append(("improved", n_arc, bits_improved(n_arc), r))
    print(f"  improved  n_arc={n_arc:3d}  bits={bits_improved(n_arc):9.0f}  "
          f"RMSE = {r:.4e}")

OUT = os.path.join(os.path.dirname(__file__), "..", "out")
os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "ripple_study.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["family", "n_arc", "bits", "rmse"])
    w.writerows(rows)
print("\nwrote", os.path.join(OUT, "ripple_study.csv"))
