"""Ball-end milling simulation with voxel, dexel and Nagata-patch models.

The benchmark case of the paper: a unit cube workpiece, ball-end tool of
radius R = 0.1, depth of cut 0.1, single straight pass along x at
y = 0.5.  With these values the tool-centre height is z_c = 1.0, so the
machined surface is the lower half-cylinder

    (y - 0.5)^2 + (z - 1)^2 = R^2,   z <= 1,   0.4 <= y <= 0.6,

joined to the flat top z = 1 elsewhere.

Three representations are compared at matched data volume:

* voxel model, n^3 occupancy bits;
* dexel model, 32 n^2 bits (one float height per grid point);
* (improved) Nagata patches, Eq. (data) of the paper:
  32 (6 n^2 + 18 * 2 (n-1)^2) bits for the improved patch,
  32 * 6 n^2 bits for the original Nagata patch.

Error metrics: the paper's Table values use a z-metric on a dense
bilinear resampling for voxel/dexel and the radial groove metric for the
Nagata surface; :func:`unified_groove_rmse` evaluates all three with the
same signed radial distance to the true cylinder, restricted to the
machined region.
"""

from __future__ import annotations

import numpy as np

from .edge import (normalize, curvature_vector, diag_q_from_midpoint,
                   improved_edge_batch)
from .patch import (nagata_tri_patch, improved_tri_patch,
                    nagata_tri_patch_many, improved_tri_patch_many,
                    sample_tri_domain)
from .optimize import fit_alphas, fit_alphas_many

__all__ = [
    "MillingCase",
    "true_height",
    "voxel_milling",
    "dexel_milling",
    "bilinear_height",
    "NagataMilledSurface",
    "voxel_data_bits",
    "dexel_data_bits",
    "nagata_data_bits",
    "improved_nagata_data_bits",
    "z_rmse_dense",
    "unified_groove_rmse",
]


class MillingCase:
    """Geometry of the benchmark cut (paper Table 1)."""

    def __init__(self, L=1.0, tool_r=0.1, depth=0.1, y_path=0.5):
        self.L = L
        self.R = tool_r
        self.depth = depth
        self.yc = y_path
        self.zc = L + tool_r - depth      # tool-centre height (= 1.0)

    @property
    def groove(self):
        """(y_min, y_max) of the machined band."""
        half = np.sqrt(max(self.R**2 - (self.zc - self.L) ** 2, 0.0))
        return self.yc - half, self.yc + half


DEFAULT = MillingCase()


def true_height(x, y, case: MillingCase = DEFAULT):
    """Height of the ideal swept surface z(x, y)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xc = np.clip(x, 0.0, case.L)
    r2 = (x - xc) ** 2 + (y - case.yc) ** 2
    z = np.full(np.broadcast(x, y).shape, case.L, dtype=float)
    inside = r2 <= case.R**2
    z[inside] = np.minimum(
        case.L, case.zc - np.sqrt(np.maximum(case.R**2 - r2[inside], 0.0)))
    return z


# ------------------------------------------------------------------ voxel
def voxel_milling(n: int = 60, n_path: int = 60, case: MillingCase = DEFAULT):
    """Voxel simulation; returns the surface-height grid H[i, j].

    Cell centres at ((i+1/2) dx, (j+1/2) dy, (k+1/2) dz); cells whose
    centre lies inside the lower tool hemisphere at any path position
    are removed; the column height is the top face of the highest
    remaining cell.
    """
    L, R, yc, zc = case.L, case.R, case.yc, case.zc
    d = L / n
    centres = (np.arange(n) + 0.5) * d
    X, Y, Z = np.meshgrid(centres, centres, centres, indexing="ij")
    work = np.ones((n, n, n), dtype=bool)

    for cx in np.linspace(0.0, L, n_path):
        i0 = max(0, int(np.floor((cx - R) / d)))
        i1 = min(n - 1, int(np.floor((cx + R) / d)))
        j0 = max(0, int(np.floor((yc - R) / d)))
        j1 = min(n - 1, int(np.floor((yc + R) / d)))
        k0 = max(0, int(np.floor((zc - R) / d)))
        k1 = min(n - 1, int(np.floor((zc + R) / d)))
        Xs = X[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1]
        Ys = Y[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1]
        Zs = Z[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1]
        hit = (((Xs - cx) ** 2 + (Ys - yc) ** 2 + (Zs - zc) ** 2 <= R**2)
               & (Zs <= zc))
        local = work[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1]
        local[hit] = False
        work[i0:i1 + 1, j0:j1 + 1, k0:k1 + 1] = local

    ks = np.arange(n)[None, None, :] + 1
    heights = np.where(work, ks, 0)
    H = heights.max(axis=2).astype(float) * d
    return H


# ------------------------------------------------------------------ dexel
def dexel_milling(n: int = 82, n_path: int = 100,
                  case: MillingCase = DEFAULT):
    """Dexel simulation; returns the height grid H[i, j] (floats)."""
    L, R, yc, zc = case.L, case.R, case.yc, case.zc
    d = L / n
    centres = (np.arange(n) + 0.5) * d
    X, Y = np.meshgrid(centres, centres, indexing="ij")
    H = np.full((n, n), L, dtype=float)

    for cx in np.linspace(0.0, L, n_path):
        i0 = max(0, int((cx - R) / d))
        i1 = min(n - 1, int((cx + R) / d))
        j0 = max(0, int((yc - R) / d))
        j1 = min(n - 1, int((yc + R) / d))
        Xs = X[i0:i1 + 1, j0:j1 + 1]
        Ys = Y[i0:i1 + 1, j0:j1 + 1]
        r2 = (Xs - cx) ** 2 + (Ys - yc) ** 2
        inside = r2 <= R**2
        if not np.any(inside):
            continue
        z_sphere = zc - np.sqrt(np.maximum(R**2 - r2, 0.0))
        local = H[i0:i1 + 1, j0:j1 + 1]
        local[inside] = np.minimum(local[inside], z_sphere[inside])
        H[i0:i1 + 1, j0:j1 + 1] = local
    return H


def bilinear_height(xp, yp, H, case: MillingCase = DEFAULT):
    """Bilinear interpolation of a cell-centre height grid H."""
    n = H.shape[0]
    d = case.L / n
    xp = np.clip(np.asarray(xp, dtype=float), 0.0, case.L - 1e-15)
    yp = np.clip(np.asarray(yp, dtype=float), 0.0, case.L - 1e-15)
    u = xp / d - 0.5
    v = yp / d - 0.5
    i0 = np.clip(np.floor(u).astype(int), 0, n - 1)
    j0 = np.clip(np.floor(v).astype(int), 0, n - 1)
    i1 = np.clip(i0 + 1, 0, n - 1)
    j1 = np.clip(j0 + 1, 0, n - 1)
    fu = u - np.floor(u)
    fv = v - np.floor(v)
    h0 = H[i0, j0] * (1 - fu) + H[i1, j0] * fu
    h1 = H[i0, j1] * (1 - fu) + H[i1, j1] * fu
    return h0 * (1 - fv) + h1 * fv


# ---------------------------------------------------------------- Nagata
def _thesis_y_lines():
    """The 14 vertex lines of the paper's reference grid (n = 14)."""
    R, rt2 = DEFAULT.R, np.sqrt(2.0)
    return np.array([0.0, 1 / 13, 2 / 13, 3 / 13, 4 / 13,
                     0.4,
                     0.5 - R / rt2, 0.5, 0.5 + R / rt2,
                     0.6,
                     10 / 13, 11 / 13, 12 / 13, 1.0])


def grid_y_lines(n: int, n_arc: int = None, case: MillingCase = DEFAULT):
    """Vertex-line positions across y, with n_arc lines on the groove arc.

    The groove arc (from (0.4, 1) through (0.5, 0.9) to (0.6, 1)) is
    sampled at ``n_arc`` equally spaced angles; the flat regions receive
    the remaining lines, uniformly.  ``n = 14`` with ``n_arc = 5``
    returns the exact grid of the paper.
    """
    if n == 14 and (n_arc is None or n_arc == 5):
        return _thesis_y_lines()
    if n_arc is None:
        n_arc = max(3, int(round(n * 5.0 / 14.0)))       # ~5/14 of n
    y0, y1 = case.groove
    n_flat = n - n_arc
    n_left = int(np.ceil(n_flat / 2))
    n_right = n_flat - n_left
    left = np.linspace(0.0, y0, n_left + 1)[:-1]
    right = np.linspace(y1, case.L, n_right + 1)[1:]
    th = np.linspace(np.pi, 0.0, n_arc)      # angle from (y0,1) to (y1,1)
    arc_y = case.yc + case.R * np.cos(th)
    return np.concatenate([left, arc_y, right])


def _arc_point(y, case: MillingCase = DEFAULT):
    """z on the groove arc for given y (lower half-cylinder)."""
    return case.zc - np.sqrt(max(case.R**2 - (y - case.yc) ** 2, 0.0))


class NagataMilledSurface:
    """Nagata-patch model of the milled surface.

    ``improved=True`` builds the improved patch (midpoint condition with
    the arc angular midpoint, per-edge exponent optimisation against the
    cylinder distance, Poisson centroid correction towards the cylinder);
    ``improved=False`` builds the original Nagata patch from the same
    vertex and normal data.
    """

    def __init__(self, n: int = 14, n_arc: int = None, improved: bool = True,
                 case: MillingCase = DEFAULT, n_sample: int = 61,
                 alpha_levels: int = 3, alpha_grid: int = 25,
                 normals: str = "exact", n_fit: int = None):
        self.case = case
        self.improved = improved
        self.normals_mode = normals
        self.n_sample = n_sample
        self.alpha_levels = alpha_levels
        self.alpha_grid = alpha_grid

        ys = grid_y_lines(n, n_arc, case)
        self.ny = len(ys)
        self.nx = n
        xs = np.linspace(0.0, case.L, self.nx)

        # vertex grid and machined flags
        tol = 1e-9
        y0, y1 = case.groove
        self._machined_y = np.array(
            [y0 - tol <= y <= y1 + tol and
             abs(_arc_point(y, case) - case.L) > -1 for y in ys])
        # a line is machined when it lies on the groove arc
        self._machined_y = np.array(
            [(y0 - tol <= y <= y1 + tol) for y in ys])

        zcol = np.where(
            self._machined_y,
            case.zc - np.sqrt(np.maximum(
                case.R**2 - (ys - case.yc) ** 2, 0.0)),
            case.L)
        V = np.empty((self.nx, self.ny, 3))
        V[:, :, 0] = xs[:, None]
        V[:, :, 1] = ys[None, :]
        V[:, :, 2] = zcol[None, :]
        self.V = V.reshape(-1, 3)
        self._machined_flat = np.tile(self._machined_y, self.nx)

        def vid(i, j):
            return i * self.ny + j

        tris = []
        for i in range(self.nx - 1):
            for j in range(self.ny - 1):
                a, b = vid(i, j), vid(i + 1, j)
                c, d = vid(i, j + 1), vid(i + 1, j + 1)
                tris.append((a, b, c))
                tris.append((b, d, c))
        self.triangles = np.asarray(tris, dtype=int)

        # vertex normals: exact (toward the tool axis on machined vertices)
        # or estimated by area-weighted averaging of adjacent facet normals
        # of the linear mesh ("averaged": the standard treatment when the
        # geometry arrives as a bare tessellation).
        if self.normals_mode == "exact":
            dvec = np.zeros_like(self.V)
            dvec[:, 1] = case.yc - self.V[:, 1]
            dvec[:, 2] = case.zc - self.V[:, 2]
            nrm = np.linalg.norm(dvec, axis=1, keepdims=True) + 1e-12
            self.N = np.where(self._machined_flat[:, None],
                              dvec / nrm,
                              np.array([0.0, 0.0, 1.0])[None, :])
        elif self.normals_mode == "averaged":
            tr = self.triangles
            P0, P1, P2 = self.V[tr[:, 0]], self.V[tr[:, 1]], self.V[tr[:, 2]]
            fn = np.cross(P1 - P0, P2 - P0)              # area-weighted
            fn = np.where(fn[:, 2:3] < 0, -fn, fn)
            acc = np.zeros_like(self.V)
            np.add.at(acc, tr[:, 0], fn)
            np.add.at(acc, tr[:, 1], fn)
            np.add.at(acc, tr[:, 2], fn)
            self.N = acc / (np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12)
        else:
            raise ValueError(f"unknown normals mode {self.normals_mode!r}")

        # fitting sampling of the per-edge exponent objective (paper
        # Sect. 3.1 sampling study); assessment grids are separate
        if n_fit is None:
            from .optimize import DEFAULT_FIT_SAMPLES
            n_fit = DEFAULT_FIT_SAMPLES
        self._edge_db = {}
        self._geom_db = {}
        self._ts = np.linspace(0.0, 1.0, n_fit)
        self._clouds = None

    # -- edge parameters ---------------------------------------------------
    def _arc_midpoint(self, Pa, Pb):
        case = self.case
        th1 = np.arctan2(Pa[2] - case.zc, Pa[1] - case.yc)
        th2 = np.arctan2(Pb[2] - case.zc, Pb[1] - case.yc)
        dth = (th2 - th1 + np.pi) % (2 * np.pi) - np.pi
        thm = th1 + 0.5 * dth
        return np.array([0.5 * (Pa[0] + Pb[0]),
                         case.yc + case.R * np.cos(thm),
                         case.zc + case.R * np.sin(thm)])

    def _geom_key(self, ia, ib):
        """Edges that differ only by a translation along x share parameters."""
        Pa, Pb = self.V[ia], self.V[ib]
        na, nb = self.N[ia], self.N[ib]
        rel = np.round(np.concatenate([Pb - Pa, na, nb, Pa[1:], Pb[1:]]), 12)
        return tuple(rel)

    def _edge_params(self, ia, ib):
        key = frozenset((ia, ib))
        if key in self._edge_db:
            return self._edge_db[key]
        gkey = self._geom_key(ia, ib)
        if gkey in self._geom_db:
            self._edge_db[key] = self._geom_db[gkey]
            return self._edge_db[key]
        Pa, Pb = self.V[ia], self.V[ib]
        na, nb = self.N[ia], self.N[ib]
        c = curvature_vector(Pb - Pa, na, nb)
        if not self.improved:
            out = (c, np.zeros(3), 1.0, 1.0)
            self._edge_db[key] = out
            return out

        case = self.case
        machined = self._machined_flat[ia] and self._machined_flat[ib]
        if machined:
            M = self._arc_midpoint(Pa, Pb)
            q = diag_q_from_midpoint(Pa, Pb, c, M)

            def res(A1, A2):
                pts = improved_edge_batch(self._ts, Pa, Pb, c, q, A1, A2)
                rho = np.sqrt((pts[..., 1] - case.yc) ** 2
                              + (pts[..., 2] - case.zc) ** 2)
                return rho - case.R

            best = fit_alphas(res, scan=self.alpha_grid)
            out = (c, q, best["alpha1"], best["alpha2"])
        elif abs(Pa[1] - Pb[1]) < 1e-12 and abs(Pa[2] - Pb[2]) < 1e-12:
            # straight edge along x: chord midpoint, keep default exponents
            M = 0.5 * (Pa + Pb)
            q = diag_q_from_midpoint(Pa, Pb, c, M)
            out = (c, q, 1.0, 1.0)
        else:
            M = 0.5 * (Pa + Pb)
            q = diag_q_from_midpoint(Pa, Pb, c, M)
            out = (c, q, 1.0, 1.0)
        self._edge_db[key] = out
        self._geom_db[gkey] = out
        return out

    def _tri_machined(self, tri):
        return all(self._machined_flat[k] for k in tri)

    def _centroid_target(self, A, B, C, eps=1e-12):
        case = self.case
        G = (A + B + C) / 3.0
        nvec = np.cross(B - A, C - A)
        nvec = nvec / (np.linalg.norm(nvec) + eps)
        a = nvec[1] ** 2 + nvec[2] ** 2
        b = 2.0 * ((G[1] - case.yc) * nvec[1] + (G[2] - case.zc) * nvec[2])
        c0 = (G[1] - case.yc) ** 2 + (G[2] - case.zc) ** 2 - case.R**2
        if a < eps:
            return G.copy()
        disc = b * b - 4.0 * a * c0
        if disc < 0.0:
            return G.copy()
        t1 = (-b + np.sqrt(disc)) / (2.0 * a)
        t2 = (-b - np.sqrt(disc)) / (2.0 * a)
        t = t1 if abs(t1) <= abs(t2) else t2
        return G + t * nvec

    # -- batched edge fitting ----------------------------------------------
    def _prefit_edges(self, triangles):
        """Fit the exponents of every not-yet-cached machined edge of
        ``triangles`` in ONE lockstep least-squares call
        (:func:`nagatapatch.optimize.fit_alphas_many`); results land in
        the geometry cache that :meth:`_edge_params` serves from."""
        if not self.improved:
            return
        case = self.case
        seen = set()
        Pa_l, Pb_l, c_l, q_l, gk_l = [], [], [], [], []
        for tri in triangles:
            if not self._tri_machined(tri):
                continue
            for ia, ib in ((tri[0], tri[1]), (tri[1], tri[2]),
                           (tri[0], tri[2])):
                key = frozenset((int(ia), int(ib)))
                if key in self._edge_db:
                    continue
                gkey = self._geom_key(ia, ib)
                if gkey in self._geom_db:
                    self._edge_db[key] = self._geom_db[gkey]
                    continue
                if gkey in seen:
                    continue
                seen.add(gkey)
                Pa, Pb = self.V[ia], self.V[ib]
                c = curvature_vector(Pb - Pa, self.N[ia], self.N[ib])
                M = self._arc_midpoint(Pa, Pb)
                q = diag_q_from_midpoint(Pa, Pb, c, M)
                Pa_l.append(Pa)
                Pb_l.append(Pb)
                c_l.append(c)
                q_l.append(q)
                gk_l.append(gkey)
        if not gk_l:
            return
        Pa = np.asarray(Pa_l)
        Pb = np.asarray(Pb_l)
        cv = np.asarray(c_l)
        qv = np.asarray(q_l)
        ts = self._ts
        t = np.clip(ts, 1e-12, 1.0 - 1e-12)
        L1 = np.log((1.0 - t) / 0.5)
        L2 = np.log(t / 0.5)
        h = ((1.0 - ts) * ts)[None, None, :]
        by = (Pa[:, 1:2] + ts[None, :] * (Pb[:, 1:2] - Pa[:, 1:2])
              - case.yc)[:, None, :]
        bz = (Pa[:, 2:3] + ts[None, :] * (Pb[:, 2:3] - Pa[:, 2:3])
              - case.zc)[:, None, :]
        cy = cv[:, 1][:, None, None]
        cz = cv[:, 2][:, None, None]
        qcy = (qv[:, 1] * cv[:, 1])[:, None, None]
        qcz = (qv[:, 2] * cv[:, 2])[:, None, None]

        def res_many(A1, A2):
            B = np.exp(A1[:, :, None] * L1[None, None, :]
                       + A2[:, :, None] * L2[None, None, :])
            ry = by - h * (cy + qcy * B)
            rz = bz - h * (cz + qcz * B)
            return np.sqrt(ry * ry + rz * rz) - case.R

        best = fit_alphas_many(res_many, len(gk_l), scan=self.alpha_grid)
        for i, gkey in enumerate(gk_l):
            self._geom_db[gkey] = (cv[i], qv[i], float(best["alpha1"][i]),
                                   float(best["alpha2"][i]))

    # -- surface sampling --------------------------------------------------
    def patch_clouds(self, machined_only: bool = False):
        """Per-triangle point clouds [(tri, machined, XYZ), ...].

        With ``machined_only=True`` the planar patches (which are exact
        and lie outside the machined band) are skipped and the result is
        not cached; used for groove-error evaluation on large grids.
        All patches of a kind are evaluated in one batched call.
        """
        if not machined_only and self._clouds is not None:
            return self._clouds
        eta, zeta = sample_tri_domain(self.n_sample)
        tri_mach = self._machined_flat[self.triangles].all(axis=1)
        if machined_only:
            triangles = self.triangles[tri_mach]
            flags = [True] * len(triangles)
        else:
            triangles = self.triangles
            flags = tri_mach.tolist()
        flat_ix = [i for i, m in enumerate(flags) if not m]
        mach_ix = [i for i, m in enumerate(flags) if m]
        results = [None] * len(triangles)
        n_pts = eta.size

        if flat_ix:
            idx = np.asarray([tuple(triangles[i]) for i in flat_ix])
            A, B, C = self.V[idx[:, 0]], self.V[idx[:, 1]], self.V[idx[:, 2]]
            Z = np.zeros_like(A)
            XYZ = nagata_tri_patch_many(eta, zeta, A, B, C, Z, Z, Z)
            for k, i in enumerate(flat_ix):
                results[i] = XYZ[k]

        if mach_ix:
            XYZ = self._eval_machined([triangles[i] for i in mach_ix],
                                      eta, zeta)
            for k, i in enumerate(mach_ix):
                results[i] = XYZ[k]

        out = [(triangles[i], flags[i], results[i])
               for i in range(len(triangles))]
        if not machined_only:
            self._clouds = out
        return out

    def _eval_machined(self, triangles, eta, zeta):
        """Evaluate all machined patches of ``triangles`` in one batched
        call; returns (T, P, 3) in the order given."""
        self._prefit_edges(triangles)
        idx = np.asarray(triangles, dtype=int)
        A, B, C = self.V[idx[:, 0]], self.V[idx[:, 1]], self.V[idx[:, 2]]
        E = len(triangles)
        n_pts = eta.size
        cs = np.empty((3, E, 3))
        qs = np.empty((3, E, 3))
        al = np.ones((E, 3, 2))
        pairs = ((0, 1), (1, 2), (0, 2))
        for k in range(E):
            for e, (pa, pb) in enumerate(pairs):
                ce, qe, a1, a2 = self._edge_params(idx[k, pa], idx[k, pb])
                cs[e, k] = ce
                qs[e, k] = qe
                al[k, e] = (a1, a2)
        if not self.improved:
            return nagata_tri_patch_many(eta, zeta, A, B, C,
                                         cs[0], cs[1], cs[2])
        Xm = improved_tri_patch_many(
            np.array([2.0 / 3.0]), np.array([1.0 / 3.0]),
            A, B, C, cs[0], cs[1], cs[2], qs[0], qs[1], qs[2], al)[:, 0, :]
        tgt = np.asarray([self._centroid_target(A[k], B[k], C[k])
                          for k in range(E)])
        dm = tgt - Xm
        XYZ = np.empty((E, n_pts, 3))
        step = max(1, 250_000 // max(n_pts, 1))
        for s in range(0, E, step):
            sl = slice(s, min(s + step, E))
            XYZ[sl] = improved_tri_patch_many(
                eta, zeta, A[sl], B[sl], C[sl],
                cs[0, sl], cs[1, sl], cs[2, sl],
                qs[0, sl], qs[1, sl], qs[2, sl], al[sl], dm[sl])
        return XYZ

    def groove_points(self):
        """All sampled points of machined patches inside the groove band."""
        y0, y1 = self.case.groove
        tris = self.triangles[self._machined_flat[self.triangles].all(axis=1)]
        if tris.size == 0:
            return np.zeros((0, 3))
        eta, zeta = sample_tri_domain(self.n_sample)
        pts = self._eval_machined(tris, eta, zeta).reshape(-1, 3)
        m = (pts[:, 1] >= y0) & (pts[:, 1] <= y1)
        return pts[m]

    @property
    def n_vertices(self):
        return self.V.shape[0]


# ------------------------------------------------------------ data volume
def voxel_data_bits(n: int) -> int:
    return n**3


def dexel_data_bits(n: int) -> int:
    return 32 * n * n


def nagata_data_bits(n_vertices: int) -> int:
    """Original Nagata patch: position + normal per vertex (6 floats)."""
    return 32 * 6 * n_vertices


def improved_nagata_data_bits(n_vertices: int, n_triangles: int) -> int:
    """Improved patch: vertex data + 18 floats per triangle.

    (q1, q2, q3, dm = 4 vectors = 12 floats; six exponents = 6 floats.)
    For the paper's square grid, n_vertices = n^2 and
    n_triangles = 2 (n-1)^2, which reproduces the closed-form expression
    32 (6 n^2 + 36 (n-1)^2) of the paper.
    """
    return 32 * (6 * n_vertices + 18 * n_triangles)


# ----------------------------------------------------------------- errors
def z_rmse_dense(height_fn, ns: int = 200, case: MillingCase = DEFAULT,
                 region=None):
    """z-metric RMSE on a dense ns x ns grid (paper's voxel/dexel metric)."""
    xs = np.linspace(0.0, case.L, ns)
    ys = np.linspace(0.0, case.L, ns) if region is None else \
        np.linspace(region[0], region[1], ns)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return float(np.sqrt(np.mean(
        (height_fn(X, Y) - true_height(X, Y, case)) ** 2)))


def radial_error(pts, case: MillingCase = DEFAULT):
    """Signed radial distance to the true cylinder, rho - R."""
    pts = np.asarray(pts, dtype=float)
    rho = np.sqrt((pts[:, 1] - case.yc) ** 2 + (pts[:, 2] - case.zc) ** 2)
    return rho - case.R


def unified_groove_rmse(source, ns: int = 200, case: MillingCase = DEFAULT):
    """Radial RMSE over the machined band, for any representation.

    ``source`` is either a height-grid callable z(x, y) (voxel/dexel via
    :func:`bilinear_height`) sampled on an ns x ns grid restricted to the
    groove band, or an (m, 3) array of surface points already inside the
    band (Nagata patches).
    """
    y0, y1 = case.groove
    if callable(source):
        xs = np.linspace(0.0, case.L, ns)
        ys = np.linspace(y0, y1, ns)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        Z = source(X, Y)
        pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    else:
        pts = np.asarray(source, dtype=float)
    err = radial_error(pts, case)
    return float(np.sqrt(np.mean(err**2)))
