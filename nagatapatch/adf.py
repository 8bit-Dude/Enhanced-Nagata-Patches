"""Adaptively sampled distance field (ADF) baseline for the milling benchmark.

Octree ADF in the sense of Frisken et al. (SIGGRAPH 2000): the signed
Euclidean distance to the machined surface is sampled at cell corners of
an octree over the workpiece cube, cells are subdivided wherever
trilinear interpolation of the corner samples misrepresents the field by
more than a tolerance ``eps`` (tested at the face centres, edge
midpoints and cell centre), and the machined surface is reconstructed as
the zero level set of the interpolant.  Refinement is surface-localised:
a cell whose corner distances exceed the cell diagonal cannot contain
the surface (the field is 1-Lipschitz) and is kept coarse.

The benchmark surface is invariant along the tool path (x), so the
exact distance field is x-invariant and trilinear interpolation along x
is exact.  The octree structure is then the x-replication of a quadtree
in the (y, z) profile plane: a cell at depth ``d`` subdivides iff its
(y, z) profile cell subdivides, identically for all 2^d x-positions.
The implementation builds and queries the 2-D quadtree, while the data
volume is counted for the full 3-D octree it represents:

    data_bits = 32 * (number of unique octree leaf-corner samples)
                + (number of octree nodes)          # 1 structure bit/node

i.e. one 32-bit float per distinct corner sample of the leaf cells
(shared corners counted once) plus one subdivision flag per node of a
pointerless linear octree.

The ADF is sampled from the exact nominal distance field (the analytic
envelope of the tool motion), the most favourable construction for this
baseline; an incremental per-movement CSG update could only degrade it.
"""

from __future__ import annotations

import math

import numpy as np

from .milling import MillingCase, DEFAULT, true_height

__all__ = ["ADFMilledSurface", "build_octree_reference"]


def profile_signed_distance(y, z, case: MillingCase = DEFAULT):
    """Signed Euclidean distance (profile plane) to the machined
    surface: positive above the material, negative inside."""
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)
    y0, y1 = case.groove
    dl = np.hypot(np.maximum(y - y0, 0.0), z - case.L)
    dr = np.hypot(np.maximum(y1 - y, 0.0), z - case.L)
    da = np.abs(np.hypot(y - case.yc, z - case.zc) - case.R)
    d = np.minimum(np.minimum(dl, dr), da)
    h = true_height(np.zeros_like(y), y, case)
    return np.where(z >= h, d, -d)

# test points of the subdivision criterion in the (v, w) unit cell: the
# projections of the 19 octree test points (6 face centres, 12 edge
# midpoints, cell centre) that are not reproduced exactly by construction
_TEST_VW = np.array([[0.5, 0.0], [0.5, 1.0], [0.0, 0.5], [1.0, 0.5],
                     [0.5, 0.5]])
_TEST_W = np.stack([(1 - _TEST_VW[:, 0]) * (1 - _TEST_VW[:, 1]),
                    _TEST_VW[:, 0] * (1 - _TEST_VW[:, 1]),
                    (1 - _TEST_VW[:, 0]) * _TEST_VW[:, 1],
                    _TEST_VW[:, 0] * _TEST_VW[:, 1]], axis=1)   # (5, 4)


class ADFMilledSurface:
    """Adaptively sampled distance field model of the milled surface.

    Parameters
    ----------
    eps : float
        Interpolation-error tolerance of the subdivision criterion.
    max_depth : int
        Maximum octree depth (finest cell size L / 2**max_depth).
    min_depth : int
        Uniform seed depth before adaptive refinement starts.
    """

    def __init__(self, eps: float, max_depth: int = 11, min_depth: int = 2,
                 case: MillingCase = DEFAULT):
        if max_depth > 20:
            raise ValueError("max_depth too large for the index packing")
        self.case = case
        self.eps = float(eps)
        self.max_depth = int(max_depth)
        self.min_depth = int(min_depth)
        self._corner_cache: dict = {}
        self._build()
        self._count()

    # ------------------------------------------------------------- oracle
    def signed_distance(self, y, z):
        """Signed Euclidean distance (profile plane) to the machined
        surface: positive above the material, negative inside."""
        return profile_signed_distance(y, z, self.case)

    def _sd_scalar(self, y: float, z: float) -> float:
        case = self.case
        y0, y1 = case.groove
        dl = math.hypot(max(y - y0, 0.0), z - case.L)
        dr = math.hypot(max(y1 - y, 0.0), z - case.L)
        da = abs(math.hypot(y - case.yc, z - case.zc) - case.R)
        d = min(dl, dr, da)
        dy = y - case.yc
        if abs(dy) <= case.R:
            hgt = min(case.zc - math.sqrt(case.R * case.R - dy * dy), case.L)
        else:
            hgt = case.L
        return d if z >= hgt else -d

    # -------------------------------------------------------------- build
    def _build(self):
        L = self.case.L
        D = self.max_depth
        leaves = []
        internal = []
        cells = np.zeros((1, 2), dtype=np.int64)        # (j, k) at depth 0
        for d in range(D + 1):
            h = L / (1 << d)
            if cells.shape[0] == 0 or d == D:
                leaves.append(cells)
                internal.append(set())
                break
            jy = cells[:, 0] * h
            kz = cells[:, 1] * h
            cy = np.stack([jy, jy + h, jy, jy + h], axis=1)      # (M, 4)
            cz = np.stack([kz, kz, kz + h, kz + h], axis=1)
            dc = self.signed_distance(cy, cz)                    # (M, 4)
            ty = jy[:, None] + _TEST_VW[None, :, 0] * h          # (M, 5)
            tz = kz[:, None] + _TEST_VW[None, :, 1] * h
            err = np.abs(dc @ _TEST_W.T - self.signed_distance(ty, tz))
            bad = err.max(axis=1) > self.eps
            # surface-localised refinement: a cell whose corner distances
            # all exceed its diagonal cannot contain the surface
            near = np.min(np.abs(dc), axis=1) <= math.sqrt(2.0) * h + 1e-15
            bad &= near
            if d < self.min_depth:
                bad = np.ones(cells.shape[0], dtype=bool)
            leaves.append(cells[~bad])
            internal.append(set((((cells[bad, 0].astype(np.int64)) << 32)
                                 | cells[bad, 1]).tolist()))
            b = cells[bad]
            if b.shape[0] == 0:
                cells = np.zeros((0, 2), dtype=np.int64)
            else:
                cells = np.concatenate(
                    [np.stack([2 * b[:, 0] + a, 2 * b[:, 1] + c], axis=1)
                     for a in (0, 1) for c in (0, 1)])
        while len(leaves) <= D:
            leaves.append(np.zeros((0, 2), dtype=np.int64))
        while len(internal) <= D:
            internal.append(set())
        self._leaves = leaves
        self._internal = internal

    # ------------------------------------------------------ data counting
    def _count(self):
        """3-D octree statistics of the x-replicated quadtree."""
        D = self.max_depth
        n3_nodes = 0
        n3_leaves = 0
        vsets = []
        for d in range(D + 1):
            lv = self._leaves[d]
            nq = lv.shape[0] + len(self._internal[d])
            n3_nodes += nq * (1 << d)
            n3_leaves += lv.shape[0] * (1 << d)
            if lv.shape[0] == 0:
                continue
            s = np.int64(1 << (D - d))
            j = lv[:, 0] * s
            k = lv[:, 1] * s
            cy = np.concatenate([j, j + s, j, j + s])
            cz = np.concatenate([k, k, k + s, k + s])
            yz = (cy << 21) | cz                        # pack (y, z) corner
            m = (np.arange((1 << d) + 1, dtype=np.int64) * s)
            pts = (m[None, :] << 42) | yz[:, None]      # x-plane x (y,z)
            vsets.append(np.unique(pts.ravel()))
        allv = np.unique(np.concatenate(vsets))
        self.n_unique_vertices = int(allv.size)
        self.n_octree_nodes = int(n3_nodes)
        self.n_octree_leaves = int(n3_leaves)

    @property
    def data_bits(self) -> int:
        """32-bit distance per unique leaf corner + 1 structure bit/node."""
        return 32 * self.n_unique_vertices + self.n_octree_nodes

    @property
    def finest_depth(self) -> int:
        return max(d for d in range(self.max_depth + 1)
                   if self._leaves[d].shape[0] > 0)

    @property
    def finest_resolution(self) -> int:
        """Cells per axis at the finest refined level, L / h_min."""
        return 1 << self.finest_depth

    # -------------------------------------------------------------- query
    def _leaf_at(self, y: float, z: float):
        L = self.case.L
        for d in range(self.max_depth + 1):
            n = 1 << d
            h = L / n
            j = min(int(y / h), n - 1)
            k = min(int(z / h), n - 1)
            if d == self.max_depth or ((j << 32) | k) not in self._internal[d]:
                return d, j, k
        raise RuntimeError("unreachable")

    def _corners(self, d: int, j: int, k: int):
        key = (d << 44) | (j << 22) | k
        c = self._corner_cache.get(key)
        if c is None:
            h = self.case.L / (1 << d)
            y0 = j * h
            z0 = k * h
            f = self._sd_scalar
            c = (f(y0, z0), f(y0 + h, z0), f(y0, z0 + h), f(y0 + h, z0 + h),
                 y0, z0, h)
            self._corner_cache[key] = c
        return c

    def height_column(self, y: float) -> float:
        """z of the reconstructed surface (zero crossing of the trilinear
        interpolant) in the column at (x, y); x-invariant."""
        L = self.case.L
        z = L * (1.0 - 1e-12)
        for _ in range(8 * self.max_depth + 16):
            d, j, k = self._leaf_at(y, z)
            d00, d10, d01, d11, y0, z0, h = self._corners(d, j, k)
            v = (y - y0) / h
            db = d00 * (1.0 - v) + d10 * v          # bottom face of the cell
            dt = d01 * (1.0 - v) + d11 * v          # top face
            if (db <= 0.0 <= dt) or (dt <= 0.0 <= db):
                if dt == db:
                    return min(z0 + h, L)
                return z0 + h * db / (db - dt)
            if db < 0.0 and dt < 0.0:
                # inside material without a crossing in this cell (can only
                # happen through a T-junction mismatch): surface at cell top
                return min(z0 + h, L)
            z = z0 - 1e-12 * L                      # continue below the cell
            if z <= 0.0:
                break
        return float("nan")

    def height_fn(self, x, y):
        """Vectorised surface height z(x, y); signature matches
        :func:`nagatapatch.milling.bilinear_height` usage."""
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        shape = np.broadcast(x, y).shape
        yb = np.broadcast_to(y, shape).ravel()
        uy, inv = np.unique(yb, return_inverse=True)
        vals = np.array([self.height_column(float(v)) for v in uy])
        return vals[inv].reshape(shape)


# 8 corner offsets of the unit cell and the 19 subdivision test points
# (6 face centres, 12 edge midpoints, cell centre) with their trilinear
# weights, used by the full 3-D reference build below.
_CORN3 = np.array([[i, j, k] for i in (0, 1) for j in (0, 1)
                   for k in (0, 1)], dtype=float)
_TP3 = np.array([(i, j, k)
                 for i in (0.0, 0.5, 1.0)
                 for j in (0.0, 0.5, 1.0)
                 for k in (0.0, 0.5, 1.0)
                 if sum(v == 0.5 for v in (i, j, k)) > 0], dtype=float)
_W3 = np.ones((len(_TP3), 8))
for _a in range(3):
    _W3 *= np.where(_CORN3[None, :, _a] == 1.0,
                    _TP3[:, _a:_a + 1], 1.0 - _TP3[:, _a:_a + 1])


def build_octree_reference(eps: float, max_depth: int = 11,
                           min_depth: int = 2, case: MillingCase = DEFAULT,
                           guard: float = np.sqrt(2.0)):
    """Full three-dimensional octree construction of the ADF.

    :class:`ADFMilledSurface` exploits the benchmark's x-invariance and
    builds only the (y, z) quadtree; this function performs the build a
    general 3-D implementation would have to do -- octree cells over the
    whole workpiece cube, 8 corner samples and the 19-point trilinear
    subdivision test per cell -- and is what the construction time of
    the paper's cost table reports.  ``guard`` scales the
    surface-localisation radius in cell sizes: ``sqrt(2)`` (default)
    matches the profile-plane guard of the library accounting, which
    the x-invariance of this benchmark makes exact, so the returned
    ``data_bits`` reproduces ``ADFMilledSurface(eps).data_bits``
    exactly; ``sqrt(3)`` is the cell diagonal a general implementation
    would use (3--13 % more cells on this benchmark).

    Returns dict with ``nodes``, ``leaves``, ``vertices`` (unique leaf
    corners) and ``data_bits``.
    """
    L = case.L
    D = int(max_depth)
    cells = np.zeros((1, 3), dtype=np.int64)
    n_nodes = 0
    n_leaves = 0
    vsets = []
    for d in range(D + 1):
        if cells.shape[0] == 0:
            break
        n_nodes += cells.shape[0]
        h = L / (1 << d)
        if d == D:
            leaves = cells
        else:
            corners = cells[:, None, :] * h + _CORN3[None, :, :] * h
            dc = profile_signed_distance(corners[..., 1], corners[..., 2],
                                         case)
            tp = cells[:, None, :] * h + _TP3[None, :, :] * h
            err = np.abs(dc @ _W3.T
                         - profile_signed_distance(tp[..., 1], tp[..., 2],
                                                   case))
            bad = err.max(axis=1) > eps
            bad &= np.min(np.abs(dc), axis=1) <= guard * h + 1e-15
            if d < min_depth:
                bad = np.ones(cells.shape[0], dtype=bool)
            leaves = cells[~bad]
            nxt = cells[bad]
            cells = ((np.repeat(nxt, 8, axis=0) * 2
                      + np.tile(_CORN3.astype(np.int64), (nxt.shape[0], 1)))
                     if nxt.shape[0] else np.zeros((0, 3), np.int64))
        n_leaves += leaves.shape[0]
        if leaves.shape[0]:
            s = np.int64(1 << (D - d))
            cs = (leaves[:, None, :] * s
                  + _CORN3.astype(np.int64)[None, :, :] * s)
            vsets.append(np.unique((cs[..., 0] << 42) | (cs[..., 1] << 21)
                                   | cs[..., 2]))
        if d == D:
            break
    verts = int(np.unique(np.concatenate(vsets)).size)
    return {"nodes": int(n_nodes), "leaves": int(n_leaves),
            "vertices": verts, "data_bits": 32 * verts + int(n_nodes)}
