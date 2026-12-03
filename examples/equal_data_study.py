"""Equal-data-budget study: accuracy vs stored data volume.

For each representation (voxel, dexel, adaptively sampled distance
field, original Nagata patch, improved Nagata patch) the
machined-surface accuracy is evaluated with ONE common metric -- the
signed radial distance to the true cylindrical groove, RMS over the
machined band -- across a sweep of resolutions, and against the stored
data volume in bits.

Both Nagata families are run twice: with exact vertex normals (from the
nominal tool geometry) and with vertex normals estimated by
area-weighted facet averaging, the standard treatment when the geometry
arrives as a bare tessellation.  The second case is where the improved
patch beats the original at equal data volume: its accuracy rests on
positional pin points rather than on normal quality.

Run:  python examples/equal_data_study.py [--fast]
Writes out/equal_data_study.csv.
"""
import sys, os, time, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from nagatapatch import milling, metrics

FAST = "--fast" in sys.argv
OUT = os.path.join(os.path.dirname(__file__), "..", "out")
os.makedirs(OUT, exist_ok=True)

rows = []


def add(family, normals, n, bits, rmse_val, tsec, note=""):
    rows.append(dict(family=family, normals=normals, n=n, bits=bits,
                     rmse=rmse_val, time_s=round(tsec, 3), note=note))
    print(f"{family:16s} {normals:8s} n={n:4d}  bits={bits:9d}  "
          f"groove RMSE={rmse_val:.4e}  ({tsec:.2f}s) {note}")


# ---------------------------------------------------------------- voxel
for n in ([30, 60, 120] if FAST else [30, 42, 60, 84, 120, 168, 215]):
    t0 = time.perf_counter()
    H = milling.voxel_milling(n, n_path=max(60, n))
    r = milling.unified_groove_rmse(
        lambda x, y: milling.bilinear_height(x, y, H))
    add("voxel", "-", n, milling.voxel_data_bits(n), r,
        time.perf_counter() - t0)

# ---------------------------------------------------------------- dexel
for n in ([41, 82, 164] if FAST else [29, 41, 58, 82, 116, 164, 232,
                                      328, 464, 557]):
    t0 = time.perf_counter()
    H = milling.dexel_milling(n, n_path=max(100, 2 * n))
    r = milling.unified_groove_rmse(
        lambda x, y: milling.bilinear_height(x, y, H))
    add("dexel", "-", n, milling.dexel_data_bits(n), r,
        time.perf_counter() - t0)

# ------------------------------------------------------------------ ADF
# Adaptively sampled distance field (octree, trilinear, Frisken et al.):
# the tolerance eps drives the refinement; (bits, RMSE) quantise by the
# reached octree depth, so the sweep lists one eps per distinct depth
# (the frontier).  Normal-independent, like voxel and dexel.
from nagatapatch.adf import ADFMilledSurface

for eps in ([3e-3, 2.5e-4] if FAST else
            [1e-2, 5e-3, 3e-3, 1e-3, 2.5e-4, 5e-5]):
    t0 = time.perf_counter()
    a = ADFMilledSurface(eps, max_depth=11)
    r = milling.unified_groove_rmse(a.height_fn)
    add("adf", "-", a.finest_resolution, a.data_bits, r,
        time.perf_counter() - t0, f"(eps={eps:g})")

# --------------------------------------------------------------- Nagata
# The groove error is governed by the number of vertex lines on the arc
# (n_arc); the flat regions are represented exactly.  Each sweep point
# therefore uses a distinct n_arc, with the grid size n ~ 14/5 * n_arc
# as in the reference model, so the curves reflect genuine convergence.
ORIG_PAIRS = [(8, 3), (14, 5), (20, 7), (25, 9), (31, 11), (34, 12), (37, 13),
              (48, 17), (68, 25), (96, 34), (136, 49), (190, 68)]
IMPR_PAIRS = [(8, 3), (14, 5), (20, 7), (25, 9), (31, 11), (36, 13),
              (42, 15), (48, 17)]
# sampling density per patch: 61-row lattice up to n = 50, 31 rows above
# (the groove RMSE changes by <1% between the two, verified at n = 48)
NS = lambda n: 61 if n <= 50 else 31
for normals in ("exact", "averaged"):
    for n, n_arc in ([(14, 5), (34, 12)] if FAST else ORIG_PAIRS):
        t0 = time.perf_counter()
        s = milling.NagataMilledSurface(n, n_arc=n_arc, improved=False,
                                        normals=normals, n_sample=NS(n))
        r = metrics.rmse(milling.radial_error(s.groove_points()))
        add("nagata-original", normals, n,
            milling.nagata_data_bits(s.n_vertices), r,
            time.perf_counter() - t0, f"(n_arc={n_arc})")
    for n, n_arc in ([(14, 5)] if FAST else IMPR_PAIRS):
        t0 = time.perf_counter()
        s = milling.NagataMilledSurface(n, n_arc=n_arc, improved=True,
                                        normals=normals, n_sample=NS(n))
        r = metrics.rmse(milling.radial_error(s.groove_points()))
        add("nagata-improved", normals, n,
            milling.improved_nagata_data_bits(s.n_vertices,
                                              len(s.triangles)),
            r, time.perf_counter() - t0, f"(n_arc={n_arc})")

with open(os.path.join(OUT, "equal_data_study.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("\nwrote", os.path.join(OUT, "equal_data_study.csv"))

print("\n=== matched to the paper's budget (~216 kbit) ===")
for fam, normals, n in [("voxel", "-", 60), ("dexel", "-", 82),
                        ("adf", "-", 128),
                        ("nagata-original", "exact", 34),
                        ("nagata-improved", "exact", 14),
                        ("nagata-original", "averaged", 34),
                        ("nagata-improved", "averaged", 14)]:
    r = [x for x in rows if x["family"] == fam and x["n"] == n
         and x["normals"] == normals]
    if r:
        print(f"  {fam:16s} {normals:8s} n={n:4d}  bits={r[0]['bits']:9d}  "
              f"RMSE={r[0]['rmse']:.4e}")
