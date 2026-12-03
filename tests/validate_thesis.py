"""Validate the library against every number reported in the thesis.

Run:  python tests/validate_thesis.py
Prints a reproduction report; (ok) marks agreement with the thesis value
to ~3 significant digits, (!!) marks discrepancies to be resolved.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from nagatapatch import (curvature_vector, nagata_edge, improved_edge,
                         edge_curvature, diag_q_from_midpoint,
                         nagata_tri_patch, improved_tri_patch,
                         sample_tri_domain, search_alphas, targets, metrics,
                         milling)

XI = np.linspace(0.0, 1.0, 600)


def report(label, got, want, tol=5e-3):
    ok = abs(got - want) <= tol * max(abs(want), 1e-12)
    flag = "ok" if ok else "!!"
    print(f"  ({flag}) {label:55s} got {got:.6e}  thesis {want:.3e}")
    return ok


def curve_stats(case, q=None, a1=1.0, a2=1.0):
    X0, X1 = case["X0"], case["X1"]
    c = curvature_vector(X1 - X0, case["n0"], case["n1"])
    if q is None and (a1, a2) == (1.0, 1.0):
        pts = nagata_edge(XI, X0, X1, c)
        kap = edge_curvature(XI, X0, X1, c)
    else:
        qq = q if q is not None else np.zeros(3)
        pts = improved_edge(XI, X0, X1, c, qq, a1, a2)
        kap = edge_curvature(XI, X0, X1, c, qq, a1, a2)
    f = metrics.ellipse_residual(pts, case["a"], case["b"])
    kt = targets.ellipse_curvature(case["theta"](XI), case["a"], case["b"])
    return (metrics.rmse(f), float(np.max(np.abs(f))),
            metrics.curvature_rmse(kap, kt, XI))


print("=== 1. Edge curves: midpoint condition (Tables 3-1 / 3-2) ===")
for name, case, vals_imp, vals_conv in [
    ("circle", targets.quarter_circle_case(),
     (3.39e-3, 5.45e-3, 6.11e-2), (7.96e-2, 1.25e-1, 2.99e-1)),
    ("ellipse", targets.quarter_ellipse_case(),
     (3.39e-3, 5.45e-3, 5.98e-2), (7.96e-2, 1.25e-1, 3.15e-1)),
]:
    X0, X1 = case["X0"], case["X1"]
    c = curvature_vector(X1 - X0, case["n0"], case["n1"])
    q = diag_q_from_midpoint(X0, X1, c, case["M"])
    print(f" {name}:  c = {c},  q = {q}")
    for (lbl, got), want in zip(
            zip(["pos RMSE", "max err", "curv RMSE"],
                curve_stats(case, q)), vals_imp):
        report(f"{name} improved {lbl}", got, want)
    for (lbl, got), want in zip(
            zip(["pos RMSE", "max err", "curv RMSE"],
                curve_stats(case)), vals_conv):
        report(f"{name} conventional {lbl}", got, want)

print("=== 2. Edge curves: alpha optimisation (Tables 3-3 / 3-4) ===")
for name, case, thesis in [
    ("circle", targets.quarter_circle_case(),
     dict(curv=(0.7425, 0.7425, 3.81e-4, 6.11e-4, 1.84e-2),
          pos=(0.7568, 0.7568, 3.70e-4, 6.11e-4, 1.85e-2))),
    ("ellipse", targets.quarter_ellipse_case(),
     dict(curv=(0.8591, 0.8448, 1.51e-3, 2.91e-3, 4.14e-2),
          pos=(0.7568, 0.7568, 3.70e-4, 6.11e-4, 4.67e-2))),
]:
    X0, X1, a, b = case["X0"], case["X1"], case["a"], case["b"]
    c = curvature_vector(X1 - X0, case["n0"], case["n1"])
    q = diag_q_from_midpoint(X0, X1, c, case["M"])
    kt = targets.ellipse_curvature(case["theta"](XI), a, b)
    mask = (XI >= 0.01) & (XI <= 0.99)

    def obj_pos(a1, a2):
        pts = improved_edge(XI, X0, X1, c, q, a1, a2)
        return metrics.rmse(metrics.ellipse_residual(pts, a, b))

    def obj_curv(a1, a2):
        kap = edge_curvature(XI, X0, X1, c, q, a1, a2)
        return metrics.rmse((kap - kt)[mask])

    for key, obj in [("curv", obj_curv), ("pos", obj_pos)]:
        best = search_alphas(obj)
        a1s, a2s, p, mx, k = thesis[key]
        got = curve_stats(case, q, best["alpha1"], best["alpha2"])
        print(f" {name} {key}-opt: alpha=({best['alpha1']:.4f},"
              f"{best['alpha2']:.4f})  thesis=({a1s},{a2s})")
        report(f"{name} {key}-opt pos RMSE", got[0], p)
        report(f"{name} {key}-opt max err", got[1], mx)
        report(f"{name} {key}-opt curv RMSE", got[2], k)
        # also evaluate at the thesis alphas for comparison
        gt = curve_stats(case, q, a1s, a2s)
        print(f"      at thesis alphas: pos {gt[0]:.3e} max {gt[1]:.3e} "
              f"curv {gt[2]:.3e}")

print("=== 3. Patches (Tables 3-5 / 3-6 / 3-7) ===")
eta, zeta = sample_tri_domain(121)


def run_patch(case, mode, err_fn):
    (c1, c2, c3), (q1, q2, q3) = targets.patch_parameters(case)
    P0, P1, P2 = case["P"]
    if mode == "original":
        pts = nagata_tri_patch(eta, zeta, P0, P1, P2, c1, c2, c3)
        return err_fn(pts)
    objs = targets.edge_alpha_objectives(case, (c1, c2, c3), (q1, q2, q3),
                                         n_ts=600)   # thesis value
    al = [search_alphas(o) for o in objs]
    alphas = [(b["alpha1"], b["alpha2"]) for b in al]
    dm = None
    if mode == "improved2":
        dm = targets.compute_dm(case, (c1, c2, c3), (q1, q2, q3), alphas)
    pts = improved_tri_patch(
        eta, zeta, P0, P1, P2, c1, c2, c3, q1, q2, q3,
        alphas[0][0], alphas[0][1], alphas[1][0], alphas[1][1],
        alphas[2][0], alphas[2][1], dm=dm)
    return err_fn(pts), alphas, dm


sph = targets.sphere_octant_case()
err_sph = lambda pts: (metrics.rmse(metrics.sphere_radial_error(pts)),
                       float(np.max(np.abs(metrics.sphere_radial_error(pts)))))
g = run_patch(sph, "original", err_sph)
report("sphere original RMSE", g[0], 2.23e-2); report("sphere original max", g[1], 6.07e-2)
(g, al, _) = run_patch(sph, "improved1", err_sph)
report("sphere improved1 RMSE", g[0], 3.92e-2); report("sphere improved1 max", g[1], 7.34e-2)
print(f"   alphas: {al}")
(g, al, dm) = run_patch(sph, "improved2", err_sph)
report("sphere improved2 RMSE", g[0], 3.03e-3); report("sphere improved2 max", g[1], 4.99e-3)
print(f"   dm = {dm} (notebook: [0.0424346]*3)")

ell = targets.ellipsoid_octant_case()
err_ell = lambda pts: (metrics.rmse(metrics.ellipsoid_residual(pts)),
                       float(np.max(np.abs(metrics.ellipsoid_residual(pts)))))
g = run_patch(ell, "original", err_ell)
report("ellipsoid original RMSE", g[0], 4.49e-2); report("ellipsoid original max", g[1], 1.25e-1)
(g, al, _) = run_patch(ell, "improved1", err_ell)
report("ellipsoid improved1 RMSE", g[0], 7.62e-2); report("ellipsoid improved1 max", g[1], 1.42e-1)
(g, al, dm) = run_patch(ell, "improved2", err_ell)
report("ellipsoid improved2 RMSE", g[0], 6.04e-3); report("ellipsoid improved2 max", g[1], 9.96e-3)
print(f"   dm = {dm} (notebook: [0.0424346, 0.0424346, 0.0848692])")

cyl = targets.cylinder_patch_case()
err_cyl = lambda pts: (
    metrics.rmse(metrics.cylinder_radial_error(pts, r=1.0)),
    float(np.max(np.abs(metrics.cylinder_radial_error(pts, r=1.0)))))
g = run_patch(cyl, "original", err_cyl)
report("cylinder original RMSE", g[0], 3.87e-2); report("cylinder original max", g[1], 6.06e-2)
(g, al, _) = run_patch(cyl, "improved1", err_cyl)
report("cylinder improved1 RMSE", g[0], 5.55e-3); report("cylinder improved1 max", g[1], 1.24e-2)
print(f"   alphas: {al}")
(g, al, dm) = run_patch(cyl, "improved2", err_cyl)
report("cylinder improved2 RMSE", g[0], 4.58e-3); report("cylinder improved2 max", g[1], 1.08e-2)
print(f"   dm = {dm} (notebook: [-0.00565437, -0.00565437, 0.])")

print("=== 4. Milling (Table 4-3) ===")
t0 = time.perf_counter()
Hv = milling.voxel_milling(60, 60)
tv = time.perf_counter() - t0
zv = milling.z_rmse_dense(lambda x, y: milling.bilinear_height(x, y, Hv), 300)
report("voxel z-RMSE (dense 300)", zv, 1.94e-3)

t0 = time.perf_counter()
Hd = milling.dexel_milling(82, 100)
td = time.perf_counter() - t0
zd = milling.z_rmse_dense(lambda x, y: milling.bilinear_height(x, y, Hd), 200)
report("dexel z-RMSE (dense 200)", zd, 3.70e-4)
print(f"   (notebook stored value 3.5603e-4)")

t0 = time.perf_counter()
nag = milling.NagataMilledSurface(14, improved=True, n_fit=300)
# n_fit pinned to the thesis value (300); the library default is the
# stability-established N* of the paper's sampling study (Sect. 3.1)
gp = nag.groove_points()
tn = time.perf_counter() - t0
rn = metrics.rmse(milling.radial_error(gp))
report("Nagata groove radial RMSE", rn, 2.72e-5)
print(f"   groove points: {gp.shape[0]} (notebook: 196519), "
      f"edge_db: {len(nag._edge_db)} (notebook: 173)")
print(f"   times [s]: voxel {tv:.2f}, dexel {td:.2f}, nagata {tn:.2f} "
      f"(thesis/Colab: 120.2 / 11.5 / 10.3)")

print("=== 5. Unified groove radial metric (new, all three) ===")
uv = milling.unified_groove_rmse(lambda x, y: milling.bilinear_height(x, y, Hv))
ud = milling.unified_groove_rmse(lambda x, y: milling.bilinear_height(x, y, Hd))
un = milling.unified_groove_rmse(gp)
print(f"   voxel {uv:.4e}   dexel {ud:.4e}   improved Nagata {un:.4e}")
print(f"   ratios: voxel/nagata {uv/un:.1f}x, dexel/nagata {ud/un:.1f}x")
print("=== 6. Data volumes (Table 4-2) ===")
bv = milling.voxel_data_bits(60)
bd = milling.dexel_data_bits(82)
bn = milling.improved_nagata_data_bits(nag.n_vertices, len(nag.triangles))
print(f"   voxel {bv} (216000)   dexel {bd} (215168)   nagata {bn} (232320)")
