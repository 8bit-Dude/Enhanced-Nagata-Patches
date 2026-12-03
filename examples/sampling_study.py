"""Sampling study: minimum number of fitting samples for a stable
exponent optimisation (paper Sect. 3.1).

The exponent fit (least squares, nagatapatch.optimize.fit_alphas)
minimises an RMS functional evaluated on N samples of the edge
parameter.  This study separates the FITTING sampling from
the ASSESSMENT grid: for each N, the exponents are optimised on
``linspace(0, 1, N)`` and the resulting curve is then assessed on a
dense reference grid (N_EVAL = 2001 points, fitting-independent).  The
reference solution uses N_REF = 4801 fitting samples.  The minimum
stable N is the smallest N for which every assessed error agrees with
the reference to the stated number of significant digits for all four
case/objective combinations (circle/ellipse x position/curvature), and
additionally for the groove-arc edge of the milling benchmark.

Run:  python examples/sampling_study.py
Writes out/sampling_study.csv and prints the paper's Sect. 3.1 table.
"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from nagatapatch import (curvature_vector, improved_edge, edge_curvature,
                         diag_q_from_midpoint, fit_alphas, targets,
                         metrics)
from nagatapatch.edge import improved_edge_batch, edge_curvature_batch

OUT = os.path.join(os.path.dirname(__file__), "..", "out")
os.makedirs(OUT, exist_ok=True)

N_SWEEP = [5, 7, 9, 11, 13, 15, 17, 21, 25, 31, 41, 51, 75, 101,
           151, 201, 301, 451, 601]
N_REF = 4801          # fitting sampling of the reference solution
N_EVAL = 2001         # dense assessment grid (fitting-independent)
XI_EVAL = np.linspace(0.0, 1.0, N_EVAL)
MASK_EVAL = (XI_EVAL >= 0.01) & (XI_EVAL <= 0.99)


def fit_and_assess(case, n_fit):
    """Optimise exponents on n_fit samples; assess on the dense grid.

    Returns dict with fitted exponents and dense-grid errors for both
    the position- and the curvature-optimised curve.
    """
    X0, X1, a, b = case["X0"], case["X1"], case["a"], case["b"]
    c = curvature_vector(X1 - X0, case["n0"], case["n1"])
    q = diag_q_from_midpoint(X0, X1, c, case["M"])

    xi = np.linspace(0.0, 1.0, n_fit)
    mask = (xi >= 0.01) & (xi <= 0.99)
    kt_fit = targets.ellipse_curvature(case["theta"](xi), a, b)
    kt_eval = targets.ellipse_curvature(case["theta"](XI_EVAL), a, b)

    def res_pos(A1, A2):
        pts = improved_edge_batch(xi, X0, X1, c, q, A1, A2)
        return (pts[..., 0] / a) ** 2 + (pts[..., 1] / b) ** 2 - 1.0

    def res_curv(A1, A2):
        kap = edge_curvature_batch(xi, X0, X1, c, q, A1, A2)
        return (kap - kt_fit[None, :])[:, mask]

    out = {}
    for tag, res in (("pos", res_pos), ("curv", res_curv)):
        best = fit_alphas(res)
        a1, a2 = best["alpha1"], best["alpha2"]
        pts = improved_edge(XI_EVAL, X0, X1, c, q, a1, a2)
        f = metrics.ellipse_residual(pts, a, b)
        kap = edge_curvature(XI_EVAL, X0, X1, c, q, a1, a2)
        out[tag] = dict(
            alpha1=a1, alpha2=a2,
            pos_rmse=metrics.rmse(f),
            pos_max=float(np.max(np.abs(f))),
            curv_rmse=metrics.rmse((kap - kt_eval)[MASK_EVAL]),
        )
    return out


def milling_arc_edge(n_fit):
    """Groove-arc edge of the milling reference grid (n = 14):
    optimise on n_fit samples, assess radial RMSE on the dense grid."""
    from nagatapatch.milling import DEFAULT, _arc_point
    case = DEFAULT
    y0, y1 = 0.4, case.yc - case.R / np.sqrt(2.0)
    Pa = np.array([0.0, y0, _arc_point(y0, case)])
    Pb = np.array([0.0, y1, _arc_point(y1, case)])
    na = np.array([0.0, case.yc - y0, case.zc - Pa[2]])
    nb = np.array([0.0, case.yc - y1, case.zc - Pb[2]])
    na, nb = na / np.linalg.norm(na), nb / np.linalg.norm(nb)
    c = curvature_vector(Pb - Pa, na, nb)
    th1 = np.arctan2(Pa[2] - case.zc, Pa[1] - case.yc)
    th2 = np.arctan2(Pb[2] - case.zc, Pb[1] - case.yc)
    thm = th1 + 0.5 * ((th2 - th1 + np.pi) % (2 * np.pi) - np.pi)
    M = np.array([0.0, case.yc + case.R * np.cos(thm),
                  case.zc + case.R * np.sin(thm)])
    q = diag_q_from_midpoint(Pa, Pb, c, M)

    xi = np.linspace(0.0, 1.0, n_fit)

    def res(A1, A2):
        pts = improved_edge_batch(xi, Pa, Pb, c, q, A1, A2)
        rho = np.sqrt((pts[..., 1] - case.yc) ** 2
                      + (pts[..., 2] - case.zc) ** 2)
        return rho - case.R

    best = fit_alphas(res)
    pts = improved_edge(XI_EVAL, Pa, Pb, c, q, best["alpha1"], best["alpha2"])
    rho = np.sqrt((pts[:, 1] - case.yc) ** 2 + (pts[:, 2] - case.zc) ** 2)
    return dict(alpha1=best["alpha1"], alpha2=best["alpha2"],
                rad_rmse=float(np.sqrt(np.mean((rho - case.R) ** 2))))


cases = {"circle": targets.quarter_circle_case(),
         "ellipse": targets.quarter_ellipse_case()}

ref = {name: fit_and_assess(case, N_REF) for name, case in cases.items()}
ref_mill = milling_arc_edge(N_REF)
print("reference (N_fit = %d, assessed on %d points):" % (N_REF, N_EVAL))
for name in cases:
    r = ref[name]
    print(f"  {name:8s} pos-opt: posRMSE={r['pos']['pos_rmse']:.6e}  "
          f"curv-opt: curvRMSE={r['curv']['curv_rmse']:.6e}")
print(f"  milling arc edge: radRMSE={ref_mill['rad_rmse']:.6e}")

rows = []
for n in N_SWEEP:
    rel_max = 0.0
    rec = dict(N=n)
    for name, case in cases.items():
        r = fit_and_assess(case, n)
        for tag, key in (("pos", "pos_rmse"), ("curv", "curv_rmse")):
            v, v0 = r[tag][key], ref[name][tag][key]
            rel = abs(v / v0 - 1.0)
            rel_max = max(rel_max, rel)
            rec[f"{name}_{tag}"] = v
            rec[f"{name}_{tag}_rel"] = rel
        rec[f"{name}_pos_alpha"] = r["pos"]["alpha1"]
    m = milling_arc_edge(n)
    relm = abs(m["rad_rmse"] / ref_mill["rad_rmse"] - 1.0)
    rel_max = max(rel_max, relm)
    rec["milling_rad"] = m["rad_rmse"]
    rec["milling_rad_rel"] = relm
    rec["rel_max"] = rel_max
    rows.append(rec)
    print(f"N={n:5d}  worst rel. deviation = {rel_max:9.2e}   "
          f"circle pos {rec['circle_pos']:.4e} ({rec['circle_pos_rel']:.1e})  "
          f"circle curv {rec['circle_curv']:.4e} ({rec['circle_curv_rel']:.1e})  "
          f"ellipse pos {rec['ellipse_pos']:.4e}  "
          f"milling {m['rad_rmse']:.4e} ({relm:.1e})")

with open(os.path.join(OUT, "sampling_study.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("\nwrote", os.path.join(OUT, "sampling_study.csv"))

def first_stable(keys, thr):
    """Smallest N whose deviations stay within thr for all larger N."""
    for rec in rows:
        if all(max(r2[k] for k in keys) <= thr
               for r2 in rows if r2["N"] >= rec["N"]):
            return rec["N"]
    return None


POS_KEYS = ["circle_pos_rel", "ellipse_pos_rel", "milling_rad_rel"]
ALL_KEYS = POS_KEYS + ["circle_curv_rel", "ellipse_curv_rel"]
for digits, thr in ((2, 5e-2), (3, 5e-3)):
    print(f"minimum N stable to {digits} significant digits "
          f"(rel. dev. <= {thr:g}):  position fits only: "
          f"N = {first_stable(POS_KEYS, thr)}   all five fits: "
          f"N = {first_stable(ALL_KEYS, thr)}")
print("The constructions of the paper fit position functionals only "
      "(library default N = 9); the curvature-functional fits of the "
      "edge study use N = 41.")
