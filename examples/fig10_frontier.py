"""Figure 10: accuracy vs data volume for the four representations.

(a) exact vertex normals; (b) vertex normals estimated by facet
averaging.  Requires out/equal_data_study.csv (run
examples/equal_data_study.py first).
"""
import sys, os, csv
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import matplotlib.pyplot as plt
from _style import save, panel_label

OUT = os.path.join(os.path.dirname(__file__), "..", "out")
rows = list(csv.DictReader(open(os.path.join(OUT, "equal_data_study.csv"))))

families = {
    "voxel": ("Voxel", "tab:gray", "s"),
    "dexel": ("Dexel", "tab:green", "D"),
    "adf": ("ADF (octree)", "tab:purple", "v"),
    "nagata-original": ("Original Nagata", "tab:orange", "^"),
    "nagata-improved": ("Enhanced Nagata", "tab:blue", "o"),
}

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0), sharey=True)
for ax, normals, letter in zip(axes, ("exact", "averaged"), "ab"):
    for fam, (label, color, marker) in families.items():
        pts = [(int(r["bits"]), float(r["rmse"])) for r in rows
               if r["family"] == fam
               and r["normals"] in ("-", normals)]
        pts.sort()
        b = np.array([p[0] for p in pts], float)
        e = np.array([p[1] for p in pts], float)
        ax.loglog(b, e, marker=marker, ms=5, color=color, label=label,
                  lw=1.3)
    ax.axvline(216000, color="k", lw=0.8, ls=":")
    ax.set_xlabel("data volume [bit]")
    ax.grid(True, which="both")
    title = ("exact vertex normals" if normals == "exact"
             else "facet-averaged vertex normals")
    ax.set_title(title, fontsize=9)
    panel_label(ax, letter, y=-0.22)
axes[0].set_ylabel("machined-band radial RMSE")
axes[0].text(216000 * 1.15, 2.2e-3, "budget of\nTable 2", fontsize=7.5)
axes[0].legend(loc="lower left", fontsize=7.5)
fig.tight_layout()
save(fig, "fig10")
