"""Shared figure style for the paper (Elsevier single-column friendly)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGDIR = os.path.join(os.path.dirname(__file__), "..", "out", "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 1.4,
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_MODEL = "tab:blue"     # computed curve / patch
C_TARGET = "tab:orange"  # analytical target
C_AUX = "tab:green"

PANEL_KW = dict(fontsize=10, fontweight="bold", ha="center", va="top")


def panel_label(ax, letter, y=-0.16):
    ax.text(0.5, y, f"({letter})", transform=ax.transAxes, **PANEL_KW)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIGDIR, f"{name}.{ext}"))
    print("saved", os.path.join(FIGDIR, name + ".{png,pdf}"))
