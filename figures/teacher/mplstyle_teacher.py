"""
mplstyle_teacher.py -- the look of Fig. 3 and Fig. S2, after the notebook of Fig. 2 (same family as
../real-data/mplstyle_parma_deepfc.py, which the real-data figures use):
boxed black axes, thick theory lines, black Monte Carlo points with capped error bars
(marker, size and cap size as in the notebook of Fig. 2).

Colours: green = no condensed unit, orange = one (the orange of Fig. 2, matplotlib's tab:orange), bright blue = two.
"""
import matplotlib.pyplot as plt

COLORS = {"m0": "#2aa84a", "m1": "#ff7f0e", "m2": "#168bff"}
INK, MUTED = "#000000", "#6f6e69"     # text and lines; transition lines and light annotations
FS = 7
LW = {"-": 1.9, "--": 1.3}          # stable and metastable branches


def use():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS + 0.5,
        "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5, "legend.fontsize": FS - 0.5,
        "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.8,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "legend.frameon": False, "legend.handlelength": 1.8,
        "legend.handletextpad": 0.5, "legend.labelspacing": 0.3, "pdf.fonttype": 42,
    })


def hmc_points(ax, runs, y, err=None):
    """N0 = 250: the Monte Carlo marker of Fig. 2 (black dot, capped error bar).  N0 = 500, which only these
    figures have: small open black square behind it."""
    for size, marker, face, ms in ((500, "s", "white", 4.2), (250, ".", INK, 5.0)):
        rs = [r for r in runs if r["N0"] == size and y(r) is not None]
        if rs:
            e = [err(r) or 0 for r in rs] if err else None
            ax.errorbar([r["alpha"] for r in rs], [y(r) for r in rs], yerr=e, fmt=marker, ms=ms, mfc=face,
                        mec=INK, mew=0.8, ecolor=INK, elinewidth=0.8, capsize=3.5, capthick=0.8, ls="none",
                        label=f"HMC, $N_0$ = {size}", zorder=5)
