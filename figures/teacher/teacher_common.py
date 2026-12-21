"""
teacher_common.py -- what Fig. 3 and Fig. S2 share: reading the analysed results, drawing the theory branches and the
Monte Carlo points, legend, histories.  Imported by fig3.py, figS2.py and theory_table.py.

    th-results/<case>.json      theory: relu, erf, two0.5 (two-index, gamma = 0.5), two1 (gamma = 1)
    hmc-results/summary.json    HMC: one entry per run (means, errors from blocks, history of the test loss)
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator

import mplstyle_teacher
from mplstyle_teacher import COLORS, FS, INK, LW, MUTED, hmc_points

HERE = os.path.dirname(os.path.abspath(__file__))
COLUMN = 3.375       # inches, one PRL column (Fig. 3)
WIDTH = 7.0          # inches, full page (Fig. S2)
NAME = {"m0": "no condensate (KR)", "m1": "one condensed unit", "m2": "two condensed units"}
SHORT = {"m0": "KR", "m1": "1 unit", "m2": "2 units"}


def load():
    th = {}
    for name in ("relu", "erf", "two0.5", "two1"):
        with open(os.path.join(HERE, "th-results", f"{name}.json")) as f:
            th[name] = json.load(f)
    with open(os.path.join(HERE, "hmc-results", "summary.json")) as f:
        hmc = json.load(f)
    return th, hmc


th, hmc = load()
mplstyle_teacher.use()


def branch(res, label):
    pts = {round(r["alpha"], 6): r for r in res["points"] if r["label"] == label}
    return [pts[a] for a in sorted(pts)]


def interpolant(rows, key):
    a = np.array([r["alpha"] for r in rows])
    f = PchipInterpolator(a, [key(r) for r in rows], extrapolate=False)
    return a, f


def losses(ax, res, logy):
    """Every branch: solid where it has the largest free entropy, dashed where metastable."""
    labels = [l for l in ("m0", "m1", "m2") if branch(res, l)]
    phi = {l: interpolant(branch(res, l), lambda r: r["Phi"]) for l in labels}
    for l in labels:
        rows = branch(res, l)
        a, f = interpolant(rows, lambda r: r["testLoss"])
        extra = [v for v in res["transitions"].values() if isinstance(v, float)]
        x = np.unique(np.concatenate([np.linspace(a[0], a[-1], 600), [e for e in extra if a[0] <= e <= a[-1]]]))
        others = [np.nan_to_num(phi[o][1](x), nan=-np.inf) for o in labels if o != l]
        stable = phi[l][1](x) >= np.max(others, axis=0) - 1e-9 if others else np.ones_like(x, bool)
        for mask, style, lw in ((stable, "-", 2.0), (~stable, "--", 1.2)):
            ax.plot(x, np.where(mask, f(x), np.nan), style, color=COLORS[l], lw=lw,
                    label=NAME[l] if mask.any() and (style == "-" or not stable.any()) else None)
        if l != "m0":
            ax.plot(a[0], f(a[0]), "|", color=COLORS[l], ms=8)                     # lowest load solved on this branch
    for key, v in res["transitions"].items():
        if isinstance(v, float):
            hi = key.split("->")[1]
            lo = key.split("->")[0]
            x_ok = [phi[o][1](v) for o in labels if o not in (lo, hi)]
            if all(np.isnan(p) or p <= phi[hi][1](v) + 1e-6 for p in x_ok):      # an equilibrium transition
                ax.axvline(v, color=MUTED, ls=":", lw=1)
    if logy:
        ax.set_yscale("log")


def stable(key, label, alpha):
    """Does this sector have the largest free entropy at this load?"""
    phi = {}
    for l in ("m0", "m1", "m2"):
        rows = branch(th[key], l)
        if rows and rows[0]["alpha"] - 1e-9 <= alpha <= rows[-1]["alpha"] + 1e-9:
            phi[l] = np.interp(alpha, [p["alpha"] for p in rows], [p["Phi"] for p in rows])
    return phi[label] >= max(phi.values()) - 1e-9


def shared_legend(fig, axes, loc="outside upper center", by_kind=False, **style):
    """Colours = number of condensed units; line styles = stability; markers = HMC.
    Two rows of four; with by_kind, three columns (colours, line styles, markers) for a narrow figure."""
    markers = {}
    for ax in axes:
        markers.update({label: handle for handle, label in zip(*ax.get_legend_handles_labels()) if "HMC" in label})
        if ax.get_legend():
            ax.get_legend().remove()
    line = lambda colour, style, width: Line2D([], [], color=colour, ls=style, lw=width)
    columns = [(("no condensate (KR)", line(COLORS["m0"], "-", LW["-"])), ("solid: stable", line(INK, "-", LW["-"]))),
               (("one condensed unit", line(COLORS["m1"], "-", LW["-"])), ("dashed: metastable", line(INK, "--", LW["--"]))),
               (("two condensed units", line(COLORS["m2"], "-", LW["-"])), ("dotted: transition", line(MUTED, ":", 0.9))),
               (("HMC, $N_0$ = 250", markers["HMC, $N_0$ = 250"]), ("HMC, $N_0$ = 500", markers["HMC, $N_0$ = 500"]))]
    entries = [entry for column in columns for entry in column]
    if by_kind:
        entries = [c[0] for c in columns[:3]] + [c[1] for c in columns[:3]] + list(columns[3])
    style = {"borderpad": 0.3, "labelspacing": 0.2, "columnspacing": 2.5, "handlelength": 2.2, **style}
    fig.legend([h for _, h in entries], [l for l, _ in entries], loc=loc,
               ncol=3 if by_kind else len(columns), **style)


def single(act):
    return lambda r: r["task"] == "single_index" and r["act"] == act


def two(gamma):
    return lambda r: r["task"] == "two_index" and r["gamma"] == gamma


def weights(ax, scale=1.0):
    """Line widths of the branches, set by stable / metastable."""
    for line in ax.lines:
        if line.get_marker() in (None, "None", "") and line.get_linestyle() in LW:
            line.set_linewidth(scale * LW[line.get_linestyle()])


def loss_panel(ax, key, select, title, logy, scale=1.0):
    losses(ax, th[key], logy)
    hmc_points(ax, [r for r in hmc if select(r)], lambda r: r["testLoss"], lambda r: r["testLoss_err"])
    ax.set(title=title, xlabel=r"$\alpha = P/N_0$", ylabel="test loss")
    weights(ax, scale)
    ax.legend()
    if logy:
        ax.set_yticks([0.02, 0.05, 0.1, 0.2])
        ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2"])
        ax.minorticks_off()
    else:
        ax.set_ylim(bottom=0)


def pick(select, N0, alpha):
    (r,) = [r for r in hmc if select(r) and r["N0"] == N0 and abs(r["alpha"] - alpha) < 1e-9]
    return r


def theory(key, label, alpha, what="testLoss"):
    return next(p[what] for p in branch(th[key], label) if abs(p["alpha"] - alpha) < 1e-6)


def history(ax, r, key, labels, title):
    y = np.array(r["trace"])
    t = (np.arange(len(y)) + 0.5) * r["trajectories"] / len(y) / 1000
    ax.plot(t, y, color=INK, lw=0.6)
    levels = [theory(key, l, r["alpha"]) for l in labels]
    for l, v in zip(labels, levels):
        ax.axhline(v, color=COLORS[l], lw=1.5, zorder=1, ls="-" if stable(key, l, r["alpha"]) else (0, (5, 2)))
        ax.annotate(SHORT[l], (1.0, v), xycoords=("axes fraction", "data"), xytext=(3, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.spines[["top", "right"]].set_visible(False)    # the histories are not boxed: too many lines
    ax.set_title(title, loc="left", pad=2)
    ax.set_yticks(levels, [f"{v:.3f}" for v in levels])      # only the two theory values
    ax.set_xlim(0, r["trajectories"] / 1000)
    ax.margins(y=0.12)


def tag(ax, letter, dx=-0.17, y=1.04):
    ax.text(dx, y, f"({letter})", transform=ax.transAxes, fontweight="bold", fontsize=FS + 1.5)


def save(fig, name):
    """<name>.pdf next to the script; <name>.png too with --png."""
    for ext in ("pdf", "png") if "--png" in sys.argv else ("pdf",):
        path = os.path.join(HERE, f"{name}.{ext}")
        fig.savefig(path, dpi=220)
        print("saved", path)


# the panels of the main text; the second is drawn again (cut in alpha) in the supplement
# alpha = 2 is left out of the ReLU panel: its markers crowd the point at alpha = 2.1 (it stays in the data and tables)
RELU = ("relu", lambda r: single("relu")(r) and abs(r["alpha"] - 2.0) > 1e-9)
TWO = ("two0.5", two(0.5))


def two_index_ticks(ax):
    ax.set_yticks([0.02, 0.05, 0.1])
    ax.set_yticklabels(["0.02", "0.05", "0.1"])
