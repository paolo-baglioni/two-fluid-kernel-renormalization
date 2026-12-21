#!/usr/bin/env python3
"""
plot_paper_figs.py -- Figure 3 of the main text and Figure S2 of the supplement.
    python analysis/plot_paper_figs.py
      -> figures/fig_main.{pdf,png}      one column: (a) ReLU, (b) two-index gamma = 0.5
      -> figures/fig_appendix.{pdf,png}  one row: (a) erf, (b) two-index gamma = 1,
                                         (c) the gamma = 0.5 panel of the main text cut in alpha, (d) its histories
Histories are means over consecutive blocks of 100 epochs, warmup excluded.
"""
import os

import matplotlib.pyplot as plt          # plot_fig3 has already selected the Agg backend
import numpy as np
from matplotlib.lines import Line2D

import parma_style
import plot_fig3
from parma_style import COLORS, FS, INK, LW, hmc_points
from plot_fig3 import MUTED, REPO, branch, load, losses

plot_fig3.COLOR.update(COLORS)          # losses() takes its colours from there
th, hmc = load()
COLUMN = 3.375       # inches, one PRL column (main figure)
WIDTH = 7.0          # inches, full page (supplement)
parma_style.use()
SHORT = {"m0": "KR", "m1": "1 unit", "m2": "2 units"}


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
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(REPO, "figures", f"{name}.{ext}"), dpi=220)


# the two panels of the main text; the second is drawn again (cut in alpha) in the supplement
# alpha = 2 is left out of the ReLU panel: its markers crowd the point at alpha = 2.1 (it stays in the data and tables)
RELU = ("relu", lambda r: single("relu")(r) and abs(r["alpha"] - 2.0) > 1e-9)
TWO = ("two0.5", two(0.5))
RUNS = [("i", two(0.5), 250, 4.0, "two0.5", ("m0", "m1"), r"$N_0 = 250$, $\alpha = 4$"),
        ("ii", two(0.5), 250, 10.0, "two0.5", ("m1", "m2"), r"$N_0 = 250$, $\alpha = 10$")]


def two_index_ticks(ax):
    ax.set_yticks([0.02, 0.05, 0.1])
    ax.set_yticklabels(["0.02", "0.05", "0.1"])


# main text: one column
fig = plt.figure(figsize=(COLUMN, 2.0), layout="constrained")
fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, wspace=0.02)
panels, below = fig.subfigures(2, 1, height_ratios=(1.53, 0.47))
a, b = panels.subplots(1, 2)
loss_panel(a, *RELU, "ReLU teacher", False, scale=0.75)
loss_panel(b, *TWO, r"two-index, $\gamma = 0.5$", True, scale=0.75)
b.set_ylabel("")
b.set_xticks([4, 8, 12])
two_index_ticks(b)
a.set_xticks([1, 2, 3, 4])
tag(a, "a", -0.27)
tag(b, "b", -0.2)
shared_legend(below, (a, b), loc="center", by_kind=True, fontsize=FS - 1, handlelength=1.4, handletextpad=0.4,
              columnspacing=1.0, borderpad=0.0, labelspacing=0.25)
save(fig, "fig_main")

# supplement, one row: (a), (b), the other two teachers; (c) the gamma = 0.5 panel of the main text;
# (d) the Monte Carlo histories of the two runs circled in (c).
fig = plt.figure(figsize=(WIDTH, 2.15), layout="constrained")
fig.get_layout_engine().set(w_pad=0.025, h_pad=0.01, hspace=0.02, wspace=0.02)
grid = fig.add_gridspec(2, 4, width_ratios=(1, 1, 1, 1.15))
a, b, c = (fig.add_subplot(grid[:, j]) for j in range(3))
loss_panel(a, "erf", single("erf"), "erf teacher", False, scale=0.75)
loss_panel(b, "two1", two(1.0), r"two-index, $\gamma = 1$", True, scale=0.75)
loss_panel(c, *TWO, r"two-index, $\gamma = 0.5$", True, scale=0.75)
a.set_xticks([2, 3, 4, 5, 6])
b.set(xticks=[4, 6, 8, 10], ylabel="")
c.set(xlim=(2.5, 11.4), ylim=(0.0145, 0.175), xticks=[3, 5, 7, 9, 11], ylabel="")
two_index_ticks(c)

for row, (mark, select, N0, alpha, key, labels, title) in enumerate(RUNS):
    r = pick(select, N0, alpha)
    c.plot(alpha, r["testLoss"], "o", ms=8, mfc="none", mec=INK, mew=0.7, zorder=6)
    c.annotate(mark, (alpha, r["testLoss"]), xytext=(-7, -7), textcoords="offset points",
               ha="right", va="top", style="italic")
    ax = fig.add_subplot(grid[row, 3])
    history(ax, r, key, labels, f"{mark}: {title}")
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_ylabel("test loss")
    if row == 0:
        tag(ax, "d", -0.3, 1.09)
        ax.tick_params(labelbottom=False)
    else:
        ax.set_xlabel("HMC epochs / 1000")
tag(a, "a", -0.27)
tag(b, "b", -0.2)
tag(c, "c", -0.2)
shared_legend(fig, (a, b, c))

save(fig, "fig_appendix")
