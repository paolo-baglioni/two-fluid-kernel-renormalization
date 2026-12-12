#!/usr/bin/env python3
"""
plot_paper_figs.py -- Figure 3 split in two (draft).
    python analysis/plot_paper_figs.py
      -> figures/fig_main.{pdf,png}      (a) ReLU, (b) two-index gamma = 0.5, (c) Monte Carlo histories
      -> figures/fig_appendix.{pdf,png}  (a) erf, (b) two-index gamma = 1, (c) condensed unit (erf)
Histories are means over consecutive blocks of 100 epochs, warmup excluded.
"""
import os

import matplotlib.pyplot as plt          # plot_fig3 has already selected the Agg backend
import numpy as np
from matplotlib.lines import Line2D

from plot_fig3 import COLOR, INK, MUTED, REPO, branch, hmc_points, load, losses

th, hmc = load()
FS = 7
WIDTH = 7.0          # inches, to fit an A4 page
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
                     "ytick.labelsize": FS, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False, "legend.fontsize": FS, "legend.handlelength": 1.6, "legend.handletextpad": 0.5,
                     "legend.labelspacing": 0.3, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "pdf.fonttype": 42})
SHORT = {"m0": "KR", "m1": "1 unit", "m2": "2 units"}


def stable(key, label, alpha):
    """Does this sector have the largest free entropy at this load?"""
    phi = {}
    for l in ("m0", "m1", "m2"):
        rows = branch(th[key], l)
        if rows and rows[0]["alpha"] - 1e-9 <= alpha <= rows[-1]["alpha"] + 1e-9:
            phi[l] = np.interp(alpha, [p["alpha"] for p in rows], [p["Phi"] for p in rows])
    return phi[label] >= max(phi.values()) - 1e-9


def shared_legend(fig, axes):
    """Colours = number of condensed units; line styles = stability; markers = HMC.  Two rows."""
    markers = {}
    for ax in axes:
        markers.update({label: handle for handle, label in zip(*ax.get_legend_handles_labels()) if "HMC" in label})
        if ax.get_legend():
            ax.get_legend().remove()
    line = lambda colour, style, width: Line2D([], [], color=colour, ls=style, lw=width)
    columns = [(("no condensate (KR)", line(COLOR["m0"], "-", 1.5)), ("solid: stable", line(INK, "-", 1.5))),
               (("one condensed unit", line(COLOR["m1"], "-", 1.5)), ("dashed: metastable", line(INK, "--", 0.9))),
               (("two condensed units", line(COLOR["m2"], "-", 1.5)), ("dotted: transition", line(MUTED, ":", 0.9))),
               (("HMC, N0 = 250", markers["HMC, N0 = 250"]), ("HMC, N0 = 500", markers["HMC, N0 = 500"]))]
    entries = [entry for column in columns for entry in column]
    fig.legend([h for _, h in entries], [l for l, _ in entries], loc="outside upper center", ncol=len(columns),
               borderpad=0.6, labelspacing=0.2, columnspacing=2.5, handlelength=2.2)


def single(act):
    return lambda r: r["task"] == "single_index" and r["act"] == act


def two(gamma):
    return lambda r: r["task"] == "two_index" and r["gamma"] == gamma


def slim(ax):
    for line in ax.lines:
        line.set_linewidth(0.75 * line.get_linewidth())
        line.set_markersize(0.75 * line.get_markersize())


def loss_panel(ax, key, select, title, logy):
    losses(ax, th[key], logy)
    hmc_points(ax, [r for r in hmc if select(r)], lambda r: r["testLoss"], lambda r: r["testLoss_err"])
    ax.set(title=title, xlabel="α = P / N0", ylabel="test loss")
    slim(ax)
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
        ax.axhline(v, color=COLOR[l], lw=1.0, zorder=1, ls="-" if stable(key, l, r["alpha"]) else (0, (5, 2)))
        ax.annotate(SHORT[l], (1.0, v), xycoords=("axes fraction", "data"), xytext=(3, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.set_title(title, loc="left", pad=2)
    ax.set_yticks(levels, [f"{v:.3f}" for v in levels])      # only the two theory values
    ax.set_xlim(0, r["trajectories"] / 1000)
    ax.margins(y=0.12)


def tag(ax, letter, dx=-0.17, y=1.04):
    ax.text(dx, y, f"({letter})", transform=ax.transAxes, fontweight="bold")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(REPO, "figures", f"{name}.{ext}"), dpi=220)


# main text
fig = plt.figure(figsize=(WIDTH, 2.2), layout="constrained")
fig.get_layout_engine().set(h_pad=0.01, hspace=0.0)      # more height for the histories
grid = fig.add_gridspec(3, 3, width_ratios=(1, 1, 1.15))
a, b = fig.add_subplot(grid[:, 0]), fig.add_subplot(grid[:, 1])
# alpha = 2 is left out of the main figure only: its markers crowd the circled point i (it stays in the data and tables)
loss_panel(a, "relu", lambda r: single("relu")(r) and abs(r["alpha"] - 2.0) > 1e-9, "ReLU teacher and student", False)
loss_panel(b, "two0.5", two(0.5), "two-index teacher, γ = 0.5", True)
runs = [(a, "i", pick(single("relu"), 500, 2.1), "relu", ("m0", "m1"), "ReLU, N0 = 500, α = 2.1"),
        (b, "ii", pick(two(0.5), 250, 4.0), "two0.5", ("m0", "m1"), "γ = 0.5, N0 = 250, α = 4"),
        (b, "iii", pick(two(0.5), 250, 10.0), "two0.5", ("m1", "m2"), "γ = 0.5, N0 = 250, α = 10")]
for row, (parent, mark, r, key, labels, title) in enumerate(runs):
    parent.plot(r["alpha"], r["testLoss"], "o", ms=9, mfc="none", mec=INK, mew=0.7, zorder=6)
    parent.annotate(mark, (r["alpha"], r["testLoss"]), xytext=(-9, -9), textcoords="offset points",
                    ha="right", va="top", style="italic")
    ax = fig.add_subplot(grid[row, 2])
    history(ax, r, key, labels, f"{mark}: {title}")
    if row == 0:
        tag(ax, "c", -0.2, 1.22)
    if row == 1:
        ax.set_ylabel("test loss")
    if row == 2:
        ax.set_xlabel("HMC epochs / 1000")
    else:
        ax.tick_params(labelbottom=False)
tag(a, "a")
tag(b, "b")
b.set_xticks([4, 6, 8, 10, 12, 14])
shared_legend(fig, (a, b))
save(fig, "fig_main")

# appendix: (a) erf, (b) gamma = 1, (c) condensed unit
fig = plt.figure(figsize=(WIDTH, 2.6), layout="constrained")
grid = fig.add_gridspec(1, 3)
a, b, c = (fig.add_subplot(grid[0, j]) for j in range(3))
loss_panel(a, "erf", single("erf"), "erf teacher and student", False)
loss_panel(b, "two1", two(1.0), "two-index teacher, γ = 1", True)
rows = branch(th["erf"], "m1")
al = np.array([r["alpha"] for r in rows])
ac = th["erf"]["transitions"]["m0->m1"]
x = np.unique(np.append(al, ac))
for name, values in (("readout c", [r["units"][0]["c"] for r in rows]),
                     ("cosine with teacher", [r["units"][0]["cosine"][0] for r in rows])):
    y = np.interp(x, al, values)
    c.plot(x[x >= ac], y[x >= ac], "-", color=COLOR["m1"], lw=1.5)
    c.plot(x[x <= ac], y[x <= ac], "--", color=COLOR["m1"], lw=0.9)
    c.annotate(name, (5.4, np.interp(5.4, al, values)), xytext=(0, -7), textcoords="offset points",
               ha="center", va="top")
c.axvline(ac, color=MUTED, ls=":", lw=0.8)
condensed = [r for r in hmc if single("erf")(r) and r.get("units") and r["units"]["cosine"][0][0] > 0.5]
hmc_points(c, condensed, lambda r: r["units"]["c"][0], lambda r: r["units"]["c_std"][0])
hmc_points(c, condensed, lambda r: r["units"]["cosine"][0][0], lambda r: r["units"]["cosine_std"][0][0])
slim(c)
c.set(title="condensed unit (erf)", xlabel="α = P / N0")
shared_legend(fig, (a, b))
for ax, letter in zip((a, b, c), "abc"):
    tag(ax, letter)

save(fig, "fig_appendix")
