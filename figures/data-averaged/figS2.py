#!/usr/bin/env python3
"""
figS2.py -- Figure S2 of the Supplemental Material, one row of four panels:
    (a) erf teacher and student, (b) two-index teacher with gamma = 1: test loss against the load;
    (c) the gamma = 0.5 panel of Fig. 3 of the Letter, cut at alpha = 11;
    (d) HMC histories of the test loss of the two runs circled in (c), with the theory values at that load.
Histories are means over consecutive blocks of 100 epochs, warmup excluded.

    python3 figS2.py         # writes figS2.pdf in this folder (figS2.png too with --png)
"""
import matplotlib.pyplot as plt

from teacher_common import *

# the runs whose histories are shown: (mark, selection, N0, alpha, theory case, sectors whose levels are drawn, title)
RUNS = [("i", two(0.5), 250, 4.0, "two0.5", ("m0", "m1"), r"$N_0 = 250$, $\alpha = 4$"),
        ("ii", two(0.5), 250, 10.0, "two0.5", ("m1", "m2"), r"$N_0 = 250$, $\alpha = 10$")]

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

save(fig, "figS2")
