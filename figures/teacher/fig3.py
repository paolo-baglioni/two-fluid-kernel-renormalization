#!/usr/bin/env python3
"""
fig3.py -- Figure 3 of the Letter (one column): test loss against the load for the ReLU teacher and the two-index
teacher with gamma = 0.5, replica theory against HMC.

    python3 fig3.py          # writes fig3.pdf in this folder (fig3.png too with --png)
"""
import matplotlib.pyplot as plt

from teacher_common import *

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
save(fig, "fig3")
