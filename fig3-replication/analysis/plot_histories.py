#!/usr/bin/env python3
"""
plot_histories.py -- Monte Carlo histories of the test loss, with the theory branches at the same load.
    python analysis/plot_histories.py        -> figures/mc_histories.{png,pdf}
Uses the traces of results/hmc/summary.json: means over consecutive blocks of 100 trajectories, warmup excluded.
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
H = json.load(open(os.path.join(REPO, "results", "hmc", "summary.json")))
R = {c: json.load(open(os.path.join(REPO, "results", "theory", f"{c}.json"))) for c in ("relu", "erf", "two0.5", "two1")}
COLOR = {"m0": "#2a78d6", "m1": "#eb6834", "m2": "#4a3aa7"}
NAME = {"m0": "theory: no condensate", "m1": "theory: one unit", "m2": "theory: two units"}
TITLE = {"relu": "ReLU", "erf": "erf", "two0.5": "two-index γ = 0.5", "two1": "two-index γ = 1"}


def case(r):
    return ("two0.5" if r["gamma"] == 0.5 else "two1") if r["task"] == "two_index" else r["act"]


def theory(c, label, a):
    p = [x for x in R[c]["points"] if x["label"] == label and abs(x["alpha"] - a) < 1e-6]
    return p[0]["testLoss"] if p else None


rows = [(c, n) for c, n in (("relu", 250), ("relu", 500), ("erf", 250), ("erf", 500), ("two0.5", 250), ("two1", 250))]
ncol = max(sum(case(r) == c and r["N0"] == n for r in H) for c, n in rows)
fig, axes = plt.subplots(len(rows), ncol, figsize=(2.2 * ncol, 1.75 * len(rows)), squeeze=False)
for i, (c, n) in enumerate(rows):
    runs = sorted((r for r in H if case(r) == c and r["N0"] == n), key=lambda r: r["alpha"])
    for j, ax in enumerate(axes[i]):
        if j >= len(runs):
            ax.axis("off")
            continue
        r = runs[j]
        y = np.array(r["trace"])
        t = (np.arange(len(y)) + 0.5) * r["trajectories"] / len(y)
        ax.plot(t / 1000, y, color="#1a1a19", lw=0.7)
        lo, hi = y.min(), y.max()
        for label in ("m0", "m1", "m2"):
            v = theory(c, label, r["alpha"])
            if v is not None and v > 0.5 * lo and v < 1.6 * hi:
                ax.axhline(v, color=COLOR[label], lw=1.3, label=NAME[label])
        ax.set_title(f"{TITLE[c]}, N0={n}, α={r['alpha']:g}", fontsize=7.5)
        ax.tick_params(labelsize=6.5)
        ax.spines[["top", "right"]].set_visible(False)
        if j == 0:
            ax.set_ylabel("test loss", fontsize=7.5)
        if i == len(rows) - 1:
            ax.set_xlabel("trajectories / 1000", fontsize=7.5)
handles = {l: plt.Line2D([], [], color=COLOR[l], lw=2) for l in COLOR}
fig.legend(handles.values(), [NAME[l] for l in handles], loc="upper center", ncol=3, frameon=False, fontsize=8)
fig.tight_layout(rect=(0, 0, 1, 0.975))
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(REPO, "figures", f"mc_histories.{ext}"), dpi=180)
