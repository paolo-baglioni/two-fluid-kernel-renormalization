"""Fig. 1 of the manuscript (two-fluid picture) with our own data: MNIST 4 vs 9, erf, N = 1000, T = 0.05, l0 = l1 = 1.
(a) sketch of the two-fluid picture; (b) bulk renormalization Q: KR, 2F-KR and HMC;
(c) sorted readout means |vbar_i| sqrt(l1) of HMC (median over samples at each rank) against the 2F-KR condensed
readouts, the 2F-KR bulk and the KR bulk.  Same colours and line styles as fig2.py, single-column width."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")     # fixed non-interactive backend: the same layout on every machine (no window is opened)
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.stats import norm
import mplstyle_parma_deepfc as mlpstyle       # style file shipped in this folder
import os
HERE = os.path.dirname(os.path.abspath(__file__))
HMC = os.path.join(HERE, "hmc-results", "")      # analysed HMC results
TH = os.path.join(HERE, "th-results", "")        # theory curves

N1 = 1000
th_root = TH + "mnist49_erf/"

# loads of panel (b): the points where theory and HMC lie on smooth curves
# (P = 3000 and 4000 are left out: there the 2F-KR closure has a bump, m* = 1 -> 2)
P_b = [250, 500, 1000, 2000, 6000, 11000]
# load of panel (c): alpha = 6, m* = 5 (HMC: 6 condensed units)
P_c = 6000

color_th = "tab:orange"
color_th_a = "#d95f02"                        # darker orange for the sketch of panel (a)
color_kr = "tab:blue"
color_onset = "wheat"
marker_S = 5.0

kr_Q = np.load(th_root + "orderParams-kr.npy")      # rows [x, Q_KR, N1, P]
fkr_Q = np.load(th_root + "orderParams-2fkr.npy")   # rows [x, Q_KR, Q_2FKR, m*, N1, P, F, nsectors]
readouts = np.load(th_root + "readouts-2fkr.npy")   # rows [x, sigma_v KR, sigma_v 2FKR, ...]
sectors = {e["P"]: e for e in json.load(open(th_root + "sectors-2fkr.json"))}
hmc = np.load(HMC + "hmc-erf-mnist-49.npy")  # rows [alpha, P, train, train_err, test, test_err, Q, Q_err]

keep = lambda a, row: a[:, np.isin(a[row], P_b)]
kr_Q, fkr_Q, hmc = keep(kr_Q, 0), keep(fkr_Q, 0), keep(hmc, 1)


def bulk_spectrum(sigma, n):
    """Sorted |v| of n Gaussian readouts of standard deviation sigma: quantiles of the half-normal at the ranks."""
    i = np.arange(1, n + 1)
    return sigma * norm.isf((i - 0.5) / (2 * n))


def hmc_spectrum(P):
    """Median over the samples (last two thirds of the chain) of the sorted |vbar_i| sqrt(l1), rank by rank."""
    # rows [rank, median, 10th percentile, 90th percentile], reduced from the saved samples of the run
    return np.load(HMC + f"readout-spectrum-mnist49-erf-P{P}.npy")[1]


fig = plt.figure(figsize=(mlpstyle.col_width, 1.0 * mlpstyle.col_width))
gs = fig.add_gridspec(2, 2, height_ratios=[0.78, 1.0])
ax_a = fig.add_subplot(gs[0, :])
ax_b = fig.add_subplot(gs[1, 0])
ax_c = fig.add_subplot(gs[1, 1])

# ---------------------------------------------------------------- (a) sketch
fs = 5.5
rng = np.random.default_rng(3)
ax_a.set_xlim(0, 10)
ax_a.set_ylim(-0.45, 4.2)          # reset after the layout so that the sketch fills the whole width
ax_a.axis("off")

# KR: every unit prior-like
c0 = np.array([1.5, 2.35])
r = 0.42 * np.sqrt(rng.chisquare(2, 220)); t = rng.uniform(0, 2 * np.pi, 220)   # Gaussian cloud: a few units outside the circle
ax_a.scatter(c0[0] + r * np.cos(t), c0[1] + r * np.sin(t), s=0.6, color=color_kr, alpha=0.6, lw=0)
ax_a.add_patch(Circle(c0, 0.85, fill=False, color=color_kr, lw=1.0))
ax_a.text(c0[0], 3.85, "kernel renormalization", color=color_kr, ha="center", fontsize=fs + 0.5)
ax_a.text(c0[0], 1.05, "all units prior-like:\nNNGP kernel rescaled by $Q$", color=color_kr,
          ha="center", va="top", fontsize=fs, linespacing=1.1)

# onset band
xb = np.linspace(4.0, 5.6, 200)
for x0, x1 in zip(xb[:-1], xb[1:]):
    ax_a.axvspan(x0, x1, ymin=0.17, ymax=1.0, color=color_onset, lw=0,
                 alpha=0.9 * np.exp(-((0.5 * (x0 + x1) - 4.8) / 0.4) ** 2))
ax_a.text(4.8, 2.35, "onset\n(real data)\n\nfirst-order\ntransition\n(data average)", ha="center", va="center",
          fontsize=fs - 0.5, color="#8a6d1f", linespacing=1.1)

# 2F-KR: depleted bulk plus m = O(1) condensed units
c1 = np.array([8.2, 2.45])
r = 0.24 * np.sqrt(rng.chisquare(2, 220)); t = rng.uniform(0, 2 * np.pi, 220)   # Gaussian cloud: a few units outside the circle
ax_a.scatter(c1[0] + r * np.cos(t), c1[1] + r * np.sin(t), s=0.6, color=color_kr, alpha=0.6, lw=0)
ax_a.add_patch(Circle(c1, 0.5, fill=False, color=color_kr, lw=1.0))
ax_a.add_patch(Circle(c1, 0.85, fill=False, color=color_kr, lw=0.6, ls="--", alpha=0.6))
for ang, rad in [(55, 1.45), (15, 1.55), (200, 1.35)]:
    p = c1 + rad * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
    ax_a.annotate("", xy=p, xytext=c1 + 0.45 * (p - c1) / rad,
                  arrowprops=dict(arrowstyle="->", color=color_th_a, lw=0.6))
    ax_a.plot(*p, "o", ms=3.0, mfc=color_th_a, mec="k", mew=0.4)
ax_a.text(c1[0], 3.85, "two-fluid KR", color=color_th_a, ha="center", fontsize=fs + 0.5)
ax_a.text(9.2, 1.75, "depleted\nbulk", color=color_kr, ha="left", va="center", fontsize=fs - 0.5, linespacing=1.0)
ax_a.text(c1[0], 1.05, "$m=O(1)$ condensed units,\nreadouts $O(\\sqrt{N})$", color=color_th_a,
          ha="center", va="top", fontsize=fs, linespacing=1.1)

# load axis
ax_a.annotate("", xy=(10.0, 0.0), xytext=(0.0, 0.0), arrowprops=dict(arrowstyle="-|>", color="k", lw=0.8))
ax_a.text(9.9, -0.12, r"load $\alpha=P/N$", ha="right", va="top", fontsize=fs)
mlpstyle.add_panel_label(ax_a, "(a)")

# ---------------------------------------------------------------- (b) bulk renormalization
ax_b.axvspan(0.5, 1.0, color=color_onset, alpha=0.6, lw=0)
ax_b.plot(kr_Q[0] / N1, kr_Q[1], ls="-", color=color_kr, label="KR")
ax_b.plot(fkr_Q[0] / N1, fkr_Q[2], ls="-", color=color_th, label="2F-KR")
ax_b.errorbar(hmc[0], hmc[6], yerr=hmc[7], marker=".", markersize=marker_S, capsize=3.5, color="k", ls="",
              label="HMC")
for P, q, m, qh in zip(fkr_Q[0], fkr_Q[2], fkr_Q[3], hmc[6]):
    ax_b.annotate(f"${int(m)}$", xy=(P / N1, min(q, qh)), xytext=(0, -5), textcoords="offset points",
                  ha="center", va="top", fontsize=4.0)
ax_b.set_xscale("log")
ax_b.set_xticks([0.25, 0.5, 1, 2, 6, 11], ["0.25", "", "1", "2", "6", "11"])
ax_b.set_xticks([], minor=True)
ax_b.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5], ["0.5", "1", "1.5", "2", "2.5"])
ax_b.set_xlim(0.2, 13)
ax_b.set_ylim(0.27, 2.55)
ax_b.set_xlabel(r"$\alpha$")
ax_b.set_ylabel(r"$Q_{\mathrm{bulk}}$")
ax_b.set_box_aspect(1)
ax_b.legend(fontsize=5, labelspacing=0.2, loc="upper left")
mlpstyle.add_panel_label(ax_b, "(b)")

# ---------------------------------------------------------------- (c) readout spectrum
rank = np.arange(1, N1 + 1)
s = [x for x in sectors[P_c]["sectors"] if x["m"] == sectors[P_c]["mStar"]][0]
m = len(s["readouts"])
ax_c.plot(rank, hmc_spectrum(P_c), color="k", lw=1.0, label="HMC")
ax_c.plot(rank, bulk_spectrum(readouts[1, readouts[0] == P_c][0], N1), ls=":", color=color_kr, lw=1.0, label="KR")
ax_c.plot(rank[m:], bulk_spectrum(readouts[2, readouts[0] == P_c][0], N1 - m), ls="--", color=color_th, lw=0.8,
          label="2F-KR bulk")
ax_c.plot(rank[:m], np.sort(np.abs(s["readouts"]))[::-1], ls="", marker="^", ms=3.0, mfc=color_th, mec="k",
          mew=0.3, label="2F-KR condensed")
ax_c.text(0.94, 0.94, fr"$\alpha={P_c / N1:g}$", transform=ax_c.transAxes, ha="right", va="top", fontsize=5)
ax_c.set_xscale("log")
ax_c.set_yscale("log")
ax_c.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "$10^3$"])
ax_c.set_xticks([], minor=True)
ax_c.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
ax_c.set_yticks([], minor=True)
ax_c.set_xlim(0.8, 1300)
ax_c.set_ylim(0.08, 60)
ax_c.set_xlabel(r"unit rank $i$")
ax_c.set_ylabel(r"$|\bar v_i|\sqrt{\lambda_1}$")
ax_c.set_box_aspect(1)
ax_c.legend(fontsize=5, labelspacing=0.2, handlelength=1.6, loc="lower left", frameon=False, borderaxespad=0.3)
mlpstyle.add_panel_label(ax_c, "(c)")

plt.tight_layout()
# panel (a): stretch it from the left edge of the (b) label to the right edge of panel (c), so that it uses the
# space left of panel (b) too, and put its label in line with the (b) label
pb, pc, pa = ax_b.get_position(), ax_c.get_position(), ax_a.get_position()
x_label = pb.x0 - 0.23 * pb.width
ax_a.set_position([x_label, pa.y0, pc.x1 - x_label, pa.height])
ax_a.texts[-1].set_x(0.0)
# the x range 0-10 spans the whole width of the panel; the y range follows from the panel shape,
# so that circles stay circles (equal scale on both axes), centred on the sketch
bb = ax_a.get_window_extent()
yc, half = 1.875, 5.0 * bb.height / bb.width
ax_a.set_ylim(yc - half, yc + half)

plt.savefig(os.path.join(HERE, "fig1.pdf"))
print("saved", os.path.join(HERE, "fig1.pdf"))
