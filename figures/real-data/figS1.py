import numpy as np
import matplotlib
matplotlib.use("Agg")     # fixed non-interactive backend: the same layout on every machine (no window is opened)
import matplotlib.pyplot as plt
import mplstyle_parma_deepfc as mlpstyle       # style file shipped in this folder
import os
HERE = os.path.dirname(os.path.abspath(__file__))
HMC = os.path.join(HERE, "hmc-results", "")      # analysed HMC results
TH = os.path.join(HERE, "th-results", "")        # theory curves

# Same tasks, colours and sizes as fig2.py, two rows: (top) training error, (bottom) bulk renormalization Q.
# hmc-results arrays: rows [alpha, P, train, train_err, test, test_err, Q, Q_err], one column per P.
# Theory (th-code): trainLoss-*.npy rows [P, mse, bias, variance, N1, P]; orderParams-kr.npy rows [P, Q_KR, N1, P];
# orderParams-2fkr.npy rows [P, Q_KR, Q_2FKR (sector m*), m*, ...]. Infinite width: Q = 1.

tasks = [
    # (hmc-results tag, theory folder, title)
    ("erf-fashion-19",  TH + "fashion19_erf/",        r"Fashion 1 vs 9, Erf"),
    ("erf-fashion-59",  TH + "fashion59_erf/",        r"Fashion 5 vs 9, Erf"),
    ("relu-mnist-01",   TH + "mnist01_relu/",         r"MNIST 0 vs 1, ReLU"),
    ("relu-mnist-49",   TH + "mnist49_relu/",         r"MNIST 4 vs 9, ReLU"),
    ("relu-cifar-01",   TH + "cifar01_relu/",  r"CIFAR 0 vs 1, ReLU"),
]

# y ticks of every panel (roughly equal ratios on the log axis)
train_ticks = [
    [0.005, 0.01, 0.02],
    [0.03, 0.04, 0.05],
    [0.01, 0.015, 0.02, 0.03],
    [0.04, 0.06, 0.08],
    [0.07, 0.1, 0.15],
]
Q_ticks = [
    [0.35, 0.5, 0.7, 1],
    [0.5, 0.7, 1, 1.4, 2],
    [0.35, 0.5, 0.7, 1],
    [0.7, 1, 1.4, 2],
    [1, 1.5, 2.5, 4, 6],
]


def drop_P(a, P=1500, row=0):
    """a: array with one column per load; row: the row that holds P."""
    return a[:, a[row] != P]


def set_limits_log(a, x, y, pad_low=0.14, pad_high=0.06):
    """Log-log limits that leave room below the lowest point for the m* labels (drawn under the 2F-KR points)
    and a margin on both sides of the alpha range: pad_low / pad_high are fractions of the panel height."""
    L, U = np.log10(np.nanmin(y)), np.log10(np.nanmax(y))
    span = (U - L) / (1 - pad_low - pad_high)
    a.set_ylim(10**(L - pad_low * span), 10**(U + pad_high * span))
    lx, ux = np.log10(np.nanmin(x)), np.log10(np.nanmax(x))
    a.set_xlim(10**(lx - 0.08 * (ux - lx)), 10**(ux + 0.08 * (ux - lx)))


def annotate_mstar(a, P, y, m, hmcP, hmcY, hmcErr):
    """m* label under each 2F-KR point, below the HMC point of the same P (and its error bar) if it is lower."""
    for p, yy, mm in zip(P, y, m):
        j = np.flatnonzero(hmcP == p)
        anchor = min(yy, hmcY[j[0]] - hmcErr[j[0]]) if len(j) else yy
        a.annotate(f'${int(mm)}$', xy=(p / 1000, anchor), xytext=(0, -5), textcoords='offset points',
                   ha='center', va='top', fontsize=4.0)


def set_yticks_log(a, ticks):
    """Major y ticks at the given values, labels without trailing zeros, no minor ticks."""
    a.set_yticks(ticks, [f"{t:g}" for t in ticks])
    a.set_yticks([], minor=True)


color_th = "tab:orange"
color_kr = "tab:blue"
color_iw = "silver"
marker_S = 5.0

fig, ax = plt.subplots(ncols=5, nrows=2, figsize=(2*mlpstyle.col_width, 2*0.43*mlpstyle.col_width))

for k, (tag, root, title) in enumerate(tasks):
    # data (P = 1500 dropped everywhere, as in fig2.py)
    hmc = drop_P(np.load(HMC + f"hmc-{tag}.npy"), row=1)
    iw_train = drop_P(np.load(root + "trainLoss-iw.npy"))
    kr_train = drop_P(np.load(root + "trainLoss-kr.npy"))
    fkr_train = drop_P(np.load(root + "trainLoss-2fkr.npy"))
    kr_Q = drop_P(np.load(root + "orderParams-kr.npy"))
    fkr_Q = drop_P(np.load(root + "orderParams-2fkr.npy"))          # also holds m* (row 3)
    fkr_ls = ":" if tag == "relu-cifar-01" else "-"                    # as in fig2.py: 2F-KR = KR on CIFAR

    # ---- top row: training error
    a = ax[0, k]
    a.plot(iw_train[0, :] / 1000, iw_train[1, :], ls="--", color=color_iw, label="NNGP")
    a.plot(kr_train[0, :] / 1000, kr_train[1, :], ls="-", color=color_kr, label="KR")
    a.plot(fkr_train[0, :] / 1000, fkr_train[1, :], ls=fkr_ls, color=color_th, label="2F-KR")
    a.errorbar(hmc[0, :], hmc[2, :], yerr=hmc[3, :], marker='.', markersize=marker_S, capsize=3.5, color='k', ls='', label="HMC")
    annotate_mstar(a, fkr_train[0], fkr_train[1], fkr_Q[3], hmc[1], hmc[2], hmc[3])
    a.set_title(title, fontsize=mlpstyle.font_size)
    data_x = [iw_train[0] / 1000, kr_train[0] / 1000, hmc[0]]
    data_y = {0: np.concatenate([iw_train[1], kr_train[1], fkr_train[1], hmc[2] - hmc[3], hmc[2] + hmc[3]])}

    # ---- bottom row: bulk renormalization Q
    a = ax[1, k]
    a.plot(kr_Q[0, :] / 1000, kr_Q[1, :], ls="-", color=color_kr, label="KR")
    a.plot(fkr_Q[0, :] / 1000, fkr_Q[2, :], ls=fkr_ls, color=color_th, label="2F-KR")
    a.errorbar(hmc[0, :], hmc[6, :], yerr=hmc[7, :], marker='.', markersize=marker_S, capsize=3.5, color='k', ls='', label="HMC")
    annotate_mstar(a, fkr_Q[0], fkr_Q[2], fkr_Q[3], hmc[1], hmc[6], hmc[7])
    a.set_xlabel(r"$\alpha$")
    data_y[1] = np.concatenate([kr_Q[1], fkr_Q[2], hmc[6] - hmc[7], hmc[6] + hmc[7]])

    # ---- axes of both rows
    for r, ticks in ((0, train_ticks[k]), (1, Q_ticks[k])):
        a = ax[r, k]
        a.set_box_aspect(1)                   # square panels
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xticks([0.5, 1, 2, 4, 10], ["0.5", "1", "2", "4", "10"])
        a.set_xticks([], minor=True)
        set_yticks_log(a, ticks)
        set_limits_log(a, np.concatenate(data_x), data_y[r])
        mlpstyle.add_panel_label(a, f"({'abcdefghij'[5*r + k]})")

ax[0, 0].set_ylabel("Train. Err.")
ax[1, 0].set_ylabel(r"$Q_{\mathrm{bulk}}$")
ax[0, 0].legend(fontsize=5, labelspacing=0.2)

plt.tight_layout()

# lower each panel's bottom limit just enough that every m* label sits inside it (2 pt margin)
fig.canvas.draw()
for a in ax.flat:
    for _ in range(10):
        r = fig.canvas.get_renderer()
        bottom = min(t.get_window_extent(r).y0 for t in a.texts)
        gap = a.get_window_extent().y0 + 2 * fig.dpi / 72 - bottom
        if gap <= 0:
            break
        lo, hi = np.log10(a.get_ylim())
        frac = gap / a.get_window_extent().height
        a.set_ylim(10**(lo - frac * (hi - lo) / (1 - frac)), 10**hi)
        fig.canvas.draw()

plt.savefig(os.path.join(HERE, "figS1.pdf"))
print("saved", os.path.join(HERE, "figS1.pdf"))
