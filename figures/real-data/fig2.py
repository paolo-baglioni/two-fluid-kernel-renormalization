import numpy as np
import matplotlib
matplotlib.use("Agg")     # fixed non-interactive backend: the same layout on every machine (no window is opened)
import matplotlib.pyplot as plt
import mplstyle_parma_deepfc as mlpstyle       # style file shipped in this folder
import os
HERE = os.path.dirname(os.path.abspath(__file__))
HMC = os.path.join(HERE, "hmc-results", "")      # analysed HMC results
TH = os.path.join(HERE, "th-results", "")        # theory curves

hmc_erf_fashion_19 = np.load(HMC + "hmc-erf-fashion-19.npy")
hmc_erf_fashion_59 = np.load(HMC + "hmc-erf-fashion-59.npy")
hmc_relu_mnist_01   = np.load(HMC + "hmc-relu-mnist-01.npy")
hmc_relu_mnist_49   = np.load(HMC + "hmc-relu-mnist-49.npy")
hmc_relu_cifar_01   = np.load(HMC + "hmc-relu-cifar-01.npy")

root = TH + "fashion19_erf/"
iw_test_erf_fashion_19  = np.load(root + "testLoss-iw.npy")
kr_test_erf_fashion_19  = np.load(root + "testLoss-kr.npy")
fkr_test_erf_fashion_19  = np.load(root + "testLoss-2fkr.npy")
m_erf_fashion_19 = np.load(root + "orderParams-2fkr.npy")

root = TH + "fashion59_erf/"
iw_test_erf_fashion_59  = np.load(root + "testLoss-iw.npy")
kr_test_erf_fashion_59  = np.load(root + "testLoss-kr.npy")
fkr_test_erf_fashion_59  = np.load(root + "testLoss-2fkr.npy")
m_erf_fashion_59 = np.load(root + "orderParams-2fkr.npy")

root = TH + "mnist01_relu/"
iw_test_relu_mnist_01  = np.load(root + "testLoss-iw.npy")
kr_test_relu_mnist_01  = np.load(root + "testLoss-kr.npy")
fkr_test_relu_mnist_01  = np.load(root + "testLoss-2fkr.npy")
m_relu_mnist_01 = np.load(root + "orderParams-2fkr.npy")

root = TH + "mnist49_relu/"
iw_test_relu_mnist_49  = np.load(root + "testLoss-iw.npy")
kr_test_relu_mnist_49  = np.load(root + "testLoss-kr.npy")
fkr_test_relu_mnist_49  = np.load(root + "testLoss-2fkr.npy")
m_relu_mnist_49 = np.load(root + "orderParams-2fkr.npy")

root = TH + "cifar01_relu/"
iw_test_relu_cifar_01  = np.load(root + "testLoss-iw.npy")
kr_test_relu_cifar_01  = np.load(root + "testLoss-kr.npy")
fkr_test_relu_cifar_01  = np.load(root + "testLoss-2fkr.npy")
m_relu_cifar_01 = np.load(root + "orderParams-2fkr.npy")

# drop P = 1500 from every theory and HMC array
def drop_P(a, P=1500, row=0):
    """a: array with one column per load; row: the row that holds P."""
    return a[:, a[row] != P]

for name in list(globals()):
    if name.startswith(("iw_test_", "kr_test_", "fkr_test_", "m_")):      # theory: row 0 = P
        globals()[name] = drop_P(globals()[name], row=0)
    elif name.startswith("hmc_"):                                        # hmc-results: row 0 = alpha, row 1 = P
        globals()[name] = drop_P(globals()[name], row=1)

color_th = "tab:orange"
color_kr = "tab:blue"
color_iw = "silver"
marker_S = 5.0

def set_yticks_log(a, ticks):
    """Major y ticks at the given values (roughly equal ratios on the log axis), labels without trailing zeros."""
    a.set_yticks(ticks, [f"{t:g}" for t in ticks])
    a.set_yticks([], minor=True)

fig, ax = plt.subplots(ncols=5, nrows=1, figsize=(2*mlpstyle.col_width, 0.48*mlpstyle.col_width))

ax[0].plot(iw_test_erf_fashion_19[0,:] / 1000, iw_test_erf_fashion_19[1,:], ls="--", color=color_iw, label="NNGP")
ax[0].plot(kr_test_erf_fashion_19[0,:] / 1000, kr_test_erf_fashion_19[1,:], ls="-", color=color_kr, label="KR")
ax[0].plot(fkr_test_erf_fashion_19[0,:] / 1000, fkr_test_erf_fashion_19[1,:], ls="-", color=color_th, label="2F-KR")
ax[0].errorbar(hmc_erf_fashion_19[0,:], hmc_erf_fashion_19[4,:], yerr=hmc_erf_fashion_19[5,:], marker='.', markersize=marker_S, capsize=3.5, color='k', ls='', label="HMC")
for i in range(m_erf_fashion_19.shape[1]):
    ax[0].annotate(f'${int(m_erf_fashion_19[3, i])}$', xy=(fkr_test_erf_fashion_19[0, i]/1000, fkr_test_erf_fashion_19[1, i]),
                 xytext=(0, -5), textcoords='offset points',
                 ha='center', va='top', fontsize=4.0)
ax[0].set_xscale("log")
ax[0].set_yscale("log")
ax[0].set_xticks([0.5, 1, 2, 4, 10], ["0.5", "1", "2", "4", "10"] )
set_yticks_log(ax[0], [0.005, 0.01, 0.02, 0.05])
ax[0].set_xticks([], minor=True)
ax[0].set_xlabel(fr"$\alpha$")
ax[0].set_ylabel(fr"Gen. Err.")
mlpstyle.add_panel_label(ax[0], "(a)")
ax[0].set_title(fr"Fashion 1 vs 9, Erf", fontsize=mlpstyle.font_size)
ax[0].legend(fontsize=5, labelspacing=0.2)

ax[1].plot(iw_test_erf_fashion_59[0,:] / 1000, iw_test_erf_fashion_59[1,:], ls="--", color=color_iw)
ax[1].plot(kr_test_erf_fashion_59[0,:] / 1000, kr_test_erf_fashion_59[1,:], ls="-", color=color_kr)
ax[1].plot(fkr_test_erf_fashion_59[0,:] / 1000, fkr_test_erf_fashion_59[1,:], ls="-", color=color_th)
ax[1].errorbar(hmc_erf_fashion_59[0,:], hmc_erf_fashion_59[4,:], yerr=hmc_erf_fashion_59[5,:], marker='.', markersize=marker_S, capsize=3.5, color='k', ls='')
for i in range(m_erf_fashion_59.shape[1]):
    ax[1].annotate(f'${int(m_erf_fashion_59[3, i])}$', xy=(fkr_test_erf_fashion_59[0, i]/1000, hmc_erf_fashion_59[4,i]),
                 xytext=(-0, -4), textcoords='offset points',
                 ha='center', va='top', fontsize=4.0)
ax[1].set_xscale("log")
ax[1].set_yscale("log")
ax[1].set_xticks([0.5, 1, 2, 4, 10], ["0.5", "1", "2", "4", "10"] )
set_yticks_log(ax[1], [0.07, 0.1, 0.15, 0.2])
ax[1].set_xticks([], minor=True)
ax[1].set_xlabel(fr"$\alpha$")
mlpstyle.add_panel_label(ax[1], "(b)")
ax[1].set_title(fr"Fashion 5 vs 9, Erf", fontsize=mlpstyle.font_size)
ax[1].set_ylim(0.056, 0.27)

ax[2].plot(iw_test_relu_mnist_01[0,:] / 1000, iw_test_relu_mnist_01[1,:], ls="--", color=color_iw)
ax[2].plot(kr_test_relu_mnist_01[0,:] / 1000, kr_test_relu_mnist_01[1,:], ls="-", color=color_kr)
ax[2].plot(fkr_test_relu_mnist_01[0,:] / 1000, fkr_test_relu_mnist_01[1,:], ls="-", color=color_th)
ax[2].errorbar(hmc_relu_mnist_01[0,:], hmc_relu_mnist_01[4,:], yerr=hmc_relu_mnist_01[5,:], marker='.', markersize=marker_S, capsize=3.5, color='k', ls='')
for i in range(m_relu_mnist_01.shape[1]):
    ax[2].annotate(f'${int(m_relu_mnist_01[3, i])}$', xy=(fkr_test_relu_mnist_01[0, i]/1000, fkr_test_relu_mnist_01[1, i]),
                 xytext=(-0, -4), textcoords='offset points',
                 ha='center', va='top', fontsize=4.0)
ax[2].set_xscale("log")
ax[2].set_yscale("log")
ax[2].set_xticks([0.5, 1, 2, 4, 10], ["0.5", "1", "2", "4", "10"] )
set_yticks_log(ax[2], [0.01, 0.02, 0.05, 0.1])
ax[2].set_xticks([], minor=True)
ax[2].set_xlabel(fr"$\alpha$")
mlpstyle.add_panel_label(ax[2], "(c)")
ax[2].set_title(fr"MNIST 0 vs 1, ReLU", fontsize=mlpstyle.font_size)
lo, hi = ax[2].get_ylim()
ax[2].set_ylim(lo * 0.75, hi) 

ax[3].plot(iw_test_relu_mnist_49[0,:] / 1000, iw_test_relu_mnist_49[1,:], ls="--", color=color_iw)
ax[3].plot(kr_test_relu_mnist_49[0,:] / 1000, kr_test_relu_mnist_49[1,:], ls="-", color=color_kr)
ax[3].plot(fkr_test_relu_mnist_49[0,:] / 1000, fkr_test_relu_mnist_49[1,:], ls="-", color=color_th)
ax[3].errorbar(hmc_relu_mnist_49[0,:], hmc_relu_mnist_49[4,:], yerr=hmc_relu_mnist_49[5,:], marker='.', markersize=marker_S, capsize=3.5, color='k', ls='')
for i in range(m_relu_mnist_49.shape[1]):
    ax[3].annotate(f'${int(m_relu_mnist_49[3, i])}$', xy=(fkr_test_relu_mnist_49[0, i]/1000, hmc_relu_mnist_49[4,i]),
                 xytext=(-0, -4), textcoords='offset points',
                 ha='center', va='top', fontsize=4.0)
ax[3].set_xscale("log")
ax[3].set_yscale("log")
ax[3].set_xticks([0.5, 1, 2, 4, 10], ["0.5", "1", "2", "4", "10"] )
set_yticks_log(ax[3], [0.05, 0.1, 0.2, 0.3])
ax[3].set_xticks([], minor=True)
ax[3].set_xlabel(fr"$\alpha$")
mlpstyle.add_panel_label(ax[3], "(d)")
ax[3].set_title(fr"MNIST 4 vs 9, ReLU", fontsize=mlpstyle.font_size)
lo, hi = ax[3].get_ylim()
ax[3].set_ylim(lo * 0.8, hi) 

ax[4].plot(iw_test_relu_cifar_01[0,:] / 1000, iw_test_relu_cifar_01[1,:], ls="--", color=color_iw, label="NNGP")
ax[4].plot(kr_test_relu_cifar_01[0,:] / 1000, kr_test_relu_cifar_01[1,:], ls="-", color=color_kr, label="KR")
ax[4].plot(fkr_test_relu_cifar_01[0,:] / 1000, fkr_test_relu_cifar_01[1,:], ls=":", color=color_th, label="2F-KR")
ax[4].errorbar(hmc_relu_cifar_01[0,:], hmc_relu_cifar_01[4,:], yerr=hmc_relu_cifar_01[5,:], marker='.', markersize=marker_S, capsize=3.5, color='k', ls='')
for i in range(m_relu_cifar_01.shape[1]):
    ax[4].annotate(f'${int(m_relu_cifar_01[3, i])}$', xy=(fkr_test_relu_cifar_01[0, i]/1000, hmc_relu_cifar_01[4,i]),
                 xytext=(-0, -4), textcoords='offset points',
                 ha='center', va='top', fontsize=4.0)
ax[4].set_xscale("log")
ax[4].set_yscale("log")
ax[4].set_xticks([0.5, 1, 2, 4, 10], ["0.5", "1", "2", "4", "10"] )
set_yticks_log(ax[4], [0.4, 0.5, 0.6, 0.8])
ax[4].set_xticks([], minor=True)
ax[4].set_xlabel(fr"$\alpha$")
ax[4].set_title(fr"CIFAR 0 vs 1, ReLU", fontsize=mlpstyle.font_size)
mlpstyle.add_panel_label(ax[4], "(e)")

plt.tight_layout()

# lower the bottom limit of a panel just enough that every m* label sits inside it (2 pt margin),
# e.g. the labels at P = 11000 in panels (a) and (b)
fig.canvas.draw()
for a in ax:
    for _ in range(10):
        r = fig.canvas.get_renderer()
        bottom = min(t.get_window_extent(r).y0 for t in a.texts if t.get_text().startswith("$"))
        gap = a.get_window_extent().y0 + 2 * fig.dpi / 72 - bottom
        if gap <= 0:
            break
        lo, hi = np.log10(a.get_ylim())
        frac = gap / a.get_window_extent().height
        a.set_ylim(10**(lo - frac * (hi - lo) / (1 - frac)), 10**hi)
        fig.canvas.draw()

plt.savefig(os.path.join(HERE, "fig2.pdf"))
print("saved", os.path.join(HERE, "fig2.pdf"))
