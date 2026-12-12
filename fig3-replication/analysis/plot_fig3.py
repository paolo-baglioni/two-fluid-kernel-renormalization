#!/usr/bin/env python3
"""
plot_fig3.py -- Figure 3 from results/theory/*.json and, when present, results/hmc/summary.json.

    python analysis/plot_fig3.py            -> figures/fig3.{pdf,png}, figures/theory_table.md
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLOR = {"m0": "#2a78d6", "m1": "#eb6834", "m2": "#4a3aa7"}
NAME = {"m0": "no condensate (KR)", "m1": "one condensed unit", "m2": "two condensed units"}
INK, MUTED = "#1a1a19", "#6f6e69"


def load():
    th = {}
    for name in ("relu", "erf", "two0.5", "two1"):
        path = os.path.join(REPO, "results", "theory", f"{name}.json")
        if os.path.exists(path):
            with open(path) as f:
                th[name] = json.load(f)
    path = os.path.join(REPO, "results", "hmc", "summary.json")
    hmc = []
    if os.path.exists(path):
        with open(path) as f:
            hmc = json.load(f)
    return th, hmc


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
            ax.plot(x, np.where(mask, f(x), np.nan), style, color=COLOR[l], lw=lw,
                    label=NAME[l] if mask.any() and (style == "-" or not stable.any()) else None)
        if l != "m0":
            ax.plot(a[0], f(a[0]), "|", color=COLOR[l], ms=8)                     # lowest load solved on this branch
    for key, v in res["transitions"].items():
        if isinstance(v, float):
            hi = key.split("->")[1]
            lo = key.split("->")[0]
            x_ok = [phi[o][1](v) for o in labels if o not in (lo, hi)]
            if all(np.isnan(p) or p <= phi[hi][1](v) + 1e-6 for p in x_ok):      # an equilibrium transition
                ax.axvline(v, color=MUTED, ls=":", lw=1)
    if logy:
        ax.set_yscale("log")


def hmc_points(ax, runs, y, err=None):
    for size, marker, face, ms in ((500, "s", "#9b9a94", 6.5), (250, "o", INK, 5)):
        rs = [r for r in runs if r["N0"] == size and y(r) is not None]
        if rs:
            e = [err(r) or 0 for r in rs] if err else None
            ax.errorbar([r["alpha"] for r in rs], [y(r) for r in rs], yerr=e, fmt=marker, ms=ms, mfc=face,
                        mec=INK, mew=0.6, ecolor=INK, elinewidth=0.8, ls="none", label=f"HMC, N0 = {size}", zorder=5)


def main():
    th, hmc = load()
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False, "legend.fontsize": 7.5})
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4))
    (a, b, c), (d, e, f) = axes
    panels = [(a, "relu", "ReLU teacher and student", False,
               lambda r: r["task"] == "single_index" and r["act"] == "relu"),
              (b, "erf", "erf teacher and student", False,
               lambda r: r["task"] == "single_index" and r["act"] == "erf"),
              (c, "two0.5", "two-index teacher, γ = 0.5", True,
               lambda r: r["task"] == "two_index" and r["gamma"] == 0.5),
              (f, "two1", "two-index teacher, γ = 1", True,
               lambda r: r["task"] == "two_index" and r["gamma"] == 1.0)]
    for ax, key, title, logy, select in panels:
        if key in th:
            losses(ax, th[key], logy)
        hmc_points(ax, [r for r in hmc if select(r)], lambda r: r["testLoss"], lambda r: r["testLoss_err"])
        ax.set(title=title, xlabel="α = P / N0", ylabel="test loss")
        ax.legend()
    for ax, key in ((a, "relu"), (b, "erf")):
        ax.set_ylim(bottom=0)
    for ax in (c, f):
        ax.set_yticks([0.02, 0.05, 0.1, 0.2])
        ax.set_yticklabels(["0.02", "0.05", "0.1", "0.2"])
        ax.minorticks_off()

    for key, style, label in (("relu", "-.", "ReLU"), ("erf", "-", "erf")):
        if key not in th:
            continue
        kr = branch(th[key], "m0")
        _, f0 = interpolant(kr, lambda r: r["Phi"])
        rows = branch(th[key], "m1")
        al = [r["alpha"] for r in rows]
        d.plot(al, [r["Phi"] - float(f0(r["alpha"])) for r in rows], style, color=COLOR["m1"], lw=2, label=label)
        ac = th[key]["transitions"].get("m0->m1")
        if ac:
            d.axvline(ac, color=MUTED, ls=":", lw=1)
            d.annotate(f"αc = {ac:.2f}", (ac, 0.28 if key == "erf" else 0.68), xytext=(4, 0), textcoords="offset points", fontsize=7.5, color=MUTED)
    d.axhline(0, color=MUTED, lw=0.8)
    d.set(title="free-entropy difference", xlabel="α = P / N0", ylabel="Φ1 − Φ0")
    d.legend(loc="center right", handlelength=3.5)

    if "erf" in th:
        rows = branch(th["erf"], "m1")
        al = [r["alpha"] for r in rows]
        e.plot(al, [r["units"][0]["c"] for r in rows], "-", color=COLOR["m1"], lw=2, label="readout c")
        e.plot(al, [r["units"][0]["cosine"][0] for r in rows], "--", color=COLOR["m1"], lw=2, label="cosine with teacher")
    condensed = [r for r in hmc if r["task"] == "single_index" and r["act"] == "erf" and r.get("units")
                 and r["units"]["cosine"][0][0] > 0.5]
    hmc_points(e, condensed, lambda r: r["units"]["c"][0], lambda r: r["units"]["c_std"][0])
    hmc_points(e, condensed, lambda r: r["units"]["cosine"][0][0], lambda r: r["units"]["cosine_std"][0][0])
    e.set(title="condensed unit (erf)", xlabel="α = P / N0")
    handles, labels = e.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    e.legend(unique.values(), unique.keys(), loc="lower right")

    for ax, tag in zip(axes.ravel(), "abcdef"):
        ax.text(-0.17, 1.04, f"({tag})", transform=ax.transAxes, fontweight="bold")
    if not hmc:
        fig.text(0.5, 0.995, "theory only: no HMC results collected yet", ha="center", va="top", color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    os.makedirs(os.path.join(REPO, "figures"), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(REPO, "figures", f"fig3.{ext}"), dpi=220)
    table(th)


def equilibrium(res, key, a):
    """Is the crossing lo->hi at load a between the two sectors of largest free entropy?"""
    lo, hi = key.split("->")
    phi = {l: interpolant(branch(res, l), lambda r: r["Phi"])[1](a) for l in ("m0", "m1", "m2") if branch(res, l)}
    return all(np.isnan(v) or v <= phi[hi] + 1e-6 for l, v in phi.items() if l not in (lo, hi))


def table(th):
    lines = ["# Theory values", "", "Transitions are crossings of free entropies; only the equilibrium ones are transitions of the posterior.",
             "For a branch end, a condensed solution was converged at the upper value and not at the lower one.  At the",
             "lower one the solver had not collapsed, it had only failed to converge: the upper value is an upper bound",
             "on the spinodal, not a measurement of it.", "",
             "| case | quantity | α |", "|---|---|---|"]
    for key, res in th.items():
        for name, v in res["transitions"].items():
            if isinstance(v, float):
                kind = "transition" if equilibrium(res, name, v) else "crossing between metastable branches"
                lines.append(f"| {key} | {kind} {name} | {v:.3f} |")
            else:
                lines.append(f"| {key} | spinodal of {name.split('_')[1]} | ≤ {v[1]:.3f} (not converged at {v[0]:.3f}) |")
    lines += ["", "| case | α | sector | Φ | test loss | Q | readouts c | cosines |", "|---|---|---|---|---|---|---|---|"]
    for key, res in th.items():
        for label in ("m0", "m1", "m2"):
            for r in branch(res, label):
                if abs(r["alpha"] * 20 - round(r["alpha"] * 20)) > 1e-9:
                    continue
                cos = "; ".join("(" + ", ".join(f"{x:.3f}" for x in u["cosine"]) + ")" for u in r["units"])
                cs = ", ".join(f"{u['c']:.3f}" for u in r["units"])
                lines.append(f"| {key} | {r['alpha']:g} | {label} | {r['Phi']:.5f} | {r['testLoss']:.5f} | "
                             f"{r['state']['Q']:.4f} | {cs} | {cos} |")
    with open(os.path.join(REPO, "figures", "theory_table.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
