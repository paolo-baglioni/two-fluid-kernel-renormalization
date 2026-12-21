#!/usr/bin/env python3
"""
theory_table.py -- the values of the theory: transitions, spinodal bounds and, for every branch, free entropy, test loss,
bulk Q, readouts and cosines at the multiples of 0.05 in alpha.

    python3 theory_table.py          # writes theory_table.md in this folder
"""
import os

import numpy as np

from teacher_common import HERE, branch, interpolant, th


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
    with open(os.path.join(HERE, "theory_table.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")



if __name__ == "__main__":
    table(th)
