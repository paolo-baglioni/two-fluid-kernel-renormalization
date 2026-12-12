#!/usr/bin/env python3
"""
finite_size.py -- finite-size analysis of the metastable states (history iii of the main figure).

    python analysis/finite_size.py        -> prints the table and writes figures/finite_size.md

Needs results/hmc/occupancy.json (analysis/collect_occupancy.py) and results/theory/*.json.

Hypothesis tested: if log Z_m = N Phi_m + log C(N, m) + O(1) (m condensed units, C = binomial: which units condense),
then two sectors m and m+1 have the log weight ratio
    ln(Z_{m+1} / Z_m)  =  N (Phi_{m+1} - Phi_m)  +  ln[C(N, m+1) / C(N, m)]  =  N dPhi + ln((N - m) / (m + 1)).
The "free entropy only" prediction is N dPhi.  The observed ratio is the fraction of kept samples in each state, the state
of a sample being decided by its test loss: below or above the midpoint of the two theory levels at that load.
Used only where the chain visits both states many times (the chain mixes): >= 40 changes of state, 3 % <= fraction <= 97 %.
"""
import json
import os
from math import lgamma, log

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OCC = json.load(open(os.path.join(REPO, "results", "hmc", "occupancy.json")))
TH = {c: json.load(open(os.path.join(REPO, "results", "theory", f"{c}.json"))) for c in ("relu", "erf", "two0.5", "two1")}


def case(r):
    return ("two0.5" if r["gamma"] == 0.5 else "two1") if r["task"] == "two_index" else r["act"]


def branch(c, m):
    return sorted([p for p in TH[c]["points"] if p["m"] == m], key=lambda p: p["alpha"])


def at(c, m, alpha, key):
    """Theory value of a branch at alpha (linear interpolation between grid points); None outside the branch."""
    b = branch(c, m)
    if not b or alpha < b[0]["alpha"] - 1e-9 or alpha > b[-1]["alpha"] + 1e-9:
        return None
    return float(np.interp(alpha, [p["alpha"] for p in b], [p[key] for p in b]))


def exact(c, m, alpha):
    return any(abs(p["alpha"] - alpha) < 1e-9 for p in branch(c, m))


def log_binomial(N, m):
    return lgamma(N + 1) - lgamma(m + 1) - lgamma(N - m + 1)


def ratio(c, N, alpha, m):
    """(N dPhi, counting term) of the sectors m -> m + 1, or None if one branch does not exist at this load."""
    p0, p1 = at(c, m, alpha, "Phi"), at(c, m + 1, alpha, "Phi")
    if p0 is None or p1 is None:
        return None
    return N * (p1 - p0), log_binomial(N, m + 1) - log_binomial(N, m)


def occupancy(run, m, min_changes=40):
    """Fraction of the sampling rows in the upper state (m + 1 units) with a 10-block error, and the number of changes."""
    c, alpha = case(run), run["alpha"]
    l0, l1 = at(c, m, alpha, "testLoss"), at(c, m + 1, alpha, "testLoss")
    if l0 is None or l1 is None:
        return None
    t = np.array(run["testLoss"])
    up = (t < (l0 + l1) / 2) if l1 < l0 else (t > (l0 + l1) / 2)
    f = float(up.mean())
    blocks = np.array([b.mean() for b in np.array_split(up.astype(float), 10)])
    se = float(blocks.std(ddof=1) / np.sqrt(10))
    return dict(frac=f, se=se, changes=int(np.sum(np.diff(up.astype(int)) != 0)),
                logodds=log(f / (1 - f)) if 0 < f < 1 else None,
                logodds_err=se / (f * (1 - f)) if 0 < f < 1 else None)


def mixing_points():
    """Runs of the ReLU and two-index gamma = 0.5 teachers in which the chain moves between two sectors many times.
    (gamma = 1 is left out: the sectors with 0, 1, 2 and 3 units are all visited and the loss levels are within 10 %.)"""
    out = []
    for run in sorted(OCC, key=lambda r: (case(r), r["N0"], r["alpha"])):
        c = case(run)
        if c not in ("relu", "two0.5"):
            continue
        for m in (0, 1):
            rt = ratio(c, run["N0"], run["alpha"], m)
            oc = occupancy(run, m)
            if rt is None or oc is None or oc["logodds"] is None:
                continue
            if oc["changes"] >= 40 and 0.03 <= oc["frac"] <= 0.97:
                out.append(dict(case=c, N=run["N0"], alpha=run["alpha"], m=m, free=rt[0], count=rt[1],
                                exact=exact(c, m, run["alpha"]) and exact(c, m + 1, run["alpha"]), **oc))
    return out


def transition_shift(c, N, m):
    """Load at which ln(Z_{m+1}/Z_m) = 0 with and without the counting term (linear interpolation of dPhi)."""
    b0, b1 = branch(c, m), branch(c, m + 1)
    al = [p["alpha"] for p in b1 if any(abs(q["alpha"] - p["alpha"]) < 1e-9 for q in b0)]
    d = np.array([at(c, m + 1, a, "Phi") - at(c, m, a, "Phi") for a in al])
    count = log_binomial(N, m + 1) - log_binomial(N, m)
    root = lambda target: float(np.interp(target, d, al)) if np.all(np.diff(d) > 0) else None
    return root(0.0), root(-count / N)


if __name__ == "__main__":
    pts = mixing_points()
    lines = ["| teacher | N0 | α | sectors | N ΔΦ | counting term | observed ln(P_up/P_down) | obs − NΔΦ | obs − (NΔΦ + counting) | changes |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for p in pts:
        lines.append(f"| {p['case']} | {p['N']} | {p['alpha']:g}{'' if p['exact'] else ' (interp.)'} | {p['m']}→{p['m']+1} | "
                     f"{p['free']:+.1f} | {p['count']:+.1f} | {p['logodds']:+.1f} ± {p['logodds_err']:.1f} | "
                     f"{p['logodds'] - p['free']:+.1f} | {p['logodds'] - p['free'] - p['count']:+.1f} | {p['changes']} |")
    d1 = np.array([p["logodds"] - p["free"] for p in pts])
    d2 = np.array([p["logodds"] - p["free"] - p["count"] for p in pts])
    lines += ["", f"Mean (std) of obs − NΔΦ: {d1.mean():+.1f} ({d1.std(ddof=1):.1f}); "
                  f"of obs − (NΔΦ + counting): {d2.mean():+.1f} ({d2.std(ddof=1):.1f}); {len(pts)} points."]
    for N in (250, 500, 1000):
        a0, a1 = transition_shift("two0.5", N, 1)
        lines.append(f"γ = 0.5, one → two units, N = {N}: ln Z-ratio = 0 at α = {a0:.3f} (free entropy only), {a1:.3f} (with counting).")
    text = "\n".join(lines)
    print(text)
    open(os.path.join(REPO, "figures", "finite_size.md"), "w").write(text + "\n")
