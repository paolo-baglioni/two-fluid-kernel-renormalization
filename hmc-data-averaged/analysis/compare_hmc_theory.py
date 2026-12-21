#!/usr/bin/env python3
"""
compare_hmc_theory.py -- HMC test losses against the theory branches at the same load.
    python analysis/compare_hmc_theory.py            -> ../figures/data-averaged/hmc_vs_theory.md
The branch listed is the one closest to the HMC value; with n_cond (mean number of units above the sampler's
condensation threshold) it shows which phase the chain was in.  Differences are finite-size and sample effects:
the statistical error of the chain is the "err" column.
"""
import json
import os

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "figures", "data-averaged")
H = json.load(open(os.path.join(FIG, "hmc-results", "summary.json")))
R = {c: json.load(open(os.path.join(FIG, "th-results", f"{c}.json"))) for c in ("relu", "erf", "two0.5", "two1")}
NAME = {"relu": "ReLU", "erf": "erf", "two0.5": "two-index, γ = 0.5", "two1": "two-index, γ = 1"}


def case(r):
    return ("two0.5" if r["gamma"] == 0.5 else "two1") if r["task"] == "two_index" else r["act"]


def theory(c, label, a):
    p = [x for x in R[c]["points"] if x["label"] == label and abs(x["alpha"] - a) < 1e-6]
    return p[0]["testLoss"] if p else None


lines = ["| case | N0 | α | HMC | err | KR | one unit | two units | closest | HMC − theory | n_cond |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(H, key=lambda r: (case(r), r["N0"], r["alpha"])):
    c = case(r)
    v = {l: theory(c, l, r["alpha"]) for l in ("m0", "m1", "m2")}
    avail = {l: x for l, x in v.items() if x is not None}
    best = min(avail, key=lambda l: abs(avail[l] - r["testLoss"]))
    f = lambda x: "–" if x is None else f"{x:.5f}"
    lines.append(f"| {NAME[c]} | {r['N0']} | {r['alpha']:g} | {r['testLoss']:.5f} | {r['testLoss_err'] or 0:.5f} | "
                 f"{f(v['m0'])} | {f(v['m1'])} | {f(v['m2'])} | {dict(m0='KR', m1='1 unit', m2='2 units')[best]} | "
                 f"{100 * (r['testLoss'] / avail[best] - 1):+.2f} % | {r.get('nCondensed', float('nan')):.2f} |")
with open(os.path.join(FIG, "hmc_vs_theory.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
