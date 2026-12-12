#!/usr/bin/env python3
"""
collect_occupancy.py -- the number of condensed units of every kept sample of every run of hmc-runs/, for the
finite-size analysis (analysis/finite_size.py).  numpy only.

    python analysis/collect_occupancy.py [--runs hmc-runs] [--out results/hmc/occupancy.json]

Per run: the identifying parameters and, for the sampling rows (warmup rows dropped), the sampler's `nCondensed`
(number of units whose conditional readout mean exceeds 3 prior standard deviations) and the test loss, one value
per kept sample (one in `savingStep` = 10 trajectories).
"""
import argparse
import glob
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def one(folder):
    with open(os.path.join(folder, "parameters.json")) as f:
        prm = json.load(f)
    if not all(os.path.exists(os.path.join(folder, n + ".npy")) for n in ("nCondensed", "testLoss")):
        return None
    nwarm = prm["warmup"] // prm["savingStep"]
    n = np.load(os.path.join(folder, "nCondensed.npy"))[nwarm:]
    t = np.load(os.path.join(folder, "testLoss.npy"))[nwarm:]
    res = {k: prm.get(k) for k in ("task", "act", "gamma", "N0", "N1", "P", "T", "seed", "dataSeed", "savingStep")}
    res.update(alpha=prm["P"] / prm["N0"], folder=os.path.basename(folder),
               nCondensed=[int(round(float(x))) for x in n], testLoss=[round(float(x), 6) for x in t])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(REPO, "hmc-runs"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "hmc", "occupancy.json"))
    a = ap.parse_args()
    runs = [r for r in (one(d) for d in sorted(glob.glob(os.path.join(a.runs, "*")))
                        if os.path.exists(os.path.join(d, "parameters.json"))) if r]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(runs, f)
    print(f"{len(runs)} runs -> {a.out}")
