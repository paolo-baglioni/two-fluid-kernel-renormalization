#!/usr/bin/env python3
"""
collect_hmc.py -- summarises the HMC runs of hmc-runs/ into ../figures/data-averaged/hmc-results/summary.json (the file that
the figure scripts read).  numpy + scipy only.

    python analysis/collect_hmc.py [--runs hmc-runs] [--discard 0.5]

The sampler saves its warmup samples as the first warmup // savingStep rows of every history; they are dropped,
then the first --discard fraction of the sampling rows as burn-in.  Errors are from 10 blocks.  The condensed
units (readout c and cosine with the teacher, Figure 3e) are computed from the configurations kept by
--keepConfigs: readouts = their conditional mean given the hidden weights, c = readout / sqrt(N).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.special import erf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(REPO)
sys.path[:0] = [os.path.join(ROOT, "hmc-code"), REPO]
import data
from teacher_data import MultiIndexTeacherData

ACT = {"erf": erf, "relu": lambda u: np.maximum(u, 0.0)}


def blocks(x, n=10):
    if len(x) < 2 * n:
        return float(np.mean(x)), None
    b = np.array([a.mean() for a in np.array_split(x, n)])
    return float(np.mean(x)), float(b.std(ddof=1) / np.sqrt(n))


def training_set(prm):
    """The training data and teacher directions (k, N0) of a run."""
    if prm["task"] == "two_index":
        t = MultiIndexTeacherData(prm["N0"], (1.0, prm["gamma"]), prm["dataSeed"])
        x, y, _, _ = t.make(prm["P"], 1)
        return x.astype(float), y.astype(float), t.theta.T
    x, y, _, _ = data.make_data(prm["task"], prm["N0"], prm["N1"], prm["act"], prm["P"], 1,
                                dataSeed=prm["dataSeed"], teacherAct=prm["teacherAct"])
    w = np.random.RandomState(prm["dataSeed"]).randn(prm["N0"])
    return x.astype(float), y.astype(float), (w / np.linalg.norm(w))[None]


def units(folder, prm, discard, top=3):
    files = sorted(glob.glob(os.path.join(folder, "configs", "config_*.npz")))
    files = files[int(len(files) * discard):]
    if not files:
        files = [f for f in [os.path.join(folder, "lastConfig.npz")] if os.path.exists(f)]
    if not files:
        return None
    x, y, theta = training_set(prm)
    out = []
    for f in files:
        w1 = np.load(f)["w1"].astype(float)
        Phi = ACT[prm["act"]](x @ w1 / np.sqrt(prm["N0"])) / np.sqrt(prm["N1"])
        vbar = np.linalg.solve(prm["l1"] * np.eye(prm["N1"]) + Phi.T @ Phi / prm["T"], Phi.T @ y / prm["T"])
        order = np.argsort(-np.abs(vbar))[:top]
        sign = np.sign(vbar[order]) if prm["act"] == "erf" else np.ones(top)      # erf: (w, v) -> (-w, -v)
        cos = (theta @ w1[:, order]) / np.linalg.norm(w1[:, order], axis=0)
        out.append(dict(c=(vbar[order] * sign / np.sqrt(prm["N1"])).tolist(), cosine=(cos * sign).T.tolist()))
    c = np.array([o["c"] for o in out])
    cos = np.array([o["cosine"] for o in out])
    return dict(n_configs=len(out), c=c.mean(0).tolist(), c_std=c.std(0).tolist(),
                cosine=cos.mean(0).tolist(), cosine_std=cos.std(0).tolist())


def summarise(folder, discard):
    with open(os.path.join(folder, "parameters.json")) as f:
        prm = json.load(f)
    path = os.path.join(folder, "testLoss.npy")
    if not os.path.exists(path):
        return None
    nwarm = prm["warmup"] // prm["savingStep"]
    res = {k: prm.get(k) for k in ("task", "act", "gamma", "N0", "N1", "P", "T", "seed", "dataSeed")}
    res.update(alpha=prm["P"] / prm["N0"], folder=os.path.basename(folder))
    for name, alias in (("testLoss", None), ("trainLoss", None), ("Q", "Qbulk"), ("nCondensed", "nCond")):
        p = os.path.join(folder, name + ".npy")
        if not os.path.exists(p) and alias:
            p = os.path.join(folder, alias + ".npy")
        if not os.path.exists(p):
            continue
        a = np.load(p)[nwarm:]
        if len(a) == 0:
            return None
        used = a[int(len(a) * discard):]
        res[name], res[name + "_err"] = blocks(used)
        if name == "testLoss":
            res.update(n_samples=len(a), n_used=len(used),
                       halves=[float(np.mean(h)) for h in np.array_split(used, 2) if len(h)],
                       trace=np.array([c.mean() for c in np.array_split(a, min(len(a), 200))]).tolist(),
                       trajectories=len(a) * prm["savingStep"])
    res["units"] = units(folder, prm, discard)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(REPO, "hmc-runs"))
    ap.add_argument("--discard", type=float, default=0.5)
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "data-averaged", "hmc-results", "summary.json"))
    a = ap.parse_args()
    out = [r for r in (summarise(d, a.discard) for d in sorted(glob.glob(os.path.join(a.runs, "*")))
                       if os.path.exists(os.path.join(d, "parameters.json"))) if r]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    for r in out:
        err = r.get("testLoss_err")
        print(f"{r['task']:12s} {r['act']:4s} gamma={r['gamma']} N0={r['N0']} alpha={r['alpha']:.2f} seed={r['seed']}: "
              f"test {r['testLoss']:.5f} +- {err if err is None else round(err, 5)}  halves {np.round(r['halves'], 5)}  "
              f"{r['trajectories']} trajectories")
    print(f"{len(out)} runs -> {a.out}")
