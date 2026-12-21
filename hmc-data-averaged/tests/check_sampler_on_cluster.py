#!/usr/bin/env python3
"""
End-to-end checks of the sampler.  Needs the HMC environment (numpyro); run it once on the cluster before the
production jobs:  <env>/bin/python tests/check_sampler_on_cluster.py      (a few minutes, tiny networks)

1. a run completes, with the expected number of rows (warmup rows included);
2. a run stopped and resubmitted gives the same trajectory as an uninterrupted one (claimed in hmc-code/README.md);
3. testLoss and Q of the last sample agree with an independent numpy recomputation from lastConfig.npz;
4. the two_index task and --keepConfigs work.
"""
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.special import erf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HMC = os.path.join(os.path.dirname(REPO), "hmc-code")
sys.path[:0] = [REPO, HMC]
import run

BASE = ("--N0 20 --N1 20 --P 40 --Pt 200 --warmup 200 --savingStep 10 --bufferSize 5 --float64")
ACT = {"erf": erf, "relu": lambda u: np.maximum(u, 0)}


def launch(opts, runs):
    argv = opts.split() + ["--runsDir", runs]
    subprocess.run([sys.executable, os.path.join(REPO, "run.py")] + argv, check=True,
                   cwd=HMC, stdout=subprocess.DEVNULL)
    return run.parameters(argv)["folder"]


def load(folder, name):
    return np.load(os.path.join(folder, name + ".npy"))


def gap_condensed(vbar, l1, rstar, kmax):
    """The sampler's criterion (hmc-code/observables.py, SM Sec. S1): z = |vbar| sqrt(l1) sorted in decreasing order; if the
    largest ratio z_(j) / z_(j+1), j = 1 ... kmax, is >= rstar the j units above it are condensed, otherwise none."""
    z = np.abs(vbar) * np.sqrt(l1)
    order = np.argsort(-z)
    a = z[order]
    K = min(kmax, len(z) - 1)
    ratio = a[:K] / np.maximum(a[1:K + 1], 1e-30)
    condensed = np.zeros(len(z), bool)
    if ratio.max() >= rstar:
        condensed[order[:int(np.argmax(ratio)) + 1]] = True
    return condensed


def recompute(folder):
    prm = json.load(open(os.path.join(folder, "parameters.json")))
    if prm["task"] == "two_index":
        x, y, xt, yt = run.MultiIndexTeacherData(prm["N0"], (1.0, prm["gamma"]), prm["dataSeed"]).make(prm["P"], prm["Pt"])
    else:
        x, y, xt, yt = run.data.make_data(prm["task"], prm["N0"], prm["N1"], prm["act"], prm["P"], prm["Pt"],
                                          dataSeed=prm["dataSeed"], teacherAct=prm["teacherAct"])
    z = np.load(os.path.join(folder, "lastConfig.npz"))
    w1, v = z["w1"], z["w_out"].ravel()
    N0, N1, T, l1 = prm["N0"], prm["N1"], prm["T"], prm["l1"]
    phi = lambda X: ACT[prm["act"]](X @ w1 / np.sqrt(N0)) / np.sqrt(N1)
    test = np.mean((phi(xt) @ v - yt) ** 2)
    P_ = phi(x)
    Cov = np.linalg.inv(l1 * np.eye(N1) + P_.T @ P_ / T)
    vbar = Cov @ P_.T @ y / T
    bulk = ~gap_condensed(vbar, l1, prm["rstar"], prm["kmax"])
    return test, l1 * np.mean((vbar ** 2 + np.diag(Cov))[bulk])


def main():
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "straight"), os.path.join(tmp, "restarted")
        opts = f"--task single_index --act relu {BASE}"
        full = launch(opts + " --epochs 350", a)
        part = launch(opts + " --epochs 250", b)
        part = launch(opts + " --epochs 350", b)
        n_warm, n = 200 // 10, 200 // 10 + 3 * 5
        assert len(load(full, "testLoss")) == n, len(load(full, "testLoss"))
        print(f"1. rows: {n}, of which the first {n_warm} are warmup samples")
        for name in ("trainLoss", "testLoss", "Qbulk"):
            p, q = load(full, name), load(part, name)
            assert p.shape == q.shape, (name, p.shape, q.shape)
            print(f"2. {name}: max |straight - restarted| = {np.max(np.abs(p - q)):.2e}")
            assert np.allclose(p, q, rtol=1e-6), f"restart changes {name}"
        two = launch(f"--task two_index --gamma 0.5 --act erf {BASE} --epochs 250 --keepConfigs", a)
        for folder in (full, two):
            test, Q = recompute(folder)
            print(f"3. testLoss {load(folder, 'testLoss')[-1]:.8f} / {test:.8f}   Q {load(folder, 'Qbulk')[-1]:.8f} / {Q:.8f}")
            assert np.isclose(load(folder, "testLoss")[-1], test, rtol=1e-6)
            assert np.isclose(load(folder, "Qbulk")[-1], Q, rtol=1e-6)
        assert len(os.listdir(os.path.join(two, "configs"))) >= 2
        print("4. two_index and --keepConfigs: ok")
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
