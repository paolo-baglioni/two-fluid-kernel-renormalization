#!/usr/bin/env python3
"""
Checks of the code under test that need only numpy, scipy and jax (no numpyro):
observables.py against dense numpy, in both of its branches (P < N1 and P >= N1), and data.py / teacher_data.py.
"""
import os
import sys

import numpy as np
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
HMC = os.path.join(HERE, "..", "..", "hmc-code")
sys.path[:0] = [HMC, os.path.join(HERE, "..")]       # the sampler, then teacher_data.py

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import data
import observables as obs
from teacher_data import MultiIndexTeacherData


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


def dense(w1, x, y, xt, yt, act, l1, T, rstar, kmax):
    N0, N1 = w1.shape
    f = {"erf": erf, "relu": lambda u: np.maximum(u, 0)}[act]
    Phi, Phit = f(x @ w1 / np.sqrt(N0)) / np.sqrt(N1), f(xt @ w1 / np.sqrt(N0)) / np.sqrt(N1)
    Cov = np.linalg.inv(l1 * np.eye(N1) + Phi.T @ Phi / T)
    vbar = Cov @ Phi.T @ y / T
    bulk = ~gap_condensed(vbar, l1, rstar, kmax)
    P = len(y)
    A = T * np.eye(P) + Phi @ Phi.T / l1
    return dict(Qbulk=l1 * np.mean((vbar ** 2 + np.diag(Cov))[bulk]), nCond=np.sum(~bulk),
                trainLossExact=np.mean((Phi @ vbar - y) ** 2 + np.sum(Phi @ Cov * Phi, 1)),
                testLossExact=np.mean((Phit @ vbar - yt) ** 2 + np.sum(Phit @ Cov * Phit, 1)),
                loglik=-0.5 * y @ np.linalg.solve(A, y) - 0.5 * np.linalg.slogdet(A)[1])


def test_observables():
    rng = np.random.default_rng(0)
    for act in ("erf", "relu"):
        for N0, N1, P in ((12, 30, 17), (12, 14, 40)):               # both branches
            l1, T, rstar, kmax = 1.7, 0.05, 1.3, 20       # rstar low enough that some units are condensed
            w1 = rng.standard_normal((N0, N1))
            x, xt = rng.standard_normal((P, N0)), rng.standard_normal((25, N0))
            y, yt = rng.standard_normal(P), rng.standard_normal(25)
            features = obs.make_features(act, N0, N1, 1)
            got = obs.make_readout_observables(features, l1, T, *map(jnp.array, (x, y, xt, yt)), rstar=rstar, kmax=kmax)({"w1": jnp.array(w1)})
            got["loglik"] = obs.collapsed_loglik(features({"w1": jnp.array(w1)}, jnp.array(x)), jnp.array(y), l1, T)
            ref = dense(w1, x, y, xt, yt, act, l1, T, rstar, kmax)
            for key, value in ref.items():
                assert np.allclose(float(got[key]), value, rtol=1e-8, atol=1e-10), (act, N1, P, key, float(got[key]), value)
            print(f"  observables {act:4s} N1={N1} P={P}: agree with dense numpy ({int(ref['nCond'])} condensed)")


def test_data():
    ref = data.make_data("single_index", 60, 60, "erf", 90, 40, dataSeed=7, teacherAct="erf")
    new = MultiIndexTeacherData(60, (1.0, 0.0), dataSeed=7).make(90, 40)
    assert all(np.array_equal(a, b) for a, b in zip(ref, new))
    t = MultiIndexTeacherData(60, (1.0, 0.5), dataSeed=7)
    x, y, xt, yt = t.make(5000, 10)
    assert np.allclose(t.theta.T @ t.theta, np.eye(2), atol=1e-12)
    eta = x @ t.theta
    assert np.allclose(y, erf(eta[:, 0]) + 0.5 * erf(eta[:, 1]), atol=1e-5)
    assert np.allclose(np.cov(eta.T), np.eye(2), atol=0.08)
    print("  teacher data: gamma = 0 reproduces the sampler's single-index data bit for bit; Theta orthonormal")


if __name__ == "__main__":
    test_observables()
    test_data()
    print("ok")
