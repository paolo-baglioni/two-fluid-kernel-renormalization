#!/usr/bin/env python3
"""Checks of the theory code.  Theory environment (requirements/theory.lock); a few minutes on a laptop."""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "theory"))

from replica import Problem, State, single_index, two_index          # sets the thread variables first

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import erf


def generic_state(m, k, act):
    d = m + 1
    M = np.full((d, k), 0.1)
    M[0, 0], M[1, 0] = 0.3, 0.6
    V = np.diag([0.6] + [0.3] * m) + 0.04 * (1 - np.eye(d))
    S = np.diag([0.2] + [0.15] * m) + 0.02 * (1 - np.eye(d))
    return State(0.6, np.linspace(0.6, 0.4, m), -0.1 if act == "relu" else 0.05, M, V, S)


def test_derivatives():
    """The analytic derivatives of G_E against finite differences."""
    worst = 0.0
    for act, t, m in (("erf", single_index("erf"), 1), ("relu", single_index("relu"), 1), ("erf", two_index(0.5), 2)):
        p = Problem(act, t, m, 4.0)
        st = generic_state(m, t.k, act)
        o, q, h = p.energetic(st), st.S + st.M @ st.M.T, 1e-4
        G = lambda M=st.M, q=q, V=st.V, Q=st.Q, c=st.c, b0=st.b0: p.energetic(State(Q, c, b0, M, V, q - M @ M.T))["G"]
        fd = lambda f, x, dx: (f(x + dx) - f(x - dx)) / (2 * h)
        d = m + 1
        for i in range(d):
            dM = np.zeros((d, t.k)); dM[i, 0] = h
            worst = max(worst, abs(fd(lambda x: G(M=x), st.M, dM) - (o["feta"] - o["H"] @ st.M)[i, 0]))
            for j in range(i, d):
                E = np.zeros((d, d)); E[i, j] = E[j, i] = h
                mult = 0.5 if i == j else 1.0
                worst = max(worst, abs(fd(lambda x: G(q=x), q, E) - mult * o["H"][i, j]))
                worst = max(worst, abs(fd(lambda x: G(V=x), st.V, E) - mult * (o["H"] + o["ff"])[i, j]))
        worst = max(worst, abs(fd(lambda x: G(Q=x), st.Q, h) - o["dG_dQ"]))
        worst = max(worst, abs(fd(lambda x: G(b0=x), st.b0, h) - o["dG_db0"]))
        for a in range(m):
            dc = np.zeros(m); dc[a] = h
            worst = max(worst, abs(fd(lambda x: G(c=x), st.c, dc) - o["dG_dc"][a]))
    print(f"  derivatives of G_E: largest |analytic - finite difference| = {worst:.1e}")
    assert worst < 2e-5


def test_stationarity_and_quadrature():
    for act, t, a in (("erf", single_index("erf"), 4.0), ("relu", single_index("relu"), 4.0)):
        p = Problem(act, t, 1, a)
        st, info = p.solve(p.initial(), tol=1e-9)
        assert info["converged"]
        phi, loss = p.free_entropy(st), p.test_loss(st)
        h, worst = 1e-5, 0.0
        x = st.vector()
        for i in range(len(x)):
            e = np.zeros_like(x); e[i] = h
            worst = max(worst, abs(p.free_entropy(st.from_vector(x + e)) - p.free_entropy(st.from_vector(x - e))) / (2 * h))
        fine = Problem(act, t, 1, a, quad=p.quad.refined())
        st2, _ = fine.solve(st, tol=1e-9)
        d_phi, d_loss = abs(fine.free_entropy(st2) - phi), abs(fine.test_loss(st2) - loss)
        print(f"  {act}: max |grad Phi| at the solution {worst:.1e};  refined grids change Phi by {d_phi:.1e}, loss by {d_loss:.1e}")
        assert worst < 1e-4 and d_phi < 1e-5 and d_loss < 1e-5


def test_empty_unit_is_kr():
    for act in ("erf", "relu"):
        p0, p1 = Problem(act, single_index(act), 0, 2.0), Problem(act, single_index(act), 1, 2.0)
        s0, _ = p0.solve(p0.initial(), tol=1e-9)
        s1 = p1.initial(c=0.0, overlap=0.0)
        s1.Q, s1.b0 = s0.Q, 0.0
        s1.M[0], s1.V, s1.S = s0.M[0], np.diag([s0.V[0, 0], 1.0]), np.diag([s0.S[0, 0], 0.0])
        assert abs(p1.free_entropy(s1) - p0.free_entropy(s0)) < 1e-8
        print(f"  {act}: sector m = 1 with c = 0 equals m = 0")


def test_kr_local_stability():
    """A weak extra unit only renormalises the bulk:  Phi(c) - Phi0 -> -l1 c^2 / (2 Q)."""
    p0, p1 = Problem("erf", single_index("erf"), 0, 4.0), Problem("erf", single_index("erf"), 1, 4.0)
    s0, _ = p0.solve(p0.initial(), tol=1e-10)
    phi0 = p0.free_entropy(s0)
    c = 0.02
    p1.fixed_c = True
    st = p1.initial(c=c, overlap=0.0)
    st.Q, st.M[0], st.V, st.S = s0.Q, s0.M[0], np.diag([s0.V[0, 0], 1.0]), np.diag([s0.S[0, 0], 1e-4])
    st, info = p1.solve(st, tol=1e-10)
    assert info["converged"]
    got, want = p1.free_entropy(st) - phi0, -c * c / (2 * s0.Q)
    print(f"  weak unit: Phi - Phi0 = {got:.3e},  -l1 c^2 / 2Q = {want:.3e}")
    assert abs(got / want - 1) < 0.05


def nngp(act, X, Y, l0=1.0):
    N0 = X.shape[1]
    G = X @ Y.T / (l0 * N0)
    a, b = np.sum(X * X, 1) / (l0 * N0), np.sum(Y * Y, 1) / (l0 * N0)
    if act == "erf":
        return 2 / np.pi * np.arcsin(2 * G / np.sqrt(np.outer(1 + 2 * a, 1 + 2 * b)))
    n = np.sqrt(np.outer(a, b))
    th = np.arccos(np.clip(G / n, -1, 1))
    return n / (2 * np.pi) * (np.sin(th) + (np.pi - th) * np.cos(th))


def test_kr_against_finite_size(N0=600, draws=8, Pt=1500):
    """m = 0 against kernel renormalization evaluated on random data with the exact NNGP kernel (no replicas,
    no Gaussian equivalence), averaged over data draws; agreement within the statistical error."""
    for act, alpha in (("erf", 2.0), ("erf", 4.0), ("relu", 2.0), ("relu", 4.0)):
        P, out = int(alpha * N0), []
        g = erf if act == "erf" else (lambda u: np.maximum(u, 0) - 1 / np.sqrt(2 * np.pi))
        for seed in range(draws):
            rng = np.random.default_rng(100 + seed)
            w = rng.standard_normal(N0); w /= np.linalg.norm(w)
            X, Xt = rng.standard_normal((P, N0)), rng.standard_normal((Pt, N0))
            y, yt = g(X @ w), g(Xt @ w)
            K = nngp(act, X, X)
            assert np.isfinite(K).all()
            ev, U = np.linalg.eigh(K)
            u = U.T @ y
            S = lambda lq: 0.5 * (np.exp(lq) - 1 - lq) + 0.5 / N0 * np.sum(
                np.log(0.05 + np.exp(lq) * ev) + u * u / (0.05 + np.exp(lq) * ev))
            best = minimize_scalar(S, bounds=(-4, 2), method="bounded", options=dict(xatol=1e-8))
            Q = np.exp(best.x)
            Ks = nngp(act, Xt, X) @ U
            mean = Q * Ks @ (u / (0.05 + Q * ev))
            n2 = np.sum(Xt ** 2, 1) / N0
            kss = 2 / np.pi * np.arcsin(2 * n2 / (1 + 2 * n2)) if act == "erf" else n2 / 2
            var = Q * kss - Q * Q * np.sum(Ks ** 2 / (0.05 + Q * ev), 1)
            out.append((Q, np.mean((yt - mean) ** 2 + var), -best.fun - 0.5 * alpha * np.log(2 * np.pi)))
        mean, err = np.mean(out, 0), np.std(out, 0, ddof=1) / np.sqrt(draws)
        p = Problem(act, single_index(act), 0, alpha)
        st, _ = p.solve(p.initial())
        theory = np.array([st.Q, p.test_loss(st), p.free_entropy(st)])
        slack = np.array([0.01, 0.002, 0.01])                    # allowance for finite-size corrections
        print(f"  {act:4s} alpha={alpha}: " + "  ".join(
            f"{n} {a:.4f} / {b:.4f}({c:.4f})" for n, a, b, c in zip(("Q", "loss", "Phi"), theory, mean, err))
              + "   [replica / finite size]")
        assert np.all(np.abs(theory - mean) < 3 * err + slack)


if __name__ == "__main__":
    for test in (test_derivatives, test_stationarity_and_quadrature, test_empty_unit_is_kr, test_kr_local_stability,
                 test_kr_against_finite_size):
        print(test.__name__)
        test()
    print("ALL THEORY CHECKS PASSED")
