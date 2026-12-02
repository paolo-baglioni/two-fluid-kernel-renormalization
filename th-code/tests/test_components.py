"""
test_components.py -- every formula of theory_2FKR.py against an independent dense / Monte Carlo / grid
evaluation on small random problems (erf and relu).  Equation numbers: Letter (Eq. n) and Supplemental
Material (Sn) of 2026-12-01.  Run from th-code/tests:   python test_components.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
from scipy.special import erf as sp_erf, gammaln

import kernels
from theory_2FKR import FC_1HL_2FKR, _t

rng = np.random.default_rng(0)
fails = []


def check(name, a, b, tol):
    a, b = np.asarray(a, float), np.asarray(b, float)
    err = float(np.max(np.abs(a - b)))
    ok = err < tol
    print(f"{'OK  ' if ok else 'FAIL'} {name:74s} err = {err:.2e}")
    if not ok:
        fails.append(name)


def logN(y, Sigma):
    return -0.5 * np.linalg.slogdet(Sigma)[1] - 0.5 * y @ np.linalg.solve(Sigma, y) - 0.5 * len(y) * math.log(2 * math.pi)


def np_act(act):
    if act == "erf":
        return sp_erf, lambda h: 2 / math.sqrt(math.pi) * np.exp(-h * h), lambda h: -4 / math.sqrt(math.pi) * h * np.exp(-h * h)
    return (lambda h: np.maximum(h, 0.0)), (lambda h: (h > 0).astype(float)), (lambda h: 0.0 * h)


for act in ("erf", "relu"):
    print(f"\n================ activation: {act} ================")
    P, N0, N1, T, l0, l1 = 60, 9, 40, 0.3, 1.3, 0.7
    X = rng.standard_normal((P, N0)) * 1.2
    y = np.sign(rng.standard_normal(P))
    Xt = rng.standard_normal((11, N0)) * 1.2
    sig, dsig, d2sig = np_act(act)
    gp = FC_1HL_2FKR(N1, T, l0, l1, act=act, closure=["clip", "rk"], nSamples=8, verbose=False, seed=3)
    gp.preprocess(X, y[:, None])
    gp.computeTestsetKernels(Xt)
    U, k = gp.Udag.T, gp.eigvalK
    cN = 1 / math.sqrt(l1 * N1)

    # ---------------- kernel (S2) and eigenbasis
    C = X @ X.T / (l0 * N0)
    dg = np.diag(C)
    if act == "erf":
        Kd = (2 / np.pi) * np.arcsin(2 * C / np.sqrt((1 + 2 * dg)[:, None] * (1 + 2 * dg)[None, :]))
    else:
        cth = np.clip(C / np.sqrt(dg[:, None] * dg[None, :]), -1, 1)
        th = np.arccos(cth)
        Kd = np.sqrt(dg[:, None] * dg[None, :]) / (2 * np.pi) * (np.sin(th) + (np.pi - th) * cth)
    check("NNGP kernel (S2) == U diag(k) U^T", U @ np.diag(k) @ U.T, Kd, 1e-9)
    # Monte Carlo of the definition K = <phi phi>_prior on a few entries
    wmc = rng.standard_normal((400000, N0)) / math.sqrt(l0)
    fmc = sig(wmc @ X[:3].T / math.sqrt(N0))
    check("kernel == <phi phi>_prior (Monte Carlo, 3x3 block)", fmc.T @ fmc / len(wmc), Kd[:3, :3], 1e-2)
    K = Kd

    # ---------------- KR action and saddle
    Q = 0.83
    A = T * np.eye(P) + Q * K / l1
    Sd = Q - math.log(Q) + (np.linalg.slogdet(A)[1] + y @ np.linalg.solve(A, y)) / N1
    check("S_KR(Q) dense (Eq. 2)", gp.effectiveAction(Q), Sd, 1e-9)
    logc = lambda n_: 0.5 * n_ * math.log(N1 / 2) - gammaln(n_ / 2)       # normalisation of gamma_n (S7)
    check("bulk(Q, N1) == log c_N1 - (N1/2) S_KR(Q)", gp.bulk(Q, N1), logc(N1) - 0.5 * N1 * Sd, 1e-8)
    qs = np.linspace(1e-4, 60, 600001)
    for n_ in (N1, N1 - 3):                               # log gamma_n of the code + log(1/Q) = the Gamma density of (S7)
        dens = np.exp(logc(n_) + (0.5 * n_ - 1) * np.log(qs) - 0.5 * N1 * qs)
        check(f"gamma_n of (S7) is normalised with c_n, n = {n_}", np.sum(dens) * (qs[1] - qs[0]), 1.0, 1e-6)
    check("bulk(Q, n) - bulk(Q, N1) == log c_n - log c_N1 - (N1 - n)/2 log Q", gp.bulk(Q, N1 - 3) - gp.bulk(Q, N1),
          logc(N1 - 3) - logc(N1) - 1.5 * math.log(Q), 1e-9)
    QKR = gp.kr_optimize(1.0)
    A = T * np.eye(P) + QKR * K / l1
    a = np.linalg.solve(A, y)
    check("KR saddle: 1/Q = 1 + [Tr(A^-1 K/l1) - a^T (K/l1) a] / N1", 1 / QKR,
          1 + (np.trace(np.linalg.solve(A, K / l1)) - a @ (K / l1) @ a) / N1, 1e-11)

    # ---------------- bulk readouts (Eq. 4, S14-S15)
    br = gp.bulk_readouts(QKR)
    Md, s2d = np.trace(np.linalg.solve(A, K)) / (l1 * N1), a @ K @ a / (l1 * N1)
    check("bulk readouts: M = tr(A^-1 K)/(l1 N1), s^2 = y^T A^-1 K A^-1 y/(l1 N1)", [br["M"], br["s2"]], [Md, s2d], 1e-10)
    check("KR saddle identity 1/Q = 1 + M - s^2", 1 / QKR, 1 + Md - s2d, 1e-11)
    check("(S15) at the KR saddle: sigma_v^2 = Q s^2/(1 + M) = Q - 1/(1 + M)", [br["sigma_v2"], br["sigma_v2"] + br["thermal"]],
          [QKR * s2d / (1 + Md), QKR], 1e-10)
    fall = sig(wmc[:200000] @ X.T / math.sqrt(N0)) * cN                    # prior features of 200000 units on the P points
    bmc = fall @ a
    check("prior of a bulk unit: <b^2> = s^2 (Monte Carlo)", np.mean(bmc ** 2), s2d, 0.02 * s2d)
    check("prior of a bulk unit: <M> = tr(A^-1 K)/(l1 N1) (Monte Carlo)", np.mean(np.einsum("ip,ip->i", fall @ np.linalg.inv(A), fall)), Md, 0.02 * Md)
    w1 = rng.standard_normal((1, N0)) * 0.9                                # (S14): the readout of one unit given the rest
    phi1 = sig(X @ w1[0] / math.sqrt(N0))
    Syy = A + np.outer(phi1, phi1) / (l1 * N1)                             # y = bulk + v phi / sqrt(N1), v ~ N(0, 1/l1)
    cov = phi1 / (l1 * math.sqrt(N1))
    st1 = gp._zero_fluct_state(w1, QKR)
    check("(S14): vbar sqrt(l1) = b/(1 + M) == dense Gaussian conditional of the readout", st1["u"].numpy()[0],
          math.sqrt(l1) * cov @ np.linalg.solve(Syy, y), 1e-9)
    check("(S14): Var(v sqrt(l1)) = 1/(1 + M)", 1 / (1 + st1["M"].numpy()[0, 0]), l1 * (1 / l1 - cov @ np.linalg.solve(Syy, cov)), 1e-9)

    # ---------------- reward R_m (Eq. 3 / S8)
    m = 3
    W = rng.standard_normal((m, N0)) * 0.9
    Q = 0.9
    A = T * np.eye(P) + Q * K / l1
    Phi = sig(X @ W.T / math.sqrt(N0))
    Cc = Phi * cN
    check("R_m == log N(y;0,A+CC^T) - log N(y;0,A)", gp.reward(W, Q), logN(y, A + Cc @ Cc.T) - logN(y, A), 1e-8)
    st = gp._zero_fluct_state(W, Q)
    b = Cc.T @ np.linalg.solve(A, y)
    M = Cc.T @ np.linalg.solve(A, Cc)
    u = np.linalg.solve(np.eye(m) + M, b)
    check("b_c = phi_c^T A^-1 y / sqrt(l1 N1)", st["b"].numpy(), b, 1e-9)
    check("M_cd = phi_c^T A^-1 phi_d / (l1 N1)", st["M"].numpy(), M, 1e-9)
    check("u = (1 + M)^-1 b", st["u"].numpy(), u, 1e-9)
    r = np.linalg.solve(A, y - Cc @ u)
    check("r = A^-1 (y - f*) == (A + CC^T)^-1 y", st["r"].numpy(), np.linalg.solve(A + Cc @ Cc.T, y), 1e-9)

    # ---------------- joint objective and its stationarity (step 2 and (S11) at zero fluctuations)
    n = N1 - m
    Jd = (logN(y, A + Cc @ Cc.T) - logN(y, A)) - 0.5 * l0 * (W ** 2).sum() + logc(n) + 0.5 * n * math.log(Q) - 0.5 * N1 * Q \
        - 0.5 * (np.linalg.slogdet(A)[1] + y @ np.linalg.solve(A, y))
    check("J(W, Q) dense", gp._joint_objective(_t(W), _t(math.log(Q)), n).item(), Jd, 1e-8)
    Wr, Qr, Jr = gp._relax_joint(W, Q, n)
    x = torch.tensor(np.concatenate([Wr.ravel(), [math.log(Qr)]]), requires_grad=True)
    g, = torch.autograd.grad(gp._joint_objective(x[:-1].reshape(m, N0), x[-1], n), x)
    check("joint relaxation: gradient of J at the solution" + (" (relu: kinks, loose)" if act == "relu" else ""),
          g.abs().max().item(), 0.0, 1e-4 if act == "erf" else 2.0)
    check("joint relaxation increases J", min(Jr, Jd), Jd, 1e-12)
    hq = 1e-5
    dR = (gp.reward(Wr, Qr + hq) - gp.reward(Wr, Qr - hq)) / (2 * hq)
    A = T * np.eye(P) + Qr * K / l1
    a = np.linalg.solve(A, y)
    check("saddle (S11): (N1-m)/(N1 Q) = 1 + [Tr(A^-1 K/l1) - a^T K/l1 a]/N1 - (2/N1) dR/dQ", (N1 - m) / (N1 * Qr),
          1 + (np.trace(np.linalg.solve(A, K / l1)) - a @ (K / l1) @ a) / N1 - 2 * dR / N1, 1e-5 if act == "erf" else 2e-3)
    # Hebbian rule ((S16), (S18) without the average): l0 w_a = grad_w R_m at the zero-fluctuation solution
    Wg = torch.tensor(Wr, requires_grad=True)
    gR, = torch.autograd.grad(gp._Rm(gp._Chat(Wg)[None], gp._D(Qr))[0][0], Wg)
    check("zero-fluctuation solution: l0 W = grad_W R_m" + (" (relu: kinks, loose)" if act == "relu" else ""),
          l0 * Wr, gR.numpy(), 1e-4 if act == "erf" else 2.0)

    # ---------------- clipped-curvature closure (Eq. 5, S19, S21)
    W0, Q0 = Wr, Qr
    st = gp._zero_fluct_state(W0, Q0)
    A = T * np.eye(P) + Q0 * K / l1
    Ainv = np.linalg.inv(A)
    H = X @ W0.T / math.sqrt(N0)
    Phi = sig(H)
    Cc = Phi * cN
    u = st["u"].numpy()
    r = Ainv @ (y - Cc @ u)
    gp.S = 400000
    Ws, KL, info = gp._closure_clip(W0, Q0, st)
    KLd = 0.0
    for a_ in range(m):
        S_ = np.diag(dsig(H[:, a_]))
        Lam = u[a_] ** 2 / (l1 * N1) * S_ @ Ainv @ S_ + np.diag(np.clip(-cN * u[a_] * d2sig(H[:, a_]) * r, 0, None))
        Pi = l0 * np.eye(N0) + X.T @ Lam @ X / N0
        Sig = np.linalg.inv(Pi)
        KLd += 0.5 * (l0 * np.trace(Sig) + l0 * W0[a_] @ W0[a_] - N0 - np.linalg.slogdet(l0 * Sig)[1])
        check(f"clip: samples of unit {a_} have mean w0", Ws[a_].mean(0), W0[a_], 1e-10)
        check(f"clip: sample covariance of unit {a_} == (l0 + X^T Lambda X / N0)^-1", np.cov(Ws[a_].T, bias=True), Sig, 0.02 * np.abs(Sig).max())
    check("clip: sum_a KL(q_a || mu0) (S17)", KL, KLd, 1e-8)
    # exact Hessian of R_1 in h-space for one unit (S20): the two leading terms + a rank-2 remainder
    w1 = W0[0]
    h1 = torch.tensor(X @ w1 / math.sqrt(N0), requires_grad=True)
    At = _t(Ainv)

    def R1h(h):
        phi = gp.sigma(h) * cN
        bb = phi @ At @ _t(y)
        MM = phi @ At @ phi
        return 0.5 * bb * bb / (1 + MM) - 0.5 * torch.log1p(MM)
    Hess = torch.autograd.functional.hessian(R1h, h1).numpy()
    phi1 = sig(h1.detach().numpy())
    M1 = cN ** 2 * phi1 @ Ainv @ phi1
    vs = 1 / (1 + M1)
    u1 = vs * cN * phi1 @ Ainv @ y
    r1 = Ainv @ (y - cN * u1 * phi1)
    g1 = cN * u1 * r1 - cN ** 2 * vs * Ainv @ phi1
    S1 = np.diag(dsig(h1.detach().numpy()))
    lead = (u1 ** 2 + vs) / (l1 * N1) * S1 @ Ainv @ S1 - np.diag(d2sig(h1.detach().numpy()) * g1)
    sv = np.linalg.svd(-Hess - lead, compute_uv=False)
    check("(S20): -Hess_h R_1 - [(u^2+s) S A^-1 S/(l1 N1) - diag(sigma'' g)] has rank <= 2", sv[2] / max(sv[0], 1e-300), 0.0, 1e-8)
    gp.S = 8

    # ---------------- (rho, kappa) closure (the two-scalar family of the SM)
    c_, V_ = gp._input_eig()
    xi = rng.standard_normal((40000, N0))
    Wa, KLa = gp._rk_unit(W0[0], 0.8, 3.0, xi)
    Sig = np.linalg.inv(l0 * np.eye(N0) + 3.0 * X.T @ X / N0)
    check("rk: sample covariance == (l0 + kappa X^T X / N0)^-1", np.cov(Wa.T, bias=True), Sig, 0.03 * np.abs(Sig).max())
    check("rk: KL == dense KL (S17)", KLa, 0.5 * (l0 * np.trace(Sig) + l0 * 0.64 * W0[0] @ W0[0] - N0 - np.linalg.slogdet(l0 * Sig)[1]), 1e-8)

    # ---------------- sector evaluation: L_m, per-sector saddle, predictor (S13)
    for kind in ("clip", "rk"):
        sec = gp._evaluate_sector(kind, W0, Q0, st, n)
        Ws, Qm = sec["Ws"], sec["Q"]
        S = Ws.shape[1]

        def Lm(Qx):
            Ax = T * np.eye(P) + Qx * K / l1
            Rs = []
            for s in range(S):
                Cs = sig(X @ Ws[:, s, :].T / math.sqrt(N0)) * cN
                Rs.append(logN(y, Ax + Cs @ Cs.T) - logN(y, Ax))
            return np.mean(Rs) - sec["KL"]
        check(f"[{kind}] L_m = <R_m>_q - KL (dense, sample by sample)", sec["L"], Lm(Qm), 1e-7)
        E = lambda Qx: gp.bulk(Qx, n) + Lm(Qx)
        check(f"[{kind}] E_m = bulk + L_m", sec["E"], E(Qm), 1e-7)
        check(f"[{kind}] per-sector saddle: dE_m/dQ = 0 at Q_m", (E(Qm * 1.001) - E(Qm / 1.001)) / (Qm * 0.002), 0.0, 2e-3)
        check(f"[{kind}] Q_m is a maximum of E_m", max(E(Qm), E(Qm * 1.05), E(Qm / 1.05)), E(Qm), 1e-12)
        Am = T * np.eye(P) + Qm * K / l1
        check(f"[{kind}] bulk readouts of the sector: sigma_v^2 = Q_m - 1/(1 + tr(A^-1 K)/(l1 N1)) at Q_m", sec["bulk"]["sigma_v2"],
              Qm - 1 / (1 + np.trace(np.linalg.solve(Am, K)) / (l1 * N1)), 1e-10)
        # dense GP conditional with the two-fluid kernel K_R, sample by sample, test and train points
        A = T * np.eye(P) + Qm * K / l1
        C0 = (Xt * Xt).sum(1) / (l0 * N0)
        K0 = gp.kernel(C0, C0, C0)
        K0X = gp.kernel(C0[:, None], Xt @ X.T / (l0 * N0), dg[None, :])
        for which, Xs, Kss, Ksx in (("test", Xt, K0, K0X), ("train", X, np.diag(K), K)):
            Gs, vs_ = [], []
            for s in range(S):
                Cs = sig(X @ Ws[:, s, :].T / math.sqrt(N0)) * cN
                c0 = sig(Xs @ Ws[:, s, :].T / math.sqrt(N0)) * cN
                KR = Qm * K / l1 + Cs @ Cs.T
                kap = Qm * Ksx / l1 + c0 @ Cs.T
                k00 = Qm * Kss / l1 + (c0 * c0).sum(1)
                Gs.append(kap @ np.linalg.solve(T * np.eye(P) + KR, y))
                vs_.append(k00 - np.einsum("ip,pi->i", kap, np.linalg.solve(T * np.eye(P) + KR, kap.T)))
            Gs, vs_ = np.array(Gs), np.array(vs_)
            G, v = sec["pred_" + which]
            check(f"[{kind}] predictor mean on the {which} points (S13)", G, Gs.mean(0), 1e-8)
            check(f"[{kind}] predictor variance on the {which} points: <sigma^2> + Var(Gamma)", v, vs_.mean(0) + Gs.var(0), 1e-8)

    # ---------------- KR predictor (m = 0) against the deepbays formulas
    G0, v0 = gp._predict(QKR, None, None, "test")
    A = QKR / l1 * K + T * np.eye(P)
    rK0X = QKR / l1 * K0X
    check("m = 0 predictor == deepbays FC_1HL.predict", G0, rK0X @ np.linalg.solve(A, y), 1e-9)
    check("m = 0 variance  == deepbays FC_1HL.averageLoss", v0, QKR / l1 * K0 - np.sum(rK0X @ np.linalg.inv(A) * rK0X, axis=1), 1e-9)
    G0, v0 = gp._predict(QKR, None, None, "train")
    rK = QKR / l1 * K
    check("m = 0 predictor on the training set", G0, rK @ np.linalg.solve(A, y), 1e-9)
    check("m = 0 variance on the training set", v0, np.diag(rK) - np.sum(rK @ np.linalg.inv(A) * rK, axis=1), 1e-9)

    # ---------------- infinite width: GP with the NNGP kernel K / l1 (Q = 1), available before optimize()
    Aiw = K / l1 + T * np.eye(P)
    Giw = gp.predict(Xt, sector="iw")
    check("infinite width: predictor == K0X/l1 (K/l1 + T)^-1 y", Giw, K0X / l1 @ np.linalg.solve(Aiw, y), 1e-9)
    check("infinite width: variance == K0/l1 - K0X/l1 (K/l1 + T)^-1 KX0/l1", gp.predVar,
          K0 / l1 - np.sum(K0X / l1 @ np.linalg.inv(Aiw) * (K0X / l1), axis=1), 1e-9)
    Giw = gp.predict(X, sector="iw")
    check("infinite width on the training set", [Giw, gp.predVar],
          [K / l1 @ np.linalg.solve(Aiw, y), np.diag(K) / l1 - np.sum(K / l1 @ np.linalg.inv(Aiw) * (K / l1), axis=1)], 1e-9)

    # ---------------- counting
    Fr = sig(X @ np.stack([np.eye(N0)[0], np.eye(N0)[1], np.eye(N0)[2]], 1) * 2.0)      # three different features
    Cx = _t(np.stack([Fr[:, 0], Fr[:, 0] * 1.3 + 1e-3 * Fr[:, 1], Fr[:, 2]], 1))
    lc, sizes = gp._log_assignments(Cx)
    ref = gammaln(N1 + 1) - gammaln(N1 - 3 + 1) - math.log(2) + (3 * math.log(2) if act == "erf" else 0.0)
    check("assignments: N1!/[(N1-m)! prod k_c!] (x 2^m if odd), two copies + one", lc, ref, 1e-9)

# ---------------- variational bound on a 2-dimensional problem: L_1 <= log Z_1 (exact, grid)
print("\n================ exact one-unit sector on a grid (N0 = 2) ================")
for act, l0, wt, amp in (("erf", 0.02, [8.0, -4.0], 1.0), ("relu", 0.2, [3.0, -1.5], 3.0)):
    rng = np.random.default_rng(1)
    P, N0, N1, T, l1 = 300, 2, 20, 0.01, 1.0
    X = rng.standard_normal((P, N0))
    sig = np_act(act)[0]
    y = amp * sig(X @ np.array(wt) / math.sqrt(N0)) + 0.05 * rng.standard_normal(P)
    y = y - (y.mean() if act == "relu" else 0.0)
    gp = FC_1HL_2FKR(N1, T, l0, l1, act=act, closure=["clip", "rk"], nSamples=512, maxM=1, verbose=False, seed=1)
    gp.preprocess(X, y)
    gp.optimize()
    grid = np.linspace(-40, 40, 801)
    W1, W2 = np.meshgrid(grid, grid, indexing="ij")
    Wg = _t(np.stack([W1.ravel(), W2.ravel()], 1))
    logprior = (-0.5 * l0 * (Wg ** 2).sum(1) + math.log(l0 / (2 * math.pi))).numpy()

    def logZ1(Q):                                        # exact log int dmu0(w) e^{R_1(w; Q)} (grid, in chunks)
        D = gp._D(Q)
        R = []
        with torch.no_grad():
            for i0 in range(0, len(Wg), 50000):
                Cg = gp.Ud_t @ (gp.sigma(gp.X_t @ Wg[i0:i0 + 50000].T / gp.sqrtN0) * gp.cN)     # (P, chunk)
                b = (Cg * (gp.y_t / D)[:, None]).sum(0)
                M = (Cg ** 2 / D[:, None]).sum(0)
                R.append((0.5 * b * b / (1 + M) - 0.5 * torch.log1p(M)).numpy())
        z = np.concatenate(R) + logprior
        return float(np.log(np.exp(z - z.max()).sum()) + z.max() + 2 * math.log(grid[1] - grid[0]))
    if len(gp.sectors) < 2:
        print(f"FAIL [{act}] no condensed sector found on the toy problem")
        fails.append(f"toy {act}")
        continue
    sp = gp.readout_spectrum(1)
    from scipy.stats import norm
    check(f"[{act}] readout spectrum: 1 condensed readout above thr, N1 - 1 bulk order statistics of N(0, sigma_v^2)",
          [len(sp["condensed"]), len(sp["bulk"]), float(sp["condensed"][0] > gp.thr), sp["bulk"][0], float(np.all(np.diff(sp["bulk"]) < 0))],
          [1, N1 - 1, 1.0, sp["sigma_v"] * norm.ppf(1 - 0.5 / (2 * (N1 - 1))), 1.0], 1e-12)
    for kind in ("clip", "rk"):
        s = gp.sectors[1][kind]
        exact = logZ1(s["Q"])
        half = exact - (math.log(2.0) if act == "erf" else 0.0)     # one of the two mirror basins of an odd unit
        print(f"     [{act}, {kind}] Q_1 = {s['Q']:.4f} (KR {gp.optQ_KR:.4f}), L_1 = {s['L']:.3f}, exact log Z_1 = {exact:.3f}, "
              f"gap to one basin = {half - s['L']:.3f} nats")
        check(f"[{act}, {kind}] variational bound L_1 <= log Z_1 (one basin)", min(s["L"], half + 0.5), s["L"], 1e-12)
        if act == "erf":     # (relu in 2 dimensions: P kink lines through the origin, the landscape is a comb of narrow
            #                      wedges and the exact integral is dominated by other wedges: only the bound is tested)
            check(f"[{act}, {kind}] variational gap below 5% of log Z_1", (half - s["L"]) / abs(half), 0.0, 0.05)

# ---------------- backward moves: a solution with fewer units found along the way replaces the one of its sector
print("\n================ backward moves (single-index teacher, erf) ================")
rng = np.random.default_rng(5)
P, N0, N1, T = 600, 30, 400, 0.02
wstar = rng.standard_normal(N0)
wstar /= np.linalg.norm(wstar)
X = rng.standard_normal((P, N0))
y = sp_erf(X @ wstar)


def new_gp():
    g = FC_1HL_2FKR(N1, T, act="erf", maxM=3, nSamples=16, verbose=False)
    g.preprocess(X, y)
    return g


def F_of(g, W, Q, k):
    st = g._zero_fluct_state(W, Q)
    sr = g._evaluate_sector("clip", W, Q, st, g.N1 - k, predict=False)
    return g._log_assignments(st["C0"])[0] + sr["E"] - g.sectors[0]["clip"]["E"]


gp = new_gp()
gp.optimize()
Fref = gp.F.copy()
print(f"     F = {np.round(Fref, 3)}")
worst = -np.inf
for m in range(2, len(gp.sectors)):                       # at the end no sector can be improved by removing one unit
    for a_ in range(m):
        r = gp._reduced_solution(gp.sectors[m]["W0"], gp.sectors[m]["Q0"], [c for c in range(m) if c != a_], "test")
        if r is not None:
            worst = max(worst, F_of(gp, r["W0"], r["Q0"], m - 1) - gp.F[m - 1])
check("no solution with one unit removed beats the sector below by more than backTol", min(worst, gp.backTol), worst, 1e-12)
# the search of the first sector is replaced by a bad one: the right solution comes back from the second sector
gp2 = new_gp()
real, state = gp2._directions, {}


def bad_first_sector(W_old, Q_old, m, extra=True):
    out = real(W_old, Q_old, m, extra=extra)
    if m == 1 and "done" not in state:
        state["done"] = True
        out = [dict(o, W0=0.6 * o["W0"], J=o["J"] - 50.0) for o in out[:1]]          # not a maximum: a worse F
    return out


gp2._directions = bad_first_sector
gp2.optimize()
check("a first sector started from a bad solution is repaired by a backward move: F(1) and J of the sectors 1, 2 of the plain run",
      [gp2.F[1], gp2.sectors[1]["J"], gp2.sectors[2]["J"]], [Fref[1], gp.sectors[1]["J"], gp.sectors[2]["J"]], 1e-5 * abs(Fref[1]))
gp3 = new_gp()
gp3.backward = False
real3, state3 = gp3._directions, {}


def bad_first_sector3(W_old, Q_old, m, extra=True):
    out = real3(W_old, Q_old, m, extra=extra)
    if m == 1 and "done" not in state3:
        state3["done"] = True
        out = [dict(o, W0=0.6 * o["W0"], J=o["J"] - 50.0) for o in out[:1]]
    return out


gp3._directions = bad_first_sector3
gp3.optimize()
check("(without backward moves the bad first sector stays: F(1) lower)", float(gp3.F[1] < Fref[1] - 1.0), 1.0, 1e-12)

print("\n" + ("ALL COMPONENT TESTS PASSED" if not fails else f"FAILED: {fails}"))
