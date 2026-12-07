"""
theory_2FKR.py -- two-fluid kernel renormalization (2F-KR) at fixed data for a Bayesian one-hidden-layer network,

    f(x) = N1^-1/2 sum_i v_i sigma(w_i . x / sqrt(N0)),   w_i ~ N(0, 1/l0),  v_i ~ N(0, 1/l1),  likelihood variance T,

after "Two-Fluid Kernel Renormalization: Feature Learning as Condensation of Hidden Units in Bayesian Networks",
Letter and Supplemental Material of 2026-12-01 (equations "Eq. (n)" are those of the Letter, "(Sn)" those of the
Supplemental Material; fixed data only, no data average).  The class follows the interface of
deepbays.rkgp.FC_1HL (preprocess / optimize / predict / averageLoss):

    gp = FC_1HL_2FKR(N1, T, l0, l1, act)
    gp.preprocess(Xtrain, Ytrain)          # NNGP kernel K = U diag(k) U^T and labels in its eigenbasis
    gp.computeTestsetKernels(Xtest)        # optional, before optimize(): test predictions of every sector for free
    gp.optimize(Q0=1.)                     # KR saddle (m = 0), then the sectors m = 1, 2, ... and the occupation m*
    Ypred = gp.predict(Xtest)              # 2F-KR predictor (sectors weighted with e^F(m)); sector=m, "mStar", "kr",
                                           # or "iw": the infinite-width (NNGP) predictor, Q = 1 (also before optimize)
    mse, bias, var = gp.averageLoss(Ytest)
    gp.readout_spectrum()                  # readouts of the two fluids: condensed |u_a| and bulk sigma_v (S15)

The theory
----------
Z = sum_m binom(N1, m) Z_m (Eq. 1, S6): m condensed units treated exactly, N1 - m normal units treated with KR.
With A(Q) = T 1 + Q K / l1 (diagonal in the eigenbasis of K, D_i = T + Q k_i / l1):

  KR        S_KR(Q) = Q - log Q + [log det A + y^T A^-1 y] / N1                                             (Eq. 2)
  bulk      log gamma_n(Q) - 1/2 [log det A + y^T A^-1 y],  n = N1 - m normal units,
            log gamma_n(Q) = log c_n + n/2 log Q - N1 Q / 2,   c_n = (N1/2)^(n/2) / Gamma(n/2)             (S7), (S9)
            i.e. Z_m ~ c_m int dQ e^{-N1/2 S_KR^(N1-m)(Q)} Z_m(Q) with S_KR^(N1-m) = S_KR + (m/N1) log Q.  The factor 1/Q
            of the Gamma density (S7) is O(1/N1) in S_KR and is dropped, as in Eq. (2), (3) and (S11).
  reward    R_m(W; Q) = 1/2 b^T (1 + M)^-1 b - 1/2 log det(1 + M),                                     (Eq. 3), (S8)
            b_c = phi_c^T A^-1 y / sqrt(l1 N1),  M_cd = phi_c^T A^-1 phi_d / (l1 N1),  phi_c = sigma(X w_c / sqrt(N0))
  sector    E_m(Q) = bulk(Q; N1 - m) + log Z_m(Q),   Z_m = int prod_c dmu0(w_c) e^{R_m}                      (S10)
  F(m)      = log(number of assignments) + E_m(Q_m) - E_0(Q_0),   m* = argmax_m F(m),  pi_m ~ e^F(m)         (S12)
  bulk readouts of the sector m:  vbar_i sqrt(l1) ~ N(0, sigma_v^2),  sigma_v^2 = Q_m - 1/(1 + M),
            M = tr(A^-1 K) / (l1 N1) at Q_m;  thermal variance 1/(1 + M)                               (S15)

Algorithm ("The closure and its algorithm" of the Supplemental Material)
  1. KR: Q_0 minimises S_KR(Q); F(0) = 0.
  2. Directions (zero-fluctuation solution W0): for m = 1, 2, ... maximise  R_m(W; Q) - l0/2 |W|^2 + bulk(Q; N1 - m)
     over W (m x N0) and Q, from the solution with m - 1 units plus one new unit.  KR is locally stable (with a
     smooth activation a new unit started at the prior scale relaxes back to the prior) and the condensed branch
     lives at a depleted Q.  Starts of the new unit, at fixed old units and together with Q:
       - an annealed tilt beta on its reward (beta = 8 -> 4 -> 2 -> 1) from the Hebbian direction
         X^T A^-1 (y - f*) of the current residual, and from nRandom random directions;
       - the Hebbian direction at four norms, and a copy of each unit already present;
       - nDirect random directions at the prior scale without tilt (a short relaxation of all of them, the best
         quarter to the end), then nHop restarts around the best candidate found so far (w -> 0.8 w + 0.6 |w| xi,
         accepted when the objective increases).  For relu the objective is piecewise smooth and has many
         maxima of different height (units active on different subsets of the examples): the annealed and
         the Hebbian starts reach the low ones, one random start in eight reaches the highest group, and the
         restarts then climb inside that group.  With erf these starts relax to the prior at once.
     The nJoint best distinct candidates are relaxed jointly with all the units, together with the nJoint best
     ones among the starts of the paper.  The sector m is built in this way from the best solution of the sector
     m - 1 and from the next ones within 30 nats of its F (nParents = 2 in all): the best solution with m units is
     not always the best one with m - 1 units plus a new one.  In addition the line of the paper (the solutions
     obtained from KR with the starts of the paper only, sector after sector) is always continued, so that every
     sector is at least as good as with the search of the paper.
     Backward moves: a joint relaxation in which some units return to the prior, or the solution of a sector
     without one of its units, gives a solution with fewer units.  If its F is larger than the one of its own
     sector (by backTol = 5 nats) that sector is replaced and the search goes back to it.  Needed when the
     dominant m-unit solution is separated by a barrier from the one the starts reach: on Fashion-MNIST 5 vs 9
     a single saturated unit that classifies the training set (|w|^2 ~ N0) is reached only through the search
     of a second unit next to a weaker one, which then returns to the prior.
     A solution is discarded if one of its units is not condensed: back to the prior, |w_a|^2 < 1e-3 N0 / l0, or with a readout inside the
     prior, |u_a| < thr = 3 prior standard deviations (the definition of a condensed unit of the paper; checked at
     zero fluctuations and again on the mean readouts under q of step 3).  Without the second rule the weak
     stationary points of relu (|u| ~ 0.2) are counted as condensed units and collect log N1 each.
     The search stops at the first sector without a condensed solution.
  3. Fluctuations: independent Gaussians q_a = N(wbar_a, Sigma_a), log Z_m >= L_m = <R_m>_q - sum_a KL(q_a || mu0)
     (S17), Sigma_a^-1 = l0 1 + X^T Lambda_a X / N0 (S19), with the clipped-curvature closure of the paper (S21, no
     free parameter):  wbar_a = w0_a,  Lambda_a = u_a^2 S_a A^-1 S_a / (l1 N1) + diag[ -c_N u_a sigma''(h_a) r ]_+ ,
     S_a = diag sigma'(h_a), r = A^-1 (y - f*), c_N = 1/sqrt(l1 N1), u = (1 + M)^-1 b.
     <R_m>_q is a Monte Carlo average over nSamples joint samples (common random numbers, antithetic pairs).
  4. Bulk: at fixed q, Q_m maximises bulk(Q; N1 - m) + L_m(Q)  (per-sector saddle, S11).
  5. Occupation: F(m) with log Z_m -> L_m; assignments N1! / [(N1 - m)! prod_c k_c!] (k_c units in the same basin:
     features with |cos| > 0.9), times 2^m for an odd activation.  Steps 3-4 are evaluated on every solution of
     step 2 and the one with the largest F (the best variational bound) is the sector; m* = argmax_m F(m).
  Predictor (S13): GP with the two-fluid kernel K_R = Q_m K / l1 + sum_c phi_c phi_c^T / (l1 N1), averaged over the
  samples of q:  <eps> = (y0 - <Gamma>)^2 + <sigma^2> + Var(Gamma)   (bias + variance); losses of the theory =
  average over the sectors with weights e^F(m); the sectors m* +- 1 give the band of Fig. 2.

Tighter bounds (options, default off = the paper)
  bound="iw": with w_s = e^{R_m(W_s; Q)} mu0(W_s) / q(W_s) on the S samples of q (antithetic, each marginally ~ q),
      log Z_m(Q) >= E[ log (1/S) sum_s w_s ] >= L_m(Q) = <log w>_q,
      log mu0(W) - log q(W) = sum_a [N0/2 log l0 - l0 |w_a|^2 / 2 - 1/2 log det Sigma_a^-1 + 1/2 |xi_a|^2]   (w_a = wbar_a + xi_a L_a^-T).
      The importance-weighted bound replaces L_m in step 4 (Q_m and E_m) and therefore in F(m) everywhere; the predictor
      keeps the unweighted samples of q.  The sector dicts also carry L_elbo, L_iw, sd_logw and the effective sample
      size ess of the weights at Q_m, whatever the option.
  basinSum=True: a mixture of Gaussians q = sum_k pi_k q_k on distinct basins (disjoint supports) gives
      log Z_m >= max_pi [sum_k pi_k L_k + H(pi)] = log sum_k e^{L_k},  pi_k ~ e^{L_k}:
      F(m) = log sum_k e^{F_k} over the distinct condensed solutions k of the sector (F_k includes its own counting),
      and the predictor of the sector is their mixture with weights pi_k.  Two solutions are one basin when their units
      can be matched one to one with feature |cos| > cosCopy (relabelings and sign flips are already in the counting).
      The solution with the largest F_k represents the sector (directions, parents, readouts); backward moves compare
      the F of a solution with fewer units with the summed F of its sector.

Everything is computed on the given dataset in the eigenbasis of K.  Cost: one P x P eigendecomposition, then
O(P^2 m) per evaluation of R_m.  Double precision throughout.
"""
import math
import time

import numpy as np
import scipy.linalg as sla
import torch
from scipy.optimize import brentq, linear_sum_assignment, minimize, minimize_scalar
from scipy.special import gammaln, logsumexp

import kernels

DT = torch.float64
VERSION = "2026-12-01c"          # saved with every point by main.py.  c = backward moves (a solution with fewer units
                                 # found while working on a sector replaces the one of its sector).  b = sector normalisation c_m, random direct starts
                                 # and restarts of the new unit, two parent solutions per sector + the line of the
                                 # starts of the paper, early stop of the stalled relaxations of relu, bulk readouts
                                 # 2026-12-03: the (rho, kappa) closure and the s scan were removed; the results of the closure of the
                                 # paper are unchanged, so the version (and the points already computed) stay the same.
CLOSURE = "clip"                 # key of the closure in the sector dicts and in the saved points: the clipped-curvature closure (S21)


class _Stalled(Exception):
    pass


def _t(a):
    return torch.as_tensor(np.asarray(a), dtype=DT)


class FC_1HL_2FKR():
    def __init__(self,
                 N1: int,
                 T: float,
                 l0: float = 1.0,
                 l1: float = 1.0,
                 act: str = "erf",
                 maxM: int = 12,            # largest number of condensed units explored
                 patience: int = 2,         # stop after this many sectors in a row with F(m) below the best one
                 nSamples: int = 96,        # joint samples of q for <R_m>_q and for the predictor (even: antithetic)
                 nJoint: int = 3,           # candidates of the new unit relaxed jointly with the others (best F is kept)
                 nParents: int = 2,         # solutions of the sector m - 1 from which the sector m is built: the best one
                 parentWindow: float = 30., # and the others within parentWindow nats of its F (the best solution with
                                            # m units is not always the best one with m - 1 units plus one)
                 nRandom: int = 2,          # random (prior) starts of the annealed search of the new unit
                 nDirect: int = 32,         # random (prior) starts of the new unit without tilt (the ones that matter for
                                            # relu): screenIter iterations each, the best quarter is relaxed to the end
                 nHop: int = 12, hopSize: float = 0.6,   # then nHop restarts around the best candidate found so far:
                                                         # w -> sqrt(1 - t^2) w + t |w| xi, t = hopSize (cos = 0.8)
                 hebbNorms=(0.5, 1.0, 2.0, 4.0),   # norms of the Hebbian start, in units of the prior norm sqrt(N0/l0)
                 annealNorms=(1.0, 0.25),          # norms of the annealed Hebbian starts (same units)
                 betas=(8.0, 4.0, 2.0, 1.0),       # annealing schedule of the new unit (must end with 1)
                 collapseTol: float = 1e-3,        # unit back to the prior: l0 |w|^2 / N0 < collapseTol, or
                 thr: float = 3.0,                 # readout |u_a| < thr prior standard deviations (as in hmc-code)
                 cosCopy: float = 0.9,             # units with feature |cos| above this are copies in one basin
                 backward: bool = True,     # backward moves: a solution with fewer units found while working on a sector
                 backTol: float = 5.0,      # (units that return to the prior, or one unit removed) replaces the solution
                 maxBack: int = 20,         # of its own sector when its F is larger by backTol nats; at most maxBack times.
                                            # 5 nats: above the Monte Carlo error of F (1-3 nats with 96 samples) and above
                                            # the spread of the nearly degenerate maxima (about 1 nat on MNIST 4 vs 9)
                 maxIter: int = 500,        # L-BFGS iterations of a joint relaxation
                 screenIter: int = 80,
                 stallWindow: int = 30, stallTol: float = 1e-3,   # relu: a relaxation stops when it gains less than
                                                                  # stallTol nats in stallWindow iterations (kinks)
                 seed: int = 0,
                 bound: str = "elbo",       # lower bound on log Z_m used for F(m) (see "Tighter bounds" in the docstring):
                                            # "elbo" = L_m of (S17) (the paper), "iw" = importance-weighted bound on the
                                            # same samples, log (1/S) sum_s w_s, w_s = e^{R_m(W_s)} mu0(W_s) / q(W_s)
                 basinSum: bool = False,    # F of a sector = log sum_k e^{F_k} over its distinct condensed solutions
                                            # (mixture of their Gaussians) instead of the largest F_k; predictor of the
                                            # sector = their mixture with weights e^{F_k}
                 verbose: bool = True):
        assert bound in ("elbo", "iw"), "bound must be 'elbo' or 'iw'"
        self.bound, self.basinSum = str(bound), bool(basinSum)
        self.N1, self.l0, self.l1, self.T = int(N1), float(l0), float(l1), float(T)
        self.act = act
        self.kernel = kernels.get_kernel(act)
        self.sigma, self.dsigma, self.d2sigma, self.odd = kernels.get_activation(act)
        self.kinked = act == "relu"                      # piecewise-smooth objective: relaxations stop when they stall
        self.closure = CLOSURE                           # the clipped-curvature closure of the paper (S21)
        self.maxM, self.patience = int(maxM), int(patience)
        self.S = int(nSamples) + int(nSamples) % 2
        self.nJoint, self.nRandom, self.nDirect = int(nJoint), int(nRandom), int(nDirect)
        self.nHop, self.hopSize = int(nHop), float(hopSize)
        self.nParents, self.parentWindow = max(1, int(nParents)), float(parentWindow)
        self.hebbNorms, self.annealNorms, self.betas = tuple(hebbNorms), tuple(annealNorms), tuple(betas)
        assert self.betas[-1] == 1.0, "the annealing schedule must end with beta = 1"
        self.collapseTol, self.thr, self.cosCopy = float(collapseTol), float(thr), float(cosCopy)
        self.maxIter = int(maxIter)
        self.backward, self.backTol, self.maxBack = bool(backward), float(backTol), int(maxBack)
        self.stallWindow, self.stallTol, self.screenIter = int(stallWindow), float(stallTol), int(screenIter)
        self.seed = int(seed)
        self.verbose = verbose
        self.test = None
        self.optQ = None

    # Messages.  Kinds: 'detail' (every start, relaxation and closure of the search), 'info' (kernel, a search that
    # stops), 'summary' (one line for a sector, which the detail lines give in full) and 'important' (a backward
    # move).  self.report(msg, kind), when set (main.py does: few lines on the terminal, all in a file), receives
    # them; otherwise detail, info and important are printed if verbose.
    report = None

    def _emit(self, msg, kind):
        if self.report is not None:
            self.report(msg, kind)
        elif self.verbose:
            print(msg, flush=True)

    def _print(self, *a):
        self._emit(" ".join(str(x) for x in a), "detail")

    def _info(self, msg, kind="info", twin=False):
        """twin: the same fact is also in a 'detail' line, so without a report function it is not printed twice."""
        if self.report is not None:
            self.report(msg, "summary" if twin else kind)
        elif not twin:
            self._emit(msg, kind)

    # --------------------------------------------------------------------------------------------------------
    # data: NNGP kernel, its eigenbasis, test kernels
    # --------------------------------------------------------------------------------------------------------
    def preprocess(self, Xtrain, Ytrain):
        X = np.ascontiguousarray(np.asarray(Xtrain, dtype=np.float64))
        self.P, self.N0 = X.shape
        self.Xtrain = X
        self.Ytrain = np.asarray(Ytrain, dtype=np.float64).reshape(-1)
        self.corrNorm = 1 / (self.N0 * self.l0)
        t0 = time.time()
        C = np.dot(X, X.T) * self.corrNorm
        self.CX = C.diagonal().copy()
        K = kernels.computeKmatrix_inplace(C, self.kernel)                  # C is overwritten by K
        eigvalK, eigvecK = sla.eigh(K, overwrite_a=True, check_finite=False)
        del C, K
        self.eigvalK = np.clip(eigvalK, 0.0, None)
        self.Udag = np.ascontiguousarray(eigvecK.T)                          # U^T (rows = eigenvectors)
        del eigvecK
        self.yT = self.Udag @ self.Ytrain                                    # labels in the eigenbasis
        self._info(f" kernel + eigendecomposition ({self.P} x {self.P}) in {time.time() - t0:.1f}s")
        # torch views (no copies)
        self.X_t, self.Ud_t = torch.from_numpy(self.Xtrain), torch.from_numpy(self.Udag)   # Ud_t = U^T
        self.k_t, self.y_t = torch.from_numpy(self.eigvalK), torch.from_numpy(self.yT)
        self.sqrtN0 = math.sqrt(self.N0)
        self.cN = 1.0 / math.sqrt(self.l1 * self.N1)
        self.test = None
        self.sectors, self.F, self.optQ = None, None, None

    def setN1(self, N1):
        """Change the width without recomputing the kernel (the eigenbasis does not depend on N1)."""
        self.N1 = int(N1)
        self.cN = 1.0 / math.sqrt(self.l1 * self.N1)
        self.sectors, self.F, self.optQ = None, None, None

    def computeTestsetKernels(self, Xtest):
        Xt = np.ascontiguousarray(np.asarray(Xtest, dtype=np.float64))
        self.Ptest = len(Xt)
        C0 = np.einsum("ij,ij->i", Xt, Xt) * self.corrNorm
        C0X = np.dot(Xt, self.Xtrain.T) * self.corrNorm
        K0 = self.kernel(C0, C0, C0)
        K0X = self.kernel(C0[:, None], C0X, self.CX[None, :])
        self.test = dict(X=Xt, X_t=torch.from_numpy(Xt), K0=torch.from_numpy(np.ascontiguousarray(K0)),
                         K0X_hat=torch.from_numpy(K0X) @ self.Ud_t.T)        # (Ptest, P): K0X U

    # --------------------------------------------------------------------------------------------------------
    # bulk: KR
    # --------------------------------------------------------------------------------------------------------
    def effectiveAction(self, x):
        """KR action S_KR(Q) (deepbays.rkgp.FC_1HL.effectiveAction)."""
        A_diag = self.T + (x / self.l1) * self.eigvalK
        return (x - np.log(x)
                + (1 / self.N1) * np.sum(np.log(A_diag))
                + (1 / self.N1) * np.sum(self.yT ** 2 / A_diag))

    def logc(self, n):
        """log of the normalisation c_n = (N1/2)^(n/2) / Gamma(n/2) of the Gamma density gamma_n of (S7): it depends
        on the sector through n = N1 - m (S9).  log c_{N1-m} - log c_{N1} ~ -m (m + 2) / (4 N1)."""
        return 0.5 * n * math.log(0.5 * self.N1) - float(gammaln(0.5 * n))

    def bulk(self, Q, n):
        """log gamma_n(Q) - 1/2 [log det A + y^T A^-1 y] with log gamma_n(Q) = log c_n + n/2 log Q - N1 Q / 2  (S7)-(S10).
        bulk(Q, N1) = log c_N1 - (N1/2) S_KR(Q)."""
        A_diag = self.T + (Q / self.l1) * self.eigvalK
        return (self.logc(n) + 0.5 * n * math.log(Q) - 0.5 * self.N1 * Q
                - 0.5 * (np.sum(np.log(A_diag)) + np.sum(self.yT ** 2 / A_diag)))

    def _bulk_t(self, logQ, n):
        Q = torch.exp(logQ)
        D = self.T + (Q / self.l1) * self.k_t
        return self.logc(n) + 0.5 * n * logQ - 0.5 * self.N1 * Q - 0.5 * (torch.log(D).sum() + (self.y_t ** 2 / D).sum()), D

    def _dS_KR(self, Q):
        """dS_KR/dQ = 1 - 1/Q + M - s^2  (zero at the KR saddle: 1/Q = 1 + M - s^2, the identity below S14)."""
        r = self.bulk_readouts(Q)
        return 1.0 - 1.0 / Q + r["M"] - r["s2"]

    def bulk_readouts(self, Q):
        """Readouts of a bulk unit at bulk renormalisation Q (S15), in units of the prior standard deviation:
        conditional means vbar_i sqrt(l1) ~ N(0, sigma_v^2) across the units, sigma_v^2 = Q - 1/(1 + M), thermal
        variance 1/(1 + M), with M = tr(A^-1 K) / (l1 N1) and s^2 = y^T A^-1 K A^-1 y / (l1 N1).  Their sum is Q."""
        D = self.T + (Q / self.l1) * self.eigvalK
        M = float(np.sum(self.eigvalK / D)) / (self.l1 * self.N1)
        s2 = float(np.sum(self.yT ** 2 * self.eigvalK / D ** 2)) / (self.l1 * self.N1)
        thermal = 1.0 / (1.0 + M)
        return dict(Q=float(Q), M=M, s2=s2, thermal=thermal, sigma_v2=Q - thermal, sigma_v=math.sqrt(max(Q - thermal, 0.0)))

    def kr_optimize(self, Q0=1.0):
        res = minimize_scalar(lambda lq: self.effectiveAction(math.exp(lq)), bracket=(math.log(Q0) - 0.5, math.log(Q0) + 0.5),
                              tol=1e-12)
        lq = res.x
        if not np.isfinite(lq) or abs(lq) > 25:
            res = minimize_scalar(lambda lq: self.effectiveAction(math.exp(lq)), bounds=(-25, 25), method="bounded",
                                  options=dict(xatol=1e-12))
            lq = res.x
        Q = float(math.exp(lq))
        try:                                             # the saddle to machine precision: root of dS_KR/dQ
            lo, hi = Q * (1 - 1e-4), Q * (1 + 1e-4)
            if self._dS_KR(lo) < 0.0 < self._dS_KR(hi):
                Q = float(brentq(self._dS_KR, lo, hi, xtol=1e-15, rtol=8.9e-16, maxiter=200))
        except (ValueError, RuntimeError):
            pass
        return Q

    def _solve_Q(self, cond, n, Qinit):
        """Per-sector saddle (S11): maximise bulk(Q; n) + cond(Q) over Q (cond = L_m at fixed q)."""
        f = lambda lq: -(self.bulk(math.exp(lq), n) + cond(math.exp(lq)))
        lq0 = math.log(Qinit)
        res = minimize_scalar(f, bounds=(lq0 - 6.0, lq0 + 6.0), method="bounded", options=dict(xatol=1e-10))
        return float(math.exp(res.x)), float(-res.fun)

    # --------------------------------------------------------------------------------------------------------
    # condensed sector: reward R_m
    # --------------------------------------------------------------------------------------------------------
    def _D(self, Q):
        return self.T + (Q / self.l1) * self.k_t

    def _Chat(self, W):
        """Columns C = phi / sqrt(l1 N1) of the units W (m, N0), in the eigenbasis of K: (P, m)."""
        phi = self.sigma(self.X_t @ W.T / self.sqrtN0)
        return (self.Ud_t @ phi) * self.cN

    def _Rm(self, CS, D):
        """R_m of Eq. (3) / (S8) for a batch of configurations: CS (S, P, m) rotated columns -> R (S,), b, M, u, chol."""
        b = torch.einsum("spm,p->sm", CS, self.y_t / D)
        M = CS.transpose(1, 2) @ (CS / D[None, :, None])
        L = torch.linalg.cholesky(torch.eye(M.shape[-1], dtype=DT) + M)
        u = torch.cholesky_solve(b[:, :, None], L)[:, :, 0]
        R = 0.5 * (b * u).sum(1) - torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(1)
        return R, b, M, u, L

    def reward(self, W, Q):
        """R_m(W; Q) for the units W (m, N0) (numpy or torch) -> float."""
        with torch.no_grad():
            return self._Rm(self._Chat(_t(W))[None], self._D(Q))[0].item()

    # --------------------------------------------------------------------------------------------------------
    # L-BFGS (scipy) on a torch objective
    # --------------------------------------------------------------------------------------------------------
    def _maximize(self, fun, x0, maxiter):
        """L-BFGS-B on a torch objective.  With relu it also stops when the best value has gained less than stallTol
        nats in the last stallWindow iterations: the objective is piecewise smooth and L-BFGS creeps along the
        kinks for hundreds of iterations without ever meeting the gradient tolerance."""
        best = [-np.inf, None]
        hist = []

        def negf(xn):
            x = torch.tensor(xn, dtype=DT, requires_grad=True)
            val = fun(x)
            g, = torch.autograd.grad(val, x)
            v = val.item()
            if v > best[0]:
                best[0], best[1] = v, np.array(xn, dtype=np.float64, copy=True)
            return -v, -g.numpy()

        def callback(xk):
            hist.append(best[0])
            if self.kinked and len(hist) > self.stallWindow and hist[-1] - hist[-1 - self.stallWindow] < self.stallTol:
                raise _Stalled
        try:
            res = minimize(negf, np.asarray(x0, dtype=np.float64), jac=True, method="L-BFGS-B", callback=callback,
                           options=dict(maxiter=maxiter, maxcor=20, ftol=1e-13, gtol=1e-7, maxfun=4 * maxiter))
            if best[1] is None or -res.fun >= best[0]:
                return res.x, -res.fun
        except _Stalled:
            pass
        return best[1], best[0]

    def _joint_objective(self, W, logQ, n):
        """J(W, Q) = R_m(W; Q) - l0/2 |W|^2 + bulk(Q; n)  (step 2 of the algorithm)."""
        bulk, D = self._bulk_t(logQ, n)
        R = self._Rm(self._Chat(W)[None], D)[0][0]
        return R - 0.5 * self.l0 * (W * W).sum() + bulk

    def _relax_joint(self, W_init, Q_init, n):
        m = W_init.shape[0]
        x0 = np.concatenate([np.asarray(W_init, dtype=np.float64).ravel(), [math.log(Q_init)]])
        fun = lambda x: self._joint_objective(x[:-1].reshape(m, self.N0), x[-1], n)
        x, J = self._maximize(fun, x0, self.maxIter)
        for _ in range(3):                               # restarts with a fresh L-BFGS memory (relu: kinks)
            x2, J2 = self._maximize(fun, x, self.maxIter)
            gain, x, J = J2 - J, x2, J2
            if gain < 1e-2:                              # nats
                break
        return x[:-1].reshape(m, self.N0).copy(), float(math.exp(x[-1])), float(J)

    # --------------------------------------------------------------------------------------------------------
    # step 2: directions of the sector m (zero-fluctuation solution)
    # --------------------------------------------------------------------------------------------------------
    PAPER_STARTS = ("anneal", "random", "hebb", "copy")      # the starts of the paper; "direct" and "hop" are the extra ones

    def _reduced_solution(self, W, Q, keep, tag):
        """The units `keep` of a configuration W, relaxed jointly in the sector len(keep): a solution of that
        sector, dict(W0, Q0, J, start, m), or None if one of its units is not condensed."""
        k = len(keep)
        if k == 0:
            return None
        Wr, Qr, Jr = self._relax_joint(np.asarray(W)[list(keep)], Q, self.N1 - k)
        norms = self.l0 * (Wr ** 2).sum(1) / self.N0
        u = np.abs(self._zero_fluct_state(Wr, Qr)["u"].numpy())
        if not ((norms > self.collapseTol).all() and (u > self.thr).all()):
            return None
        return dict(W0=Wr, Q0=Qr, J=Jr, start=tag, m=k)

    def _directions(self, W_old, Q_old, m, extra=True):
        """Sector m from the sector m - 1 (W_old (m-1, N0), Q_old) plus one new unit.  Returns the list of the
        zero-fluctuation solutions found, dict(W0, Q0, J), best J first (empty: no condensed solution).

        The new unit w is first searched together with Q at fixed old units, on the tilted objective
            J_beta(w, Q) = R_{m-1}(W_old; Q) + beta [R_m(W_old, w; Q) - R_{m-1}(W_old; Q)] - l0/2 |w|^2 + bulk(Q; N1 - m)
        (beta = 1: the joint objective of step 2).  KR is locally stable: with erf a start at beta = 1 at the prior
        scale relaxes to the prior, and the condensed branch, which lives at a depleted Q, is reached by annealing
        beta from large values down to 1.  With relu the starts at beta = 1 from random directions condense, on
        maxima of very different height (the annealed and the Hebbian starts reach the low ones): nDirect of them
        are tried (all for screenIter iterations, the best quarter to the end), followed by nHop restarts around
        the best candidate.  The nJoint best distinct candidates are then relaxed jointly with all the other units."""
        n = self.N1 - m
        t0 = time.time()
        if not hasattr(self, "_reduced"):
            self._reduced = []
        with torch.no_grad():                            # objective of the parent with one more prior-like unit removed
            J_ref = self._joint_objective(_t(W_old), _t(math.log(Q_old)), n).item() if m > 1 else self.bulk(Q_old, n)
        rng = np.random.default_rng([self.seed, m])
        rprior = math.sqrt(self.N0 / self.l0)
        tol = self.collapseTol * self.N0 / self.l0
        with torch.no_grad():
            D = self._D(Q_old)
            Cold = self._Chat(_t(W_old)) if m > 1 else torch.zeros((self.P, 0), dtype=DT)
            u_old = self._Rm(Cold[None], D)[3][0] if m > 1 else torch.zeros(0, dtype=DT)
            rhat = (self.y_t - Cold @ u_old) / D          # residual field A^-1 (y - f*) in the eigenbasis
            g = (self.X_t.T @ (self.Ud_t.T @ rhat)).numpy()
            ghat = g / np.linalg.norm(g)                 # Hebbian direction X^T A^-1 (y - f*)

        def tilted(x, beta):
            w, logQ = x[:-1], x[-1]
            bulk, Dq = self._bulk_t(logQ, n)
            c = (self.Ud_t @ self.sigma(self.X_t @ w / self.sqrtN0)) * self.cN
            R_all = self._Rm(torch.cat([Cold, c[:, None]], 1)[None], Dq)[0][0]
            R_old = self._Rm(Cold[None], Dq)[0][0] if m > 1 else 0.0
            return R_old + beta * (R_all - R_old) - 0.5 * self.l0 * (w * w).sum() + bulk

        def relax(w, Q, beta, iters=200):
            x, val = self._maximize(lambda x: tilted(x, beta), np.concatenate([w, [math.log(Q)]]), iters)
            return x[:-1].copy(), float(math.exp(x[-1])), val

        signs = (1.0,) if self.odd else (1.0, -1.0)
        seeds = [(f"anneal{'+' if sg > 0 else '-'}x{s:g}", sg * s * rprior * ghat) for sg in signs for s in self.annealNorms]
        seeds += [(f"random{i}", rng.standard_normal(self.N0) / math.sqrt(self.l0)) for i in range(self.nRandom)]
        cands = []
        for name, w in seeds:                            # annealed tilt: beta = 8 -> 4 -> 2 -> 1
            Q = Q_old
            for beta in self.betas:
                w, Q, val = relax(w, Q, beta)
            cands.append((name, w, Q, val))
        starts = [(f"hebb{'+' if sg > 0 else '-'}x{s:g}", sg * s * rprior * ghat) for sg in signs for s in self.hebbNorms]
        starts += [(f"copy{c}", W_old[c] * (1.0 + 1e-2 * rng.standard_normal(self.N0))) for c in range(m - 1)]
        for name, w in starts:                           # direct starts at beta = 1
            w, Q, val = relax(w, Q_old, 1.0)
            cands.append((name, w, Q, val))
        # random directions at the prior scale, no tilt: a short relaxation of all of them (the value after
        # screenIter iterations ranks them as the final one does), then the best quarter is relaxed to the end
        rng2 = np.random.default_rng([self.seed, m, 1])
        nDirect, nHop = (self.nDirect, self.nHop) if extra else (0, 0)       # extra=False: the starts of the paper only
        pool = [(f"direct{i}",) + relax(rng2.standard_normal(self.N0) / math.sqrt(self.l0), Q_old, 1.0, iters=self.screenIter)
                for i in range(nDirect)]
        pool.sort(key=lambda c: -c[3] if c[1] @ c[1] > tol else np.inf)
        nKeep = max(self.nJoint + 1, nDirect // 4)
        cands += [(c[0],) + relax(c[1], c[2], 1.0) if c[1] @ c[1] > tol else c for c in pool[:nKeep]]
        nDirectAlive = sum(c[1] @ c[1] > tol for c in pool)
        # restarts around the best candidate: the high maxima of relu are close to each other (cos ~ 0.8-0.9) and a
        # few hops from the best one found by the starts above reach them whichever start was the lucky one
        rng3 = np.random.default_rng([self.seed, m, 2])
        best = max([c for c in cands if c[1] @ c[1] > tol], key=lambda c: c[3], default=None)
        if best is not None:
            t = self.hopSize
            for k in range(nHop):
                xi = rng3.standard_normal(self.N0)
                w = math.sqrt(1.0 - t * t) * best[1] + t * np.linalg.norm(best[1]) * xi / np.linalg.norm(xi)
                w, Q, val = relax(w, best[2], 1.0)
                cands.append((f"hop{k}", w, Q, val))
                if val > best[3] and w @ w > tol:
                    best = cands[-1]
        J_prev = min(c[3] for c in cands)
        top = sorted(cands, key=lambda c: -c[3])[:10]
        self._print(f"      new unit, {len(cands) + nDirect - min(nKeep, nDirect)} starts in {time.time() - t0:.0f}s "
                    + (f"({nDirectAlive} of the {nDirect} random directions condense)" if nDirect else "(the starts of the paper)")
                    + "; the best ten (J - min J / Q / l0|w|^2/N0): "
                    + ", ".join(f"{nm} {v - J_prev:.1f}/{Q:.3f}/{self.l0 * (w @ w) / self.N0:.3f}" for nm, w, Q, v in top))
        # the best distinct non-collapsed candidates are relaxed jointly with the units already present: the nJoint
        # best ones, and the nJoint best ones among the starts of the paper when they are not already there
        cosw = lambda a, b: (abs(a @ b) if self.odd else a @ b) / math.sqrt((a @ a) * (b @ b))   # relu: w and -w differ
        alive = sorted([c for c in cands if c[1] @ c[1] > tol], key=lambda c: -c[3])
        chosen, nPaper = [], 0                           # [name, w, Q, reached by a start of the paper]
        for nm, w, Q, v in alive:
            paper = nm.startswith(self.PAPER_STARTS)
            if not (len(chosen) < self.nJoint or (paper and nPaper < self.nJoint)):
                continue
            dup = [c for c in chosen if cosw(w, c[1]) >= 0.98]
            if not dup:
                chosen.append([nm, w, Q, paper])
                nPaper += paper
            elif paper and not dup[0][3]:                # the same solution as a chosen one, also from a start of the paper
                dup[0][3] = True
                nPaper += 1
        out = []
        for nm, w, Qc, paper in chosen:
            t1 = time.time()
            W, Q, J = self._relax_joint(np.concatenate([W_old, w[None, :]], 0), Qc, n)
            norms = self.l0 * (W ** 2).sum(1) / self.N0
            u = np.abs(self._zero_fluct_state(W, Q)["u"].numpy())
            ok = bool((norms > self.collapseTol).all() and (u > self.thr).all())
            same = any(abs(J - o["J"]) < 1e-6 * abs(J) and abs(Q - o["Q0"]) < 1e-5 * Q for o in out)
            self._print(f"      joint relaxation from {nm:12s} ({time.time() - t1:.0f}s): J = {J:.3f}, Q = {Q:.4f}, "
                        f"l0|w|^2/N0 = {np.round(norms, 3)}, |u| = {np.round(u, 2)}"
                        + ("" if ok else "  (a unit is not condensed)") + ("  (same solution)" if same else ""))
            if ok and not same:
                out.append(dict(W0=W, Q0=Q, J=J, start=nm, paper=bool(paper)))
            if not ok and self.backward and J > J_ref + 1.0:
                # units back to the prior (or inside it) although the objective is above the one of the parent: the
                # others are a solution with fewer units, possibly better than the one known for their sector
                keep = [a for a in range(m) if norms[a] > self.collapseTol and u[a] > self.thr]
                r = self._reduced_solution(W, Q, keep, f"{nm} (m = {m})") if 0 < len(keep) < m else None
                if r is not None and not any(abs(r["J"] - o["J"]) < 1e-6 * abs(r["J"]) and r["m"] == o["m"] for o in self._reduced):
                    self._reduced.append(r)
        return sorted(out, key=lambda o: -o["J"])

    # --------------------------------------------------------------------------------------------------------
    # step 3: fluctuations (the Gaussian closure) -> samples of the condensed weights
    # --------------------------------------------------------------------------------------------------------
    def _noise(self, m, a):
        """Common random numbers of unit a in sector m: (S, N0), antithetic pairs."""
        xi = np.random.default_rng([self.seed, 1000 + m, a]).standard_normal((self.S // 2, self.N0))
        return np.concatenate([xi, -xi], 0)

    def _zero_fluct_state(self, W0, Q0):
        """Readouts u = (1 + M)^-1 b, pre-activations and residual field r = A^-1 (y - f*) at (W0, Q0)."""
        with torch.no_grad():
            D = self._D(Q0)
            H = self.X_t @ _t(W0).T / self.sqrtN0
            C0 = (self.Ud_t @ self.sigma(H)) * self.cN
            R, b, M, u, _ = self._Rm(C0[None], D)
            rhat = (self.y_t - C0 @ u[0]) / D
            r = self.Ud_t.T @ rhat
        return dict(D=D, H=H, C0=C0, R=R.item(), b=b[0], M=M[0], u=u[0], r=r)

    def _closure_clip(self, W0, Q0, st):
        """Clipped-curvature closure (S21): wbar_a = w0_a, Lambda_a = u_a^2 S A^-1 S / (l1 N1) + diag[-c_N u_a sigma'' r]_+."""
        m = W0.shape[0]
        Ws, KL, info = np.empty((m, self.S, self.N0)), 0.0, []
        logr = np.zeros(self.S)                          # log mu0(W_s) - log q(W_s) of every sample (bound "iw")
        for a in range(m):
            with torch.no_grad():
                h = st["H"][:, a]
                ua = st["u"][a].item()
                SX = self.dsigma(h)[:, None] * self.X_t
                B = self.Ud_t @ SX                                               # U^T S X  (P, N0)
                curv = torch.clamp(-self.cN * ua * self.d2sigma(h) * st["r"], min=0.0)
                Pi = (ua * ua * self.cN ** 2 / self.N0) * (B.T @ (B / st["D"][:, None])) \
                    + (self.X_t.T @ (curv[:, None] * self.X_t)) / self.N0
                Pi = (0.5 * (Pi + Pi.T)).numpy() + self.l0 * np.eye(self.N0)    # Sigma_a^-1 (S19)
            Lc = np.linalg.cholesky(Pi)
            Linv = sla.solve_triangular(Lc, np.eye(self.N0), lower=True)
            trSigma = float((Linv ** 2).sum())
            logdetPi = 2.0 * float(np.log(np.diag(Lc)).sum())
            KL += 0.5 * (self.l0 * trSigma + self.l0 * float(W0[a] @ W0[a]) - self.N0 - self.N0 * math.log(self.l0) + logdetPi)
            xi = self._noise(m, a)
            Ws[a] = W0[a][None, :] + xi @ Linv                                  # w = wbar + L^-T xi
            # log N(w; 0, 1/l0) - log N(w; wbar, Pi^-1), with (w - wbar)^T Pi (w - wbar) = |xi|^2
            logr += 0.5 * self.N0 * math.log(self.l0) - 0.5 * self.l0 * (Ws[a] ** 2).sum(1) - 0.5 * logdetPi \
                + 0.5 * (xi ** 2).sum(1)
            info.append(dict(trSigma=self.l0 * trSigma / self.N0))
        return Ws, KL, info, logr

    def _features_samples(self, Ws, X_t=None, rotate=True):
        """Ws (m, S, N0) -> columns phi / sqrt(l1 N1) of every sample as (S, P, m); rotated to the eigenbasis of K
        for the training inputs (rotate=True), plain for other inputs X_t."""
        m, S, _ = Ws.shape
        with torch.no_grad():
            X_t = self.X_t if X_t is None else X_t
            phi = self.sigma(X_t @ _t(Ws.reshape(m * S, self.N0)).T / self.sqrtN0) * self.cN     # (P, m S)
            if rotate:
                phi = self.Ud_t @ phi
            return phi.reshape(-1, m, S).permute(2, 0, 1).contiguous()

    def _log_assignments(self, C0):
        """log of the number of assignments of m units to basins (step 5 of the algorithm: it replaces the binomial of S12)."""
        m = C0.shape[1]
        nrm = C0 / C0.norm(dim=0, keepdim=True)
        cos = (nrm.T @ nrm).abs().numpy()
        basin = list(range(m))                           # connected components of the graph |cos| > cosCopy
        for a in range(m):
            for b in range(a + 1, m):
                if cos[a, b] > self.cosCopy:
                    ra, rb = basin[a], basin[b]
                    basin = [ra if x == rb else x for x in basin]
        sizes = np.bincount(np.unique(basin, return_inverse=True)[1])
        lc = gammaln(self.N1 + 1) - gammaln(self.N1 - m + 1) - gammaln(sizes + 1).sum()
        if self.odd:
            lc += m * math.log(2.0)
        return float(lc), [int(s) for s in sizes]

    # --------------------------------------------------------------------------------------------------------
    # predictor of one sector (S13) from the samples of q
    # --------------------------------------------------------------------------------------------------------
    def _predict(self, Q, CS, Ws, which):
        """Posterior mean and variance of f on the training set (which='train') or on the registered test set
        (which='test'): GP conditional with K_R = Q K / l1 + C C^T for every sample, then the average over the
        samples: Gamma = <Gamma_s>, var = <sigma_s^2> + Var_s(Gamma_s).  With d = c(x0) - (Q/l1) kappa(x0)^T A^-1 C,
        Gamma_s = Gamma_KR + d u,  sigma_s^2 = sigma_KR^2 + d (1 + M)^-1 d^T."""
        with torch.no_grad():
            q = Q / self.l1
            D = self._D(Q)
            if which == "train":
                Gam = torch.from_numpy(self.Ytrain) - self.T * (self.Ud_t.T @ (self.y_t / D))
                var = self.T - self.T ** 2 * torch.einsum("ip,ip,i->p", self.Ud_t, self.Ud_t, 1.0 / D)
            else:
                K0X_hat = self.test["K0X_hat"]
                Gam = q * (K0X_hat @ (self.y_t / D))
                var = q * self.test["K0"] - q * q * torch.einsum("ti,ti,i->t", K0X_hat, K0X_hat, 1.0 / D)
            if CS is None or CS.shape[2] == 0:
                return Gam.numpy().copy(), var.numpy().copy()
            S, P, m = CS.shape
            C2 = CS.permute(1, 0, 2).reshape(P, S * m)
            if which == "train":
                d = self.T * (self.Ud_t.T @ (C2 / D[:, None]))
            else:
                c0 = self._features_samples(Ws, X_t=self.test["X_t"], rotate=False).permute(1, 0, 2).reshape(-1, S * m)
                d = c0 - q * ((K0X_hat / D[None, :]) @ C2)
            d = d.reshape(-1, S, m)
            _, _, _, u, L = self._Rm(CS, D)
            Gs = Gam[:, None] + torch.einsum("tsm,sm->ts", d, u)
            z = torch.linalg.solve_triangular(L, d.permute(1, 2, 0), upper=False)        # (S, m, Pt): L^-1 d^T
            vs = var[:, None] + (z ** 2).sum(1).T
            return Gs.mean(1).numpy().copy(), (vs.mean(1) + Gs.var(1, unbiased=False)).numpy().copy()

    # --------------------------------------------------------------------------------------------------------
    # one closure of one sector: L_m, Q_m, E_m and the predictions
    # --------------------------------------------------------------------------------------------------------
    def _evaluate_sector(self, W0, Q0, st, n, predict=True):
        """The closure on one solution of step 2: L_m, the per-sector saddle Q_m, E_m, the readouts under q and (predict)
        the predictions of the sector."""
        t0 = time.time()
        Ws, KL, info, logr = self._closure_clip(W0, Q0, st)
        CS = self._features_samples(Ws)
        logr = torch.from_numpy(logr)
        logS = math.log(self.S)
        with torch.no_grad():
            if self.bound == "iw":                       # log (1/S) sum_s e^{R_m(W_s; Q)} mu0(W_s) / q(W_s)
                cond = lambda Q: (torch.logsumexp(self._Rm(CS, self._D(Q))[0] + logr, 0) - logS).item()
            else:                                        # L_m = <R_m>_q - KL (S17)
                cond = lambda Q: self._Rm(CS, self._D(Q))[0].mean().item() - KL
            Q, E = self._solve_Q(cond, n, Q0)                                   # step 4: per-sector saddle
            R, _, _, u, _ = self._Rm(CS, self._D(Q))
            logw = R + logr                                                     # log importance weights at Q_m
            wn = torch.softmax(logw, 0)
            diag = dict(L_elbo=R.mean().item() - KL, L_iw=(torch.logsumexp(logw, 0) - logS).item(),
                        sd_logw=logw.std().item(), ess=(1.0 / (wn * wn).sum()).item())
        sec = dict(Q=Q, E=E, L=E - self.bulk(Q, n), R=R.mean().item(), Rstd=R.std().item(), KL=KL, info=info,
                   u=u.mean(0).numpy().copy(), Ws=Ws, _CS=CS, bulk=self.bulk_readouts(Q), **diag)
        if predict:
            self._add_predictions(sec)
        sec["time"] = time.time() - t0
        return sec

    def _add_predictions(self, sec):
        CS = sec.pop("_CS")
        sec["pred_train"] = self._predict(sec["Q"], CS, sec["Ws"], "train")
        if self.test is not None:
            sec["pred_test"] = self._predict(sec["Q"], CS, sec["Ws"], "test")

    # --------------------------------------------------------------------------------------------------------
    # optimize: KR, then the sectors and the occupation
    # --------------------------------------------------------------------------------------------------------
    def optimize(self, Q0=1.0, resume=None, checkpoint=None):
        """KR saddle, then the sectors m = 1, 2, ... and the occupation.
        checkpoint : function called with self.sectors after every sector (main.py saves the directions found).
        resume     : for the sectors m = 1, 2, ... already found by an interrupted run, the list of their solutions
                     dict(W0, Q0, J, start) (the sector solution first, then the other parents of the next
                     sector; a single dict is accepted): their search (step 2) is skipped, the closure is
                     evaluated again, the loop continues.
        The sector m is built from the best nParents solutions of the sector m - 1 (those within parentWindow
        nats of the best F): each gives its own candidates, and the largest F among all of them is the sector.
        The line of the paper (from KR with the starts of the paper only, sector after sector: the search of the
        first version of this code) is always continued, with those starts, also when its solution is not among
        the best ones: the result of a sector is then at least the one of the search of the paper."""
        Q0 = float(np.ravel(np.asarray(Q0, dtype=float))[0])
        resume = list(resume) if resume else []
        t0 = time.time()
        self.optQ_KR = self.kr_optimize(Q0)
        E0 = self.bulk(self.optQ_KR, self.N1)
        sec0 = dict(m=0, W0=np.zeros((0, self.N0)), Q0=self.optQ_KR, J=E0, basins=[], logAssign=0.0)
        kr = dict(Q=self.optQ_KR, E=E0, L=0.0, R=0.0, Rstd=0.0, KL=0.0, info=[], u=np.zeros(0), Ws=None, F=0.0,
                  bulk=self.bulk_readouts(self.optQ_KR), pred_train=self._predict(self.optQ_KR, None, None, "train"))
        if self.test is not None:
            kr["pred_test"] = self._predict(self.optQ_KR, None, None, "test")
        sec0[CLOSURE] = kr
        self.sectors = [sec0]
        self._print(f" [2FKR] KR saddle: Q = {self.optQ_KR:.5f}, E_0 = {E0:.3f}")
        self._info(f" KR saddle: Q = {self.optQ_KR:.5f}", twin=True)
        main = CLOSURE
        # parents of a sector: solutions of the previous one.  'line' marks the line of the paper: the solutions
        # obtained from KR with the starts of the paper only, sector after sector (the search of the first version)
        parents = [dict(W0=sec0["W0"], Q0=self.optQ_KR, F=0.0, line=True, ext=True)]
        same = lambda c, o: abs(c["J"] - o["J"]) < 1e-6 * abs(c["J"]) and abs(c["Q0"] - o["Q0"]) < 1e-5 * c["Q0"]
        forced, extra, nBack = {}, {}, 0                 # backward moves: sector to evaluate again / candidates to add

        def backward(found, m):
            """Solutions with fewer units obtained while working on the sector m (units that returned to the prior
            in a joint relaxation, or one unit removed from the solution of the sector): if one of them has a larger
            F than the solution of its own sector, that sector is replaced and the search goes back to it.
            Returns the sector to go back to, or None."""
            better = {}
            for r in found:
                k = r["m"]
                if not (1 <= k < len(self.sectors)):
                    continue
                known = [self.sectors[k]] + self.sectors[k]["alts"] + self.sectors[k].get("basinCands", []) + better.get(k, [])
                if any(same(r, o) for o in known):
                    continue
                st = self._zero_fluct_state(r["W0"], r["Q0"])
                logA, basins = self._log_assignments(st["C0"])
                sr = self._evaluate_sector(r["W0"], r["Q0"], st, self.N1 - k, predict=False)
                sr.pop("_CS")
                F = logA + sr["E"] - E0
                ok = bool((np.abs(sr["u"]) > self.thr).all())
                self._print(f"      {k} unit(s) left from {r['start']:14s}: J = {r['J']:.3f}, Q = {r['Q0']:.4f}, F = {F:.3f} "
                            f"(sector m = {k}: F = {self.sectors[k][main]['F']:.3f})" + ("" if ok else "  (a unit is not condensed)"))
                if ok and F > self.sectors[k][main]["F"] + self.backTol:
                    better.setdefault(k, []).append(dict(W0=r["W0"], Q0=r["Q0"], J=r["J"], start=r["start"], line=False, F=F))
            if not better:
                return None
            k = min(better)
            old = self.sectors[k]
            olds = [old] + old["alts"]
            olds += [c for c in old.get("basinCands", []) if not any(same(c, o) for o in olds)]   # basinSum: keep its basins
            forced[k] = better[k] + [dict(W0=o["W0"], Q0=o["Q0"], J=o["J"], start=o["start"], line=o["line"]) for o in olds]
            for j in better:                             # better solutions of higher sectors: added when they are reached
                if j > k:
                    extra.setdefault(j, []).extend(better[j])
            self._info(f" sector m = {m}: a solution with {k} unit(s) found here has F = {max(b['F'] for b in better[k]):.2f}, "
                       f"above F({k}) = {old[main]['F']:.2f} -> back to the sector m = {k}", "important")
            del self.sectors[k:]
            return k

        m = 1
        while m <= self.maxM:
            self._reduced = []
            searched = False
            if m in forced:
                self._print(f" [2FKR] sector m = {m}: evaluated again with the new solution ({time.time() - t0:.0f}s)")
                cands = forced.pop(m)
            elif m <= len(resume):
                self._print(f" [2FKR] sector m = {m}: directions from the checkpoint ({time.time() - t0:.0f}s)")
                cands = [dict(c) for c in ([resume[m - 1]] if isinstance(resume[m - 1], dict) else resume[m - 1])]
                for c in cands:
                    c.setdefault("line", True)
            else:
                self._print(f" [2FKR] sector m = {m}: directions ({time.time() - t0:.0f}s)")
                searched = True
                cands = []
                for k, par in enumerate(parents):
                    if len(parents) > 1:
                        self._print(f"    from the solution {k + 1} of the sector m = {m - 1} (F = {par['F']:.3f}"
                                    + ("" if par["ext"] else "; line of the starts of the paper") + "):")
                    for c in self._directions(par["W0"], par["Q0"], m, extra=par["ext"]):
                        c["line"] = bool(par["line"] and c.pop("paper"))
                        if k > 0:
                            c["start"] = f"{c['start']}/p{k + 1}"
                        dup = [o for o in cands if same(c, o)]
                        if dup:
                            dup[0]["line"] = dup[0]["line"] or c["line"]
                        else:
                            cands.append(c)
                cands += [c for c in extra.pop(m, []) if not any(same(c, o) for o in cands)]
                # backward move 1: joint relaxations in which some units returned to the prior (or inside it)
                if self.backward and nBack < self.maxBack and self._reduced:
                    k = backward(self._reduced, m)
                    if k is not None:
                        nBack, m, resume = nBack + 1, k, resume[:k - 1]
                        continue
            if not cands:
                self._info(f" sector m = {m}: no condensed solution (a unit returns to the prior / |u| < {self.thr:g}) -> stop")
                break
            sec, passed, pool = None, [], []
            for cand in cands:                           # closure on every solution found: the largest F is kept
                st = self._zero_fluct_state(cand["W0"], cand["Q0"])
                logA, basins = self._log_assignments(st["C0"])
                s = self._evaluate_sector(cand["W0"], cand["Q0"], st, self.N1 - m, predict=False)
                s["F"] = logA + s["E"] - E0
                self._log_sector(m, s, st, cand, basins)
                if not (np.abs(s["u"]) > self.thr).all():                    # mean readouts under q inside the prior
                    self._print(f"             discarded: a unit is not condensed (|u| < {self.thr:g} prior standard deviations)")
                    s.pop("_CS")
                    continue
                passed.append(dict(W0=cand["W0"], Q0=cand["Q0"], J=cand["J"], start=cand["start"], F=s["F"], line=cand["line"], ext=True))
                if self.basinSum:                        # every condensed solution is a basin of the mixture
                    self._add_predictions(s)
                    pool.append(dict(F=s["F"], s=s, C=(st["C0"] / st["C0"].norm(dim=0, keepdim=True)).numpy(),
                                     cand=dict(W0=cand["W0"], Q0=cand["Q0"], J=cand["J"], start=cand["start"], line=cand["line"])))
                if sec is None or s["F"] > sec[main]["F"]:
                    sec = dict(m=m, W0=cand["W0"], Q0=cand["Q0"], J=cand["J"], start=cand["start"], line=cand["line"], basins=basins,
                               logAssign=logA, u0=st["u"].numpy().copy(), R0=st["R"],
                               norms=self.l0 * (cand["W0"] ** 2).sum(1) / self.N0, _st=st)
                    sec[main] = s
                else:
                    s.pop("_CS", None)
            if sec is None:
                self._info(f" sector m = {m}: no condensed solution (|u| < {self.thr:g}) -> stop")
                break
            if self.basinSum:
                self._sum_basins(sec, pool)
            st = sec.pop("_st")
            W, Q = sec["W0"], sec["Q0"]
            passed.sort(key=lambda c: -c["F"])               # parents of the next sector (the first is this sector):
            parents = [c for c in passed if c["F"] > passed[0]["F"] - self.parentWindow][:self.nParents]
            line = [c for c in passed if c["line"]]          # ... the best ones, and the best one of the line of the
            if line and not any(c["line"] for c in parents) and (self.nDirect or self.nHop):   # paper if it is not
                line[0]["ext"] = False                       # among them (continued with the starts of the paper)
                parents.append(line[0])
            sec["alts"] = parents[1:]
            if "_CS" in sec[main]:
                self._add_predictions(sec[main])
            del st
            self.sectors.append(sec)
            Fs = [s[main]["F"] for s in self.sectors]
            self._print(f" [2FKR] sector m = {m}: F = {Fs[-1]:.3f} (start '{sec['start']}'), Q_m = {sec[main]['Q']:.4f}")
            self._info(f" sector m = {m}: F = {Fs[-1]:.2f}, Q = {sec[main]['Q']:.4f}, readouts {np.round(np.abs(sec[main]['u']), 1)}"
                       f"  ({time.time() - t0:.0f}s)", twin=True)
            if checkpoint is not None:
                checkpoint(self.sectors)
            # backward move 2: the solution of this sector without one of its units, relaxed in the sector m - 1
            if self.backward and searched and m >= 2 and nBack < self.maxBack:
                found = [r for r in (self._reduced_solution(W, Q, [c for c in range(m) if c != a], f"sector {m} - unit {a}")
                                     for a in range(m)) if r is not None]
                k = backward(found, m)
                if k is not None:
                    nBack, m, resume = nBack + 1, k, resume[:k - 1]
                    continue
            if m - int(np.argmax(Fs)) >= self.patience:      # sectors in a row below the best F
                break
            m += 1
        self._set_occupation()
        self.converged = True
        self._print(f" [2FKR] occupation m* = {self.mStar}, Q = {self.optQ:.5f} (KR {self.optQ_KR:.5f}), "
                    f"F = {np.round(self.F, 2)}  ({time.time() - t0:.0f}s)")

    # --------------------------------------------------------------------------------------------------------
    # basinSum: the sector as a mixture of its distinct condensed solutions
    # --------------------------------------------------------------------------------------------------------
    def _same_basin(self, Ca, Cb):
        """Two solutions (normalized feature columns (P, m)) are one basin if their units can be matched one to one
        with feature |cos| > cosCopy: the same solution, or one of its relabelings / sign flips (already counted by
        the assignments)."""
        cos = np.abs(Ca.T @ Cb)
        r, c = linear_sum_assignment(-cos)
        return bool(cos[r, c].min() > self.cosCopy)

    @staticmethod
    def _mix(parts):
        """Mixture of predictors [(weight, (mean, var)), ...] -> (mean, var)."""
        G = sum(w * p[0] for w, p in parts)
        V = sum(w * (p[1] + p[0] ** 2) for w, p in parts) - G ** 2
        return G, V

    def _sum_basins(self, sec, pool):
        """log Z_m >= log sum_k e^{L_k} for a mixture of Gaussians with disjoint supports (weights pi_k ~ e^{L_k}):
        F of the sector = log sum_k e^{F_k} over its distinct basins, predictor = their mixture."""
        s = sec[CLOSURE]
        bset = []
        for b in sorted(pool, key=lambda b: -b["F"]):
            if not any(self._same_basin(b["C"], o["C"]) for o in bset):
                bset.append(b)
        Fk = np.array([b["F"] for b in bset])
        w = np.exp(Fk - Fk.max())
        w /= w.sum()
        for key in ("pred_train", "pred_test"):
            if key in s:
                parts = [(wk, b["s"][key]) for wk, b in zip(w, bset)]
                s[key + "_best"] = s[key]
                s[key] = self._mix(parts)
        s["F_best"] = s["F"]
        s["F"] = float(logsumexp(Fk))
        s["lse_gain"] = s["F"] - s["F_best"]
        s["n_basins"] = len(bset)
        s["basinF"] = Fk.tolist()
        s["basinStarts"] = [b["cand"]["start"] for b in bset]
        s["basinMix"] = [dict(w=float(wk), Q=b["s"]["Q"], Ws=b["s"]["Ws"]) for wk, b in zip(w, bset)]
        sec["basinCands"] = [b["cand"] for b in bset if b["s"] is not s]
        self._print(f"      [basins] {len(bset)} distinct of {len(pool)}: F = log sum e^F_k = {s['F']:.3f} "
                    f"(best {s['F_best']:.3f}, +{s['lse_gain']:.3f}); F_k = {np.round(Fk, 2)}")

    def _log_sector(self, m, s, st, cand, basins):
        self._print(f"      [clip] from {cand['start']:12s}: F = {s['F']:9.3f}  (L_m = {s['L']:.3f} = <R> {s['R']:.3f} "
                    f"+- {s['Rstd'] / math.sqrt(self.S):.3f} - KL {s['KL']:.3f}; R_m(W0) = {st['R']:.3f}),  "
                    f"Q_m = {s['Q']:.4f} (Q0 = {cand['Q0']:.4f}),  |u| = {np.round(np.abs(s['u']), 2)},  basins {basins}  [{s['time']:.0f}s]")

    def setIW(self):
        """Infinite-width (NNGP) predictor: Q = 1, no condensate."""
        self.optQ_KR = 1.0
        kr = dict(Q=1.0, E=self.bulk(1.0, self.N1), L=0.0, R=0.0, Rstd=0.0, KL=0.0, info=[], u=np.zeros(0), Ws=None, F=0.0,
                  bulk=self.bulk_readouts(1.0), pred_train=self._predict(1.0, None, None, "train"))
        if self.test is not None:
            kr["pred_test"] = self._predict(1.0, None, None, "test")
        sec0 = dict(m=0, W0=np.zeros((0, self.N0)), Q0=1.0, J=kr["E"], basins=[], logAssign=0.0)
        sec0[CLOSURE] = kr
        self.sectors = [sec0]
        self._set_occupation()

    def _set_occupation(self):
        """F(m), m*, Q and the sector weights pi_m ~ e^F(m) from the sectors found (step 5)."""
        self.F = np.array([s[CLOSURE]["F"] for s in self.sectors])
        self.mStar = int(np.argmax(self.F))
        self.optQ = self.sectors[self.mStar][CLOSURE]["Q"]
        w = np.exp(self.F - self.F.max())
        self.pi = w / w.sum()                                                   # sector weights pi_m ~ e^F(m)

    # --------------------------------------------------------------------------------------------------------
    # readouts of the two fluids (Fig. 1c of the Letter)
    # --------------------------------------------------------------------------------------------------------
    def readout_spectrum(self, sector="mStar", ranks=None):
        """Sorted conditional readout means |vbar_i| sqrt(l1) of the sector (default m*; 'kr' or 0: KR), in units of the
        prior standard deviation: the m condensed units, |u_a| averaged over q, then the N1 - m bulk units as the
        order statistics of N(0, sigma_v^2), |vbar|_(i) = sigma_v Phi^-1(1 - (i - 1/2) / (2 (N1 - m)))  (S15).
        Returns dict(m, Q, sigma_v, thermal, condensed (m,), bulk (N1 - m,) or the bulk ranks asked, rank (same shape))."""
        from scipy.stats import norm
        m = int({"mStar": self.mStar, "kr": 0}.get(sector, sector))
        s = self.sectors[m][self.closure]
        b = s["bulk"]
        r = np.arange(1, self.N1 - m + 1) if ranks is None else np.asarray(ranks, dtype=float)
        q = b["sigma_v"] * norm.ppf(1.0 - (r - 0.5) / (2.0 * (self.N1 - m)))
        return dict(m=m, Q=s["Q"], sigma_v=b["sigma_v"], thermal=b["thermal"],
                    condensed=np.sort(np.abs(np.asarray(s["u"], dtype=float)))[::-1].copy(), bulk=q, rank=r)

    # --------------------------------------------------------------------------------------------------------
    # predictor
    # --------------------------------------------------------------------------------------------------------
    def _which(self, Xtest):
        Xt = np.asarray(Xtest)
        if Xt.shape == self.Xtrain.shape and np.array_equal(Xt, self.Xtrain):
            return "train"
        if self.test is None or Xt.shape != self.test["X"].shape or not np.array_equal(Xt, self.test["X"]):
            self.computeTestsetKernels(Xt)                                      # new inputs: recompute every sector
            for sec in (self.sectors or []):
                s = sec[CLOSURE]
                if "basinMix" in s:                                             # basinSum: mixture of the basins
                    s["pred_test"] = self._mix([(b["w"], self._predict(b["Q"], self._features_samples(b["Ws"]), b["Ws"], "test"))
                                                for b in s["basinMix"]])
                    continue
                CS = None if s["Ws"] is None else self._features_samples(s["Ws"])
                s["pred_test"] = self._predict(s["Q"], CS, s["Ws"], "test")
        return "test"

    def predict(self, Xtest, sector=None):
        """Posterior-mean predictor on Xtest (the training inputs, or test inputs).  sector=None: mixture of the
        sectors with weights pi_m ~ e^F(m); sector=m, 'mStar' or 'kr' (= 0): a single sector; sector='iw': the
        infinite-width limit, i.e. the GP with the NNGP kernel K / l1 (KR at Q = 1, no condensate), which needs
        preprocess() only."""
        key = "pred_" + self._which(Xtest)
        if sector == "iw":
            self.Ypred, self.predVar = self._predict(1.0, None, None, key[5:])
        elif sector is None:
            Gs = np.stack([s[self.closure][key][0] for s in self.sectors])
            vs = np.stack([s[self.closure][key][1] for s in self.sectors])
            self.Ypred = self.pi @ Gs
            self.predVar = self.pi @ (vs + Gs ** 2) - self.Ypred ** 2
        else:
            m = {"mStar": self.mStar, "kr": 0}.get(sector, sector)
            self.Ypred, self.predVar = self.sectors[int(m)][self.closure][key]
        return self.Ypred

    def averageLoss(self, Ytest):
        bias = np.asarray(Ytest, dtype=np.float64).reshape(-1) - self.Ypred
        var = self.predVar
        predLoss = bias ** 2 + var
        return predLoss.mean().item(), (bias ** 2).mean().item(), var.mean().item()
