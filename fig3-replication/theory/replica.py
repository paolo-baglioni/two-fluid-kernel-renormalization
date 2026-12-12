"""
replica.py -- data-averaged two-fluid theory of a one-hidden-layer Bayesian network on Gaussian inputs.

Written from the model definition (derivation: DERIVATION.md in this folder).  No code is shared with the
sampler repository.

Model      f(x) = N^-1/2 sum_i v_i sigma(w_i.x / sqrt(N0)),  w ~ N(0, 1/l0), v ~ N(0, 1/l1), noise variance T,
           N = N0 -> inf,  P = alpha N0,  x ~ N(0, 1_N0),  y = g(eta),  eta = Theta^T x,  Theta^T Theta = 1_k.
Sector m   m condensed units (v_a = c_a sqrt(N)) on top of the bulk.  The bulk is a Gaussian process with kernel
           Q K / l1; its Gaussian equivalent is   b0 + s h_0 + noise(Q kappa*/l1),  s = sqrt(Q kappa1 / l1).
           Student fields h = (h_0, h_1..h_m), h_0 the linear unit of the bulk; d = m + 1.
Replicas   order parameters  M (d,k) teacher overlap, q (d,d) inter-replica overlap, V = R - q (d,d),
           plus the scalars Q, c (m), b0.   S = q - M M^T.

    Phi = -(Q - 1 - log Q)/2 - l1 |c|^2/2 + G_S + alpha G_E            (extremum; max over Q, c, b0)
    G_S = [log det V + tr V^-1 S + d + log det L - tr L (V + q)] / 2,    L = diag(1, l0, ..., l0)
    G_E = E_{eta, omega} log int dh N(h; omega, V) N(g(eta); b0 + c.sigma(h_c) + s h_0, T + Q kappa*/l1)

h_0 is integrated analytically.  The remaining m-dimensional integral over the condensed fields is done in
closed form for relu (m = 1) and on a grid for erf (m = 1, 2).
"""
import math
import os
from dataclasses import dataclass

# numba does the parallel work; a multithreaded BLAS next to it oversubscribes the cores (very slow)
for _var, _val in (("OPENBLAS_NUM_THREADS", "1"), ("MKL_NUM_THREADS", "1"), ("VECLIB_MAXIMUM_THREADS", "1"),
                   ("NUMBA_NUM_THREADS", str(min(8, os.cpu_count() or 1)))):
    os.environ.setdefault(_var, _val)

import numpy as np
from numba import njit, prange
from scipy.special import erf, log_ndtr, ndtr

SQ2PI = np.sqrt(2.0 * np.pi)


# ---------------------------------------------------------------------------------------------- activations
def activation(name, u):
    if name == "erf":
        return erf(u)
    if name == "relu":
        return np.maximum(u, 0.0)
    if name == "id":
        return u
    if name == "one":
        return np.ones_like(u)
    raise ValueError(name)


def smoothed(name, mu, var):
    """E f(mu + sqrt(var) z), z ~ N(0, 1)."""
    var = np.maximum(var, 0.0)
    if name == "erf":
        return erf(mu / np.sqrt(1.0 + 2.0 * var))
    if name == "relu":
        sd = np.sqrt(var)
        if np.all(sd < 1e-12):
            return np.maximum(mu, 0.0)
        t = mu / sd
        return mu * ndtr(t) + sd * np.exp(-0.5 * t * t) / SQ2PI
    if name == "id":
        return mu
    if name == "one":
        return np.ones_like(mu)
    raise ValueError(name)


def kernel_coefficients(name, l0):
    """kappa0 = E s(u), kappa1 = (E s'(u))^2 / l0, kappa* = E s(u)^2 - kappa0^2 - kappa1,  u ~ N(0, 1/l0)."""
    v = 1.0 / l0
    if name == "erf":
        k0 = 0.0
        d1 = 2.0 / np.sqrt(np.pi) / np.sqrt(1.0 + 2.0 * v)
        m2 = 2.0 / np.pi * np.arcsin(2.0 * v / (1.0 + 2.0 * v))
    elif name == "relu":
        k0 = np.sqrt(v) / SQ2PI
        d1 = 0.5
        m2 = 0.5 * v
    else:
        raise ValueError(name)
    k1 = d1 * d1 * v
    return k0, k1, m2 - k0 * k0 - k1


# ------------------------------------------------------------------------------------------------- teachers
@dataclass(frozen=True)
class Teacher:
    """g(eta) = const + sum_j coef_j act_j(eta_{dir_j})."""
    terms: tuple          # ((coef, direction, activation), ...)
    const: float = 0.0
    k: int = 1

    def __call__(self, eta):
        out = self.const
        for coef, j, act in self.terms:
            out = out + coef * activation(act, eta[..., j])
        return out

    @property
    def has_kink(self):
        return any(act == "relu" for _, _, act in self.terms)


def single_index(act):
    const = -1.0 / SQ2PI if act == "relu" else 0.0
    return Teacher(((1.0, 0, act),), const, 1)


def two_index(gamma):
    return Teacher(((1.0, 0, "erf"), (float(gamma), 1, "erf")), 0.0, 2)


# ----------------------------------------------------------------------------------------------- quadrature
def gauss_hermite(n):
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x, w / SQ2PI


def tensor(rules):
    """Tensor product of 1-d rules [(x, w), ...] -> nodes (N, dim), weights (N,)."""
    if not rules:
        return np.zeros((1, 0)), np.ones(1)
    xs = np.meshgrid(*[r[0] for r in rules], indexing="ij")
    ws = np.meshgrid(*[r[1] for r in rules], indexing="ij")
    return np.stack([a.ravel() for a in xs], 1), np.prod(np.stack([a.ravel() for a in ws], 1), 1)


def psd_cholesky(C, eps=1e-13):
    """Lower-triangular L with L L^T = C for positive semidefinite C (zero pivots give zero columns)."""
    n = len(C)
    L = np.zeros((n, n))
    for j in range(n):
        piv = C[j, j] - L[j, :j] @ L[j, :j]
        if piv > eps:
            L[j, j] = np.sqrt(piv)
            L[j + 1:, j] = (C[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L


@dataclass
class Quadrature:
    """The Gaussian average is taken in the order eta -> omega_c | eta -> omega_0 | eta, omega_c."""
    n_eta: int = 81            # per teacher direction (trapezoidal rule on [-eta_max, eta_max])
    n_eta_kink: int = 64       # per half line, relu teacher (Gauss-Legendre)
    n_omega: int = 12          # per condensed field, conditional on eta
    n_omega0: int = 10         # bulk field, conditional on eta and omega_c
    n_z: int = 81              # inner grid per condensed field (erf, trapezoidal rule)
    z_max: float = 8.0
    eta_max: float = 8.0

    @staticmethod
    def default(m, k):
        if m <= 1:
            return Quadrature() if k == 1 else Quadrature(n_eta=49, n_omega=8, n_omega0=8, n_z=65)
        return Quadrature(n_eta=35, n_omega=5, n_omega0=5, n_z=25, z_max=6.5, eta_max=7.0)

    def refined(self, factor=1.35):
        up = lambda n: int(round(n * factor))
        return Quadrature(up(self.n_eta), up(self.n_eta_kink), up(self.n_omega), up(self.n_omega0), up(self.n_z),
                          self.z_max + 0.5, self.eta_max + 0.5)


# ------------------------------------------------------------------------------------------- inner integral
def layout(m):
    """Slices of the moment vector returned by the inner integral."""
    sizes = [("logZ", 1), ("z", m), ("zz", m * m), ("e", 1), ("ee", 1), ("ez", m), ("es", m), ("s", m), ("ss", m * m)]
    out, i = {}, 0
    for key, n in sizes:
        out[key] = slice(i, i + n)
        i += n
    return out, i


@njit(parallel=True, cache=True)
def _inner_points(omega_c, r, c, zL, zbl, z, lw, tau, nmom):
    """Inner integrals.  omega_c (U,m) distinct condensed means; r (U,n0) residuals sharing each of them;
    zL (nz,m) = z Lc^T;  zbl (nz,) = s beta Lc z.  Returns moments (U,n0,nmom)."""
    nu, m = omega_c.shape
    n0 = r.shape[1]
    nz = z.shape[0]
    out = np.zeros((nu, n0, nmom))
    for i in prange(nu):
        sg = np.empty((nz, m))
        shift = np.empty(nz)
        t = np.empty(nz)
        acc = np.empty(nmom)
        for n in range(nz):
            sh = zbl[n]
            for a in range(m):
                sg[n, a] = math.erf(omega_c[i, a] + zL[n, a])
                sh += c[a] * sg[n, a]
            shift[n] = sh
        for j in range(n0):
            top = -1e300
            for n in range(nz):
                e = r[i, j] - shift[n]
                t[n] = lw[n] - 0.5 * e * e / tau
                if t[n] > top:
                    top = t[n]
            acc[:] = 0.0
            tot = 0.0
            for n in range(nz):
                d = t[n] - top
                if d < -32.0:
                    continue
                p = math.exp(d)
                e = r[i, j] - shift[n]
                tot += p
                k = 1
                for a in range(m):
                    acc[k] += p * z[n, a]
                    k += 1
                for a in range(m):
                    for b in range(m):
                        acc[k] += p * z[n, a] * z[n, b]
                        k += 1
                acc[k] += p * e
                k += 1
                acc[k] += p * e * e
                k += 1
                for a in range(m):
                    acc[k] += p * e * z[n, a]
                    k += 1
                for a in range(m):
                    acc[k] += p * e * sg[n, a]
                    k += 1
                for a in range(m):
                    acc[k] += p * sg[n, a]
                    k += 1
                for a in range(m):
                    for b in range(m):
                        acc[k] += p * sg[n, a] * sg[n, b]
                        k += 1
            for k in range(1, nmom):
                out[i, j, k] = acc[k] / tot
            out[i, j, 0] = top + math.log(tot) - 0.5 * math.log(2.0 * math.pi * tau)
    return out


def inner_erf(omega_c, r, Lc, c, bl, tau, quad):
    """Moments for erf units, trapezoidal rule in z.  omega_c (U,m), r (U,n0)."""
    m = len(c)
    _, nmom = layout(m)
    g = np.linspace(-quad.z_max, quad.z_max, quad.n_z)
    z, _ = tensor([(g, np.ones_like(g))] * m)
    r2 = np.sum(z ** 2, 1)
    z, r2 = z[r2 <= quad.z_max ** 2], r2[r2 <= quad.z_max ** 2]
    lw = -0.5 * r2 - 0.5 * m * np.log(2.0 * np.pi) + m * np.log(g[1] - g[0])
    z = np.ascontiguousarray(z)
    return _inner_points(np.ascontiguousarray(omega_c), np.ascontiguousarray(r), np.ascontiguousarray(c),
                         np.ascontiguousarray(z @ Lc.T), np.ascontiguousarray(z @ bl), z, lw, tau, nmom)


def _truncated(mz, vz, z0, upper):
    """log mass, E z, E z^2 of N(mz, vz) restricted to z > z0 (upper) or z < z0."""
    sd = np.sqrt(vz)
    a = (z0 - mz) / sd
    sign = -1.0 if upper else 1.0
    lm = log_ndtr(sign * a)
    lam = np.exp(-0.5 * a * a - 0.5 * np.log(2.0 * np.pi) - lm)
    ez = mz - sign * sd * lam
    ezz = mz * mz + vz - sign * sd * lam * (z0 + mz)
    return lm, ez, ezz


def inner_relu(omega_c, r, Lc, c, bl, tau):
    """Closed form for one relu unit: the integrand is Gaussian on each side of h = 0."""
    w = omega_c[:, 0]
    L, cc, b = Lc[0, 0], c[0], bl[0]
    z0 = -w / L
    parts = []
    for upper in (False, True):
        a = r - cc * w if upper else r
        k = cc * L + b if upper else b
        s2 = tau + k * k
        lm, ez, ezz = _truncated(a * k / s2, tau / s2, z0, upper)
        lz = lm - 0.5 * a * a / s2 - 0.5 * np.log(2.0 * np.pi * s2)
        e = a - k * ez
        ee = a * a - 2.0 * a * k * ez + k * k * ezz
        eez = a * ez - k * ezz
        if upper:
            s = w + L * ez
            es = w * e + L * eez
            ss = w * w + 2.0 * w * L * ez + L * L * ezz
        else:
            s = es = ss = np.zeros_like(r)
        parts.append((lz, np.stack([ez, ezz, e, ee, eez, es, s, ss], -1)))
    lz = np.logaddexp(parts[0][0], parts[1][0])
    p = np.exp(parts[0][0] - lz)[..., None]
    mom = p * np.nan_to_num(parts[0][1]) + (1.0 - p) * np.nan_to_num(parts[1][1])
    return np.concatenate([lz[..., None], mom], -1)


# ------------------------------------------------------------------------------------------------- solution
@dataclass
class State:
    Q: float
    c: np.ndarray
    b0: float
    M: np.ndarray
    V: np.ndarray
    S: np.ndarray

    def copy(self):
        return State(self.Q, self.c.copy(), self.b0, self.M.copy(), self.V.copy(), self.S.copy())

    def vector(self):
        i = np.triu_indices(len(self.V))
        return np.concatenate([[np.log(self.Q)], self.c, [self.b0], self.M.ravel(), self.V[i], self.S[i]])

    def from_vector(self, x):
        m, d, k = len(self.c), len(self.V), self.M.shape[1]
        i = np.triu_indices(d)
        n = len(i[0])
        j = 0

        def take(size):
            nonlocal j
            j += size
            return x[j - size:j]

        Q = float(np.exp(take(1)[0]))
        c = take(m).copy()
        b0 = float(take(1)[0])
        M = take(d * k).reshape(d, k).copy()
        mats = []
        for floor in (1e-7, 0.0):
            A = np.zeros((d, d))
            A[i] = take(n)
            A = A + A.T - np.diag(np.diag(A))
            ev, U = np.linalg.eigh(A)
            if ev.min() < floor:
                A = (U * np.maximum(ev, floor)) @ U.T
            mats.append(A)
        return State(Q, c, b0, M, mats[0], mats[1])

    def to_dict(self):
        return dict(Q=self.Q, c=self.c.tolist(), b0=self.b0, M=self.M.tolist(), V=self.V.tolist(), S=self.S.tolist())

    @staticmethod
    def from_dict(d):
        return State(d["Q"], np.array(d["c"], float), d["b0"], np.array(d["M"], float),
                     np.array(d["V"], float), np.array(d["S"], float))


@dataclass
class Problem:
    act: str
    teacher: Teacher
    m: int
    alpha: float
    T: float = 0.05
    l0: float = 1.0
    l1: float = 1.0
    quad: Quadrature = None
    fixed_c: bool = False      # keep the readouts at their starting value (used by the stability check)

    def __post_init__(self):
        if self.quad is None:
            self.quad = Quadrature.default(self.m, self.teacher.k)
        self.kappa0, self.kappa1, self.kappas = kernel_coefficients(self.act, self.l0)
        self.Lambda = np.diag([1.0] + [self.l0] * self.m)
        if self.act == "relu" and self.m > 1:
            raise NotImplementedError("relu is implemented for m <= 1")

    # --------------------------------------------------------------------------------------- initial points
    def initial(self, directions=None, c=0.8, overlap=0.9):
        """m = 0: the prior.  m > 0: unit a seeded along the teacher direction (row a of `directions`)."""
        m, k, d = self.m, self.teacher.k, self.m + 1
        M = np.zeros((d, k))
        V = np.diag([0.6] + [0.15] * m)
        S = np.diag([0.2] + [0.04] * m)
        if m:
            if directions is None:
                directions = np.eye(k)[np.arange(m) % k]
            directions = np.atleast_2d(np.array(directions, float))
            M[1:] = overlap * directions / np.linalg.norm(directions, axis=1, keepdims=True)
        M[0] = 0.2
        cs = np.full(m, c) if np.isscalar(c) else np.array(c, float)
        return State(0.8, cs, 0.0, M, V, S)

    # ------------------------------------------------------------------------------------------- energetics
    def energetic(self, st):
        """G_E and the averages that enter the stationarity conditions."""
        m, k, d = self.m, self.teacher.k, self.m + 1
        qd = self.quad
        s = np.sqrt(st.Q * self.kappa1 / self.l1)
        TQ = self.T + st.Q * self.kappas / self.l1
        V, M = st.V, st.M
        q = st.S + M @ M.T
        Vcc = V[1:, 1:]
        beta = np.linalg.solve(Vcc, V[1:, 0]) if m else np.zeros(0)
        v = V[0, 0] - (V[0, 1:] @ beta if m else 0.0)
        tau = TQ + s * s * v
        Lc = np.linalg.cholesky(Vcc) if m else np.zeros((0, 0))

        # joint Gaussian of (eta, omega_c, omega_0), integrated in this order
        n = k + m + 1
        C = np.eye(n)
        C[:k, k:k + m] = M[1:].T
        C[:k, -1] = M[0]
        C[k:k + m, k:k + m] = q[1:, 1:]
        C[k:k + m, -1] = q[1:, 0]
        C[-1, -1] = q[0, 0]
        C = np.triu(C) + np.triu(C, 1).T
        L = psd_cholesky(C)

        if self.teacher.has_kink:                                # split the eta integral at the kink
            assert k == 1
            gl, glw = np.polynomial.legendre.leggauss(qd.n_eta_kink)
            x = np.concatenate([-4.5 + 4.5 * gl, 4.5 + 4.5 * gl])
            we = np.concatenate([glw, glw]) * 4.5 * np.exp(-0.5 * x * x) / SQ2PI
            xe = x[:, None]
        else:
            g = np.linspace(-qd.eta_max, qd.eta_max, qd.n_eta)
            xe, we = tensor([(g, (g[1] - g[0]) * np.exp(-0.5 * g * g) / SQ2PI)] * k)
        keep = we > 1e-12
        xe, we = xe[keep], we[keep] / we[keep].sum()
        xc, wc = tensor([gauss_hermite(qd.n_omega)] * m)
        keep = wc > 1e-11
        xc, wc = xc[keep], wc[keep] / wc[keep].sum()
        x0, w0 = gauss_hermite(qd.n_omega0)
        ne, nc, n0 = len(we), len(wc), len(w0)
        # distinct (eta, omega_c) points; omega_0 is attached to each of them
        base = np.concatenate([np.repeat(xe, nc, axis=0), np.tile(xc, (ne, 1))], axis=1)
        head = base @ L[:k + m, :k + m].T
        eta_u, omega_u = head[:, :k], head[:, k:]
        om0_u = (base @ L[-1, :k + m])[:, None] + L[-1, -1] * x0[None, :]             # (U, n0)
        r_u = (self.teacher(eta_u) - st.b0)[:, None] - s * om0_u
        eta = np.repeat(eta_u, n0, axis=0)
        omega_c = np.repeat(omega_u, n0, axis=0)
        om0, r = om0_u.ravel(), r_u.ravel()
        w = np.outer(np.outer(we, wc).ravel(), w0).ravel()

        slc, nmom = layout(m)
        bl = s * (beta @ Lc) if m else np.zeros(0)
        if m == 0:
            mom = np.stack([-0.5 * r * r / tau - 0.5 * np.log(2 * np.pi * tau), r, r * r], -1)
        elif self.act == "relu":
            mom = inner_relu(omega_c, r, Lc, st.c, bl, tau)
        else:
            mom = inner_erf(omega_u, r_u, Lc, st.c, bl, tau, qd).reshape(-1, nmom)

        get = {key: mom[:, sl] for key, sl in slc.items()}
        avg = {key: w @ val for key, val in get.items()}
        e, ee = get["e"][:, 0], get["ee"][:, 0]
        Eee, Ee = avg["ee"][0], avg["e"][0]
        var_e = w @ (ee - e * e)

        # derivatives in the coordinates t = B (h - omega) = (h_0 - omega_0 - beta (h_c - omega_c), h_c - omega_c)
        B = np.eye(d)
        B[0, 1:] = -beta
        Li = np.linalg.inv(Lc) if m else np.zeros((0, 0))
        ft = np.concatenate([(s / tau) * e[:, None], get["z"] @ Li], 1)               # (N, d)
        f = ft @ B
        K = np.zeros((d, d))
        K[0, 0] = s * s * var_e / tau ** 2 - s * s / tau
        if m:
            cov_ez = w @ (get["ez"] - e[:, None] * get["z"])
            zz = get["zz"].reshape(-1, m, m) - get["z"][:, :, None] * get["z"][:, None, :]
            cov_zz = np.tensordot(w, zz, 1)
            K[0, 1:] = K[1:, 0] = (s / tau) * (cov_ez @ Li)
            K[1:, 1:] = Li.T @ (cov_zz - np.eye(m)) @ Li
        H = B.T @ K @ B
        fw = f * w[:, None]
        ff = fw.T @ f
        feta = fw.T @ eta

        bLz_e = get["ez"] @ (beta @ Lc) if m else 0.0
        dG_ds = (w @ (om0 * e + bLz_e)) / tau + v * s * (Eee / tau ** 2 - 1.0 / tau)
        dG_dTQ = 0.5 * (Eee / tau ** 2 - 1.0 / tau)
        dG_dQ = dG_ds * s / (2.0 * st.Q) + dG_dTQ * self.kappas / self.l1
        out = dict(G=avg["logZ"][0], H=H, ff=ff, feta=feta, dG_dQ=dG_dQ, tau=tau,
                   dG_dc=avg["es"] / tau, dG_db0=Ee / tau, Ee=Ee, es=avg["es"], s=avg["s"],
                   ss=avg["ss"].reshape(m, m))
        return out

    # ------------------------------------------------------------------------------------------- stationarity
    def update(self, st):
        """One application of the fixed-point map."""
        a, m = self.alpha, self.m
        o = self.energetic(st)
        Vhat = -a * o["H"]
        qhat = a * o["ff"]
        Mhat = a * (o["feta"] - o["H"] @ st.M)
        A = self.Lambda + 0.5 * (Vhat + Vhat.T)
        ev, U = np.linalg.eigh(A)
        V = (U / np.maximum(ev, 0.05)) @ U.T
        M = V @ Mhat
        S = V @ qhat @ V
        # (c, b0): least-squares form of  alpha dG/dc = l1 c,  dG/db0 = 0
        phi1 = np.concatenate([o["s"], [1.0]])
        F = np.empty((m + 1, m + 1))
        F[:m, :m] = o["ss"]
        F[m, :] = F[:, m] = phi1
        theta = np.concatenate([st.c, [st.b0]])
        rhs = np.concatenate([o["es"], [o["Ee"]]]) + F @ theta
        reg = np.diag(np.concatenate([np.full(m, self.l1 * o["tau"] / a), [0.0]]))
        theta = np.linalg.solve(F + reg, rhs)
        if self.fixed_c:
            theta = np.concatenate([st.c, [st.b0 + o["Ee"]]])
        grad = 0.5 * (1.0 - st.Q) + a * st.Q * o["dG_dQ"]            # d Phi / d log Q
        Q = st.Q * np.exp(np.clip(grad / (0.5 * st.Q + 0.25 * a), -0.4, 0.4))
        return State(float(Q), theta[:m], float(theta[m]), M, V, 0.5 * (S + S.T))

    def residual(self, st):
        return np.max(np.abs(self.update(st).vector() - st.vector()))

    def solve(self, start, tol=2e-7, max_iter=1500, damping=0.6, memory=8, verbose=False):
        """Damped fixed-point iteration with Anderson acceleration."""
        st = start.copy()
        X, F = [], []
        best = np.inf
        for it in range(max_iter):
            x = st.vector()
            g = self.update(st).vector() - x
            err = np.max(np.abs(g))
            if verbose and it % 10 == 0:
                print(f"   it {it:4d} err {err:.2e} Q {st.Q:.4f} c {np.round(st.c, 4)} M {np.round(st.M, 3).tolist()}")
            if err < tol:
                return st, dict(converged=True, iterations=it, error=float(err))
            if err > 20 * best and len(X) > 2:                      # acceleration went astray: forget history
                X, F = [], []
            best = min(best, err)
            X.append(x)
            F.append(g)
            X, F = X[-memory:], F[-memory:]
            if it > 5 and len(X) > 1:
                dX = np.diff(np.array(X), axis=0).T
                dF = np.diff(np.array(F), axis=0).T
                gam = np.linalg.lstsq(dF, g, rcond=1e-10)[0]
                step = damping * g - (dX + damping * dF) @ gam
                n = np.linalg.norm(step)
                if n > 0.3:
                    step *= 0.3 / n
            else:
                step = damping * g
            st = st.from_vector(x + step)
        return st, dict(converged=False, iterations=max_iter, error=float(err))

    # ----------------------------------------------------------------------------------------------- outputs
    def entropic(self, st):
        d = self.m + 1
        q = st.S + st.M @ st.M.T
        return 0.5 * (np.linalg.slogdet(st.V)[1] + np.trace(np.linalg.solve(st.V, st.S)) + d
                      + np.linalg.slogdet(self.Lambda)[1] - np.trace(self.Lambda @ (st.V + q)))

    def free_entropy(self, st):
        return float(-0.5 * (st.Q - 1.0 - np.log(st.Q)) - 0.5 * self.l1 * st.c @ st.c
                     + self.entropic(st) + self.alpha * self.energetic(st)["G"])

    def test_loss(self, st):
        """E (g(eta) - f(x))^2 for a network drawn from the posterior (what the sampler's testLoss measures)."""
        m, k = self.m, self.teacher.k
        s = np.sqrt(st.Q * self.kappa1 / self.l1)
        R = st.V + st.S + st.M @ st.M.T
        C = np.block([[R, st.M], [st.M.T, np.eye(k)]])           # (h_0, h_c, eta)
        atoms = [(coef, m + 1 + j, act) for coef, j, act in self.teacher.terms]
        atoms.append((self.teacher.const - st.b0, None, "one"))
        atoms.append((-s, 0, "id"))
        atoms += [(-st.c[a], 1 + a, self.act) for a in range(m)]
        total = sum(ci * cj * pair_expectation(C, i, fi, j, fj)
                    for ci, i, fi in atoms for cj, j, fj in atoms)
        return float(total + st.Q * self.kappas / self.l1)

    def unit_observables(self, st):
        """Readout c and cosine with the teacher directions of every condensed unit."""
        R = st.V + st.S + st.M @ st.M.T
        return [dict(c=float(st.c[a]), cosine=(st.M[1 + a] / np.sqrt(R[1 + a, 1 + a])).tolist()) for a in range(self.m)]


def pair_expectation(C, i, fi, j, fj, n=200):
    """E fi(u_i) fj(u_j) for a centred Gaussian vector u of covariance C (index None: constant)."""
    if i is None and j is None:
        return 1.0
    if i is None:
        i, fi, j, fj = j, fj, i, fi
    gl, glw = np.polynomial.legendre.leggauss(n)
    x = np.concatenate([-4.5 + 4.5 * gl, 4.5 + 4.5 * gl])
    w = np.concatenate([4.5 * glw, 4.5 * glw]) * np.exp(-0.5 * x * x) / SQ2PI
    sd = np.sqrt(C[i, i])
    u = sd * x
    if j is None:
        return float(w @ activation(fi, u))
    rho = C[i, j] / C[i, i]
    return float(w @ (activation(fi, u) * smoothed(fj, rho * u, C[j, j] - rho * C[i, j])))
