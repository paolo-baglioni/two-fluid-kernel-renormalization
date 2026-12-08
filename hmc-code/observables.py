"""
observables.py -- what is measured on every saved NUTS sample of the hidden weights W.

Given W, the readouts v of f(x) = sum_i v_i phi_i(x), phi_i(x) = act(w_i . x / sqrt(N0)) / sqrt(N1), are Gaussian
under the posterior (Gaussian likelihood of variance T, prior N(0, 1/l1)):

    Cov = (l1 1 + Phi^T Phi / T)^-1,   vbar = Cov Phi^T y / T,                       Phi^{mu i} = phi_i(x^mu).

For P < N1 the same quantities are computed in the P x P form, Cov = (1/l1) [1 - Phi^T (l1 T 1 + Phi Phi^T)^-1 Phi].
From them:
    condensed units : |vbar_i| sqrt(l1) > thr  (thr prior standard deviations),
    Q               = l1 < vbar_i^2 + Cov_ii >  over the other (bulk) units: the bulk renormalization,
    gapped units    : the criterion of the Letter (units above thr AND separated by a gap from the rest): sort
                      z_i = |vbar_i| sqrt(l1) in decreasing order, keep the units with z_i > thr, find the largest
                      ratio z_(j) / z_(j+1) among them (including the last unit above thr against the first below)
                      and cut there: the j units above the cut are condensed (none if no unit is above thr),
    Qgap            = l1 < vbar_i^2 + Cov_ii >  over the units that are not gapped (Q_eff of the Letter),
    exact conditional losses E_v[(f - y)^2 | W] = (Phi vbar - y)^2 + diag(Phi Cov Phi^T), averaged over the points
                      (used as train / test loss by the --collapsed sampler, which has no sampled readouts).
collapsed_loglik(Phi, y, l1, T) = log N(y; 0, T 1 + Phi Phi^T / l1), the marginal likelihood with the readouts
integrated out, used by the --collapsed sampler.
"""
import jax
import jax.numpy as jnp
import jax.nn as jnn
import jax.scipy.special as jss
from jax.scipy.linalg import cho_factor, cho_solve


def activation(act):
    return {"tanh": jnp.tanh, "relu": jnn.relu, "linear": (lambda x: x), "erf": jss.erf}[act]


def make_features(act, N0, N1, L):
    """Phi(params, X) = z / sqrt(N1), (P, N1): last hidden layer, so that f = Phi @ w_out (BNNclass.forward)."""
    sigma = activation(act)

    def features(params, X):
        z = sigma(jnp.dot(X, params["w1"]) / jnp.sqrt(N0))
        for i in range(1, L):
            z = sigma(jnp.dot(z, params[f"w{i+1}"]) / jnp.sqrt(N1))
        return z / jnp.sqrt(N1)

    return features


def collapsed_loglik(Phi, y, l1, T):
    """log N(y; 0, A), A = T 1_P + Phi Phi^T / l1, up to the constant -P/2 log 2 pi."""
    P, N1 = Phi.shape
    if P <= N1:
        A = T * jnp.eye(P) + Phi @ Phi.T / l1
        c = cho_factor(A)
        quad = y @ cho_solve(c, y)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(c[0])))
    else:                                           # matrix determinant lemma / Woodbury in the N1 x N1 form
        Lam = l1 * jnp.eye(N1) + Phi.T @ Phi / T
        c = cho_factor(Lam)
        b = Phi.T @ y / T
        quad = y @ y / T - b @ cho_solve(c, b)
        logdet = P * jnp.log(T) + 2.0 * jnp.sum(jnp.log(jnp.diag(c[0]))) - N1 * jnp.log(l1)
    return -0.5 * quad - 0.5 * logdet


def make_readout_observables(features, l1, T, thr, x, y, xt, yt):
    """f(params) -> dict(Q, nCondensed, Qgap, nGap, trainLossExact, testLossExact, readoutMean) for one sample of the
    hidden weights.
    readoutMean = vbar sqrt(l1), the conditional readout means of the N1 units in prior standard deviations (unsorted,
    in the order of the units; saved with --saveReadouts, for the sorted spectrum of Fig. 1c)."""
    P = x.shape[0]

    def f(params):
        Phi = features(params, x)                   # (P, N1)
        Phit = features(params, xt)                 # (Pt, N1)
        N1 = Phi.shape[1]
        if P < N1:
            A = l1 * T * jnp.eye(P) + Phi @ Phi.T
            c = cho_factor(A)
            vbar = Phi.T @ cho_solve(c, y)
            B = cho_solve(c, Phi)                   # A^-1 Phi (P, N1)
            var = (1.0 - jnp.sum(Phi * B, axis=0)) / l1
            G = Phi @ Phi.T                          # (P, P)
            sig2_tr = (jnp.diag(G) - jnp.sum(G * cho_solve(c, G), axis=0)) / l1
            C = Phit @ Phi.T                         # (Pt, P)
            sig2_te = (jnp.sum(Phit ** 2, axis=1) - jnp.sum(C * cho_solve(c, C.T).T, axis=1)) / l1
        else:
            Lam = l1 * jnp.eye(N1) + Phi.T @ Phi / T
            c = cho_factor(Lam)
            vbar = cho_solve(c, Phi.T @ y / T)
            Cov = cho_solve(c, jnp.eye(N1))
            var = jnp.diag(Cov)
            sig2_tr = jnp.sum((Phi @ Cov) * Phi, axis=1)
            sig2_te = jnp.sum((Phit @ Cov) * Phit, axis=1)
        condensed = jnp.abs(vbar) * jnp.sqrt(l1) > thr
        bulk = ~condensed
        second = vbar ** 2 + var
        Q = l1 * jnp.sum(jnp.where(bulk, second, 0.0)) / jnp.maximum(jnp.sum(bulk), 1)
        gapped = gap_condensed(jnp.abs(vbar) * jnp.sqrt(l1), thr)
        Qgap = l1 * jnp.sum(jnp.where(gapped, 0.0, second)) / jnp.maximum(jnp.sum(~gapped), 1)
        return dict(Q=Q, nCondensed=jnp.sum(condensed).astype(jnp.float32),
                    Qgap=Qgap, nGap=jnp.sum(gapped).astype(jnp.float32),
                    trainLossExact=jnp.mean((Phi @ vbar - y) ** 2 + sig2_tr),
                    testLossExact=jnp.mean((Phit @ vbar - yt) ** 2 + sig2_te),
                    readoutMean=(vbar * jnp.sqrt(l1)).astype(jnp.float32))

    return f


def gap_condensed(z, thr):
    """Boolean mask of the condensed units by the criterion of the Letter: z sorted in decreasing order, the units
    with z > thr kept, cut at the largest ratio z_(j) / z_(j+1) among them (j = 1 ... number above thr, so the last
    unit above thr is compared with the first one below); the j units above the cut are condensed.  No unit above
    thr: none condensed."""
    N = z.shape[0]
    order = jnp.argsort(-z)                         # indices, largest z first
    a = z[order]
    nAbove = jnp.sum(a > thr)
    ratio = a[:-1] / jnp.maximum(a[1:], 1e-30)      # ratio[j] = z_(j+1) / z_(j+2) in 1-based ranks
    ratio = jnp.where(jnp.arange(N - 1) < nAbove, ratio, -jnp.inf)
    k = jnp.where(nAbove > 0, jnp.argmax(ratio) + 1, 0)
    rank = jnp.zeros(N, dtype=jnp.int32).at[order].set(jnp.arange(N, dtype=jnp.int32))
    return rank < k


def map_over_samples(fn, samples, L, has_readout):
    """Apply fn(params) to every saved sample sequentially (jax.lax.map: one P x P solve at a time)."""
    keys = [f"w{j+1}" for j in range(L)] + (["w_out"] if has_readout else [])
    return jax.lax.map(fn, {k: samples[k] for k in keys})
