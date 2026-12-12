"""
teacher_data.py -- Gaussian inputs with a multi-index teacher, the data the sampler does not provide.

    x ~ N(0, 1_N0),   eta = Theta^T x in R^k,   Theta^T Theta = 1_k,   y = sum_a w_a g(eta_a)   (noiseless)

Figure 3 (c, f) uses k = 2, g = erf, weights (1, gamma).

Conventions follow data.py (single_index): the first teacher direction, the training inputs and the test
inputs come from np.random.RandomState(dataSeed) in the same order, so weights (1, 0) reproduce the sampler's
single-index data bit for bit.  The other directions come from independent streams and are orthonormalised
against the previous ones.  Arrays are returned as float32, as in the sampler.
"""
import numpy as np
from scipy.special import erf


class MultiIndexTeacherData:
    def __init__(self, N0, weights, dataSeed=1234, g=erf):
        self.N0 = int(N0)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.k = len(self.weights)
        if not 1 <= self.k <= self.N0:
            raise ValueError("need 1 <= k <= N0")
        self.dataSeed = int(dataSeed)
        self.g = g
        self._rng = None
        self.theta = None

    def _directions(self):
        """(N0, k) with orthonormal columns; also returns the generator positioned before the inputs."""
        rng = np.random.RandomState(self.dataSeed)
        theta = np.zeros((self.N0, self.k))
        for a in range(self.k):
            source = rng if a == 0 else np.random.RandomState([self.dataSeed, a])
            v = source.randn(self.N0)
            for _ in range(2):                                  # Gram-Schmidt, twice for accuracy
                v -= theta[:, :a] @ (theta[:, :a].T @ v)
            theta[:, a] = v / np.linalg.norm(v)
        return theta, rng

    def labels(self, x):
        return self.g(x @ self.theta) @ self.weights

    def make(self, P, Pt):
        """x (P, N0), y (P,), xt (Pt, N0), yt (Pt,)."""
        self.theta, rng = self._directions()
        x = rng.randn(P, self.N0)
        y = self.labels(x)
        xt = rng.randn(Pt, self.N0)
        yt = self.labels(xt)
        return tuple(a.astype(np.float32) for a in (x, y, xt, yt))
