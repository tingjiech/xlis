"""Baseline interference predictors."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

from .base import Predictor
from .optim import adam


class DeviceMean(Predictor):
    """Mean observed log-slowdown of each accelerator type."""

    name = "Device-Mean"

    def fit(self, Y, observed, features=None):
        self.shape = Y.shape
        self.mu = np.array([np.mean(Y[g][observed[g]]) for g in range(Y.shape[0])])
        return self

    def predict(self):
        G, n, _ = self.shape
        return np.repeat(self.mu[:, None, None], n, 1).repeat(n, 2)


class AdditiveSP(Predictor):
    """Scalar victim sensitivity plus scalar aggressor pressure per accelerator type (Bubble-Up style)."""

    name = "Additive-SP"

    def __init__(self, reg: float = 0.05, steps: int = 1500, lr: float = 0.05):
        self.reg, self.steps, self.lr = reg, steps, lr

    def fit(self, Y, observed, features=None):
        G, n, _ = Y.shape
        M, Y0, lam = observed.astype(float), np.where(observed, Y, 0), self.reg
        p = dict(mu=np.zeros((G, 1, 1)), a=np.zeros((G, n, 1)), c=np.zeros((G, 1, n)))

        def grad(p):
            R = (p["mu"] + p["a"] + p["c"] - Y0) * M
            cnt = max(M.sum(), 1)
            return dict(mu=2 * R.sum((1, 2), keepdims=True) / cnt,
                        a=2 * R.sum(2, keepdims=True) / cnt + 2 * lam * p["a"] / cnt,
                        c=2 * R.sum(1, keepdims=True) / cnt + 2 * lam * p["c"] / cnt)

        self.p = adam(p, grad, self.steps, self.lr)
        return self

    def predict(self):
        p = self.p
        return p["mu"] + p["a"] + p["c"]


class PerDeviceMF(Predictor):
    """Biased low-rank factorization per accelerator type (collaborative filtering, Paragon style).

    ``y_gij = mu_g + a_gi + c_gj + <u_gi, v_gj>``: victim sensitivity, aggressor pressure and
    ``rank`` latent contention channels.
    """

    name = "Per-Device MF"

    def __init__(self, rank: int = 3, reg: float = 0.05, seed: int = 0, steps: int = 3000, lr: float = 0.03):
        self.rank, self.reg, self.seed, self.steps, self.lr = rank, reg, seed, steps, lr

    def fit(self, Y, observed, features=None):
        G, n, _ = Y.shape
        rng = np.random.default_rng(self.seed)
        M, Y0, lam = observed.astype(float), np.where(observed, Y, 0), self.reg
        p = dict(mu=np.zeros((G, 1, 1)), a=np.zeros((G, n, 1)), c=np.zeros((G, 1, n)),
                 U=0.1 * rng.standard_normal((G, n, self.rank)), V=0.1 * rng.standard_normal((G, n, self.rank)))

        def grad(p):
            P = p["mu"] + p["a"] + p["c"] + np.einsum("gir,gjr->gij", p["U"], p["V"])
            R = (P - Y0) * M
            cnt = max(M.sum(), 1)
            return dict(mu=2 * R.sum((1, 2), keepdims=True) / cnt,
                        a=2 * R.sum(2, keepdims=True) / cnt + 2 * lam * p["a"] / cnt,
                        c=2 * R.sum(1, keepdims=True) / cnt + 2 * lam * p["c"] / cnt,
                        U=2 * np.einsum("gij,gjr->gir", R, p["V"]) / cnt + 2 * lam * p["U"] / cnt,
                        V=2 * np.einsum("gij,gir->gjr", R, p["U"]) / cnt + 2 * lam * p["V"] / cnt)

        self.p = adam(p, grad, self.steps, self.lr)
        return self

    def predict(self):
        p = self.p
        return p["mu"] + p["a"] + p["c"] + np.einsum("gir,gjr->gij", p["U"], p["V"])


class FeatureGBT(Predictor):
    """Gradient-boosted trees on solo-profile pair features, pooled across accelerator types."""

    name = "Feature-GBT"

    def __init__(self, n_estimators: int = 300, max_depth: int = 3, learning_rate: float = 0.05,
                 subsample: float = 0.8, random_state: int = 0):
        self.kw = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
                       subsample=subsample, random_state=random_state)

    def fit(self, Y, observed, features=None):
        if features is None:
            raise ValueError("FeatureGBT needs pair features")
        self.X, self.shape = features, Y.shape
        idx = np.argwhere(observed)
        self.model = GradientBoostingRegressor(**self.kw).fit(self.X[idx[:, 0], idx[:, 1], idx[:, 2]], Y[observed])
        return self

    def predict(self):
        G, n, _ = self.shape
        return self.model.predict(self.X.reshape(-1, self.X.shape[-1])).reshape(G, n, n)
