"""SPF-X: sensitivity-pressure factorization with cross-device transfer.

Two channels are blended per accelerator type:

* channel A, a per-device biased factorization (``PerDeviceMF``) that captures pair-specific,
  asymmetric contention;
* channel B, a gradient-boosted regressor on solo-profile features (``FeatureGBT``) that transfers
  structure across accelerator generations and to sparsely profiled workloads.

The blend weight of each device is chosen from a grid by K-fold cross-validation over unordered
pairs. The out-of-fold residuals are kept for conformal calibration (see ``conformal``).
"""
from __future__ import annotations

import numpy as np

from .base import Predictor
from .baselines import FeatureGBT, PerDeviceMF


class SPFX(Predictor):
    name = "SPF-X"

    def __init__(self, seed: int = 0, folds: int = 4, alpha: float = 0.1, grid=np.linspace(0, 1, 11)):
        self.seed, self.folds, self.alpha, self.grid = seed, folds, alpha, grid

    def _fit_channels(self, Y, observed, features):
        A = PerDeviceMF(seed=self.seed).fit(Y, observed).predict()
        B = FeatureGBT().fit(Y, observed, features).predict()
        return A, B

    def fit(self, Y, observed, features=None):
        G, n, _ = Y.shape
        rng = np.random.default_rng(self.seed)
        fold = rng.integers(0, self.folds, (G, n, n))
        fold = np.minimum(fold, np.transpose(fold, (0, 2, 1)))  # both directions of a pair share a fold
        oofA, oofB = np.zeros_like(Y), np.zeros_like(Y)
        for k in range(self.folds):
            tr, te = observed & (fold != k), observed & (fold == k)
            if te.sum() == 0 or tr.sum() < 10:
                continue
            A, B = self._fit_channels(Y, tr, features)
            oofA[te], oofB[te] = A[te], B[te]
        self.weights = np.zeros(G)
        for g in range(G):
            m = observed[g]
            if m.sum() < 8:
                self.weights[g] = 0.5
                continue
            errs = [np.mean(np.abs(w * oofA[g][m] + (1 - w) * oofB[g][m] - Y[g][m])) for w in self.grid]
            self.weights[g] = self.grid[int(np.argmin(errs))]
        A, B = self._fit_channels(Y, observed, features)
        w = self.weights[:, None, None]
        self.P = w * A + (1 - w) * B
        self.oof = w * oofA + (1 - w) * oofB
        self.observed = observed
        self.residuals = np.where(observed, Y - self.oof, np.nan)
        return self

    def predict(self):
        return self.P

    def upper(self, alpha: float | None = None) -> np.ndarray:
        """Log-space upper envelope with one split-conformal margin per accelerator type.

        For very small calibration sets the largest residual is used, and 0.3 if a type has none.
        """
        alpha = self.alpha if alpha is None else alpha
        G = self.P.shape[0]
        q = np.zeros(G)
        for g in range(G):
            r = self.residuals[g][self.observed[g]]
            if len(r) == 0:
                q[g] = 0.3
                continue
            k = min(len(r) - 1, int(np.ceil((len(r) + 1) * (1 - alpha))) - 1)
            q[g] = np.sort(r)[max(k, 0)]
        return self.P + q[:, None, None]
