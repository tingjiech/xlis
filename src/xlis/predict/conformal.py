"""One-sided conformal envelopes for predicted slowdowns.

All calibrators take the out-of-fold residuals of a predictor (``Y - oof`` on profiled entries) and
return an additive log-space margin ``Q[g, i]`` for victim ``i`` on accelerator type ``g``; the
upper envelope of the slowdown is ``exp(prediction + Q)``.

* ``device_margin``: one split-conformal quantile per accelerator type (the default of XLIS);
* ``mondrian_margin``: one quantile per (accelerator type, victim family) group;
* ``shrunk_group_margin``: group quantiles shrunk toward the device-level quantile and device-level
  quantiles shrunk toward the pooled quantile, with weights ``n / (n + eta)`` (HACC-style post-hoc
  shrinkage transferred from forecast horizons to accelerator and model groups).
"""
from __future__ import annotations

import numpy as np


def conformal_quantile(r: np.ndarray, alpha: float) -> float:
    """The ceil((n+1)(1-alpha))-th smallest residual; ``inf`` if there are too few residuals."""
    n = len(r)
    if n == 0:
        return np.inf
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(np.sort(r)[k - 1])


def device_margin(residuals: np.ndarray, observed: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    G, n, _ = residuals.shape
    pooled = conformal_quantile(residuals[observed], alpha)
    q = np.array([conformal_quantile(residuals[g][observed[g]], alpha) for g in range(G)])
    return np.repeat(np.where(np.isfinite(q), q, pooled)[:, None], n, 1)


def mondrian_margin(residuals, observed, groups: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    G, n, _ = residuals.shape
    pooled = conformal_quantile(residuals[observed], alpha)
    out = np.zeros((G, n))
    for g in range(G):
        qd = conformal_quantile(residuals[g][observed[g]], alpha)
        for f in range(groups.max() + 1):
            vict = groups == f
            qf = conformal_quantile(residuals[g][observed[g] & vict[:, None]], alpha)
            out[g, vict] = qf if np.isfinite(qf) else (qd if np.isfinite(qd) else pooled)
    return out


def shrunk_group_margin(residuals, observed, groups: np.ndarray, alpha: float = 0.1, eta: float = 10.0) -> np.ndarray:
    G, n, _ = residuals.shape
    pooled = conformal_quantile(residuals[observed], alpha)
    out = np.zeros((G, n))
    for g in range(G):
        ng = observed[g].sum()
        qd = conformal_quantile(residuals[g][observed[g]], alpha)
        qd_s = (ng * (qd if np.isfinite(qd) else pooled) + eta * pooled) / (ng + eta)
        for f in range(groups.max() + 1):
            vict = groups == f
            r = residuals[g][observed[g] & vict[:, None]]
            qe = float(np.quantile(r, 1 - alpha, method="higher")) if len(r) > 0 else qd_s
            w = len(r) / (len(r) + eta)
            out[g, vict] = w * qe + (1 - w) * qd_s
    return out


def coverage_report(Y, prediction, margin, test, groups, min_group: int = 10) -> dict:
    """Coverage of unprofiled entries, worst coverage over (type, family) groups, mean width in slowdown units."""
    G, n, _ = Y.shape
    U = prediction + margin[:, :, None]
    width = np.exp(np.maximum(U[test], 0)) - np.exp(np.maximum(prediction[test], 0))
    covs = []
    for g in range(G):
        for f in range(groups.max() + 1):
            m = test[g] & (groups == f)[:, None]
            if m.sum() >= min_group:
                covs.append(np.mean(Y[g][m] <= U[g][m]))
    return dict(cov=float(np.mean(Y[test] <= U[test])), worst=float(min(covs)) if covs else float("nan"),
                width=float(np.mean(width)), width_med=float(np.median(width)))
