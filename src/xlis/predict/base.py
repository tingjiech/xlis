"""Common conventions of interference predictors.

Predictors work on a tensor ``Y`` of shape ``[G, n, n]`` holding the log-slowdown
``log s_g(i, j)`` of workload ``i`` co-located with workload ``j`` on accelerator type ``g``, and a
boolean mask ``observed`` of the same shape marking profiled entries. ``fit`` uses only observed
entries; ``predict`` returns a complete ``[G, n, n]`` tensor of log-slowdowns.
"""
from __future__ import annotations

import numpy as np


class Predictor:
    name = "predictor"

    def fit(self, Y: np.ndarray, observed: np.ndarray, features: np.ndarray | None = None) -> "Predictor":
        raise NotImplementedError

    def predict(self) -> np.ndarray:
        raise NotImplementedError


def log_slowdown(N: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Log-slowdown tensor and validity mask from normalized co-located throughput (0 = infeasible)."""
    valid = N > 0
    return np.where(valid, -np.log(np.where(valid, N, 1)), 0.0), valid


def pair_mask(rng: np.random.Generator, shape: tuple, fraction: float) -> np.ndarray:
    """Random profiling plan: each unordered pair (one co-location run) is profiled with probability
    ``fraction`` on each accelerator type, which reveals both directions of the pair."""
    G, n, _ = shape
    iu = np.triu_indices(n)
    m = np.zeros(shape, bool)
    for g in range(G):
        r = rng.random(len(iu[0])) < fraction
        a = np.zeros((n, n), bool)
        a[iu[0][r], iu[1][r]] = True
        m[g] = a | a.T
    return m
