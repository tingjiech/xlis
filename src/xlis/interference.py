"""Pairwise co-location slowdown tables.

A slowdown table ``S`` has shape ``[G, M, M]``: ``S[g, i, j]`` is the factor by which model ``i``
slows down on an accelerator of type ``g`` while model ``j`` runs next to it. Pairs that cannot share
an accelerator (for instance because their joint memory footprint does not fit) are marked with
``inf``. With more than one co-runner, pairwise contention is composed additively.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

INF = float("inf")


def compose(S, g: int, m: int, others: Sequence[int]) -> float:
    """Slowdown of model ``m`` on type ``g`` with co-runner models ``others``."""
    if not others:
        return 1.0
    if len(others) == 1:
        return S[g][m][others[0]]
    return 1.0 + sum(S[g][m][o] - 1.0 for o in others)


def compatible(compat, g: int, m: int, others: Sequence[int]) -> bool:
    """True if model ``m`` may run on type ``g`` next to every model in ``others``."""
    return all(compat[g][m][o] and compat[g][o][m] for o in others)


def from_normalized_throughput(N: np.ndarray) -> np.ndarray:
    """Converts normalized co-located throughput (co-located / solo, 0 = infeasible) to slowdowns."""
    N = np.asarray(N, dtype=float)
    ok = N > 0
    return np.where(ok, 1.0 / np.where(ok, N, 1.0), INF)


def oblivious(compat: np.ndarray) -> np.ndarray:
    """Slowdown table of an interference-oblivious scheduler: 1 for feasible pairs, ``inf`` otherwise."""
    return np.where(compat, 1.0, INF)


def with_compat(S: np.ndarray, compat: np.ndarray) -> np.ndarray:
    """Marks infeasible pairs of an estimated table with ``inf``."""
    return np.where(compat, S, INF)


def perturb(S: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Multiplicative log-normal noise in log space, clipped at a slowdown of 1."""
    if sigma == 0:
        return S
    z = rng.standard_normal(S.shape)
    finite = np.isfinite(S)
    return np.where(finite, np.exp(np.maximum(np.log(np.where(finite, S, 1)) + sigma * z, 0)), INF)
