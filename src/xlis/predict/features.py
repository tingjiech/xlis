"""Pair features derived from solo profiles, shared across accelerator types."""
from __future__ import annotations

from typing import Sequence

import numpy as np


def pair_features(solo: np.ndarray, families: Sequence[str], batch_sizes: Sequence[int]) -> np.ndarray:
    """Feature tensor ``[G, n, n, d]``: victim and aggressor family one-hots, log solo times,
    log batch sizes, and an accelerator-type one-hot."""
    n, G = solo.shape
    fams = sorted(set(families))
    F = len(fams)
    X = np.zeros((G, n, n, 2 * F + 4 + G))
    for g in range(G):
        for i in range(n):
            fi, bi = fams.index(families[i]), batch_sizes[i]
            for j in range(n):
                fj, bj = fams.index(families[j]), batch_sizes[j]
                v = np.zeros(2 * F + 4 + G)
                v[fi] = 1
                v[F + fj] = 1
                v[2 * F:2 * F + 4] = [np.log(solo[i, g]), np.log(solo[j, g]), np.log(bi), np.log(bj)]
                v[2 * F + 4 + g] = 1
                X[g, i, j] = v
    return X
