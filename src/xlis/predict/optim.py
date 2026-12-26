"""Minimal Adam optimizer over a dictionary of numpy parameters."""
from __future__ import annotations

import numpy as np


def adam(params: dict, grad_fn, steps: int = 3000, lr: float = 0.03, b1: float = 0.9, b2: float = 0.999,
         eps: float = 1e-8) -> dict:
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v2 = {k: np.zeros_like(v) for k, v in params.items()}
    for t in range(1, steps + 1):
        g = grad_fn(params)
        for k in params:
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            v2[k] = b2 * v2[k] + (1 - b2) * g[k] ** 2
            params[k] -= lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v2[k] / (1 - b2 ** t)) + eps)
    return params
