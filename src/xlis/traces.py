"""Arrival processes and uplink capacity series."""
from __future__ import annotations

import numpy as np


def rescale_arrivals(times: np.ndarray, rate: float, duration: float, offset: float = 0.0) -> np.ndarray:
    """Time-scales an arrival trace to a target mean rate and cuts a window of ``duration`` seconds.

    The trace is tiled as often as needed, so any window length can be produced while the burst
    structure of the original trace is preserved. ``offset`` (a fraction in [0, 1)) selects the
    starting point inside the trace.
    """
    a = np.sort(np.asarray(times, dtype=float))
    a = a * (len(a) / a.max()) / rate
    span = a.max()
    shift = offset * span
    reps = int(np.ceil((duration + shift) / span)) + 1
    a = np.concatenate([a + k * span for k in range(reps)]) - shift
    return a[(a >= 0) & (a < duration)]


def poisson_arrivals(rate: float, duration: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = rng.poisson(rate * duration)
    return np.sort(rng.uniform(0.0, duration, n))


def constant_capacity(mbps: float, seconds: int = 3600) -> np.ndarray:
    """Per-second capacity series (Mbps) of a link with fixed capacity."""
    return np.full(seconds, float(mbps))


def markov_capacity(levels_mbps, stay: float = 0.9, seconds: int = 3600, seed: int = 0) -> np.ndarray:
    """Per-second capacity series that switches between discrete levels (simple on-off style link)."""
    rng = np.random.default_rng(seed)
    levels = np.asarray(levels_mbps, dtype=float)
    k = 0
    out = np.empty(seconds)
    for t in range(seconds):
        if rng.random() > stay:
            k = int(rng.integers(0, len(levels)))
        out[t] = levels[k]
    return out
