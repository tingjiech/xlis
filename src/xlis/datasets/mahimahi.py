"""Cellular link traces in Mahimahi format (https://github.com/ravinet/mahimahi).

Each line is the millisecond timestamp of a delivery opportunity for one 1500-byte packet.
"""
from __future__ import annotations

import numpy as np


def load_capacity(path) -> np.ndarray:
    """Per-second capacity in Mbps."""
    x = np.loadtxt(path)
    per_second = np.bincount((x // 1000).astype(int))
    return per_second * 1500 * 8 / 1e6
