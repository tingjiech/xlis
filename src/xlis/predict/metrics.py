"""Accuracy metrics of slowdown predictions."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def prediction_metrics(Y, P, test, threshold: float = 1.5) -> dict:
    st, sp = np.exp(Y[test]), np.exp(np.maximum(P[test], 0))
    return dict(mae=float(np.mean(np.abs(st - sp))), mape=float(np.mean(np.abs(st - sp) / st) * 100),
                spear=float(spearmanr(st, sp).correlation), acc=float(np.mean((st <= threshold) == (sp <= threshold)) * 100))
