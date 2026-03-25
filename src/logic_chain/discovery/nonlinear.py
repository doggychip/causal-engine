"""Nonlinear causality: Mutual Information and HSIC kernel test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mutual_info_score


def compute_lagged_mi(x: np.ndarray, y: np.ndarray,
                      lag: int = 1, bins: int = 8) -> float:
    """Mutual information between x_{t-lag} and y_t (nonlinear dependence)."""
    n = len(x)
    if n < lag + 20:
        return 0.0

    x_lagged = x[:-lag] if lag > 0 else x
    y_current = y[lag:] if lag > 0 else y

    mask = ~(np.isnan(x_lagged) | np.isnan(y_current))
    x_lagged = x_lagged[mask]
    y_current = y_current[mask]

    if len(x_lagged) < 20 or np.std(x_lagged) < 1e-10 or np.std(y_current) < 1e-10:
        return 0.0

    try:
        x_binned = pd.qcut(x_lagged, q=bins, labels=False, duplicates='drop')
        y_binned = pd.qcut(y_current, q=bins, labels=False, duplicates='drop')
    except ValueError:
        return 0.0

    mask2 = ~(np.isnan(x_binned) | np.isnan(y_binned))
    if mask2.sum() < 20:
        return 0.0

    return mutual_info_score(x_binned[mask2], y_binned[mask2])


def hsic_test(x: np.ndarray, y: np.ndarray,
              sigma_x: float | None = None,
              sigma_y: float | None = None,
              n_perm: int = 200) -> tuple[float, float]:
    """Hilbert-Schmidt Independence Criterion (kernel-based nonlinear dependence).

    Returns (hsic_statistic, p_value).
    """
    n = len(x)
    if n < 20:
        return 0.0, 1.0

    x = x.reshape(-1, 1) if x.ndim == 1 else x
    y = y.reshape(-1, 1) if y.ndim == 1 else y

    if sigma_x is None:
        dists_x = np.abs(x - x.T)
        sigma_x = np.median(dists_x[dists_x > 0]) + 1e-10
    if sigma_y is None:
        dists_y = np.abs(y - y.T)
        sigma_y = np.median(dists_y[dists_y > 0]) + 1e-10

    K = np.exp(-0.5 * (x - x.T) ** 2 / sigma_x ** 2)
    L = np.exp(-0.5 * (y - y.T) ** 2 / sigma_y ** 2)

    H = np.eye(n) - np.ones((n, n)) / n
    Kc = H @ K @ H
    Lc = H @ L @ H

    hsic_stat = np.trace(Kc @ Lc) / ((n - 1) ** 2)

    null_dist = []
    for _ in range(n_perm):
        perm = np.random.permutation(n)
        L_perm = L[perm][:, perm]
        Lc_perm = H @ L_perm @ H
        null_dist.append(np.trace(Kc @ Lc_perm) / ((n - 1) ** 2))

    p_value = np.mean(np.array(null_dist) >= hsic_stat)
    return hsic_stat, p_value
