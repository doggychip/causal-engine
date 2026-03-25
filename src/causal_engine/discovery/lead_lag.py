"""Lead-lag analysis via cross-correlation."""

from __future__ import annotations

import numpy as np


def lead_lag_cross_correlation(x: np.ndarray, y: np.ndarray,
                               max_lag: int = 10
                               ) -> tuple[int, float]:
    """Find which series leads/lags via cross-correlation.

    Returns (best_lag, best_correlation).
    Positive lag means x leads y.
    """
    if np.std(x) < 1e-10 or np.std(y) < 1e-10 or len(x) < 30:
        return 0, 0.0

    x_norm = (x - np.mean(x)) / (np.std(x) + 1e-10)
    y_norm = (y - np.mean(y)) / (np.std(y) + 1e-10)

    best_lag, best_corr = 0, 0.0
    for lag in range(-max_lag, max_lag + 1):
        if lag > 0:
            c = np.corrcoef(x_norm[:-lag], y_norm[lag:])[0, 1]
        elif lag < 0:
            c = np.corrcoef(x_norm[-lag:], y_norm[:lag])[0, 1]
        else:
            c = np.corrcoef(x_norm, y_norm)[0, 1]

        if abs(c) > abs(best_corr):
            best_lag, best_corr = lag, c

    return best_lag, best_corr
