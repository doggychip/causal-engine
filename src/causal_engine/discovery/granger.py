"""Granger causality test."""

from __future__ import annotations

import numpy as np
from numpy.linalg import lstsq
from scipy import stats


def granger_causality_test(series_x: np.ndarray, series_y: np.ndarray,
                           max_lag: int = 5) -> tuple[float, float, int]:
    """Granger F-test: does X improve prediction of Y beyond Y's own lags?

    Returns (best_f_stat, best_p_value, best_lag).
    """
    n = len(series_x)
    best_f, best_p, best_lag = 0.0, 1.0, 1

    for lag in range(1, max_lag + 1):
        if n <= 2 * lag + 2:
            continue

        Y = series_y[lag:]
        Y_lags = np.column_stack([series_y[lag - i - 1:n - i - 1] for i in range(lag)])
        ones = np.ones((len(Y), 1))
        X_restricted = np.hstack([ones, Y_lags])
        X_lags = np.column_stack([series_x[lag - i - 1:n - i - 1] for i in range(lag)])
        X_unrestricted = np.hstack([ones, Y_lags, X_lags])

        res_r, _, _, _ = lstsq(X_restricted, Y, rcond=None)
        res_u, _, _, _ = lstsq(X_unrestricted, Y, rcond=None)

        rss_r = np.sum((Y - X_restricted @ res_r) ** 2)
        rss_u = np.sum((Y - X_unrestricted @ res_u) ** 2)

        n_obs = len(Y)
        df1 = X_unrestricted.shape[1] - X_restricted.shape[1]
        df2 = n_obs - X_unrestricted.shape[1]

        if rss_u <= 0 or df2 <= 0 or df1 <= 0:
            continue

        f_stat = ((rss_r - rss_u) / df1) / (rss_u / df2)
        p_value = 1 - stats.f.cdf(f_stat, df1, df2)

        if f_stat > best_f:
            best_f, best_p, best_lag = f_stat, p_value, lag

    return best_f, best_p, best_lag
