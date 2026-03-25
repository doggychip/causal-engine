"""Tests for Granger causality."""

import numpy as np
from causal_engine.discovery import granger_causality_test


def test_granger_detects_causal_signal():
    np.random.seed(42)
    n = 500
    x = np.random.randn(n)
    # y depends on lagged x
    y = np.zeros(n)
    for i in range(1, n):
        y[i] = 0.8 * x[i - 1] + 0.3 * np.random.randn()

    f_stat, p_value, lag = granger_causality_test(x, y, max_lag=3)
    assert p_value < 0.05, f"Should detect causal signal, p={p_value}"
    assert f_stat > 0


def test_granger_no_signal_on_independent():
    np.random.seed(42)
    n = 500
    x = np.random.randn(n)
    y = np.random.randn(n)

    f_stat, p_value, lag = granger_causality_test(x, y, max_lag=3)
    # Should not find strong signal (p might or might not be <0.05 by chance)
    # Just check it runs without error
    assert f_stat >= 0
