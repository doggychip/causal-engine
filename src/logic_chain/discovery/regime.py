"""Regime transition analysis — what conditions precede regime changes."""

from __future__ import annotations

import numpy as np
from scipy import stats


def regime_transition_test(onset_values: np.ndarray,
                           baseline_values: np.ndarray
                           ) -> dict:
    """Mann-Whitney U test comparing onset vs baseline periods.

    Returns dict with onset_mean, baseline_mean, effect, p_value, significant.
    """
    onset_clean = onset_values[~np.isnan(onset_values)]
    baseline_clean = baseline_values[~np.isnan(baseline_values)]

    if len(onset_clean) < 3 or len(baseline_clean) < 3:
        return {
            "onset_mean": float(np.nanmean(onset_values)) if len(onset_clean) > 0 else 0.0,
            "baseline_mean": float(np.nanmean(baseline_values)) if len(baseline_clean) > 0 else 0.0,
            "effect": 0.0,
            "p_value": 1.0,
            "significant": False,
        }

    stat, p = stats.mannwhitneyu(onset_clean, baseline_clean, alternative='two-sided')
    effect = float(np.mean(onset_clean) - np.mean(baseline_clean))

    return {
        "onset_mean": round(float(np.mean(onset_clean)), 3),
        "baseline_mean": round(float(np.mean(baseline_clean)), 3),
        "effect": round(effect, 3),
        "p_value": round(float(p), 4),
        "significant": p < 0.05,
    }
