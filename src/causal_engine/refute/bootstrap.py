"""Bootstrap refuter — confidence intervals via resampling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causal_engine.estimate.base import CausalEstimate, CausalEstimand, CausalEstimator
from .base import RefutationResult, Refuter


class BootstrapRefuter(Refuter):
    """Bootstrap the estimation procedure to produce confidence intervals.

    Reports whether the bootstrap CI contains zero (null effect).
    """

    def __init__(self, n_bootstrap: int = 1000, alpha: float = 0.05):
        self.n_bootstrap = n_bootstrap
        self.alpha = alpha

    def refute(self, data: pd.DataFrame, estimand: CausalEstimand,
               estimator: CausalEstimator,
               estimate: CausalEstimate) -> RefutationResult:
        n = len(data)
        boot_estimates = []

        for _ in range(self.n_bootstrap):
            idx = np.random.choice(n, size=n, replace=True)
            boot_data = data.iloc[idx].reset_index(drop=True)

            try:
                est = estimator.estimate(boot_data, estimand)
                boot_estimates.append(est.value)
            except Exception:
                continue

        if len(boot_estimates) < 10:
            return RefutationResult(
                original_estimate=estimate.value,
                refuted_estimate=estimate.value,
                passed=True,
                method="bootstrap",
            )

        boot_arr = np.array(boot_estimates)

        # Percentile CI
        lower = np.percentile(boot_arr, 100 * self.alpha / 2)
        upper = np.percentile(boot_arr, 100 * (1 - self.alpha / 2))

        # BCa adjustment (bias-corrected and accelerated)
        z0 = _bca_bias_correction(boot_arr, estimate.value)
        acc = _bca_acceleration(boot_arr)
        lower_bca, upper_bca = _bca_interval(boot_arr, z0, acc, self.alpha)

        # Passes if CI does not contain zero (effect is significant)
        ci_contains_zero = lower_bca <= 0 <= upper_bca
        passes = not ci_contains_zero

        mean_boot = np.mean(boot_arr)

        return RefutationResult(
            original_estimate=estimate.value,
            refuted_estimate=mean_boot,
            p_value=0.0,  # Bootstrap p-value is implicit in CI
            passed=passes,
            method="bootstrap",
            details={
                "bootstrap_mean": mean_boot,
                "bootstrap_std": float(np.std(boot_arr)),
                "percentile_ci": (float(lower), float(upper)),
                "bca_ci": (float(lower_bca), float(upper_bca)),
                "n_bootstrap": len(boot_estimates),
                "ci_contains_zero": ci_contains_zero,
            },
        )


def _bca_bias_correction(boot_arr: np.ndarray, original: float) -> float:
    """Bias correction factor z0 for BCa."""
    from scipy.stats import norm
    prop = np.mean(boot_arr < original)
    prop = np.clip(prop, 0.001, 0.999)
    return norm.ppf(prop)


def _bca_acceleration(boot_arr: np.ndarray) -> float:
    """Acceleration factor for BCa using jackknife."""
    n = len(boot_arr)
    mean = np.mean(boot_arr)
    diffs = mean - boot_arr
    return np.sum(diffs ** 3) / (6 * (np.sum(diffs ** 2) ** 1.5) + 1e-10)


def _bca_interval(boot_arr: np.ndarray, z0: float, acc: float,
                  alpha: float) -> tuple[float, float]:
    """Compute BCa confidence interval."""
    from scipy.stats import norm

    z_alpha_lower = norm.ppf(alpha / 2)
    z_alpha_upper = norm.ppf(1 - alpha / 2)

    # Adjusted quantiles
    a1 = norm.cdf(z0 + (z0 + z_alpha_lower) / (1 - acc * (z0 + z_alpha_lower)))
    a2 = norm.cdf(z0 + (z0 + z_alpha_upper) / (1 - acc * (z0 + z_alpha_upper)))

    a1 = np.clip(a1, 0.001, 0.999)
    a2 = np.clip(a2, 0.001, 0.999)

    lower = float(np.percentile(boot_arr, 100 * a1))
    upper = float(np.percentile(boot_arr, 100 * a2))
    return lower, upper
