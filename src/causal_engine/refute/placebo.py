"""Placebo treatment refuter — permute treatment to check if effect disappears."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from causal_engine.estimate.base import CausalEstimate, CausalEstimand, CausalEstimator
from .base import RefutationResult, Refuter


class PlaceboTreatmentRefuter(Refuter):
    """Replace treatment with a random permutation and re-estimate.

    If the original finding is real, the placebo estimate should be ~0.
    If placebo estimate is significantly different from 0, the original
    finding is suspect.
    """

    def __init__(self, n_permutations: int = 100):
        self.n_permutations = n_permutations

    def refute(self, data: pd.DataFrame, estimand: CausalEstimand,
               estimator: CausalEstimator,
               estimate: CausalEstimate) -> RefutationResult:
        placebo_estimates = []

        for _ in range(self.n_permutations):
            placebo_data = data.copy()
            placebo_data[estimand.treatment] = np.random.permutation(
                placebo_data[estimand.treatment].values
            )
            placebo_est = estimator.estimate(placebo_data, estimand)
            placebo_estimates.append(placebo_est.value)

        placebo_arr = np.array(placebo_estimates)
        mean_placebo = np.mean(placebo_arr)
        std_placebo = np.std(placebo_arr) + 1e-10

        # p-value: is the original estimate consistent with the placebo distribution?
        z = abs(estimate.value - mean_placebo) / std_placebo
        p_value = 2 * (1 - stats.norm.cdf(z))

        # Passes if placebo estimates are near zero (original effect is real)
        passes = abs(mean_placebo) < abs(estimate.value) * 0.5

        return RefutationResult(
            original_estimate=estimate.value,
            refuted_estimate=mean_placebo,
            p_value=p_value,
            passed=passes,
            method="placebo_treatment",
            details={
                "placebo_mean": mean_placebo,
                "placebo_std": std_placebo,
                "n_permutations": self.n_permutations,
            },
        )
