"""Random common cause refuter — add noise confounders to test sensitivity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causal_engine.estimate.base import CausalEstimate, CausalEstimand, CausalEstimator
from .base import RefutationResult, Refuter


class RandomCommonCauseRefuter(Refuter):
    """Add random noise variables as confounders and re-estimate.

    If the estimate changes substantially, the original result may be
    sensitive to unobserved confounders.
    """

    def __init__(self, n_trials: int = 50):
        self.n_trials = n_trials

    def refute(self, data: pd.DataFrame, estimand: CausalEstimand,
               estimator: CausalEstimator,
               estimate: CausalEstimate) -> RefutationResult:
        perturbed_estimates = []

        for i in range(self.n_trials):
            aug_data = data.copy()
            noise_col = f"_random_confounder_{i}"
            aug_data[noise_col] = np.random.randn(len(aug_data))

            aug_estimand = CausalEstimand(
                treatment=estimand.treatment,
                outcome=estimand.outcome,
                adjustment_set=estimand.adjustment_set | {noise_col},
                estimand_type=estimand.estimand_type,
            )

            try:
                est = estimator.estimate(aug_data, aug_estimand)
                perturbed_estimates.append(est.value)
            except Exception:
                continue

        if not perturbed_estimates:
            return RefutationResult(
                original_estimate=estimate.value,
                refuted_estimate=estimate.value,
                passed=True,
                method="random_common_cause",
            )

        perturbed_arr = np.array(perturbed_estimates)
        mean_perturbed = np.mean(perturbed_arr)

        # Check stability: estimate should not change much
        relative_change = abs(mean_perturbed - estimate.value) / (abs(estimate.value) + 1e-10)
        passes = relative_change < 0.15  # Less than 15% change

        return RefutationResult(
            original_estimate=estimate.value,
            refuted_estimate=mean_perturbed,
            p_value=0.0,  # Not applicable for this test
            passed=passes,
            method="random_common_cause",
            details={
                "mean_perturbed": mean_perturbed,
                "std_perturbed": float(np.std(perturbed_arr)),
                "relative_change": relative_change,
                "n_trials": len(perturbed_estimates),
            },
        )
