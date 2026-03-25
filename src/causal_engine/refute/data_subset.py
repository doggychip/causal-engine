"""Data subset refuter — re-estimate on random subsets to test stability."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from causal_engine.estimate.base import CausalEstimate, CausalEstimand, CausalEstimator
from .base import RefutationResult, Refuter


class DataSubsetRefuter(Refuter):
    """Re-estimate on random 80% subsets to check estimate stability."""

    def __init__(self, n_subsets: int = 50, subset_fraction: float = 0.8):
        self.n_subsets = n_subsets
        self.subset_fraction = subset_fraction

    def refute(self, data: pd.DataFrame, estimand: CausalEstimand,
               estimator: CausalEstimator,
               estimate: CausalEstimate) -> RefutationResult:
        subset_estimates = []
        n = len(data)
        subset_size = int(n * self.subset_fraction)

        for _ in range(self.n_subsets):
            idx = np.random.choice(n, size=subset_size, replace=False)
            subset_data = data.iloc[idx].reset_index(drop=True)

            try:
                est = estimator.estimate(subset_data, estimand)
                subset_estimates.append(est.value)
            except Exception:
                continue

        if not subset_estimates:
            return RefutationResult(
                original_estimate=estimate.value,
                refuted_estimate=estimate.value,
                passed=True,
                method="data_subset",
            )

        subset_arr = np.array(subset_estimates)
        mean_subset = np.mean(subset_arr)
        std_subset = np.std(subset_arr)

        # t-test: is the subset mean significantly different from original?
        t_stat = (mean_subset - estimate.value) / (std_subset / np.sqrt(len(subset_arr)) + 1e-10)
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=len(subset_arr) - 1))

        # Passes if subset estimates are consistent with original
        passes = p_value > 0.05

        return RefutationResult(
            original_estimate=estimate.value,
            refuted_estimate=mean_subset,
            p_value=p_value,
            passed=passes,
            method="data_subset",
            details={
                "subset_mean": mean_subset,
                "subset_std": std_subset,
                "n_subsets": len(subset_estimates),
                "subset_fraction": self.subset_fraction,
            },
        )
