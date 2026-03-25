"""Tests for causal refutation methods."""

import numpy as np
import pytest

from causal_engine import (
    CausalEstimand, DoublyRobustEstimator,
    PlaceboTreatmentRefuter, RandomCommonCauseRefuter,
    DataSubsetRefuter, BootstrapRefuter,
)


@pytest.fixture
def estimand():
    return CausalEstimand(
        treatment="T", outcome="Y",
        adjustment_set={"Z"}, estimand_type="ATE",
    )


@pytest.fixture
def estimator():
    return DoublyRobustEstimator()


class TestPlacebo:
    def test_placebo_near_zero(self, synthetic_ate_data, estimand, estimator):
        estimate = estimator.estimate(synthetic_ate_data, estimand)
        refuter = PlaceboTreatmentRefuter(n_permutations=20)
        result = refuter.refute(synthetic_ate_data, estimand, estimator, estimate)
        # Placebo should be near zero
        assert abs(result.refuted_estimate) < abs(estimate.value)
        assert result.method == "placebo_treatment"


class TestRandomCommonCause:
    def test_stable_under_random_confounder(self, synthetic_ate_data, estimand, estimator):
        estimate = estimator.estimate(synthetic_ate_data, estimand)
        refuter = RandomCommonCauseRefuter(n_trials=10)
        result = refuter.refute(synthetic_ate_data, estimand, estimator, estimate)
        # Should pass (estimate stable when adding noise confounders)
        assert result.passed
        assert result.method == "random_common_cause"


class TestDataSubset:
    def test_stable_across_subsets(self, synthetic_ate_data, estimand, estimator):
        estimate = estimator.estimate(synthetic_ate_data, estimand)
        refuter = DataSubsetRefuter(n_subsets=10)
        result = refuter.refute(synthetic_ate_data, estimand, estimator, estimate)
        assert result.passed
        assert result.method == "data_subset"


class TestBootstrap:
    def test_bootstrap_ci_excludes_zero(self, synthetic_ate_data, estimand, estimator):
        estimate = estimator.estimate(synthetic_ate_data, estimand)
        refuter = BootstrapRefuter(n_bootstrap=100)
        result = refuter.refute(synthetic_ate_data, estimand, estimator, estimate)
        # True ATE=2.0, CI should not contain zero
        assert result.passed
        assert not result.details["ci_contains_zero"]
        assert result.method == "bootstrap"
