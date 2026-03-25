"""Tests for causal estimation methods."""

import numpy as np
import pytest

from causal_engine import (
    CausalEstimand,
    PropensityScoreMatching, InverseProbabilityWeighting,
    DoublyRobustEstimator, DoubleMLEstimator,
)


class TestEstimators:
    """All estimators should recover true ATE=2.0 from synthetic data."""

    @pytest.fixture
    def estimand(self):
        return CausalEstimand(
            treatment="T", outcome="Y",
            adjustment_set={"Z"}, estimand_type="ATE",
        )

    def test_psm(self, synthetic_ate_data, estimand):
        est = PropensityScoreMatching().estimate(synthetic_ate_data, estimand)
        assert abs(est.value - 2.0) < 0.5, f"PSM ATE={est.value}, expected ~2.0"
        assert est.method == "propensity_score_matching"

    def test_ipw(self, synthetic_ate_data, estimand):
        est = InverseProbabilityWeighting().estimate(synthetic_ate_data, estimand)
        assert abs(est.value - 2.0) < 0.5, f"IPW ATE={est.value}, expected ~2.0"
        assert est.method == "ipw"

    def test_doubly_robust(self, synthetic_ate_data, estimand):
        est = DoublyRobustEstimator().estimate(synthetic_ate_data, estimand)
        assert abs(est.value - 2.0) < 0.5, f"DR ATE={est.value}, expected ~2.0"
        assert est.method == "doubly_robust"

    def test_dml(self, synthetic_ate_data, estimand):
        est = DoubleMLEstimator(n_folds=3).estimate(synthetic_ate_data, estimand)
        assert abs(est.value - 2.0) < 0.5, f"DML ATE={est.value}, expected ~2.0"
        assert est.method == "double_ml"

    def test_confidence_intervals(self, synthetic_ate_data, estimand):
        est = DoublyRobustEstimator().estimate(synthetic_ate_data, estimand)
        lo, hi = est.confidence_interval
        assert lo < 2.0 < hi, f"CI ({lo}, {hi}) should contain true ATE=2.0"

    def test_no_confounders(self, synthetic_ate_data):
        # Without adjusting for Z, estimate should be biased
        estimand = CausalEstimand(treatment="T", outcome="Y")
        est = DoublyRobustEstimator().estimate(synthetic_ate_data, estimand)
        # Still returns an estimate, but may be biased
        assert est.value != 0.0
