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

    def test_dml_se_scales_with_n(self, estimand):
        """Regression: DML SE must shrink as n grows (proportional to 1/sqrt(n)).

        The old formula computed asymptotic variance instead of SE,
        producing CIs that were sqrt(n) too wide.
        """
        import pandas as pd

        ses = []
        for n in [200, 1000, 5000]:
            np.random.seed(42)
            Z = np.random.randn(n)
            T = (0.5 * Z + np.random.randn(n) > 0).astype(int)
            Y = 2.0 * T + 1.5 * Z + np.random.randn(n)
            data = pd.DataFrame({"T": T, "Y": Y, "Z": Z})
            est = DoubleMLEstimator(n_folds=3).estimate(data, estimand)
            ses.append(est.std_error)

        # SE should decrease as n increases
        assert ses[0] > ses[1] > ses[2], (
            f"DML SE should shrink with larger n: {ses}"
        )
        # SE at n=1000 should be roughly 1/sqrt(5) of SE at n=200
        ratio = ses[0] / ses[1]
        assert 1.5 < ratio < 4.0, (
            f"SE ratio (n=200 vs n=1000) is {ratio:.2f}, expected ~sqrt(5)=2.24"
        )

    def test_dml_ci_contains_true_ate(self, estimand):
        """DML confidence interval should contain the true ATE=2.0."""
        np.random.seed(42)
        import pandas as pd
        n = 2000
        Z = np.random.randn(n)
        T = (0.5 * Z + np.random.randn(n) > 0).astype(int)
        Y = 2.0 * T + 1.5 * Z + np.random.randn(n)
        data = pd.DataFrame({"T": T, "Y": Y, "Z": Z})

        est = DoubleMLEstimator(n_folds=5).estimate(data, estimand)
        lo, hi = est.confidence_interval
        assert lo < 2.0 < hi, (
            f"DML CI ({lo:.3f}, {hi:.3f}) should contain true ATE=2.0"
        )
        # CI width should be reasonable (not sqrt(n) too wide)
        width = hi - lo
        assert width < 1.0, (
            f"DML CI width {width:.3f} is too wide (SE formula bug?)"
        )

    def test_no_confounders(self, synthetic_ate_data):
        # Without adjusting for Z, estimate should be biased
        estimand = CausalEstimand(treatment="T", outcome="Y")
        est = DoublyRobustEstimator().estimate(synthetic_ate_data, estimand)
        # Still returns an estimate, but may be biased
        assert est.value != 0.0
