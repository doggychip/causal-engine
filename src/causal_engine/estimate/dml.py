"""Double Machine Learning (DML) estimator with cross-fitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LassoCV
from sklearn.model_selection import KFold

from .base import CausalEstimate, CausalEstimand, CausalEstimator


class DoubleMLEstimator(CausalEstimator):
    """Debiased Machine Learning for causal effect estimation.

    Uses Frisch-Waugh-Lovell-style residualization with cross-fitting:
      1. Regress treatment on confounders → treatment residuals
      2. Regress outcome on confounders → outcome residuals
      3. Regress outcome residuals on treatment residuals → causal effect

    Cross-fitting prevents overfitting bias.
    """

    def __init__(self, n_folds: int = 5, nuisance_model=None):
        self.n_folds = n_folds
        self.nuisance_model = nuisance_model  # sklearn estimator, default LassoCV

    def _get_nuisance_model(self):
        if self.nuisance_model is not None:
            from sklearn.base import clone
            return clone(self.nuisance_model)
        return LassoCV(cv=3, max_iter=2000)

    def estimate(self, data: pd.DataFrame,
                 estimand: CausalEstimand) -> CausalEstimate:
        confounders = list(estimand.adjustment_set)
        t = data[estimand.treatment].values.astype(float)
        y = data[estimand.outcome].values.astype(float)
        n = len(y)

        if not confounders:
            ate = y[t == 1].mean() - y[t == 0].mean() if len(np.unique(t)) > 1 else 0.0
            se = np.std(y) / np.sqrt(n)
            ci = (ate - 1.96 * se, ate + 1.96 * se)
            return CausalEstimate(
                value=ate, std_error=se, confidence_interval=ci,
                p_value=1.0, method="double_ml",
            )

        X = data[confounders].values

        # Cross-fitted residuals
        t_residuals = np.zeros(n)
        y_residuals = np.zeros(n)

        kf = KFold(n_splits=min(self.n_folds, n), shuffle=True, random_state=42)

        for train_idx, test_idx in kf.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            t_train, t_test = t[train_idx], t[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # Treatment nuisance model
            model_t = self._get_nuisance_model()
            model_t.fit(X_train, t_train)
            t_residuals[test_idx] = t_test - model_t.predict(X_test)

            # Outcome nuisance model
            model_y = self._get_nuisance_model()
            model_y.fit(X_train, y_train)
            y_residuals[test_idx] = y_test - model_y.predict(X_test)

        # Final stage: regress y_residuals on t_residuals
        # theta = sum(t_res * y_res) / sum(t_res^2)
        denom = np.sum(t_residuals ** 2)
        if denom < 1e-10:
            return CausalEstimate(value=0.0, method="double_ml")

        theta = np.sum(t_residuals * y_residuals) / denom

        # Standard error via sandwich estimator
        # psi_i = t_res_i * (y_res_i - theta * t_res_i) / E[t_res^2]
        # SE = sqrt(Var(psi) / n) = sqrt(mean(psi^2) / n)
        psi = t_residuals * (y_residuals - theta * t_residuals) / (denom / n)
        se = np.sqrt(np.mean(psi ** 2) / n)
        ci = (theta - 1.96 * se, theta + 1.96 * se)
        p = 2 * (1 - stats.norm.cdf(abs(theta / (se + 1e-10))))

        return CausalEstimate(
            value=theta, std_error=se, confidence_interval=ci,
            p_value=p, method="double_ml",
        )
