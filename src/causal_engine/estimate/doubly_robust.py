"""Doubly robust estimator (AIPW)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

from .base import CausalEstimate, CausalEstimand, CausalEstimator


class DoublyRobustEstimator(CausalEstimator):
    """Augmented Inverse Probability Weighting (AIPW).

    Consistent if EITHER the propensity model OR the outcome model
    is correctly specified.
    """

    def estimate(self, data: pd.DataFrame,
                 estimand: CausalEstimand) -> CausalEstimate:
        confounders = list(estimand.adjustment_set)
        t = data[estimand.treatment].values.astype(int)
        y = data[estimand.outcome].values.astype(float)
        n = len(y)

        if not confounders:
            treated = y[t == 1]
            control = y[t == 0]
            ate = treated.mean() - control.mean()
            se = np.sqrt(treated.var() / len(treated) + control.var() / len(control))
            ci = (ate - 1.96 * se, ate + 1.96 * se)
            p = 2 * (1 - stats.norm.cdf(abs(ate / (se + 1e-10))))
            return CausalEstimate(
                value=ate, std_error=se, confidence_interval=ci,
                p_value=p, method="doubly_robust",
            )

        X = data[confounders].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Propensity model
        ps_model = LogisticRegression(max_iter=1000, solver='lbfgs')
        ps_model.fit(X_scaled, t)
        ps = np.clip(ps_model.predict_proba(X_scaled)[:, 1], 0.01, 0.99)

        # Outcome models: E[Y|X, T=1] and E[Y|X, T=0]
        treated_mask = t == 1
        control_mask = t == 0

        mu1 = np.zeros(n)
        mu0 = np.zeros(n)

        if treated_mask.sum() > 1:
            model1 = LinearRegression()
            model1.fit(X_scaled[treated_mask], y[treated_mask])
            mu1 = model1.predict(X_scaled)

        if control_mask.sum() > 1:
            model0 = LinearRegression()
            model0.fit(X_scaled[control_mask], y[control_mask])
            mu0 = model0.predict(X_scaled)

        # AIPW estimator
        # phi_1 = mu1(X) + T*(Y - mu1(X))/ps
        # phi_0 = mu0(X) + (1-T)*(Y - mu0(X))/(1-ps)
        phi_1 = mu1 + t * (y - mu1) / ps
        phi_0 = mu0 + (1 - t) * (y - mu0) / (1 - ps)

        ate = np.mean(phi_1 - phi_0)
        se = np.std(phi_1 - phi_0) / np.sqrt(n)
        ci = (ate - 1.96 * se, ate + 1.96 * se)
        p = 2 * (1 - stats.norm.cdf(abs(ate / (se + 1e-10))))

        return CausalEstimate(
            value=ate, std_error=se, confidence_interval=ci,
            p_value=p, method="doubly_robust",
        )
