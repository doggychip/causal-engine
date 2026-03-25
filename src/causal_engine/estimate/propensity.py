"""Propensity score methods: matching and inverse probability weighting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .base import CausalEstimate, CausalEstimand, CausalEstimator


def _fit_propensity(data: pd.DataFrame, treatment: str,
                    confounders: list[str]) -> np.ndarray:
    """Fit propensity scores P(T=1|X) via logistic regression."""
    X = data[confounders].values
    t = data[treatment].values.astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000, solver='lbfgs')
    model.fit(X_scaled, t)
    ps = model.predict_proba(X_scaled)[:, 1]

    # Clip to avoid extreme weights
    return np.clip(ps, 0.01, 0.99)


class PropensityScoreMatching(CausalEstimator):
    """Estimate causal effect via nearest-neighbor propensity score matching."""

    def estimate(self, data: pd.DataFrame,
                 estimand: CausalEstimand) -> CausalEstimate:
        confounders = list(estimand.adjustment_set)
        if not confounders:
            # No confounders: simple difference in means
            treated = data[data[estimand.treatment] == 1][estimand.outcome]
            control = data[data[estimand.treatment] == 0][estimand.outcome]
            ate = treated.mean() - control.mean()
            se = np.sqrt(treated.var() / len(treated) + control.var() / len(control))
            ci = (ate - 1.96 * se, ate + 1.96 * se)
            p = 2 * (1 - stats.norm.cdf(abs(ate / (se + 1e-10))))
            return CausalEstimate(
                value=ate, std_error=se, confidence_interval=ci,
                p_value=p, method="propensity_score_matching",
            )

        ps = _fit_propensity(data, estimand.treatment, confounders)
        t = data[estimand.treatment].values.astype(int)
        y = data[estimand.outcome].values.astype(float)

        treated_idx = np.where(t == 1)[0]
        control_idx = np.where(t == 0)[0]

        if len(treated_idx) == 0 or len(control_idx) == 0:
            return CausalEstimate(value=0.0, method="propensity_score_matching")

        # Nearest-neighbor matching: for each treated, find closest control
        matched_effects = []
        for i in treated_idx:
            distances = np.abs(ps[control_idx] - ps[i])
            best_match = control_idx[np.argmin(distances)]
            matched_effects.append(y[i] - y[best_match])

        ate = np.mean(matched_effects)
        se = np.std(matched_effects) / np.sqrt(len(matched_effects))
        ci = (ate - 1.96 * se, ate + 1.96 * se)
        p = 2 * (1 - stats.norm.cdf(abs(ate / (se + 1e-10))))

        return CausalEstimate(
            value=ate, std_error=se, confidence_interval=ci,
            p_value=p, method="propensity_score_matching",
        )


class InverseProbabilityWeighting(CausalEstimator):
    """Horvitz-Thompson estimator using inverse probability weights."""

    def estimate(self, data: pd.DataFrame,
                 estimand: CausalEstimand) -> CausalEstimate:
        confounders = list(estimand.adjustment_set)
        t = data[estimand.treatment].values.astype(int)
        y = data[estimand.outcome].values.astype(float)

        if not confounders:
            treated = y[t == 1]
            control = y[t == 0]
            ate = treated.mean() - control.mean()
            se = np.sqrt(treated.var() / len(treated) + control.var() / len(control))
            ci = (ate - 1.96 * se, ate + 1.96 * se)
            p = 2 * (1 - stats.norm.cdf(abs(ate / (se + 1e-10))))
            return CausalEstimate(
                value=ate, std_error=se, confidence_interval=ci,
                p_value=p, method="ipw",
            )

        ps = _fit_propensity(data, estimand.treatment, confounders)

        # IPW estimator: E[Y(1)] - E[Y(0)]
        # E[Y(1)] = sum(T*Y/ps) / sum(T/ps)
        # E[Y(0)] = sum((1-T)*Y/(1-ps)) / sum((1-T)/(1-ps))
        w1 = t / ps
        w0 = (1 - t) / (1 - ps)

        ey1 = np.sum(w1 * y) / np.sum(w1)
        ey0 = np.sum(w0 * y) / np.sum(w0)
        ate = ey1 - ey0

        # Approximate standard error via influence function
        n = len(y)
        phi = w1 * (y - ey1) - w0 * (y - ey0)
        se = np.std(phi) / np.sqrt(n)
        ci = (ate - 1.96 * se, ate + 1.96 * se)
        p = 2 * (1 - stats.norm.cdf(abs(ate / (se + 1e-10))))

        return CausalEstimate(
            value=ate, std_error=se, confidence_interval=ci,
            p_value=p, method="ipw",
        )
