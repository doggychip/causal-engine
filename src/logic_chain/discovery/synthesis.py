"""Unified causal evidence synthesis across multiple methods."""

from __future__ import annotations

import pandas as pd


def synthesize_evidence(evidence: dict[str, dict]) -> pd.DataFrame:
    """Combine causal evidence from multiple methods into a ranked DataFrame.

    Args:
        evidence: Dict mapping feature names to evidence dicts. Expected keys
            per feature (all optional):
            - granger_pct, granger_f: Granger causality results
            - te_net, te_sig_pct: Transfer entropy results
            - mi_net, hsic_causes_pct: Nonlinear results
            - regime_significant, regime_effect: Regime transition results
            - pc_direct: PC algorithm found direct edge
            - avg_lead: Lead-lag analysis average lead

    Returns:
        DataFrame with columns: feature, causal_score, confidence, n_methods, plus evidence.
    """
    rankings = []
    for feat, ev in evidence.items():
        score = 0.0
        n_methods = 0

        # Granger (0-25)
        if 'granger_pct' in ev:
            score += ev['granger_pct'] * 15 + min(ev.get('granger_f', 0) / 20, 1) * 10
            n_methods += 1

        # Transfer Entropy (0-25)
        if 'te_net' in ev:
            score += max(ev['te_net'] * 50, 0) * 0.5
            score += ev.get('te_sig_pct', 0) * 15
            n_methods += 1

        # Nonlinear (0-20)
        if 'mi_net' in ev:
            score += max(ev['mi_net'] * 30, 0)
            score += ev.get('hsic_causes_pct', 0) * 10
            n_methods += 1

        # Regime (0-15)
        if 'regime_significant' in ev:
            score += 10 if ev['regime_significant'] else 0
            score += min(abs(ev.get('regime_effect', 0)) * 2, 5)
            n_methods += 1

        # PC (0-10)
        if ev.get('pc_direct'):
            score += 10
            n_methods += 1

        # Lead-lag bonus (0-5)
        if ev.get('avg_lead', 0) > 0:
            score += min(ev['avg_lead'] * 2, 5)
            n_methods += 1

        confidence = n_methods / 6.0

        rankings.append({
            'feature': feat,
            'causal_score': round(score, 2),
            'confidence': round(confidence, 2),
            'n_methods': n_methods,
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in ev.items()},
        })

    return pd.DataFrame(rankings).sort_values('causal_score', ascending=False)
