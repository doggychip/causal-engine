"""Transfer entropy with permutation-based significance testing."""

from __future__ import annotations

import numpy as np
import pandas as pd


def transfer_entropy(source: np.ndarray, target: np.ndarray,
                     lag: int = 1, bins: int = 8) -> float:
    """Transfer entropy T_{X→Y} with binned estimation."""
    n = len(source)
    if n < lag + 10:
        return 0.0

    try:
        src_binned = pd.qcut(source, q=bins, labels=False, duplicates='drop')
        tgt_binned = pd.qcut(target, q=bins, labels=False, duplicates='drop')
    except ValueError:
        return 0.0

    y_t = np.asarray(tgt_binned[lag:])
    y_past = np.asarray(tgt_binned[:-lag])
    x_past = np.asarray(src_binned[:-lag])

    df_r = pd.DataFrame({'y_t': y_t, 'y_past': y_past}).dropna()
    df_f = pd.DataFrame({'y_t': y_t, 'y_past': y_past, 'x_past': x_past}).dropna()

    if len(df_r) < 10 or len(df_f) < 10:
        return 0.0

    joint_r = df_r.groupby(['y_t', 'y_past']).size()
    p_joint_r = joint_r / joint_r.sum()
    marginal_r = df_r.groupby('y_past').size()
    p_marginal_r = marginal_r / marginal_r.sum()

    h_r = 0.0
    for (yt, yp), p in p_joint_r.items():
        if p > 0 and p_marginal_r.get(yp, 0) > 0:
            h_r -= p * np.log2(p / p_marginal_r[yp])

    joint_u = df_f.groupby(['y_t', 'y_past', 'x_past']).size()
    p_joint_u = joint_u / joint_u.sum()
    marginal_u = df_f.groupby(['y_past', 'x_past']).size()
    p_marginal_u = marginal_u / marginal_u.sum()

    h_u = 0.0
    for (yt, yp, xp), p in p_joint_u.items():
        if p > 0 and p_marginal_u.get((yp, xp), 0) > 0:
            h_u -= p * np.log2(p / p_marginal_u[(yp, xp)])

    return max(h_r - h_u, 0)


def transfer_entropy_with_significance(source: np.ndarray, target: np.ndarray,
                                       lag: int = 1, bins: int = 8,
                                       n_perm: int = 100
                                       ) -> tuple[float, float, float]:
    """TE with permutation-based p-value.

    Returns (te_value, p_value, z_score).
    """
    te_real = transfer_entropy(source, target, lag, bins)

    null_tes = []
    for _ in range(n_perm):
        perm_source = np.random.permutation(source)
        null_tes.append(transfer_entropy(perm_source, target, lag, bins))

    null_tes = np.array(null_tes)
    p_value = np.mean(null_tes >= te_real)
    z_score = (te_real - np.mean(null_tes)) / (np.std(null_tes) + 1e-10)

    return te_real, p_value, z_score
