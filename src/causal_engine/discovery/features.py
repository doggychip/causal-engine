"""Temporal feature engineering for time-series causal analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd


def engineer_temporal_features(
    df: pd.DataFrame,
    group_col: str,
    time_col: str,
    target_col: str,
    feature_cols: list[str],
    rolling_windows: list[int] | None = None,
) -> pd.DataFrame:
    """Build time-series features per group: rolling stats, diffs, regimes.

    Args:
        df: Input DataFrame.
        group_col: Column to group by (e.g., 'pair_id').
        time_col: Timestamp column for sorting.
        target_col: The target variable (e.g., 'spread_cents').
        feature_cols: Columns to compute rate-of-change for.
        rolling_windows: Window sizes for rolling stats. Defaults to [5, 10].

    Returns:
        DataFrame with added temporal features.
    """
    if rolling_windows is None:
        rolling_windows = [5, 10]

    all_dfs = []

    for group_id, pdf in df.groupby(group_col):
        pdf = pdf.sort_values(time_col).copy()
        if len(pdf) < 20:
            continue

        # Rate of change (first differences)
        for col in feature_cols:
            if col in pdf.columns:
                pdf[f'd_{col}'] = pdf[col].diff()

        # Rolling statistics
        for w in rolling_windows:
            if target_col in pdf.columns:
                pdf[f'{target_col}_roll_mean_{w}'] = (
                    pdf[target_col].rolling(w, min_periods=2).mean()
                )
                pdf[f'{target_col}_roll_std_{w}'] = (
                    pdf[target_col].rolling(w, min_periods=2).std()
                )
            for col in feature_cols:
                if col in pdf.columns:
                    pdf[f'{col}_roll_{w}'] = (
                        pdf[col].rolling(w, min_periods=2).mean()
                    )

        # Regime features (if target is available)
        if target_col in pdf.columns:
            pdf['regime_active'] = (pdf[target_col] > 0).astype(int)
            pdf['regime_onset'] = (pdf['regime_active'].diff() == 1).astype(int)
            pdf['regime_close'] = (pdf['regime_active'].diff() == -1).astype(int)

        all_dfs.append(pdf)

    if not all_dfs:
        return pd.DataFrame()

    return pd.concat(all_dfs, ignore_index=True)
