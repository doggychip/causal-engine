"""PC Algorithm for constraint-based causal DAG discovery."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def conditional_independence_test(data: pd.DataFrame, x: str, y: str,
                                 z_set: list[str],
                                 alpha: float = 0.05) -> tuple[bool, float]:
    """Partial correlation CI test with Fisher Z-transform.

    Returns (is_independent, p_value).
    """
    if len(z_set) == 0:
        r, p = stats.pearsonr(data[x], data[y])
        return p > alpha, p

    from numpy.linalg import lstsq

    Z = data[list(z_set)].values
    ones = np.ones((len(Z), 1))
    Z_aug = np.hstack([ones, Z])

    x_vals = data[x].values
    coef_x, _, _, _ = lstsq(Z_aug, x_vals, rcond=None)
    res_x = x_vals - Z_aug @ coef_x

    y_vals = data[y].values
    coef_y, _, _, _ = lstsq(Z_aug, y_vals, rcond=None)
    res_y = y_vals - Z_aug @ coef_y

    if np.std(res_x) < 1e-10 or np.std(res_y) < 1e-10:
        return True, 1.0

    r, _ = stats.pearsonr(res_x, res_y)
    n = len(data) - len(z_set)
    if n <= 3:
        return True, 1.0
    z_score = 0.5 * np.log((1 + r) / (1 - r + 1e-10)) * np.sqrt(n - len(z_set) - 3)
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
    return p_value > alpha, p_value


def pc_algorithm(data: pd.DataFrame, variables: list[str],
                 alpha: float = 0.05,
                 max_cond_set: int = 3) -> list[dict]:
    """PC algorithm for causal DAG discovery.

    Returns list of edge dicts: {"from", "to", "directed", "display"}.
    """
    n_vars = len(variables)
    edges = set()
    for i, j in combinations(range(n_vars), 2):
        edges.add((i, j))

    sep_sets: dict[tuple, set] = {}

    for cond_size in range(0, max_cond_set + 1):
        to_remove = []
        for (i, j) in list(edges):
            neighbors_i = [k for (a, b) in edges
                           for k in ([b] if a == i else [a] if b == i else [])
                           if k != j]
            if len(neighbors_i) < cond_size:
                continue
            for z_idx in combinations(neighbors_i, cond_size):
                z_vars = [variables[k] for k in z_idx]
                indep, p = conditional_independence_test(
                    data, variables[i], variables[j], z_vars, alpha
                )
                if indep:
                    to_remove.append((i, j))
                    sep_sets[(i, j)] = set(z_idx)
                    sep_sets[(j, i)] = set(z_idx)
                    break
        for e in to_remove:
            edges.discard(e)

    # Orient v-structures
    directed: dict[tuple, str] = {}
    for (i, j) in list(edges):
        ni = set(
            k for (a, b) in edges
            for k in ([b] if a == i else [a] if b == i else [])
            if k != j
        )
        nj = set(
            k for (a, b) in edges
            for k in ([b] if a == j else [a] if b == j else [])
            if k != i
        )
        for k in ni & nj:
            if k not in sep_sets.get((i, j), set()):
                directed[(i, k)] = '→'
                directed[(j, k)] = '→'

    graph = []
    for (i, j) in sorted(edges):
        if (i, j) in directed and (j, i) in directed:
            disp = f"{variables[i]} → {variables[j]} (collider)"
        elif (i, j) in directed:
            disp = f"{variables[i]} → {variables[j]}"
        elif (j, i) in directed:
            disp = f"{variables[j]} → {variables[i]}"
        else:
            disp = f"{variables[i]} — {variables[j]}"
        graph.append({
            'from': variables[i], 'to': variables[j],
            'directed': (i, j) in directed or (j, i) in directed,
            'display': disp,
        })

    return graph
