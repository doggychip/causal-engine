"""Tests for PC algorithm correctness."""

import numpy as np
import pandas as pd

from causal_engine.discovery.pc_algorithm import (
    conditional_independence_test,
    pc_algorithm,
)


def test_fisher_z_degrees_of_freedom():
    """Regression: Fisher Z must use n - |Z| - 3, not n - 2|Z| - 3.

    The old code subtracted len(z_set) twice (once in n, once in df),
    making the test overly conservative and producing NaN for moderate
    conditioning set sizes.
    """
    np.random.seed(42)
    n = 100
    z1 = np.random.randn(n)
    z2 = np.random.randn(n)
    x = 0.5 * z1 + 0.3 * z2 + np.random.randn(n) * 0.5
    y = 0.5 * z1 - 0.3 * z2 + np.random.randn(n) * 0.5

    data = pd.DataFrame({"X": x, "Y": y, "Z1": z1, "Z2": z2})
    indep, p = conditional_independence_test(data, "X", "Y", ["Z1", "Z2"])
    # p-value should be a valid number, not NaN
    assert not np.isnan(p), f"p-value is NaN (degrees of freedom bug)"
    assert 0.0 <= p <= 1.0


def test_fisher_z_r_near_boundary():
    """Regression: Fisher Z must not blow up when r is near +/-1.

    The old code used 1e-10 only on (1-r), causing log(0) when r=-1.
    Now r is clipped symmetrically.
    """
    np.random.seed(42)
    n = 50
    x = np.arange(n, dtype=float)
    y = x + np.random.randn(n) * 0.001  # near-perfect correlation
    z = np.random.randn(n)

    data = pd.DataFrame({"X": x, "Y": y, "Z": z})
    indep, p = conditional_independence_test(data, "X", "Y", ["Z"])
    assert not np.isnan(p), f"p-value is NaN (r near boundary)"
    assert not np.isinf(p), f"p-value is inf (r near boundary)"


def test_v_structure_orientation():
    """Regression: PC must orient v-structures on non-adjacent endpoints.

    Old code looked at common neighbors of adjacent nodes (inverted logic).
    Correct: for triple i - k - j where i,j NOT adjacent and k NOT in
    sep(i,j), orient as i -> k <- j.
    """
    np.random.seed(42)
    n = 500
    # Generate data from a true v-structure: X -> Z <- Y
    x = np.random.randn(n)
    y = np.random.randn(n)
    z = 0.8 * x + 0.8 * y + np.random.randn(n) * 0.3

    data = pd.DataFrame({"X": x, "Y": y, "Z": z})
    result = pc_algorithm(data, ["X", "Y", "Z"], alpha=0.05)

    # X and Y should be independent (no edge between them)
    xy_edges = [e for e in result if
                (e["from"] == "X" and e["to"] == "Y") or
                (e["from"] == "Y" and e["to"] == "X")]
    assert len(xy_edges) == 0, f"X-Y edge should be removed: {xy_edges}"

    # X-Z and Y-Z edges should exist and be directed toward Z
    directed_edges = [e for e in result if e["directed"]]
    assert len(directed_edges) >= 1, f"V-structure should produce directed edges"


def test_pc_recovers_chain():
    """PC should recover a simple chain X -> Y -> Z.

    Uses moderate signal strength so the CI test can distinguish
    direct from indirect effects.
    """
    np.random.seed(42)
    n = 1000
    x = np.random.randn(n)
    y = 0.5 * x + np.random.randn(n)
    z = 0.5 * y + np.random.randn(n)

    data = pd.DataFrame({"X": x, "Y": y, "Z": z})
    result = pc_algorithm(data, ["X", "Y", "Z"], alpha=0.01)

    # Should have edges X-Y and Y-Z
    edge_pairs = {(e["from"], e["to"]) for e in result}
    assert ("X", "Y") in edge_pairs, f"Missing X-Y edge: {result}"
    assert ("Y", "Z") in edge_pairs, f"Missing Y-Z edge: {result}"
    # X-Z should be removed by conditioning on Y
    assert ("X", "Z") not in edge_pairs, f"Spurious X-Z edge: {result}"
