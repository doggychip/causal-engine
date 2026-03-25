"""Shared test fixtures for causal-engine."""

import numpy as np
import pandas as pd
import pytest

from causal_engine import CausalGraph, EdgeType, EvidenceStrength


@pytest.fixture
def simple_chain():
    """X → M → Y (simple mediation chain)."""
    g = CausalGraph()
    g.add_edge("X", "M", EdgeType.CAUSES, EvidenceStrength.STRONG, 0.9)
    g.add_edge("M", "Y", EdgeType.CAUSES, EvidenceStrength.STRONG, 0.9)
    return g


@pytest.fixture
def confounded_graph():
    """X → Y with confounder Z: Z → X, Z → Y, X → Y."""
    g = CausalGraph()
    g.add_edge("Z", "X", EdgeType.CAUSES, EvidenceStrength.STRONG, 0.9)
    g.add_edge("Z", "Y", EdgeType.CAUSES, EvidenceStrength.STRONG, 0.9)
    g.add_edge("X", "Y", EdgeType.CAUSES, EvidenceStrength.MODERATE, 0.7)
    return g


@pytest.fixture
def pure_fork():
    """Z → X, Z → Y (no direct X-Y edge)."""
    g = CausalGraph()
    g.add_edge("Z", "X", EdgeType.CAUSES, EvidenceStrength.STRONG, 0.9)
    g.add_edge("Z", "Y", EdgeType.CAUSES, EvidenceStrength.STRONG, 0.9)
    return g


@pytest.fixture
def collider_graph():
    """X → C ← Y (collider)."""
    g = CausalGraph()
    g.add_edge("X", "C", EdgeType.CAUSES, EvidenceStrength.STRONG, 0.9)
    g.add_edge("Y", "C", EdgeType.CAUSES, EvidenceStrength.STRONG, 0.9)
    return g


@pytest.fixture
def iv_graph():
    """Z → X → Y with confounder U: U → X, U → Y.
    Z is a valid instrument."""
    g = CausalGraph()
    g.add_edge("Z", "X", EdgeType.CAUSES, EvidenceStrength.STRONG, 0.9)
    g.add_edge("X", "Y", EdgeType.CAUSES, EvidenceStrength.STRONG, 0.9)
    g.add_edge("U", "X", EdgeType.CAUSES, EvidenceStrength.MODERATE, 0.7)
    g.add_edge("U", "Y", EdgeType.CAUSES, EvidenceStrength.MODERATE, 0.7)
    return g


@pytest.fixture
def synthetic_ate_data():
    """Synthetic data with known ATE=2.0 and confounder."""
    np.random.seed(42)
    n = 1000
    Z = np.random.randn(n)  # confounder
    T = (0.5 * Z + np.random.randn(n) > 0).astype(int)  # treatment
    Y = 2.0 * T + 1.5 * Z + np.random.randn(n)  # outcome, true ATE = 2.0

    return pd.DataFrame({"T": T, "Y": Y, "Z": Z})
