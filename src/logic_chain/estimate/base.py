"""Base classes for causal estimation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd


@dataclass
class CausalEstimand:
    """What we want to estimate."""
    treatment: str
    outcome: str
    adjustment_set: set[str] = field(default_factory=set)
    estimand_type: str = "ATE"  # ATE, ATT, ATC


@dataclass
class CausalEstimate:
    """Result of causal estimation."""
    value: float
    std_error: float = 0.0
    confidence_interval: tuple[float, float] = (0.0, 0.0)
    p_value: float = 1.0
    method: str = ""


class CausalEstimator(ABC):
    """Abstract base class for causal estimators."""

    @abstractmethod
    def estimate(self, data: pd.DataFrame,
                 estimand: CausalEstimand) -> CausalEstimate:
        """Estimate the causal effect."""
        ...
