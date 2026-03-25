"""Base classes for causal refutation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import pandas as pd

from causal_engine.estimate.base import CausalEstimate, CausalEstimand, CausalEstimator


@dataclass
class RefutationResult:
    """Result of a refutation test."""
    original_estimate: float
    refuted_estimate: float
    p_value: float = 1.0
    passed: bool = True
    method: str = ""
    details: dict = field(default_factory=dict)


class Refuter(ABC):
    """Abstract base class for causal refutation methods."""

    @abstractmethod
    def refute(self, data: pd.DataFrame, estimand: CausalEstimand,
               estimator: CausalEstimator,
               estimate: CausalEstimate) -> RefutationResult:
        """Run the refutation test."""
        ...
