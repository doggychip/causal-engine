"""Prediction engine: forward causal inference."""

from .types import Observation, Prediction, PropagationConfig
from .propagation import EffectPropagator
from .aggregation import aggregate_noisy_or, aggregate_max, aggregate_sum_clipped
from .predictor import CausalPredictor

__all__ = [
    "Observation", "Prediction", "PropagationConfig",
    "EffectPropagator", "CausalPredictor",
    "aggregate_noisy_or", "aggregate_max", "aggregate_sum_clipped",
]
