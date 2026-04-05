"""Data types for the prediction engine."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..graph.types import EdgeType


@dataclass
class Observation:
    """An observed event in the causal system."""
    node: str
    value: float = 1.0
    timestamp: float | None = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Prediction:
    """A predicted downstream effect."""
    target_node: str
    effect_magnitude: float
    confidence: float
    estimated_delay: float | None = None
    causal_paths: list[list[str]] = field(default_factory=list)
    path_contributions: list[float] = field(default_factory=list)
    depth: int = 0

    @property
    def direction(self) -> str:
        if self.effect_magnitude > 0:
            return "increase"
        elif self.effect_magnitude < 0:
            return "decrease"
        return "neutral"

    def summary(self) -> str:
        sign = "+" if self.effect_magnitude >= 0 else ""
        delay = f", delay={self.estimated_delay:.1f}" if self.estimated_delay is not None else ""
        return (
            f"{self.target_node}: {sign}{self.effect_magnitude:.3f} "
            f"(confidence={self.confidence:.3f}, depth={self.depth}{delay})"
        )


@dataclass
class PropagationConfig:
    """Configuration for effect propagation."""
    max_depth: int = 5
    min_confidence: float = 0.01
    decay_factor: float = 1.0
    aggregation: str = "noisy_or"  # "noisy_or", "max", "sum_clipped"
    edge_types: set[EdgeType] = field(default_factory=lambda: {
        EdgeType.CAUSES, EdgeType.ENABLES, EdgeType.MEDIATES,
    })
    include_prevents: bool = True
