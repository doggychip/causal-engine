"""Core forward traversal engine for effect propagation."""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from ..graph.causal_graph import CausalGraph
from ..graph.types import EdgeType
from .types import Observation, PropagationConfig


@dataclass
class _PathContribution:
    """A single path's contribution to a target node."""
    path: list[str]
    confidence: float
    magnitude: float
    delay: float | None


@dataclass
class NodeAccumulator:
    """Collects all path contributions reaching a target node."""
    paths: list[list[str]] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    magnitudes: list[float] = field(default_factory=list)
    delays: list[float | None] = field(default_factory=list)
    min_depth: int = 999

    def add(self, contrib: _PathContribution) -> None:
        self.paths.append(contrib.path)
        self.confidences.append(contrib.confidence)
        self.magnitudes.append(contrib.magnitude)
        self.delays.append(contrib.delay)
        depth = len(contrib.path) - 1  # hops = nodes - 1
        if depth < self.min_depth:
            self.min_depth = depth


class EffectPropagator:
    """BFS forward traversal from an observation node along causal edges."""

    def __init__(self, graph: CausalGraph, config: PropagationConfig | None = None):
        self.graph = graph
        self.config = config or PropagationConfig()
        self._traversable = set(self.config.edge_types)
        if self.config.include_prevents:
            self._traversable.add(EdgeType.PREVENTS)

    def propagate(self, observation: Observation) -> dict[str, NodeAccumulator]:
        """Propagate effects forward from the observation node.

        Returns a dict mapping target_node -> NodeAccumulator with all
        path contributions reaching that node.
        """
        if observation.node not in self.graph.nodes:
            raise ValueError(f"Node '{observation.node}' not in graph")

        accumulators: dict[str, NodeAccumulator] = {}

        # Priority queue: (-confidence, counter, current_node, path, magnitude, confidence, delay)
        # Negative confidence for max-heap behavior
        counter = 0
        queue: list[tuple[float, int, str, list[str], float, float, float | None]] = []
        heapq.heappush(queue, (
            -1.0, counter, observation.node,
            [observation.node], observation.value, 1.0, 0.0,
        ))

        while queue:
            neg_conf, _, current, path, magnitude, confidence, delay = heapq.heappop(queue)

            if len(path) - 1 >= self.config.max_depth:
                continue

            for edge in self.graph._adjacency.get(current, []):
                if edge.edge_type not in self._traversable:
                    continue

                next_node = edge.target

                # Cycle prevention per-path
                if next_node in path:
                    continue

                # Sign modifier
                sign = -1.0 if edge.edge_type == EdgeType.PREVENTS else 1.0

                new_magnitude = magnitude * sign * edge.confidence * self.config.decay_factor
                new_confidence = confidence * edge.confidence * self.config.decay_factor
                edge_delay = edge.metadata.get("delay")
                if delay is not None and edge_delay is not None:
                    new_delay = delay + edge_delay
                elif edge_delay is not None:
                    new_delay = edge_delay
                else:
                    new_delay = delay  # could be None if no delays anywhere

                # Prune weak paths
                if new_confidence < self.config.min_confidence:
                    continue

                new_path = path + [next_node]

                # Record this contribution
                if next_node not in accumulators:
                    accumulators[next_node] = NodeAccumulator()
                accumulators[next_node].add(_PathContribution(
                    path=new_path,
                    confidence=new_confidence,
                    magnitude=new_magnitude,
                    delay=new_delay,
                ))

                # Continue propagation
                counter += 1
                heapq.heappush(queue, (
                    -new_confidence, counter, next_node,
                    new_path, new_magnitude, new_confidence, new_delay,
                ))

        return accumulators
