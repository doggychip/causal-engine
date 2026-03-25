"""Frontdoor criterion for causal identification."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from causal_engine.graph import CausalGraph


class FrontdoorCriterion:
    """Find valid frontdoor adjustment sets.

    A set M satisfies the frontdoor criterion relative to (X, Y) if:
      (a) X blocks all directed paths from X to M (X intercepts)
      (b) There is no unblocked backdoor path from X to M
      (c) All backdoor paths from M to Y are blocked by X
    """

    def __init__(self, graph: "CausalGraph"):
        self.graph = graph

    def is_valid_frontdoor_set(self, treatment: str, outcome: str,
                               mediator_set: set[str]) -> bool:
        """Check if a proposed set satisfies the frontdoor criterion."""
        # (a) All directed paths from treatment to outcome go through M
        paths = self.graph.find_causal_paths(treatment, outcome)
        for path in paths:
            intermediates = set(path[1:-1])
            if not (intermediates & mediator_set):
                return False  # Path bypasses M

        # (b) No unblocked backdoor path from treatment to any m in M
        for m in mediator_set:
            if not self.graph.is_d_separated(treatment, m, set()):
                # There's an active path — check if it's only the direct one
                # Actually for frontdoor, we need no confounding X↔M
                # This is checked via: no backdoor path from X to M
                # i.e., in graph without X→M edges, X and M are d-separated
                from causal_engine.graph.causal_graph import CausalGraph
                sub = CausalGraph()
                for name, node in self.graph.nodes.items():
                    sub.add_node(name, node.description, node.domain, node.node_type)
                for edge in self.graph.edges:
                    if edge.source == treatment and edge.target in mediator_set:
                        continue
                    sub.add_edge(
                        edge.source, edge.target, edge.edge_type,
                        edge.strength, edge.confidence, edge.evidence, edge.domain,
                    )
                if not sub.is_d_separated(treatment, m, set()):
                    return False

        # (c) All backdoor paths from M to Y are blocked by {X}
        for m in mediator_set:
            if not self.graph.is_d_separated(m, outcome, {treatment}):
                # Check in graph without M→Y edges
                from causal_engine.graph.causal_graph import CausalGraph
                sub = CausalGraph()
                for name, node in self.graph.nodes.items():
                    sub.add_node(name, node.description, node.domain, node.node_type)
                for edge in self.graph.edges:
                    if edge.source in mediator_set and edge.target == outcome:
                        continue
                    sub.add_edge(
                        edge.source, edge.target, edge.edge_type,
                        edge.strength, edge.confidence, edge.evidence, edge.domain,
                    )
                if not sub.is_d_separated(m, outcome, {treatment}):
                    return False

        return True

    def find_frontdoor_sets(self, treatment: str, outcome: str,
                            max_size: int = 2) -> list[set[str]]:
        """Find valid frontdoor sets up to max_size."""
        candidates = [
            n for n in self.graph.nodes
            if n not in {treatment, outcome}
        ]

        valid_sets: list[set[str]] = []
        for size in range(1, min(max_size + 1, len(candidates) + 1)):
            for combo in combinations(candidates, size):
                m = set(combo)
                if self.is_valid_frontdoor_set(treatment, outcome, m):
                    valid_sets.append(m)

        return sorted(valid_sets, key=len)
