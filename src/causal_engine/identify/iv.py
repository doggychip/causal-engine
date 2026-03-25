"""Instrumental variable identification."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from causal_engine.graph import CausalGraph


class InstrumentalVariable:
    """Find valid instrumental variables in a causal graph.

    A variable Z is a valid instrument for estimating the effect of X on Y if:
      (a) Z affects X (relevance)
      (b) Z does not directly affect Y (exclusion restriction)
      (c) Z is independent of confounders of X and Y (independence)
    """

    def __init__(self, graph: "CausalGraph"):
        self.graph = graph

    def is_valid_instrument(self, instrument: str, treatment: str,
                            outcome: str) -> bool:
        """Check if a variable is a valid instrument."""
        if instrument not in self.graph.nodes:
            return False

        # (a) Z must have a causal path to X
        paths_to_treatment = self.graph.find_causal_paths(instrument, treatment)
        if not paths_to_treatment:
            return False

        # (b) Z must not have a direct causal path to Y
        #     (other than through X)
        paths_to_outcome = self.graph.find_causal_paths(instrument, outcome)
        for path in paths_to_outcome:
            if treatment not in path[1:-1]:
                return False  # Path to Y that doesn't go through X

        # (c) Z must be d-separated from Y given the empty set
        #     in the graph where X→Y and all X→...→Y paths are removed
        #     (i.e., no backdoor from Z to Y)
        from causal_engine.graph.causal_graph import CausalGraph

        sub = CausalGraph()
        for name, node in self.graph.nodes.items():
            sub.add_node(name, node.description, node.domain, node.node_type)

        # Remove all edges on directed paths from treatment to outcome
        paths_x_y = self.graph.find_causal_paths(treatment, outcome)
        edges_on_paths = set()
        for path in paths_x_y:
            for i in range(len(path) - 1):
                edges_on_paths.add((path[i], path[i + 1]))

        for edge in self.graph.edges:
            if (edge.source, edge.target) in edges_on_paths:
                continue
            sub.add_edge(
                edge.source, edge.target, edge.edge_type,
                edge.strength, edge.confidence, edge.evidence, edge.domain,
            )

        return sub.is_d_separated(instrument, outcome, set())

    def find_instruments(self, treatment: str, outcome: str) -> list[str]:
        """Find all valid instrumental variables."""
        candidates = [
            n for n in self.graph.nodes
            if n not in {treatment, outcome}
        ]
        return [z for z in candidates
                if self.is_valid_instrument(z, treatment, outcome)]
