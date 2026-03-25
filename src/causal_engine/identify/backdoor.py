"""Backdoor criterion for causal identification."""

from __future__ import annotations

from itertools import combinations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from causal_engine.graph import CausalGraph


class BackdoorCriterion:
    """Find valid adjustment sets using the backdoor criterion.

    A set Z satisfies the backdoor criterion relative to (treatment, outcome) if:
      (a) No node in Z is a descendant of treatment
      (b) Z blocks all backdoor paths from treatment to outcome
    """

    def __init__(self, graph: "CausalGraph"):
        self.graph = graph

    def is_valid_adjustment_set(self, treatment: str, outcome: str,
                                adjustment_set: set[str]) -> bool:
        """Check if a proposed adjustment set satisfies the backdoor criterion."""
        # (a) No node in Z should be a descendant of treatment
        descendants = self.graph.get_descendants(treatment)
        if adjustment_set & descendants:
            return False

        # (b) Z must d-separate treatment and outcome in the mutilated graph
        #     (graph with outgoing edges from treatment removed)
        #     Equivalently: Z blocks all backdoor paths
        mutilated = self.graph.do_intervention(treatment)
        # In the mutilated graph (outgoing from treatment removed),
        # we actually need to remove OUTGOING edges, but do_intervention
        # removes INCOMING edges. We need a different mutation.
        # Instead, check d-separation in the original graph considering
        # only backdoor paths: remove all treatment→child edges, then
        # check if treatment and outcome are d-separated given Z.
        return self._blocks_backdoor_paths(treatment, outcome, adjustment_set)

    def _blocks_backdoor_paths(self, treatment: str, outcome: str,
                               adjustment_set: set[str]) -> bool:
        """Check if Z blocks all backdoor paths from treatment to outcome.

        A backdoor path is any path from treatment to outcome that starts
        with an arrow INTO treatment (i.e., treatment ← ...).
        We check this by creating a graph without treatment→child edges
        and testing d-separation.
        """
        from causal_engine.graph.causal_graph import CausalGraph
        from causal_engine.graph.types import EdgeType

        # Build graph without outgoing edges from treatment
        sub = CausalGraph()
        for name, node in self.graph.nodes.items():
            sub.add_node(name, node.description, node.domain, node.node_type)

        for edge in self.graph.edges:
            if edge.source == treatment:
                continue  # Remove outgoing edges from treatment
            sub.add_edge(
                edge.source, edge.target, edge.edge_type,
                edge.strength, edge.confidence, edge.evidence, edge.domain,
            )

        return sub.is_d_separated(treatment, outcome, adjustment_set)

    def find_adjustment_sets(self, treatment: str, outcome: str,
                             max_size: int = 3) -> list[set[str]]:
        """Find all minimal valid adjustment sets up to max_size.

        Returns list of sets, sorted by size (smallest first).
        """
        descendants = self.graph.get_descendants(treatment)
        # Candidate nodes: all nodes except treatment, outcome, and descendants of treatment
        candidates = [
            n for n in self.graph.nodes
            if n not in {treatment, outcome} and n not in descendants
        ]

        valid_sets: list[set[str]] = []

        # Check empty set first
        if self.is_valid_adjustment_set(treatment, outcome, set()):
            valid_sets.append(set())

        # Enumerate adjustment sets by size
        for size in range(1, min(max_size + 1, len(candidates) + 1)):
            for combo in combinations(candidates, size):
                z = set(combo)
                if self.is_valid_adjustment_set(treatment, outcome, z):
                    # Check minimality: no proper subset is already valid
                    is_minimal = True
                    for existing in valid_sets:
                        if existing < z:  # existing is a proper subset
                            is_minimal = False
                            break
                    if is_minimal:
                        valid_sets.append(z)

        return sorted(valid_sets, key=len)

    def find_minimal_adjustment_set(self, treatment: str,
                                    outcome: str) -> set[str] | None:
        """Find the smallest valid adjustment set, or None if none exists."""
        sets = self.find_adjustment_sets(treatment, outcome, max_size=3)
        return sets[0] if sets else None
