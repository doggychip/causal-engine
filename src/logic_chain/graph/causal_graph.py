"""Causal DAG with query capabilities."""

from __future__ import annotations

from typing import Any

from .types import CausalEdge, CausalNode, EdgeType, EvidenceStrength


class CausalGraph:
    """Maintains a causal DAG with query capabilities.

    Supports:
      - Adding/removing edges with evidence
      - Finding causal paths (direct + mediated)
      - d-separation queries (conditional independence)
      - Intervention simulation (do-calculus via graph surgery)
    """

    def __init__(self):
        self.nodes: dict[str, CausalNode] = {}
        self.edges: list[CausalEdge] = []
        self._adjacency: dict[str, list[CausalEdge]] = {}  # source → edges
        self._reverse: dict[str, list[CausalEdge]] = {}    # target → edges

    def add_node(self, name: str, description: str = "", domain: str = "",
                 node_type: str = "observed") -> CausalNode:
        if name not in self.nodes:
            self.nodes[name] = CausalNode(
                name=name, description=description,
                domain=domain, node_type=node_type,
            )
        return self.nodes[name]

    def add_edge(self, source: str, target: str,
                 edge_type: EdgeType = EdgeType.CAUSES,
                 strength: EvidenceStrength = EvidenceStrength.WEAK,
                 confidence: float = 0.5,
                 evidence: dict | None = None,
                 domain: str = "") -> CausalEdge:
        """Add a causal edge. Auto-creates nodes if needed."""
        self.add_node(source, domain=domain)
        self.add_node(target, domain=domain)

        for existing in self._adjacency.get(source, []):
            if existing.target == target:
                if confidence > existing.confidence:
                    existing.confidence = confidence
                    existing.strength = strength
                    existing.evidence.update(evidence or {})
                return existing

        edge = CausalEdge(
            source=source, target=target, edge_type=edge_type,
            strength=strength, confidence=confidence,
            evidence=evidence or {}, domain=domain,
        )
        self.edges.append(edge)
        self._adjacency.setdefault(source, []).append(edge)
        self._reverse.setdefault(target, []).append(edge)
        return edge

    def get_causes(self, target: str) -> list[CausalEdge]:
        """Get all direct causes of a variable."""
        return [e for e in self._reverse.get(target, [])
                if e.edge_type in (EdgeType.CAUSES, EdgeType.ENABLES)]

    def get_effects(self, source: str) -> list[CausalEdge]:
        """Get all direct effects of a variable."""
        return [e for e in self._adjacency.get(source, [])
                if e.edge_type in (EdgeType.CAUSES, EdgeType.ENABLES)]

    def find_causal_paths(self, source: str, target: str,
                          max_depth: int = 5) -> list[list[str]]:
        """Find all directed causal paths from source to target (BFS)."""
        if source not in self.nodes or target not in self.nodes:
            return []

        paths = []
        queue = [(source, [source])]

        while queue:
            current, path = queue.pop(0)
            if len(path) > max_depth:
                continue

            for edge in self._adjacency.get(current, []):
                if edge.edge_type not in (EdgeType.CAUSES, EdgeType.ENABLES, EdgeType.MEDIATES):
                    continue
                next_node = edge.target
                if next_node == target:
                    paths.append(path + [target])
                elif next_node not in path:
                    queue.append((next_node, path + [next_node]))

        return paths

    def get_ancestors(self, node: str, _visited: set | None = None) -> set[str]:
        """Get all causal ancestors of a node."""
        if _visited is None:
            _visited = set()

        for edge in self._reverse.get(node, []):
            if edge.edge_type in (EdgeType.CAUSES, EdgeType.ENABLES):
                if edge.source not in _visited:
                    _visited.add(edge.source)
                    self.get_ancestors(edge.source, _visited)

        return _visited

    def get_descendants(self, node: str, _visited: set | None = None) -> set[str]:
        """Get all causal descendants of a node."""
        if _visited is None:
            _visited = set()

        for edge in self._adjacency.get(node, []):
            if edge.edge_type in (EdgeType.CAUSES, EdgeType.ENABLES):
                if edge.target not in _visited:
                    _visited.add(edge.target)
                    self.get_descendants(edge.target, _visited)

        return _visited

    def is_d_separated(self, x: str, y: str, conditioning: set[str]) -> bool:
        """Check if X and Y are d-separated given conditioning set Z."""
        from .dseparation import is_d_separated
        return is_d_separated(self, x, y, conditioning)

    def do_intervention(self, variable: str, value: Any = None) -> "CausalGraph":
        """Simulate do(X=x) — create a mutilated graph."""
        mutilated = CausalGraph()

        for name, node in self.nodes.items():
            mutilated.add_node(name, node.description, node.domain, node.node_type)

        if variable in mutilated.nodes:
            mutilated.nodes[variable].node_type = "intervention"
            mutilated.nodes[variable].metadata["intervention_value"] = value

        for edge in self.edges:
            if edge.target == variable:
                continue  # Graph surgery: remove incoming edges
            mutilated.add_edge(
                edge.source, edge.target, edge.edge_type,
                edge.strength, edge.confidence, edge.evidence, edge.domain,
            )

        return mutilated

    def get_parents(self, node: str) -> set[str]:
        """Get direct parent node names."""
        return {e.source for e in self._reverse.get(node, [])
                if e.edge_type in (EdgeType.CAUSES, EdgeType.ENABLES)}

    def get_children(self, node: str) -> set[str]:
        """Get direct child node names."""
        return {e.target for e in self._adjacency.get(node, [])
                if e.edge_type in (EdgeType.CAUSES, EdgeType.ENABLES)}

    def to_dict(self) -> dict:
        return {
            "nodes": {n: {"description": nd.description, "domain": nd.domain}
                      for n, nd in self.nodes.items()},
            "edges": [e.to_dict() for e in self.edges],
        }

    def summary(self) -> str:
        """Text summary of the graph."""
        if not self.edges:
            return "Empty causal graph"

        lines = ["因果图 Causal Graph"]
        domains = sorted(set(e.domain for e in self.edges))
        for domain in domains:
            lines.append(f"  [{domain or 'general'}]")
            for edge in sorted(self.edges, key=lambda e: -e.confidence):
                if edge.domain != domain:
                    continue
                arrow = {"causes": "→", "prevents": "⊣"}.get(edge.edge_type.value, "~")
                lines.append(
                    f"    {edge.source} {arrow} {edge.target} "
                    f"({edge.strength.value}, {edge.confidence:.2f})"
                )
        return "\n".join(lines)
