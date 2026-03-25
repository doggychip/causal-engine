"""Bayes-Ball algorithm for d-separation queries.

Reference: Shachter (1998), "Bayes-Ball: The Rational Pastime"

Signal propagation rules at node W:

Signal arrives going DOWN (parent → W → children):
  W not in Z: send DOWN to children only
  W in Z: BLOCKED

Signal arrives going UP (children → W → parents):
  W not in Z: send UP to parents AND DOWN to children (fork)
  W in Z (or ancestor of Z): send UP to parents only (collider activated)
  W in Z: do NOT send DOWN
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .causal_graph import CausalGraph


def is_d_separated(graph: "CausalGraph", x: str, y: str,
                   conditioning: set[str]) -> bool:
    """Check if X and Y are d-separated given conditioning set Z."""
    if x not in graph.nodes or y not in graph.nodes:
        return True
    if x == y:
        return False

    # Precompute: nodes that are in Z or are ancestors of Z
    # (for collider activation via descendant conditioning)
    z_or_ancestor_of_z: set[str] = set(conditioning)
    for z in conditioning:
        z_or_ancestor_of_z |= graph.get_ancestors(z)

    visited: set[tuple[str, str]] = set()
    reachable: set[str] = set()
    queue: list[tuple[str, str]] = []

    # From X: send down to children, up to parents
    for edge in graph._adjacency.get(x, []):
        queue.append((edge.target, "down"))
    for edge in graph._reverse.get(x, []):
        queue.append((edge.source, "up"))

    while queue:
        node, direction = queue.pop(0)

        if (node, direction) in visited:
            continue
        visited.add((node, direction))
        reachable.add(node)

        if direction == "down":
            # Signal traveling parent→node (downward)
            if node not in conditioning:
                # Non-conditioned: continue down only (chain)
                for edge in graph._adjacency.get(node, []):
                    queue.append((edge.target, "down"))
            else:
                # Conditioned: blocked for chain/fork propagation
                # BUT: can bounce UP to parents (collider activation)
                for edge in graph._reverse.get(node, []):
                    queue.append((edge.source, "up"))

        elif direction == "up":
            # Signal traveling child→node (upward)
            if node not in conditioning:
                # Non-conditioned: fork — go up to parents AND down to children
                for edge in graph._reverse.get(node, []):
                    queue.append((edge.source, "up"))
                for edge in graph._adjacency.get(node, []):
                    queue.append((edge.target, "down"))
            elif node in z_or_ancestor_of_z:
                # Conditioned collider (or ancestor of conditioned):
                # activated — can go up to parents only
                for edge in graph._reverse.get(node, []):
                    queue.append((edge.source, "up"))

    return y not in reachable
