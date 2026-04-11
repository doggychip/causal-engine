"""Tests for causal graph and d-separation."""

from causal_engine import CausalGraph, EdgeType, EvidenceStrength


class TestCausalGraph:
    def test_add_nodes_and_edges(self):
        g = CausalGraph()
        g.add_edge("X", "Y")
        assert "X" in g.nodes
        assert "Y" in g.nodes
        assert len(g.edges) == 1

    def test_auto_update_stronger_edge(self):
        g = CausalGraph()
        g.add_edge("X", "Y", confidence=0.3)
        g.add_edge("X", "Y", confidence=0.9)
        assert len(g.edges) == 1
        assert g.edges[0].confidence == 0.9

    def test_find_causal_paths(self, simple_chain):
        paths = simple_chain.find_causal_paths("X", "Y")
        assert len(paths) == 1
        assert paths[0] == ["X", "M", "Y"]

    def test_get_ancestors(self, simple_chain):
        ancestors = simple_chain.get_ancestors("Y")
        assert ancestors == {"X", "M"}

    def test_get_descendants(self, simple_chain):
        desc = simple_chain.get_descendants("X")
        assert desc == {"M", "Y"}

    def test_do_intervention(self, confounded_graph):
        mutilated = confounded_graph.do_intervention("X")
        # X should have no incoming edges
        assert len(mutilated._reverse.get("X", [])) == 0
        # X should still have outgoing edge to Y
        outgoing = mutilated._adjacency.get("X", [])
        assert any(e.target == "Y" for e in outgoing)

    def test_summary(self, simple_chain):
        s = simple_chain.summary()
        assert "X" in s
        assert "Y" in s


class TestDSeparation:
    def test_chain_unconditional(self, simple_chain):
        # X → M → Y: not d-separated unconditionally
        assert not simple_chain.is_d_separated("X", "Y", set())

    def test_chain_conditioned_on_mediator(self, simple_chain):
        # X → M → Y: d-separated when conditioning on M
        assert simple_chain.is_d_separated("X", "Y", {"M"})

    def test_fork_unconditional(self, pure_fork):
        # Z → X, Z → Y: X and Y not d-separated unconditionally
        assert not pure_fork.is_d_separated("X", "Y", set())

    def test_fork_conditioned(self, pure_fork):
        # Z → X, Z → Y: X and Y d-separated when conditioning on Z
        assert pure_fork.is_d_separated("X", "Y", {"Z"})

    def test_confounded_not_separable(self, confounded_graph):
        # Z → X, Z → Y, X → Y: conditioning on Z still leaves X→Y path
        assert not confounded_graph.is_d_separated("X", "Y", {"Z"})

    def test_collider_unconditional(self, collider_graph):
        # X → C ← Y: X and Y d-separated unconditionally
        assert collider_graph.is_d_separated("X", "Y", set())

    def test_collider_conditioned(self, collider_graph):
        # X → C ← Y: X and Y NOT d-separated when conditioning on C
        assert not collider_graph.is_d_separated("X", "Y", {"C"})

    def test_nonexistent_nodes(self, simple_chain):
        assert simple_chain.is_d_separated("X", "NONEXISTENT", set())

    def test_chain_conditioned_blocks(self):
        """Conditioning on a chain node blocks the path."""
        g = CausalGraph()
        g.add_edge("A", "B", EdgeType.CAUSES)
        g.add_edge("B", "C", EdgeType.CAUSES)
        assert g.is_d_separated("A", "C", {"B"})

    def test_collider_descendant_activation(self):
        """Conditioning on a descendant of a collider should activate it."""
        g = CausalGraph()
        g.add_edge("X", "C", EdgeType.CAUSES)
        g.add_edge("Y", "C", EdgeType.CAUSES)
        g.add_edge("C", "D", EdgeType.CAUSES)
        # Unconditional: X and Y are d-separated (collider blocks)
        assert g.is_d_separated("X", "Y", set())
        # Conditioning on D (descendant of collider C) activates it
        assert not g.is_d_separated("X", "Y", {"D"})

    def test_collider_activation_with_extra_parent(self):
        """Collider with additional parent: conditioning activates all paths."""
        g = CausalGraph()
        g.add_edge("A", "B", EdgeType.CAUSES)
        g.add_edge("D", "B", EdgeType.CAUSES)
        g.add_edge("B", "C", EdgeType.CAUSES)
        # A and D are d-separated unconditionally (collider at B)
        assert g.is_d_separated("A", "D", set())
        # Conditioning on B or C should activate the collider
        assert not g.is_d_separated("A", "D", {"B"})
        assert not g.is_d_separated("A", "D", {"C"})
