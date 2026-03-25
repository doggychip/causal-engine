"""Tests for causal identification (backdoor, frontdoor, IV)."""

from causal_engine import (
    CausalGraph, EdgeType, EvidenceStrength,
    BackdoorCriterion, FrontdoorCriterion, InstrumentalVariable,
)


class TestBackdoorCriterion:
    def test_confounded_requires_adjustment(self, pure_fork):
        bd = BackdoorCriterion(pure_fork)
        # Z → X, Z → Y (no direct X→Y): backdoor path X ← Z → Y is open
        assert not bd.is_valid_adjustment_set("X", "Y", set())
        # Adjusting for Z blocks the backdoor
        assert bd.is_valid_adjustment_set("X", "Y", {"Z"})

    def test_find_adjustment_sets(self, pure_fork):
        bd = BackdoorCriterion(pure_fork)
        sets = bd.find_adjustment_sets("X", "Y")
        assert any({"Z"} == s for s in sets)

    def test_minimal_adjustment(self, pure_fork):
        bd = BackdoorCriterion(pure_fork)
        minimal = bd.find_minimal_adjustment_set("X", "Y")
        assert minimal is not None
        assert "Z" in minimal

    def test_no_confounding(self, simple_chain):
        bd = BackdoorCriterion(simple_chain)
        # X → M → Y: no backdoor paths, empty set is valid
        assert bd.is_valid_adjustment_set("X", "Y", set())


class TestInstrumentalVariable:
    def test_valid_instrument(self, iv_graph):
        iv = InstrumentalVariable(iv_graph)
        assert iv.is_valid_instrument("Z", "X", "Y")

    def test_confounder_not_instrument(self, iv_graph):
        iv = InstrumentalVariable(iv_graph)
        # U directly affects both X and Y — not a valid instrument
        assert not iv.is_valid_instrument("U", "X", "Y")

    def test_find_instruments(self, iv_graph):
        iv = InstrumentalVariable(iv_graph)
        instruments = iv.find_instruments("X", "Y")
        assert "Z" in instruments
        assert "U" not in instruments
