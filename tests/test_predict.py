"""Tests for the prediction engine."""

import pytest

from logic_chain.graph.causal_graph import CausalGraph
from logic_chain.graph.types import EdgeType, EvidenceStrength
from logic_chain.predict.types import Observation, PropagationConfig
from logic_chain.predict.predictor import CausalPredictor
from logic_chain.predict import aggregation as agg


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def chain_graph():
    """A → B → C with known confidences and delays."""
    g = CausalGraph()
    e1 = g.add_edge("A", "B", EdgeType.CAUSES, EvidenceStrength.STRONG, confidence=0.9)
    e1.metadata["delay"] = 2.0
    e2 = g.add_edge("B", "C", EdgeType.CAUSES, EvidenceStrength.MODERATE, confidence=0.8)
    e2.metadata["delay"] = 3.0
    return g


@pytest.fixture
def diamond_graph():
    """A → B → D, A → C → D (two paths to D)."""
    g = CausalGraph()
    g.add_edge("A", "B", EdgeType.CAUSES, confidence=0.8)
    g.add_edge("A", "C", EdgeType.CAUSES, confidence=0.6)
    g.add_edge("B", "D", EdgeType.CAUSES, confidence=0.7)
    g.add_edge("C", "D", EdgeType.CAUSES, confidence=0.5)
    return g


@pytest.fixture
def prevents_graph():
    """A causes B, B prevents C."""
    g = CausalGraph()
    g.add_edge("A", "B", EdgeType.CAUSES, confidence=0.9)
    g.add_edge("B", "C", EdgeType.PREVENTS, confidence=0.8)
    return g


@pytest.fixture
def complex_graph():
    """
    BTC_vol → ETH_vol → ALT_vol
    BTC_vol → DEFI_tvl
    ETH_vol → DEFI_tvl
    Simulates crypto market causal structure.
    """
    g = CausalGraph()
    e1 = g.add_edge("BTC_vol", "ETH_vol", EdgeType.CAUSES, confidence=0.85)
    e1.metadata["delay"] = 5.0
    e2 = g.add_edge("ETH_vol", "ALT_vol", EdgeType.CAUSES, confidence=0.7)
    e2.metadata["delay"] = 10.0
    e3 = g.add_edge("BTC_vol", "DEFI_tvl", EdgeType.CAUSES, confidence=0.6)
    e3.metadata["delay"] = 15.0
    e4 = g.add_edge("ETH_vol", "DEFI_tvl", EdgeType.CAUSES, confidence=0.5)
    e4.metadata["delay"] = 8.0
    return g


# ── Aggregation tests ────────────────────────────────────────────────────


class TestAggregation:

    def test_noisy_or_single(self):
        assert agg.aggregate_noisy_or([0.5]) == pytest.approx(0.5)

    def test_noisy_or_two_paths(self):
        # 1 - (1-0.3)(1-0.3) = 1 - 0.49 = 0.51
        assert agg.aggregate_noisy_or([0.3, 0.3]) == pytest.approx(0.51)

    def test_noisy_or_reinforces(self):
        """More paths should increase confidence."""
        c1 = agg.aggregate_noisy_or([0.4])
        c2 = agg.aggregate_noisy_or([0.4, 0.4])
        assert c2 > c1

    def test_max(self):
        assert agg.aggregate_max([0.3, 0.7, 0.5]) == pytest.approx(0.7)

    def test_sum_clipped(self):
        assert agg.aggregate_sum_clipped([0.4, 0.5, 0.3]) == pytest.approx(1.0)

    def test_effect_competing_paths(self):
        """Positive and negative paths partially cancel."""
        mag = agg.aggregate_effect([1.0, -0.5], [0.8, 0.8])
        assert mag == pytest.approx(0.25)

    def test_delay_weighted(self):
        d = agg.aggregate_delay([2.0, 10.0], [0.9, 0.1])
        assert d is not None
        assert d == pytest.approx(2.8)

    def test_delay_all_none(self):
        assert agg.aggregate_delay([None, None], [0.5, 0.5]) is None


# ── Single chain propagation ─────────────────────────────────────────────


class TestChainPropagation:

    def test_basic_chain(self, chain_graph):
        predictor = CausalPredictor(chain_graph)
        preds = predictor.predict(Observation(node="A", value=1.0))

        targets = {p.target_node for p in preds}
        assert "B" in targets
        assert "C" in targets

    def test_confidence_decays(self, chain_graph):
        predictor = CausalPredictor(chain_graph)
        preds = predictor.predict(Observation(node="A", value=1.0))

        pred_b = next(p for p in preds if p.target_node == "B")
        pred_c = next(p for p in preds if p.target_node == "C")

        # B confidence = 0.9, C confidence via noisy_or of single path = 0.9*0.8 = 0.72
        assert pred_b.confidence > pred_c.confidence

    def test_delays_accumulate(self, chain_graph):
        predictor = CausalPredictor(chain_graph)
        preds = predictor.predict(Observation(node="A", value=1.0))

        pred_b = next(p for p in preds if p.target_node == "B")
        pred_c = next(p for p in preds if p.target_node == "C")

        assert pred_b.estimated_delay == pytest.approx(2.0)
        assert pred_c.estimated_delay == pytest.approx(5.0)

    def test_depth_tracking(self, chain_graph):
        predictor = CausalPredictor(chain_graph)
        preds = predictor.predict(Observation(node="A", value=1.0))

        pred_b = next(p for p in preds if p.target_node == "B")
        pred_c = next(p for p in preds if p.target_node == "C")

        assert pred_b.depth == 1
        assert pred_c.depth == 2

    def test_causal_path_recorded(self, chain_graph):
        predictor = CausalPredictor(chain_graph)
        preds = predictor.predict(Observation(node="A", value=1.0))

        pred_c = next(p for p in preds if p.target_node == "C")
        assert ["A", "B", "C"] in pred_c.causal_paths


# ── Multi-path (diamond) ─────────────────────────────────────────────


class TestDiamondPropagation:

    def test_two_paths_to_target(self, diamond_graph):
        predictor = CausalPredictor(diamond_graph)
        preds = predictor.predict(Observation(node="A", value=1.0))

        pred_d = next(p for p in preds if p.target_node == "D")
        # Two paths: A→B→D and A→C→D
        assert len(pred_d.causal_paths) == 2

    def test_noisy_or_increases_confidence(self, diamond_graph):
        """Two paths to D should give higher confidence than either alone."""
        predictor = CausalPredictor(diamond_graph)
        preds = predictor.predict(Observation(node="A", value=1.0))

        pred_d = next(p for p in preds if p.target_node == "D")
        # Path1: 0.8*0.7=0.56, Path2: 0.6*0.5=0.30
        # noisy_or: 1 - (1-0.56)(1-0.30) = 1 - 0.44*0.70 = 1 - 0.308 = 0.692
        assert pred_d.confidence == pytest.approx(0.692)

    def test_max_aggregation(self, diamond_graph):
        config = PropagationConfig(aggregation="max")
        predictor = CausalPredictor(diamond_graph, config)
        preds = predictor.predict(Observation(node="A", value=1.0))

        pred_d = next(p for p in preds if p.target_node == "D")
        assert pred_d.confidence == pytest.approx(0.56)  # max of 0.56, 0.30


# ── PREVENTS edges ────────────────────────────────────────────────────


class TestPreventsEdge:

    def test_sign_flips(self, prevents_graph):
        predictor = CausalPredictor(prevents_graph)
        preds = predictor.predict(Observation(node="A", value=1.0))

        pred_c = next(p for p in preds if p.target_node == "C")
        assert pred_c.effect_magnitude < 0
        assert pred_c.direction == "decrease"

    def test_positive_input_negative_output(self, prevents_graph):
        predictor = CausalPredictor(prevents_graph)
        preds = predictor.predict(Observation(node="A", value=2.0))

        pred_b = next(p for p in preds if p.target_node == "B")
        pred_c = next(p for p in preds if p.target_node == "C")

        assert pred_b.effect_magnitude > 0
        assert pred_c.effect_magnitude < 0


# ── Intervention vs observation ─────────────────────────────────────────


class TestIntervention:

    def test_intervention_cuts_incoming(self):
        """do(B) should not propagate A's confounding influence."""
        g = CausalGraph()
        g.add_edge("A", "B", EdgeType.CAUSES, confidence=0.9)
        g.add_edge("A", "C", EdgeType.CAUSES, confidence=0.9)
        g.add_edge("B", "D", EdgeType.CAUSES, confidence=0.8)

        predictor = CausalPredictor(g)

        # Observing B: propagates to D only (B→D)
        obs_preds = predictor.predict(Observation(node="B", value=1.0))
        obs_targets = {p.target_node for p in obs_preds}

        # Intervening on B: same result — only D
        int_preds = predictor.predict_intervention("B", value=1.0)
        int_targets = {p.target_node for p in int_preds}

        assert "D" in obs_targets
        assert "D" in int_targets

    def test_intervention_graph_surgery(self):
        """After do(B), B has no parents in the mutilated graph."""
        g = CausalGraph()
        g.add_edge("A", "B", EdgeType.CAUSES, confidence=0.9)
        g.add_edge("B", "C", EdgeType.CAUSES, confidence=0.8)

        mutilated = g.do_intervention("B")
        assert len(mutilated._reverse.get("B", [])) == 0


# ── Multiple observations ─────────────────────────────────────────────


class TestMultipleObservations:

    def test_two_observations_merge(self, diamond_graph):
        predictor = CausalPredictor(diamond_graph)
        preds = predictor.predict_multiple([
            Observation(node="A", value=1.0),
            Observation(node="C", value=0.5),
        ])

        # D should have contributions from both A and C
        pred_d = next(p for p in preds if p.target_node == "D")
        assert len(pred_d.causal_paths) >= 2


# ── Config: pruning and depth limit ──────────────────────────────────────


class TestConfig:

    def test_max_depth_limits_propagation(self, chain_graph):
        config = PropagationConfig(max_depth=1)
        predictor = CausalPredictor(chain_graph, config)
        preds = predictor.predict(Observation(node="A", value=1.0))

        targets = {p.target_node for p in preds}
        assert "B" in targets
        assert "C" not in targets  # depth 2 is pruned

    def test_min_confidence_prunes(self, chain_graph):
        config = PropagationConfig(min_confidence=0.75)
        predictor = CausalPredictor(chain_graph, config)
        preds = predictor.predict(Observation(node="A", value=1.0))

        targets = {p.target_node for p in preds}
        assert "B" in targets
        # C has confidence 0.9*0.8=0.72 < 0.75, should be pruned
        assert "C" not in targets

    def test_decay_factor(self, chain_graph):
        config = PropagationConfig(decay_factor=0.5)
        predictor = CausalPredictor(chain_graph, config)
        preds = predictor.predict(Observation(node="A", value=1.0))

        pred_b = next(p for p in preds if p.target_node == "B")
        # confidence = 0.9 * 0.5 = 0.45
        assert pred_b.confidence == pytest.approx(0.45)

    def test_exclude_prevents(self, prevents_graph):
        config = PropagationConfig(include_prevents=False)
        predictor = CausalPredictor(prevents_graph, config)
        preds = predictor.predict(Observation(node="A", value=1.0))

        targets = {p.target_node for p in preds}
        assert "B" in targets
        assert "C" not in targets  # PREVENTS edge excluded


# ── Crypto scenario (integration test) ─────────────────────────────────


class TestCryptoScenario:

    def test_btc_shock_propagates(self, complex_graph):
        """BTC volatility shock should propagate to ETH, ALT, and DEFI."""
        predictor = CausalPredictor(complex_graph)
        preds = predictor.predict(Observation(node="BTC_vol", value=1.0))

        targets = {p.target_node for p in preds}
        assert targets == {"ETH_vol", "ALT_vol", "DEFI_tvl"}

    def test_btc_shock_ordering(self, complex_graph):
        """ETH should be predicted with higher confidence than ALT."""
        predictor = CausalPredictor(complex_graph)
        preds = predictor.predict(Observation(node="BTC_vol", value=1.0))

        pred_eth = next(p for p in preds if p.target_node == "ETH_vol")
        pred_alt = next(p for p in preds if p.target_node == "ALT_vol")

        assert pred_eth.confidence > pred_alt.confidence

    def test_defi_has_two_paths(self, complex_graph):
        """DEFI_tvl should be reached via BTC→DEFI and BTC→ETH→DEFI."""
        predictor = CausalPredictor(complex_graph)
        preds = predictor.predict(Observation(node="BTC_vol", value=1.0))

        pred_defi = next(p for p in preds if p.target_node == "DEFI_tvl")
        assert len(pred_defi.causal_paths) == 2

    def test_prediction_summary(self, complex_graph):
        predictor = CausalPredictor(complex_graph)
        preds = predictor.predict(Observation(node="BTC_vol", value=1.0))

        for p in preds:
            s = p.summary()
            assert p.target_node in s
            assert "confidence" in s


# ── what_if scenario ────────────────────────────────────────────────────


class TestWhatIf:

    def test_what_if_combined(self, complex_graph):
        predictor = CausalPredictor(complex_graph)
        preds = predictor.what_if(
            observations=[Observation(node="BTC_vol", value=1.0)],
            interventions={"ETH_vol": 0.5},
        )
        # Should still produce predictions for downstream nodes
        targets = {p.target_node for p in preds}
        assert "ALT_vol" in targets
        assert "DEFI_tvl" in targets
