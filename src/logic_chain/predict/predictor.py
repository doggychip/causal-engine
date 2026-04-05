"""CausalPredictor: top-level orchestrator for forward causal inference."""

from __future__ import annotations

from ..graph.causal_graph import CausalGraph
from . import aggregation as agg
from .propagation import EffectPropagator, NodeAccumulator
from .types import Observation, Prediction, PropagationConfig


_AGG_FUNCS = {
    "noisy_or": agg.aggregate_noisy_or,
    "max": agg.aggregate_max,
    "sum_clipped": agg.aggregate_sum_clipped,
}


class CausalPredictor:
    """Forward causal inference engine.

    Given a CausalGraph and observed events, traverses the graph forward
    along causal edges to predict downstream effects with confidence scores.
    """

    def __init__(self, graph: CausalGraph, config: PropagationConfig | None = None):
        self.graph = graph
        self.config = config or PropagationConfig()

    def predict(self, observation: Observation) -> list[Prediction]:
        """Predict downstream effects of an observation.

        Returns predictions sorted by confidence (descending).
        """
        propagator = EffectPropagator(self.graph, self.config)
        accumulators = propagator.propagate(observation)
        return self._build_predictions(accumulators)

    def predict_intervention(self, node: str, value: float = 1.0,
                             timestamp: float | None = None) -> list[Prediction]:
        """Predict effects of do(node=value) using graph surgery.

        Unlike predict(), this cuts incoming edges to the intervention node,
        isolating only genuine downstream causal effects.
        """
        mutilated = self.graph.do_intervention(node, value)
        predictor = CausalPredictor(mutilated, self.config)
        obs = Observation(node=node, value=value, timestamp=timestamp)
        return predictor.predict(obs)

    def predict_multiple(self, observations: list[Observation]) -> list[Prediction]:
        """Predict effects of multiple simultaneous observations.

        Each observation is propagated independently, then contributions
        to the same target are merged.
        """
        propagator = EffectPropagator(self.graph, self.config)
        merged: dict[str, NodeAccumulator] = {}

        for obs in observations:
            accumulators = propagator.propagate(obs)
            for target, acc in accumulators.items():
                if target not in merged:
                    merged[target] = NodeAccumulator()
                for i in range(len(acc.paths)):
                    from .propagation import _PathContribution
                    merged[target].add(_PathContribution(
                        path=acc.paths[i],
                        confidence=acc.confidences[i],
                        magnitude=acc.magnitudes[i],
                        delay=acc.delays[i],
                    ))

        return self._build_predictions(merged)

    def what_if(self, observations: list[Observation],
                interventions: dict[str, float]) -> list[Prediction]:
        """Combined scenario: observe some events AND intervene on others.

        Applies graph surgery for interventions, then propagates both
        observations and intervention values through the mutilated graph.
        """
        mutilated = self.graph
        for var, val in interventions.items():
            mutilated = mutilated.do_intervention(var, val)

        predictor = CausalPredictor(mutilated, self.config)

        all_obs = list(observations)
        for var, val in interventions.items():
            all_obs.append(Observation(node=var, value=val))

        return predictor.predict_multiple(all_obs)

    def _build_predictions(self, accumulators: dict[str, NodeAccumulator]) -> list[Prediction]:
        """Convert accumulators into sorted Prediction list."""
        agg_func = _AGG_FUNCS.get(self.config.aggregation, agg.aggregate_noisy_or)
        predictions = []

        for target, acc in accumulators.items():
            confidence = agg_func(acc.confidences)
            magnitude = agg.aggregate_effect(acc.magnitudes, acc.confidences)
            delay = agg.aggregate_delay(acc.delays, acc.confidences)

            predictions.append(Prediction(
                target_node=target,
                effect_magnitude=magnitude,
                confidence=confidence,
                estimated_delay=delay if delay != 0.0 else None,
                causal_paths=acc.paths,
                path_contributions=acc.confidences,
                depth=acc.min_depth,
            ))

        predictions.sort(key=lambda p: -p.confidence)
        return predictions
