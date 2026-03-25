"""Load prediction-arb causal discovery data into a CausalGraph."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from causal_engine.graph import CausalGraph

from causal_engine.graph.types import EdgeType, EvidenceStrength


def load_arb_causal_data(graph: "CausalGraph",
                         report_path: str | Path | None = None) -> int:
    """Import causal findings from prediction-arb into the graph.

    Reads causal_report_v2.json and creates edges in the causal graph.
    Returns number of edges added.
    """
    if report_path is None:
        candidates = [
            Path.home() / "prediction-arb" / "analysis" / "output" / "causal_report_v2.json",
            Path.home() / "prediction-arb" / "analysis" / "output" / "causal_report.json",
        ]
        report_path = None
        for c in candidates:
            if c.exists():
                report_path = c
                break

    if report_path is None or not Path(report_path).exists():
        return 0

    with open(report_path) as f:
        report = json.load(f)

    n_added = 0
    rankings = report.get("rankings", [])

    for entry in rankings:
        feature = entry.get("feature", "")
        score = entry.get("causal_score", 0)
        n_methods = entry.get("n_methods", 0)
        confidence = min(score / 50.0, 1.0)

        if n_methods >= 4:
            strength = EvidenceStrength.STRONG
        elif n_methods >= 2:
            strength = EvidenceStrength.MODERATE
        elif n_methods >= 1:
            strength = EvidenceStrength.WEAK
        else:
            strength = EvidenceStrength.HYPOTHETICAL

        if score > 5:
            evidence = {}
            if "granger_pct" in entry:
                evidence["granger"] = entry["granger_pct"]
            if "te_net" in entry:
                evidence["transfer_entropy"] = entry["te_net"]
            if "mi_net" in entry:
                evidence["mutual_info"] = entry["mi_net"]
            if entry.get("regime_significant"):
                evidence["regime_transition"] = True
            if entry.get("pc_direct"):
                evidence["pc_algorithm"] = True

            graph.add_edge(
                source=feature, target="arb_spread",
                edge_type=EdgeType.CAUSES, strength=strength,
                confidence=confidence, evidence=evidence,
                domain="prediction_arb",
            )
            n_added += 1

    # Regime-specific causal knowledge
    regime = report.get("regime_analysis", {})
    for feature, data in regime.items():
        if data.get("significant"):
            effect = data.get("effect", 0)
            edge_type = EdgeType.CAUSES if effect > 0 else EdgeType.PREVENTS
            graph.add_edge(
                source=feature, target="spread_onset",
                edge_type=edge_type,
                strength=EvidenceStrength.MODERATE,
                confidence=min(1.0 - data.get("p_value", 1.0), 0.99),
                evidence={"regime_test": data},
                domain="prediction_arb",
            )
            n_added += 1

    # PC algorithm structural edges
    for edge in report.get("pc_graph", []):
        if edge.get("directed"):
            graph.add_edge(
                source=edge["from"], target=edge["to"],
                edge_type=EdgeType.CAUSES,
                strength=EvidenceStrength.MODERATE,
                confidence=0.6,
                evidence={"method": "PC_algorithm"},
                domain="prediction_arb",
            )
            n_added += 1

    return n_added
