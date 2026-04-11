"""Bridge to zhihuiti's knowledge base (SQLite).

Reads causal_knowledge, knowledge_chunks, consolidated_knowledge,
and predictions from zhihuiti's SQLite DB to enrich logic-chain's
causal graphs with prior learnings.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from ..graph.causal_graph import CausalGraph
from ..graph.types import EdgeType, EvidenceStrength


# Maps zhihuiti's edge_type strings to logic-chain EdgeType
_EDGE_TYPE_MAP = {
    "causes": EdgeType.CAUSES,
    "prevents": EdgeType.PREVENTS,
    "enables": EdgeType.ENABLES,
    "correlates": EdgeType.CORRELATES,
    "mediates": EdgeType.MEDIATES,
    "confounded": EdgeType.CONFOUNDED,
}

_STRENGTH_MAP = {
    "strong": EvidenceStrength.STRONG,
    "moderate": EvidenceStrength.MODERATE,
    "weak": EvidenceStrength.WEAK,
    "hypothetical": EvidenceStrength.HYPOTHETICAL,
}


@dataclass
class KnowledgeChunk:
    """A piece of knowledge from zhihuiti's knowledge base."""
    id: str
    source: str
    title: str
    content: str
    chunk_type: str = "text"
    confidence: float = 0.5
    tags: list[str] = field(default_factory=list)


@dataclass
class ConsolidatedPrinciple:
    """An abstract principle learned from past goals."""
    id: str
    principle: str
    domain: str
    evidence_count: int
    confidence: float


@dataclass
class PredictionRecord:
    """A past prediction with actual outcome for calibration."""
    id: str
    agent_id: str
    predicted_score: float | None
    actual_score: float | None
    prediction_error: float | None
    predicted_outcome: str
    actual_outcome: str


class ZhihuitiKnowledgeBridge:
    """Reads from zhihuiti's SQLite database to enrich logic-chain.

    Connects to zhihuiti's zhihuiti.db and loads:
    - Causal edges into a CausalGraph
    - Knowledge chunks for context
    - Consolidated principles for domain expertise
    - Past predictions for calibration

    Args:
        db_path: Path to zhihuiti's SQLite database file.
    """

    def __init__(self, db_path: str | Path = "zhihuiti.db"):
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"zhihuiti DB not found: {self.db_path}")
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def load_causal_graph(
        self,
        min_confidence: float = 0.0,
        domain: str | None = None,
    ) -> CausalGraph:
        """Load causal edges from zhihuiti's causal_knowledge table.

        Returns a CausalGraph populated with edges from zhihuiti's
        accumulated causal knowledge.
        """
        graph = CausalGraph()
        conn = self._connect()
        try:
            query = "SELECT source, target, edge_type, strength, confidence, evidence, domain FROM causal_knowledge WHERE confidence >= ?"
            params: list = [min_confidence]
            if domain:
                query += " AND domain = ?"
                params.append(domain)

            for row in conn.execute(query, params):
                edge_type = _EDGE_TYPE_MAP.get(row["edge_type"], EdgeType.CAUSES)
                strength = _STRENGTH_MAP.get(row["strength"], EvidenceStrength.WEAK)
                graph.add_edge(
                    source=row["source"],
                    target=row["target"],
                    edge_type=edge_type,
                    strength=strength,
                    confidence=row["confidence"],
                    domain=row["domain"] or "",
                )
        finally:
            conn.close()

        return graph

    def query_knowledge(
        self,
        query: str | None = None,
        min_confidence: float = 0.0,
        limit: int = 20,
    ) -> list[KnowledgeChunk]:
        """Query knowledge chunks from zhihuiti's knowledge_chunks table.

        Simple keyword search (zhihuiti uses TF-IDF internally,
        but we do a basic LIKE search for the bridge).
        """
        conn = self._connect()
        try:
            if query:
                sql = (
                    "SELECT id, source, title, content, chunk_type, confidence, tags "
                    "FROM knowledge_chunks WHERE confidence >= ? "
                    "AND (title LIKE ? OR content LIKE ?) "
                    "ORDER BY confidence DESC LIMIT ?"
                )
                like = f"%{query}%"
                rows = conn.execute(sql, [min_confidence, like, like, limit]).fetchall()
            else:
                sql = (
                    "SELECT id, source, title, content, chunk_type, confidence, tags "
                    "FROM knowledge_chunks WHERE confidence >= ? "
                    "ORDER BY confidence DESC LIMIT ?"
                )
                rows = conn.execute(sql, [min_confidence, limit]).fetchall()

            chunks = []
            for row in rows:
                import json
                tags = []
                try:
                    tags = json.loads(row["tags"]) if row["tags"] else []
                except (json.JSONDecodeError, TypeError):
                    pass
                chunks.append(KnowledgeChunk(
                    id=row["id"],
                    source=row["source"] or "",
                    title=row["title"] or "",
                    content=row["content"] or "",
                    chunk_type=row["chunk_type"] or "text",
                    confidence=row["confidence"],
                    tags=tags,
                ))
            return chunks
        finally:
            conn.close()

    def get_principles(
        self,
        domain: str | None = None,
        min_confidence: float = 0.0,
        limit: int = 20,
    ) -> list[ConsolidatedPrinciple]:
        """Get consolidated principles from zhihuiti's learning history."""
        conn = self._connect()
        try:
            if domain:
                sql = (
                    "SELECT id, principle, domain, evidence_count, confidence "
                    "FROM consolidated_knowledge WHERE confidence >= ? AND domain = ? "
                    "ORDER BY confidence DESC LIMIT ?"
                )
                rows = conn.execute(sql, [min_confidence, domain, limit]).fetchall()
            else:
                sql = (
                    "SELECT id, principle, domain, evidence_count, confidence "
                    "FROM consolidated_knowledge WHERE confidence >= ? "
                    "ORDER BY confidence DESC LIMIT ?"
                )
                rows = conn.execute(sql, [min_confidence, limit]).fetchall()

            return [
                ConsolidatedPrinciple(
                    id=row["id"],
                    principle=row["principle"],
                    domain=row["domain"] or "",
                    evidence_count=row["evidence_count"],
                    confidence=row["confidence"],
                )
                for row in rows
            ]
        finally:
            conn.close()

    def get_prediction_history(
        self,
        limit: int = 50,
    ) -> list[PredictionRecord]:
        """Get past predictions for calibration analysis."""
        conn = self._connect()
        try:
            sql = (
                "SELECT id, agent_id, predicted_score, actual_score, "
                "prediction_error, predicted_outcome, actual_outcome "
                "FROM predictions ORDER BY rowid DESC LIMIT ?"
            )
            rows = conn.execute(sql, [limit]).fetchall()
            return [
                PredictionRecord(
                    id=row["id"],
                    agent_id=row["agent_id"] or "",
                    predicted_score=row["predicted_score"],
                    actual_score=row["actual_score"],
                    prediction_error=row["prediction_error"],
                    predicted_outcome=row["predicted_outcome"] or "",
                    actual_outcome=row["actual_outcome"] or "",
                )
                for row in rows
            ]
        finally:
            conn.close()

    def enrich_graph(
        self,
        graph: CausalGraph,
        min_confidence: float = 0.3,
        domain: str | None = None,
    ) -> CausalGraph:
        """Enrich an existing CausalGraph with zhihuiti's causal knowledge.

        Merges edges from zhihuiti's DB into the given graph. If an edge
        already exists, the higher confidence wins (handled by CausalGraph.add_edge).
        """
        conn = self._connect()
        try:
            query = "SELECT source, target, edge_type, strength, confidence, evidence, domain FROM causal_knowledge WHERE confidence >= ?"
            params: list = [min_confidence]
            if domain:
                query += " AND domain = ?"
                params.append(domain)

            for row in conn.execute(query, params):
                edge_type = _EDGE_TYPE_MAP.get(row["edge_type"], EdgeType.CAUSES)
                strength = _STRENGTH_MAP.get(row["strength"], EvidenceStrength.WEAK)
                graph.add_edge(
                    source=row["source"],
                    target=row["target"],
                    edge_type=edge_type,
                    strength=strength,
                    confidence=row["confidence"],
                    domain=row["domain"] or "",
                )
        finally:
            conn.close()

        return graph
