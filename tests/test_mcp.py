"""Tests for the MCP server and zhihuiti knowledge bridge."""

import json
import sqlite3
import tempfile
from pathlib import Path

import pytest

from logic_chain.graph.causal_graph import CausalGraph
from logic_chain.graph.types import EdgeType, EvidenceStrength
from logic_chain.mcp.server import LogicChainMCPServer, TOOLS
from logic_chain.mcp.knowledge_bridge import (
    ZhihuitiKnowledgeBridge,
    KnowledgeChunk,
    ConsolidatedPrinciple,
    PredictionRecord,
)


# ── Fixtures ──────────────────────────────────────────────────────────────


@pytest.fixture
def server():
    """MCP server with a pre-loaded graph."""
    s = LogicChainMCPServer()
    s.graph.add_edge("BTC_vol", "ETH_vol", EdgeType.CAUSES, confidence=0.85)
    s.graph.add_edge("ETH_vol", "ALT_vol", EdgeType.CAUSES, confidence=0.7)
    s.graph.add_edge("BTC_vol", "DEFI_tvl", EdgeType.CAUSES, confidence=0.6)
    s.graph.add_edge("ETH_vol", "DEFI_tvl", EdgeType.CAUSES, confidence=0.5)
    return s


@pytest.fixture
def zhihuiti_db():
    """Create a temporary SQLite DB mimicking zhihuiti's schema."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name

    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE causal_knowledge (
            id TEXT PRIMARY KEY,
            source TEXT,
            target TEXT,
            edge_type TEXT DEFAULT 'causes',
            strength TEXT DEFAULT 'weak',
            confidence REAL DEFAULT 0.5,
            evidence TEXT,
            domain TEXT,
            observation_count INTEGER DEFAULT 1
        );

        CREATE TABLE knowledge_chunks (
            id TEXT PRIMARY KEY,
            source TEXT,
            title TEXT,
            content TEXT,
            chunk_type TEXT DEFAULT 'text',
            tags TEXT,
            confidence REAL DEFAULT 0.5,
            metadata TEXT
        );

        CREATE TABLE consolidated_knowledge (
            id TEXT PRIMARY KEY,
            principle TEXT,
            domain TEXT,
            evidence_count INTEGER DEFAULT 1,
            confidence REAL DEFAULT 0.5,
            source_goals TEXT
        );

        CREATE TABLE predictions (
            id TEXT PRIMARY KEY,
            agent_id TEXT,
            task_id TEXT,
            goal_id TEXT,
            predicted_score REAL,
            predicted_outcome TEXT,
            actual_score REAL,
            actual_outcome TEXT,
            prediction_error REAL,
            causal_update TEXT
        );

        INSERT INTO causal_knowledge VALUES
            ('ck1', 'sentiment', 'price', 'causes', 'moderate', 0.75, '{}', 'crypto', 5),
            ('ck2', 'volume', 'volatility', 'causes', 'strong', 0.9, '{}', 'crypto', 10),
            ('ck3', 'regulation', 'price', 'prevents', 'weak', 0.4, '{}', 'crypto', 2),
            ('ck4', 'hype', 'sentiment', 'enables', 'moderate', 0.65, '{}', 'social', 3);

        INSERT INTO knowledge_chunks VALUES
            ('kc1', 'goal-123', 'BTC correlation patterns', 'BTC leads ETH by 2-4 hours in volatility spikes', 'text', '["crypto","correlation"]', 0.8, '{}'),
            ('kc2', 'goal-456', 'Social sentiment lag', 'Twitter sentiment changes precede price moves by 6-12 hours', 'text', '["social","sentiment"]', 0.7, '{}'),
            ('kc3', 'goal-789', 'Regime detection', 'Mean-reversion regime lasts 3-5 days on average', 'text', '["regime"]', 0.5, '{}');

        INSERT INTO consolidated_knowledge VALUES
            ('cp1', 'High volume precedes volatility spikes with 80% reliability', 'crypto', 5, 0.85, '["g1","g2","g3"]'),
            ('cp2', 'Social sentiment is a leading indicator for meme coins', 'social', 3, 0.7, '["g4","g5"]');

        INSERT INTO predictions VALUES
            ('p1', 'agent-007', 'task-1', 'goal-1', 0.8, 'price increase', 0.75, 'price increase', 0.05, '{}'),
            ('p2', 'agent-007', 'task-2', 'goal-2', 0.6, 'volatility spike', 0.9, 'volatility spike', 0.3, '{}');
    """)
    conn.close()

    yield db_path

    Path(db_path).unlink(missing_ok=True)


# ── MCP Server tool tests ────────────────────────────────────────────────


class TestMCPServer:

    def test_tools_defined(self):
        assert len(TOOLS) == 7
        names = {t["name"] for t in TOOLS}
        assert "logic_chain_predict" in names
        assert "logic_chain_intervene" in names
        assert "logic_chain_what_if" in names
        assert "logic_chain_add_edge" in names
        assert "logic_chain_load_knowledge" in names
        assert "logic_chain_query_knowledge" in names
        assert "logic_chain_graph_summary" in names

    def test_predict(self, server):
        result = server.handle_tool_call("logic_chain_predict", {"node": "BTC_vol", "value": 1.0})
        assert "predictions" in result
        targets = {p["target"] for p in result["predictions"]}
        assert "ETH_vol" in targets
        assert "ALT_vol" in targets
        assert "DEFI_tvl" in targets

    def test_predict_confidence_order(self, server):
        result = server.handle_tool_call("logic_chain_predict", {"node": "BTC_vol"})
        confs = [p["confidence"] for p in result["predictions"]]
        assert confs == sorted(confs, reverse=True)

    def test_predict_unknown_node(self, server):
        result = server.handle_tool_call("logic_chain_predict", {"node": "UNKNOWN"})
        assert "error" in result

    def test_intervene(self, server):
        result = server.handle_tool_call("logic_chain_intervene", {"node": "ETH_vol", "value": 2.0})
        assert "predictions" in result
        targets = {p["target"] for p in result["predictions"]}
        assert "ALT_vol" in targets

    def test_what_if(self, server):
        result = server.handle_tool_call("logic_chain_what_if", {
            "observations": [{"node": "BTC_vol", "value": 1.0}],
            "interventions": {"ETH_vol": 0.5},
        })
        assert "predictions" in result
        targets = {p["target"] for p in result["predictions"]}
        assert "ALT_vol" in targets

    def test_add_edge(self, server):
        before = len(server.graph.edges)
        result = server.handle_tool_call("logic_chain_add_edge", {
            "source": "NEWS", "target": "BTC_vol", "edge_type": "causes", "confidence": 0.7,
        })
        assert result["graph_size"]["edges"] == before + 1

    def test_graph_summary(self, server):
        result = server.handle_tool_call("logic_chain_graph_summary", {})
        assert result["nodes"] == 4
        assert result["edges"] == 4
        assert "BTC_vol" in result["summary"]

    def test_unknown_tool(self, server):
        result = server.handle_tool_call("nonexistent_tool", {})
        assert "error" in result


class TestMCPProtocol:

    def test_initialize(self):
        server = LogicChainMCPServer()
        response = server._handle_request({
            "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {},
        })
        assert response["result"]["serverInfo"]["name"] == "logic-chain"

    def test_tools_list(self):
        server = LogicChainMCPServer()
        response = server._handle_request({
            "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {},
        })
        assert len(response["result"]["tools"]) == 7

    def test_tools_call(self, server):
        response = server._handle_request({
            "jsonrpc": "2.0", "id": 3, "method": "tools/call",
            "params": {"name": "logic_chain_graph_summary", "arguments": {}},
        })
        content = json.loads(response["result"]["content"][0]["text"])
        assert content["nodes"] == 4

    def test_notification_no_response(self):
        server = LogicChainMCPServer()
        response = server._handle_request({
            "jsonrpc": "2.0", "method": "notifications/initialized",
        })
        assert response is None

    def test_unknown_method(self):
        server = LogicChainMCPServer()
        response = server._handle_request({
            "jsonrpc": "2.0", "id": 4, "method": "unknown/method", "params": {},
        })
        assert "error" in response


# ── Knowledge bridge tests ────────────────────────────────────────────────


class TestKnowledgeBridge:

    def test_load_causal_graph(self, zhihuiti_db):
        bridge = ZhihuitiKnowledgeBridge(zhihuiti_db)
        graph = bridge.load_causal_graph()

        assert len(graph.edges) == 4
        assert "sentiment" in graph.nodes
        assert "price" in graph.nodes
        assert "volume" in graph.nodes

    def test_load_with_min_confidence(self, zhihuiti_db):
        bridge = ZhihuitiKnowledgeBridge(zhihuiti_db)
        graph = bridge.load_causal_graph(min_confidence=0.6)

        # Only edges with confidence >= 0.6 (ck1=0.75, ck2=0.9, ck4=0.65)
        assert len(graph.edges) == 3

    def test_load_with_domain_filter(self, zhihuiti_db):
        bridge = ZhihuitiKnowledgeBridge(zhihuiti_db)
        graph = bridge.load_causal_graph(domain="social")

        assert len(graph.edges) == 1
        assert "hype" in graph.nodes

    def test_enrich_graph(self, zhihuiti_db):
        bridge = ZhihuitiKnowledgeBridge(zhihuiti_db)
        graph = CausalGraph()
        graph.add_edge("X", "Y", EdgeType.CAUSES, confidence=0.9)

        enriched = bridge.enrich_graph(graph, min_confidence=0.5)

        assert "X" in enriched.nodes
        assert "sentiment" in enriched.nodes
        assert len(enriched.edges) >= 4  # original + zhihuiti edges

    def test_query_knowledge(self, zhihuiti_db):
        bridge = ZhihuitiKnowledgeBridge(zhihuiti_db)
        chunks = bridge.query_knowledge(query="BTC")

        assert len(chunks) >= 1
        assert any("BTC" in c.title for c in chunks)
        assert all(isinstance(c, KnowledgeChunk) for c in chunks)

    def test_query_knowledge_no_query(self, zhihuiti_db):
        bridge = ZhihuitiKnowledgeBridge(zhihuiti_db)
        chunks = bridge.query_knowledge()
        assert len(chunks) == 3  # all chunks

    def test_get_principles(self, zhihuiti_db):
        bridge = ZhihuitiKnowledgeBridge(zhihuiti_db)
        principles = bridge.get_principles()

        assert len(principles) == 2
        assert all(isinstance(p, ConsolidatedPrinciple) for p in principles)
        assert principles[0].confidence >= principles[1].confidence  # ordered by confidence

    def test_get_principles_domain_filter(self, zhihuiti_db):
        bridge = ZhihuitiKnowledgeBridge(zhihuiti_db)
        principles = bridge.get_principles(domain="crypto")

        assert len(principles) == 1
        assert principles[0].domain == "crypto"

    def test_get_prediction_history(self, zhihuiti_db):
        bridge = ZhihuitiKnowledgeBridge(zhihuiti_db)
        preds = bridge.get_prediction_history()

        assert len(preds) == 2
        assert all(isinstance(p, PredictionRecord) for p in preds)
        assert preds[0].predicted_score is not None

    def test_db_not_found(self):
        bridge = ZhihuitiKnowledgeBridge("/nonexistent/path.db")
        with pytest.raises(FileNotFoundError):
            bridge.load_causal_graph()


class TestMCPWithKnowledge:
    """Integration: MCP server loading from zhihuiti DB."""

    def test_load_knowledge_tool(self, zhihuiti_db):
        server = LogicChainMCPServer()
        result = server.handle_tool_call("logic_chain_load_knowledge", {
            "db_path": zhihuiti_db, "min_confidence": 0.5,
        })
        assert result["loaded"] is True
        assert result["graph_size"]["edges"] >= 3

    def test_predict_after_loading_knowledge(self, zhihuiti_db):
        server = LogicChainMCPServer()
        server.handle_tool_call("logic_chain_load_knowledge", {
            "db_path": zhihuiti_db, "min_confidence": 0.3,
        })

        result = server.handle_tool_call("logic_chain_predict", {"node": "sentiment"})
        assert "predictions" in result
        targets = {p["target"] for p in result["predictions"]}
        assert "price" in targets

    def test_query_knowledge_tool(self, zhihuiti_db):
        server = LogicChainMCPServer()
        result = server.handle_tool_call("logic_chain_query_knowledge", {
            "db_path": zhihuiti_db, "query": "sentiment",
        })
        assert "results" in result
        assert len(result["results"]) >= 1

    def test_load_knowledge_bad_path(self):
        server = LogicChainMCPServer()
        result = server.handle_tool_call("logic_chain_load_knowledge", {
            "db_path": "/nonexistent/path.db",
        })
        assert "error" in result
