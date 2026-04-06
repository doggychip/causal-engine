"""MCP server for logic-chain: exposes causal reasoning tools over stdio JSON-RPC.

Compatible with zhihuiti's MCP transport (Content-Length framing over stdio).
Tools:
  - logic_chain_predict: Forward causal inference from an observation
  - logic_chain_intervene: do(X) calculus prediction
  - logic_chain_what_if: Combined observe + intervene scenario
  - logic_chain_discover: Discover causal relationships from time series
  - logic_chain_load_knowledge: Load causal graph from zhihuiti's knowledge base
  - logic_chain_query_knowledge: Search zhihuiti's knowledge chunks
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from ..graph.causal_graph import CausalGraph
from ..graph.types import EdgeType, EvidenceStrength
from ..predict.types import Observation, PropagationConfig
from ..predict.predictor import CausalPredictor


# ── Tool definitions ──────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "logic_chain_predict",
        "description": "Observe an event and predict downstream causal effects. "
                       "Traverses the causal graph forward with confidence decay.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node": {"type": "string", "description": "The observed node/variable name"},
                "value": {"type": "number", "description": "Magnitude of observation (default 1.0)", "default": 1.0},
                "max_depth": {"type": "integer", "description": "Max hops to traverse (default 5)", "default": 5},
            },
            "required": ["node"],
        },
    },
    {
        "name": "logic_chain_intervene",
        "description": "Predict effects of do(node=value) using graph surgery. "
                       "Cuts incoming edges to isolate genuine causal effects.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "node": {"type": "string", "description": "The intervention variable"},
                "value": {"type": "number", "description": "Intervention value (default 1.0)", "default": 1.0},
            },
            "required": ["node"],
        },
    },
    {
        "name": "logic_chain_what_if",
        "description": "Combined scenario: observe events AND intervene on variables.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "observations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "node": {"type": "string"},
                            "value": {"type": "number", "default": 1.0},
                        },
                        "required": ["node"],
                    },
                    "description": "List of observed events",
                },
                "interventions": {
                    "type": "object",
                    "additionalProperties": {"type": "number"},
                    "description": "Map of variable -> intervention value",
                },
            },
            "required": ["observations", "interventions"],
        },
    },
    {
        "name": "logic_chain_add_edge",
        "description": "Add a causal edge to the active graph.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source": {"type": "string"},
                "target": {"type": "string"},
                "edge_type": {"type": "string", "enum": ["causes", "prevents", "enables", "correlates", "mediates", "confounded"], "default": "causes"},
                "confidence": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5},
                "domain": {"type": "string", "default": ""},
            },
            "required": ["source", "target"],
        },
    },
    {
        "name": "logic_chain_load_knowledge",
        "description": "Load causal graph from zhihuiti's knowledge base (SQLite DB).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "db_path": {"type": "string", "description": "Path to zhihuiti.db"},
                "min_confidence": {"type": "number", "default": 0.3},
                "domain": {"type": "string", "description": "Filter by domain (optional)"},
            },
            "required": ["db_path"],
        },
    },
    {
        "name": "logic_chain_query_knowledge",
        "description": "Search zhihuiti's knowledge chunks for relevant context.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "db_path": {"type": "string", "description": "Path to zhihuiti.db"},
                "query": {"type": "string", "description": "Search query"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["db_path"],
        },
    },
    {
        "name": "logic_chain_graph_summary",
        "description": "Get a summary of the current causal graph.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]

_EDGE_TYPE_MAP = {
    "causes": EdgeType.CAUSES,
    "prevents": EdgeType.PREVENTS,
    "enables": EdgeType.ENABLES,
    "correlates": EdgeType.CORRELATES,
    "mediates": EdgeType.MEDIATES,
    "confounded": EdgeType.CONFOUNDED,
}


# ── Server class ──────────────────────────────────────────────────────────

class LogicChainMCPServer:
    """MCP server that exposes logic-chain tools over stdio JSON-RPC."""

    def __init__(self):
        self.graph = CausalGraph()
        self._request_id = 0

    def handle_tool_call(self, name: str, arguments: dict) -> dict:
        """Dispatch a tool call and return the result."""
        if name == "logic_chain_predict":
            return self._predict(arguments)
        elif name == "logic_chain_intervene":
            return self._intervene(arguments)
        elif name == "logic_chain_what_if":
            return self._what_if(arguments)
        elif name == "logic_chain_add_edge":
            return self._add_edge(arguments)
        elif name == "logic_chain_load_knowledge":
            return self._load_knowledge(arguments)
        elif name == "logic_chain_query_knowledge":
            return self._query_knowledge(arguments)
        elif name == "logic_chain_graph_summary":
            return self._graph_summary()
        else:
            return {"error": f"Unknown tool: {name}"}

    def _predict(self, args: dict) -> dict:
        node = args["node"]
        value = args.get("value", 1.0)
        max_depth = args.get("max_depth", 5)

        config = PropagationConfig(max_depth=max_depth)
        predictor = CausalPredictor(self.graph, config)
        obs = Observation(node=node, value=value)

        try:
            preds = predictor.predict(obs)
        except ValueError as e:
            return {"error": str(e)}

        return {
            "observation": {"node": node, "value": value},
            "predictions": [
                {
                    "target": p.target_node,
                    "effect": round(p.effect_magnitude, 4),
                    "direction": p.direction,
                    "confidence": round(p.confidence, 4),
                    "delay": p.estimated_delay,
                    "depth": p.depth,
                    "paths": p.causal_paths,
                }
                for p in preds
            ],
        }

    def _intervene(self, args: dict) -> dict:
        node = args["node"]
        value = args.get("value", 1.0)

        predictor = CausalPredictor(self.graph)
        try:
            preds = predictor.predict_intervention(node, value)
        except ValueError as e:
            return {"error": str(e)}

        return {
            "intervention": {"node": node, "value": value},
            "predictions": [
                {
                    "target": p.target_node,
                    "effect": round(p.effect_magnitude, 4),
                    "direction": p.direction,
                    "confidence": round(p.confidence, 4),
                    "depth": p.depth,
                }
                for p in preds
            ],
        }

    def _what_if(self, args: dict) -> dict:
        observations = [
            Observation(node=o["node"], value=o.get("value", 1.0))
            for o in args.get("observations", [])
        ]
        interventions = args.get("interventions", {})

        predictor = CausalPredictor(self.graph)
        preds = predictor.what_if(observations, interventions)

        return {
            "observations": [{"node": o.node, "value": o.value} for o in observations],
            "interventions": interventions,
            "predictions": [
                {
                    "target": p.target_node,
                    "effect": round(p.effect_magnitude, 4),
                    "direction": p.direction,
                    "confidence": round(p.confidence, 4),
                    "depth": p.depth,
                }
                for p in preds
            ],
        }

    def _add_edge(self, args: dict) -> dict:
        source = args["source"]
        target = args["target"]
        edge_type = _EDGE_TYPE_MAP.get(args.get("edge_type", "causes"), EdgeType.CAUSES)
        confidence = args.get("confidence", 0.5)
        domain = args.get("domain", "")

        edge = self.graph.add_edge(source, target, edge_type, confidence=confidence, domain=domain)
        return {
            "added": {"source": source, "target": target, "type": edge.edge_type.value, "confidence": edge.confidence},
            "graph_size": {"nodes": len(self.graph.nodes), "edges": len(self.graph.edges)},
        }

    def _load_knowledge(self, args: dict) -> dict:
        db_path = args["db_path"]
        min_confidence = args.get("min_confidence", 0.3)
        domain = args.get("domain")

        try:
            from .knowledge_bridge import ZhihuitiKnowledgeBridge
            bridge = ZhihuitiKnowledgeBridge(db_path)
            self.graph = bridge.enrich_graph(self.graph, min_confidence=min_confidence, domain=domain)
            return {
                "loaded": True,
                "graph_size": {"nodes": len(self.graph.nodes), "edges": len(self.graph.edges)},
            }
        except FileNotFoundError as e:
            return {"error": str(e)}

    def _query_knowledge(self, args: dict) -> dict:
        db_path = args["db_path"]
        query = args.get("query")
        limit = args.get("limit", 10)

        try:
            from .knowledge_bridge import ZhihuitiKnowledgeBridge
            bridge = ZhihuitiKnowledgeBridge(db_path)
            chunks = bridge.query_knowledge(query=query, limit=limit)
            return {
                "query": query,
                "results": [
                    {"title": c.title, "content": c.content[:500], "source": c.source, "confidence": c.confidence}
                    for c in chunks
                ],
            }
        except FileNotFoundError as e:
            return {"error": str(e)}

    def _graph_summary(self) -> dict:
        return {
            "nodes": len(self.graph.nodes),
            "edges": len(self.graph.edges),
            "summary": self.graph.summary(),
        }

    # ── JSON-RPC transport (Content-Length framing over stdio) ────────

    def _read_message(self) -> dict | None:
        """Read a JSON-RPC message with Content-Length framing."""
        headers = {}
        while True:
            line = sys.stdin.readline()
            if not line:
                return None
            line = line.strip()
            if not line:
                break
            if ":" in line:
                key, value = line.split(":", 1)
                headers[key.strip().lower()] = value.strip()

        content_length = int(headers.get("content-length", 0))
        if content_length == 0:
            return None

        body = sys.stdin.read(content_length)
        return json.loads(body)

    def _send(self, msg: dict) -> None:
        """Send a JSON-RPC message with Content-Length framing."""
        body = json.dumps(msg)
        header = f"Content-Length: {len(body)}\r\n\r\n"
        sys.stdout.write(header + body)
        sys.stdout.flush()

    def _handle_request(self, request: dict) -> dict:
        """Handle a single JSON-RPC request."""
        method = request.get("method", "")
        req_id = request.get("id")
        params = request.get("params", {})

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "logic-chain", "version": "0.1.0"},
                },
            }
        elif method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": TOOLS},
            }
        elif method == "tools/call":
            name = params.get("name", "")
            arguments = params.get("arguments", {})
            result = self.handle_tool_call(name, arguments)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, indent=2)}],
                },
            }
        elif method == "notifications/initialized":
            return None  # No response needed for notifications
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }

    def run(self) -> None:
        """Main event loop: read requests, dispatch, respond."""
        while True:
            request = self._read_message()
            if request is None:
                break

            response = self._handle_request(request)
            if response is not None:
                self._send(response)


def main() -> None:
    """Entry point for the MCP server."""
    server = LogicChainMCPServer()
    server.run()


if __name__ == "__main__":
    main()
