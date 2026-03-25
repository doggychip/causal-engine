"""Core causal graph data types."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EdgeType(str, Enum):
    """Types of causal relationships."""
    CAUSES = "causes"               # X → Y (direct cause)
    PREVENTS = "prevents"           # X ⊣ Y (inhibits)
    ENABLES = "enables"             # X enables Y (necessary condition)
    CORRELATES = "correlates"       # X ~ Y (associated, not causal)
    MEDIATES = "mediates"           # X → M → Y (M mediates)
    CONFOUNDED = "confounded"       # X ← Z → Y (common cause)


class EvidenceStrength(str, Enum):
    """Strength of causal evidence."""
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    HYPOTHETICAL = "hypothetical"


@dataclass
class CausalEdge:
    """A directed causal relationship between two variables."""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    source: str = ""
    target: str = ""
    edge_type: EdgeType = EdgeType.CAUSES
    strength: EvidenceStrength = EvidenceStrength.WEAK
    confidence: float = 0.5
    evidence: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    domain: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "source": self.source,
            "target": self.target,
            "type": self.edge_type.value,
            "strength": self.strength.value,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "domain": self.domain,
        }


@dataclass
class CausalNode:
    """A variable in the causal graph."""
    name: str
    description: str = ""
    domain: str = ""
    node_type: str = "observed"  # observed, latent, intervention
    metadata: dict = field(default_factory=dict)
