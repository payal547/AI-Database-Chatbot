"""Database-independent retrieval strategy models."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RetrievalStrategy(str, Enum):
    """Supported retrieval modes chosen based on actual database capabilities."""

    UNCONFIGURED = "unconfigured"
    STRUCTURED = "structured"
    LEXICAL = "lexical"
    SEMANTIC = "semantic"
    HYBRID = "hybrid"


@dataclass(frozen=True)
class RetrievedRecord:
    """Generic container for a retrieved evidence item from any data source."""

    content: str
    source: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float | None = None


@dataclass(frozen=True)
class RetrievalPlan:
    """Execution plan deciding how evidence should be retrieved for a query."""

    strategy: RetrievalStrategy
    limit: int
    reason: str
