"""Query processing and structured natural-language understanding models."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class QueryIntent(str, Enum):
    """High-level user query intent categories independent of database technology."""

    LOOKUP = "lookup"
    AGGREGATION = "aggregation"
    RANKING = "ranking"
    COMPARISON = "comparison"
    EXPLORATORY = "exploratory"
    CLARIFICATION_NEEDED = "clarification_needed"
    CONVERSATIONAL = "conversational"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ProcessedQuery:
    """Normalized, screened, and structured representation of a user question."""

    original_text: str
    normalized_text: str
    intent: QueryIntent
    keywords: tuple[str, ...] = field(default_factory=tuple)
    requires_aggregation: bool = False
    needs_clarification: bool = False
    language: str = "en"
    canonical_text: str = ""
    subject: str | None = None
    requested_info: tuple[str, ...] = field(default_factory=tuple)
    entities: dict[str, list[str]] = field(default_factory=dict)
    filters: dict[str, Any] = field(default_factory=dict)
    time_range: dict[str, str] | None = None
    comparison_targets: tuple[str, ...] = ()
    aggregation: str | None = None
    group_by: str | None = None
    ranking: dict[str, Any] | None = None
    search_terms: tuple[str, ...] = ()
    unavailable_fields: tuple[str, ...] = ()
    clarification_question: str | None = None
    resolved_from_context: bool = False
    is_conversational: bool = False
    conversational_reply: str | None = None
    asks_about_sources: bool = False
    asks_technical_details: bool = False
    confidence: float = 1.0
    understanding_source: str = "deterministic"
    corrections: dict[str, str] = field(default_factory=dict)
