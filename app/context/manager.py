"""Context budgeting, deduplication, and grounded evidence packaging."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from app.core.logging import get_logger
from app.query.models import ProcessedQuery
from app.retrieval.models import RetrievedRecord

logger = get_logger("context.manager")


@dataclass(frozen=True)
class ContextBundle:
    """Prepared evidence package passed to the LLM provider and response validator."""

    formatted_context: str
    records: list[RetrievedRecord] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    total_chars: int = 0
    truncated: bool = False


class ContextManager(ABC):
    """Abstract interface for assembling grounded context within model limits."""

    @abstractmethod
    def prepare(
        self, query: ProcessedQuery, records: Sequence[RetrievedRecord]
    ) -> ContextBundle:
        """Deduplicate, budget, and format retrieved records for generation."""


class DefaultContextManager(ContextManager):
    """Budgets retrieved records safely and preserves source attribution."""

    def __init__(self, max_context_chars: int = 12000) -> None:
        self._max_context_chars = max(500, max_context_chars)

    def prepare(
        self, query: ProcessedQuery, records: Sequence[RetrievedRecord]
    ) -> ContextBundle:
        seen_keys: set[tuple[str | None, str]] = set()
        selected: list[RetrievedRecord] = []
        formatted_blocks: list[str] = []
        sources: list[dict[str, Any]] = []
        used_chars = 0
        truncated = False

        for record in records:
            cleaned_content = record.content.strip()
            if not cleaned_content:
                continue

            dedup_key = (record.source, cleaned_content)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            index = len(selected) + 1
            source_label = record.source or "unspecified_source"
            block = f"[{index}] (source: {source_label})\n{cleaned_content}"
            separator_cost = 2 if formatted_blocks else 0

            if used_chars + separator_cost + len(block) > self._max_context_chars:
                truncated = True
                break

            selected.append(record)
            formatted_blocks.append(block)
            used_chars += separator_cost + len(block)
            meta = dict(record.metadata) if record.metadata else {}
            sources.append(
                {
                    "index": index,
                    "content": cleaned_content,
                    "source": record.source,
                    "metadata": meta,
                    "score": record.score,
                }
            )

        formatted_context = "\n\n".join(formatted_blocks)
        logger.info(
            "Context prepared for generation.",
            extra={
                "event_name": "context_prepared",
                "event_details": {
                    "intent": query.intent.value,
                    "input_records": len(records),
                    "selected_records": len(selected),
                    "total_chars": len(formatted_context),
                    "truncated": truncated,
                },
            },
        )
        return ContextBundle(
            formatted_context=formatted_context,
            records=selected,
            sources=sources,
            total_chars=len(formatted_context),
            truncated=truncated,
        )
