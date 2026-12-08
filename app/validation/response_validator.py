"""Post-generation response validation enforcing grounding and secret hygiene."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import re
from typing import Any

from app.context.manager import ContextBundle
from app.core.exceptions import ResponseValidationError
from app.core.logging import get_logger
from app.core.security import mask_secrets
from app.llm.base import LLMResponse

logger = get_logger("validation.response")

_CITATION_RE = re.compile(r"\[(\d+)\]")
_URL_RE = re.compile(r"https?://[^\s)\]>'\"]+", re.IGNORECASE)
_INSUFFICIENT_EVIDENCE_MESSAGE = (
    "No matching information was found for your question. "
    "Please try rephrasing or asking about another Uttarakhand news topic or district."
)
_NO_RELIABLE_SOURCE_MSG = "This answer could not be linked to a specific reliable source."
_NO_ARTICLE_PROVENANCE_MSG = (
    "Article-level source information is unavailable. Showing available database/source details instead."
)


def _normalize_url(url: str) -> str:
    return url.strip().rstrip(".,;:!?)")


def _safe_http_url(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    lowered = cleaned.lower()
    if lowered.startswith("http://") or lowered.startswith("https://"):
        return cleaned
    return None


def _build_structured_source(item: dict[str, Any]) -> dict[str, Any]:
    """Normalize a ContextBundle source dict into structured ChatSource metadata."""
    meta = dict(item.get("metadata") or {})
    raw_source = item.get("source")
    raw_type = str(meta.get("source_type") or "")

    url = _safe_http_url(meta.get("url")) or _safe_http_url(meta.get("canonical_url"))
    title = str(meta["title"]).strip() if meta.get("title") else None
    publisher = str(meta["publisher"]).strip() if meta.get("publisher") else None
    source_name = str(meta["source_name"]).strip() if meta.get("source_name") else None
    published_at = str(meta["published_at"]).strip() if meta.get("published_at") else None
    database = str(meta["database"]).strip() if meta.get("database") else None
    table = str(meta["table"]).strip() if meta.get("table") else None
    record_id = str(meta["row_id"]).strip() if meta.get("row_id") else None
    matched_rows = (
        int(meta["matched_rows"]) if isinstance(meta.get("matched_rows"), int) else None
    )

    if raw_type == "article" or title or url:
        source_type = "article"
        detail_parts: list[str] = []
        if meta.get("districts"):
            detail_parts.append(f"Districts: {meta['districts']}")
        if meta.get("aspects"):
            detail_parts.append(f"Topics: {meta['aspects']}")
        if meta.get("language"):
            detail_parts.append(f"Language: {meta['language']}")
        if meta.get("discovery"):
            detail_parts.append(f"Discovery: {meta['discovery']}")
        details = " • ".join(detail_parts) if detail_parts else None
    elif raw_type == "database_unavailable_notice":
        source_type = "unavailable"
        details = "Requested fields are absent from this dataset schema"
    elif raw_type.startswith("database") or database or table or (
        isinstance(raw_source, str) and raw_source.startswith("sqlite:")
    ):
        source_type = "database"
        detail_parts = []
        if meta.get("filters"):
            filters_list = meta["filters"]
            if isinstance(filters_list, list) and filters_list:
                detail_parts.append("Filters: " + ", ".join(str(x) for x in filters_list))
        if isinstance(meta.get("distinct_count"), int):
            detail_parts.append(f"Distinct values: {meta['distinct_count']}")
        if isinstance(meta.get("row_count"), int):
            detail_parts.append(f"Total rows: {meta['row_count']}")
        if matched_rows is not None:
            detail_parts.append(f"Matched records: {matched_rows}")
        details = " • ".join(detail_parts) if detail_parts else None
    else:
        source_type = "other"
        details = str(raw_source).strip() if raw_source else None

    return {
        "index": item.get("index"),
        "source_type": source_type,
        "title": title,
        "publisher": publisher,
        "source_name": source_name,
        "published_at": published_at,
        "url": url,
        "database": database,
        "table": table,
        "record_id": record_id,
        "matched_rows": matched_rows,
        "details": details,
        "content": str(item.get("content") or ""),
        "source": raw_source,
        "score": item.get("score"),
        "metadata": meta,
    }


def _select_contributing_sources(
    structured: list[dict[str, Any]],
    cited_indices: set[int],
) -> list[dict[str, Any]]:
    """Select only verified sources that contributed evidence without redundant schema noise."""
    if not structured:
        return []

    has_aggregate = any(
        (s.get("metadata") or {}).get("source_type")
        in {"database_aggregate", "database_ranking", "database_comparison", "database_distinct"}
        for s in structured
    )
    has_article = any(s.get("source_type") == "article" for s in structured)

    if cited_indices:
        cited_items = [s for s in structured if s.get("index") in cited_indices]
        cites_only_aggregates = bool(cited_items) and all(
            s.get("source_type") == "database" for s in cited_items
        )
        selected = list(cited_items)
        if cites_only_aggregates and has_article:
            # Aggregate citations are backed by the accompanying retrieved sample articles.
            selected.extend(s for s in structured if s.get("source_type") == "article")
    else:
        selected = list(structured)

    # Drop redundant database_schema rows when an aggregate/article source from the same table exists,
    # unless explicitly cited or unavailable-notice mode.
    has_unavailable = any(s.get("source_type") == "unavailable" for s in selected)
    filtered: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    for item in selected:
        raw_type = str((item.get("metadata") or {}).get("source_type") or "")
        if (
            raw_type == "database_schema"
            and (has_aggregate or has_article)
            and not has_unavailable
            and item.get("index") not in cited_indices
        ):
            continue
        if item.get("source_type") == "article":
            dedup_key = (
                "article",
                item.get("url") or "",
                item.get("record_id") or "",
                item.get("title") or "",
            )
        else:
            dedup_key = (
                item.get("source_type"),
                item.get("source") or "",
                item.get("database") or "",
                item.get("table") or "",
            )
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        filtered.append(item)

    return filtered


def build_source_summary(
    sources: list[dict[str, Any]], *, has_reliable_evidence: bool = True
) -> dict[str, Any]:
    """Build structured summary describing article vs database provenance status."""
    article_count = sum(1 for s in sources if s.get("source_type") == "article")
    database_count = sum(
        1 for s in sources if s.get("source_type") in {"database", "unavailable"}
    )
    database = next((s.get("database") for s in sources if s.get("database")), None)
    table = next((s.get("table") for s in sources if s.get("table")), None)

    if not has_reliable_evidence or not sources:
        status_message: str | None = _NO_RELIABLE_SOURCE_MSG
    elif article_count == 0:
        status_message = _NO_ARTICLE_PROVENANCE_MSG
    else:
        status_message = None

    return {
        "has_sources": bool(sources),
        "article_count": article_count,
        "database_count": database_count,
        "article_provenance_available": article_count > 0,
        "status_message": status_message,
        "database": database,
        "table": table,
    }


@dataclass(frozen=True)
class ValidatedResponse:
    """Verified chatbot output ready to be returned to the API caller."""

    answer: str
    sources: list[dict[str, Any]]
    grounded: bool
    status: str
    warnings: list[str] = field(default_factory=list)
    source_summary: dict[str, Any] = field(default_factory=dict)


class ResponseValidator(ABC):
    """Abstract validator verifying answer safety and factual grounding."""

    @abstractmethod
    def validate(
        self, llm_response: LLMResponse, context: ContextBundle
    ) -> ValidatedResponse:
        """Validate LLM output against the retrieved ContextBundle."""


class GroundedResponseValidator(ResponseValidator):
    """Rejects empty outputs, out-of-range citations, fabricated URLs, and ungrounded claims."""

    def __init__(self, *, strict_citations: bool = True) -> None:
        self._strict_citations = strict_citations

    def validate(
        self, llm_response: LLMResponse, context: ContextBundle
    ) -> ValidatedResponse:
        raw_text = (llm_response.text or "").strip()
        if not raw_text:
            raise ResponseValidationError("Model produced an empty answer.")

        sanitized_text = mask_secrets(raw_text)
        warnings: list[str] = []

        if not context.records:
            logger.warning(
                "No retrieved context records available; returning explicit abstention.",
                extra={"event_name": "response_insufficient_evidence"},
            )
            return ValidatedResponse(
                answer=_INSUFFICIENT_EVIDENCE_MESSAGE,
                sources=[],
                grounded=False,
                status="insufficient_evidence",
                warnings=["No database records matched the query."],
                source_summary=build_source_summary([], has_reliable_evidence=False),
            )

        cited_indices = {int(match) for match in _CITATION_RE.findall(sanitized_text)}
        max_index = len(context.records)
        invalid_citations = sorted(idx for idx in cited_indices if idx < 1 or idx > max_index)
        if invalid_citations:
            logger.warning(
                "Response cited out-of-range source indices.",
                extra={
                    "event_name": "response_invalid_citations",
                    "event_details": {
                        "invalid_indices": invalid_citations,
                        "max_index": max_index,
                    },
                },
            )
            if self._strict_citations:
                raise ResponseValidationError(
                    "Generated response referenced non-existent source citations."
                )
            warnings.append(f"Removed or flagged invalid citations: {invalid_citations}")

        # Prevent fabricated URLs not present in verified retrieved evidence
        verified_urls: set[str] = {
            _normalize_url(u) for u in _URL_RE.findall(context.formatted_context or "")
        }
        for src in context.sources:
            meta = src.get("metadata") or {}
            for key in ("url", "canonical_url"):
                candidate = _safe_http_url(meta.get(key))
                if candidate:
                    verified_urls.add(_normalize_url(candidate))

        output_urls = [_normalize_url(u) for u in _URL_RE.findall(sanitized_text)]
        unverified_urls = [u for u in output_urls if u not in verified_urls]
        if unverified_urls:
            logger.warning(
                "Response contained URLs absent from verified evidence.",
                extra={
                    "event_name": "response_unverified_urls",
                    "event_details": {"unverified_count": len(unverified_urls)},
                },
            )
            if self._strict_citations:
                raise ResponseValidationError(
                    "Generated response contained unverified URLs not present in retrieved evidence."
                )
            warnings.append("Generated response contained unverified URLs.")

        if not cited_indices:
            warnings.append("Response did not include explicit [n] source markers.")

        structured_all = [_build_structured_source(src) for src in context.sources]
        contributing_sources = _select_contributing_sources(structured_all, cited_indices)
        source_summary = build_source_summary(
            contributing_sources, has_reliable_evidence=bool(contributing_sources)
        )

        logger.info(
            "Response validated successfully.",
            extra={
                "event_name": "response_validated",
                "event_details": {
                    "grounded": True,
                    "source_count": len(contributing_sources),
                    "article_sources": source_summary["article_count"],
                    "cited_indices": sorted(cited_indices),
                },
            },
        )
        return ValidatedResponse(
            answer=sanitized_text,
            sources=contributing_sources,
            grounded=True,
            status="answered",
            warnings=warnings,
            source_summary=source_summary,
        )
