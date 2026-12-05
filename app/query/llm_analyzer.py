"""Optional Gemini-assisted query analyzer for complex or low-confidence queries."""

from dataclasses import replace
import json
import re
from typing import Any

from app.core.logging import get_logger
from app.database.schema import SchemaCatalog
from app.llm.base import LLMProvider, LLMRequest
from app.query.models import ProcessedQuery, QueryIntent

logger = get_logger("query.llm_analyzer")

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)

_NLU_SYSTEM_PROMPT = (
    "You are a database query understanding analyzer. Given a database schema summary, "
    "recent conversation context, and a user question (in English, Hindi, or Hinglish), "
    "extract a JSON object with keys:\n"
    "- intent: one of [lookup, aggregation, ranking, comparison, exploratory, clarification_needed, unavailable]\n"
    "- subject: short string or null\n"
    "- filters: object mapping exact existing schema column names to list of matched filter values\n"
    "- group_by: exact column name or null\n"
    "- ranking_order: 'desc' or 'asc' or null\n"
    "- ranking_limit: integer 1..20 or null\n"
    "- comparison_targets: list of strings\n"
    "- search_terms: list of short topic keywords (empty if none)\n"
    "- unavailable_concepts: list of concepts requested by user that do not exist in schema\n"
    "- needs_clarification: boolean\n"
    "- clarification_question: short question string or null\n"
    "Rules: Never invent column names outside the schema. Return ONLY valid JSON."
)


def _should_invoke_llm_nlu(query: ProcessedQuery) -> bool:
    """Invoke Gemini NLU only for low-confidence or unstructured natural-language questions."""
    if query.is_conversational or query.needs_clarification:
        return False
    if (
        not query.entities
        and not query.group_by
        and not query.requires_aggregation
        and not query.unavailable_fields
        and query.intent in {QueryIntent.LOOKUP, QueryIntent.EXPLORATORY}
        and query.confidence <= 0.75
    ):
        return True
    return False


class GeminiQueryAnalyzer:
    """Uses LLMProvider selectively to disambiguate complex natural-language queries."""

    def __init__(self, llm_provider: LLMProvider) -> None:
        self._llm = llm_provider

    async def enrich(
        self,
        query: ProcessedQuery,
        *,
        catalog: SchemaCatalog | None,
        history: list[dict[str, Any]],
    ) -> ProcessedQuery:
        """Enrich a low-confidence ProcessedQuery using schema-validated Gemini JSON output."""
        if not self._llm.is_configured() or catalog is None or not _should_invoke_llm_nlu(query):
            return query

        prompt = (
            f"Schema:\n{catalog.to_summary_text()}\n\n"
            f"Recent Conversation:\n{json.dumps(history, ensure_ascii=False)}\n\n"
            f"User Question ({query.language}): {query.normalized_text}\n"
        )
        try:
            response = await self._llm.generate(
                LLMRequest(
                    prompt=prompt,
                    system_instruction=_NLU_SYSTEM_PROMPT,
                    temperature=0.0,
                    max_output_tokens=350,
                )
            )
            match = _JSON_BLOCK_RE.search(response.text)
            if not match:
                return query
            parsed = json.loads(match.group(0))
            if not isinstance(parsed, dict):
                return query
        except Exception as exc:
            logger.warning(
                "Gemini query analyzer fallback skipped due to error: %s",
                exc,
                extra={"event_name": "nlu_llm_fallback_skipped"},
            )
            return query

        primary_tbl = catalog.primary_table()
        valid_cols = {c.lower() for c in primary_tbl.column_names} if primary_tbl else set()

        validated_filters = dict(query.filters)
        validated_entities = {k: list(v) for k, v in query.entities.items()}
        raw_filters = parsed.get("filters")
        if isinstance(raw_filters, dict):
            for col_name, val_list in raw_filters.items():
                if str(col_name).lower() in valid_cols and isinstance(val_list, list) and val_list:
                    clean_vals = [str(v).strip() for v in val_list if str(v).strip()]
                    if clean_vals:
                        validated_filters[str(col_name)] = clean_vals
                        validated_entities[str(col_name)] = clean_vals

        raw_group = parsed.get("group_by")
        group_by = query.group_by
        if isinstance(raw_group, str) and raw_group.lower() in valid_cols:
            group_by = raw_group

        raw_unavail = parsed.get("unavailable_concepts")
        unavailable_fields = query.unavailable_fields
        if isinstance(raw_unavail, list) and raw_unavail:
            clean_unavail = tuple(
                str(u).strip() for u in raw_unavail if str(u).strip() and str(u).lower() not in valid_cols
            )
            if clean_unavail:
                unavailable_fields = clean_unavail

        intent_map = {item.value: item for item in QueryIntent}
        parsed_intent = intent_map.get(str(parsed.get("intent", "")).lower(), query.intent)
        needs_clarification = bool(parsed.get("needs_clarification", False))
        clarification_q = parsed.get("clarification_question") if needs_clarification else None

        ranking = query.ranking
        if parsed.get("ranking_order") in {"asc", "desc"}:
            limit_val = parsed.get("ranking_limit") or 5
            ranking = {
                "order": parsed["ranking_order"],
                "limit": max(1, min(20, int(limit_val))),
                "metric": "article_count",
                "target": group_by,
            }

        raw_terms = parsed.get("search_terms")
        search_terms = query.search_terms
        if isinstance(raw_terms, list) and raw_terms:
            search_terms = tuple(str(t).strip().lower() for t in raw_terms if str(t).strip())[:8]

        raw_cmp = parsed.get("comparison_targets")
        cmp_targets = query.comparison_targets
        if isinstance(raw_cmp, list) and len(raw_cmp) >= 2:
            cmp_targets = tuple(str(x).strip() for x in raw_cmp if str(x).strip())[:4]

        return replace(
            query,
            intent=QueryIntent.CLARIFICATION_NEEDED if needs_clarification else parsed_intent,
            subject=str(parsed.get("subject")) if parsed.get("subject") else query.subject,
            entities=validated_entities,
            filters=validated_filters,
            group_by=group_by,
            ranking=ranking,
            search_terms=search_terms,
            comparison_targets=cmp_targets,
            unavailable_fields=unavailable_fields,
            needs_clarification=needs_clarification,
            clarification_question=str(clarification_q) if clarification_q else query.clarification_question,
            requires_aggregation=parsed_intent in {QueryIntent.AGGREGATION, QueryIntent.RANKING},
            understanding_source="hybrid_gemini",
        )
