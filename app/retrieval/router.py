"""Selects the appropriate retrieval strategy from database capabilities and query intent."""

from app.core.logging import get_logger
from app.database.connector import DatabaseConnector
from app.query.models import ProcessedQuery, QueryIntent
from app.retrieval.models import RetrievalPlan, RetrievalStrategy

logger = get_logger("retrieval.router")


class RetrievalStrategyRouter:
    """Selects structured, lexical, semantic, or hybrid retrieval without assuming DB format."""

    def __init__(self, default_limit: int = 8) -> None:
        self._default_limit = max(1, default_limit)

    def select_plan(self, connector: DatabaseConnector, query: ProcessedQuery) -> RetrievalPlan:
        """Determine a retrieval plan strictly from live connector state and capabilities."""
        if not connector.is_connected():
            plan = RetrievalPlan(
                strategy=RetrievalStrategy.UNCONFIGURED,
                limit=0,
                reason="No database is connected yet.",
            )
            logger.info(
                "Retrieval strategy selected.",
                extra={
                    "event_name": "retrieval_strategy_selected",
                    "event_details": {"strategy": plan.strategy.value, "reason": plan.reason},
                },
            )
            return plan

        caps = connector.capabilities()
        limit = min(self._default_limit, max(1, caps.max_results_limit))

        if (
            query.intent in {QueryIntent.AGGREGATION, QueryIntent.RANKING, QueryIntent.COMPARISON}
            and caps.supports_structured_queries
        ):
            strategy = RetrievalStrategy.STRUCTURED
            reason = f"{query.intent.value.title()} intent matched structured query capability."
        elif caps.supports_structured_queries and caps.supports_semantic_search:
            strategy = RetrievalStrategy.HYBRID
            reason = "Connector supports both structured and semantic retrieval."
        elif caps.supports_structured_queries:
            strategy = RetrievalStrategy.STRUCTURED
            reason = "Connector supports deterministic structured retrieval."
        elif caps.supports_full_text and caps.supports_semantic_search:
            strategy = RetrievalStrategy.HYBRID
            reason = "Connector supports lexical and semantic search."
        elif caps.supports_semantic_search:
            strategy = RetrievalStrategy.SEMANTIC
            reason = "Connector supports semantic retrieval."
        elif caps.supports_full_text:
            strategy = RetrievalStrategy.LEXICAL
            reason = "Connector supports lexical full-text retrieval."
        else:
            strategy = RetrievalStrategy.UNCONFIGURED
            reason = "Connected adapter declared no active retrieval capabilities."

        plan = RetrievalPlan(strategy=strategy, limit=limit, reason=reason)
        logger.info(
            "Retrieval strategy selected.",
            extra={
                "event_name": "retrieval_strategy_selected",
                "event_details": {
                    "strategy": plan.strategy.value,
                    "limit": plan.limit,
                    "reason": plan.reason,
                },
            },
        )
        return plan
