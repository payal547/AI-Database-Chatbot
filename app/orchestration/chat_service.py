"""Application orchestration layer coordinating all chatbot pipeline stages."""

from dataclasses import dataclass, field
import time
from typing import Any
import uuid

from app.context.conversation import ConversationContextManager
from app.context.manager import ContextManager
from app.core.exceptions import PipelineNotReadyError
from app.core.logging import get_logger, get_request_id
from app.database.connector import DatabaseConnector
from app.llm.base import LLMProvider, LLMRequest
from app.llm.prompts import SYSTEM_GROUNDING_INSTRUCTION, build_grounded_user_prompt
from app.query.llm_analyzer import GeminiQueryAnalyzer
from app.query.models import ProcessedQuery
from app.query.processor import QueryProcessor
from app.retrieval.models import RetrievalStrategy
from app.retrieval.retriever import DataRetriever
from app.retrieval.router import RetrievalStrategyRouter
from app.validation.response_validator import ResponseValidator, build_source_summary

logger = get_logger("orchestration.chat_service")


@dataclass(frozen=True)
class PipelineReadiness:
    """Truthful readiness flags distinguishing app, Gemini, DB, and chatbot status."""

    application_ready: bool
    database_connected: bool
    retriever_ready: bool
    gemini_configured: bool
    chatbot_ready: bool
    phase: str


@dataclass(frozen=True)
class ChatResult:
    """Completed execution result returned from ChatService to the API layer."""

    answer: str
    sources: list[dict[str, Any]]
    model: str
    provider: str
    status: str
    grounded: bool
    request_id: str
    warnings: list[str] = field(default_factory=list)
    session_id: str | None = None
    query_understanding: dict[str, Any] = field(default_factory=dict)
    source_summary: dict[str, Any] | None = None


def _summarize_understanding(query: ProcessedQuery, strategy: str) -> dict[str, Any]:
    return {
        "language": query.language,
        "intent": query.intent.value,
        "subject": query.subject,
        "entities": query.entities,
        "group_by": query.group_by,
        "ranking": query.ranking,
        "comparison_targets": list(query.comparison_targets),
        "time_range": query.time_range,
        "unavailable_fields": list(query.unavailable_fields),
        "resolved_from_context": query.resolved_from_context,
        "needs_clarification": query.needs_clarification,
        "asks_about_sources": query.asks_about_sources,
        "asks_technical_details": query.asks_technical_details,
        "understanding_source": query.understanding_source,
        "corrections": query.corrections,
        "retrieval_strategy": strategy,
    }


def _build_interpretation_notes(query: ProcessedQuery) -> str | None:
    notes: list[str] = [f"Response language: {query.language}", f"Question type: {query.intent.value}"]
    if query.subject:
        notes.append(f"Primary subject: {query.subject}")
    if query.resolved_from_context:
        notes.append("Follow-up references resolved from prior conversation turns.")
    if query.asks_about_sources:
        notes.append(
            "Source disclosure explicitly requested: Yes. Explain the actual dataset source "
            "(such as the uttarakhand.db SQLite news dataset and articles table) along with specific "
            "publishers, article titles, and URLs visible in the Verified Evidence."
        )
    else:
        notes.append("Source disclosure requested: No.")
    if query.asks_technical_details:
        notes.append(
            "Technical/schema details explicitly requested: Yes. Answer accurately using only "
            "the schema details present in the Verified Evidence."
        )
    else:
        notes.append(
            "Internal pipeline/database mechanics requested: No — answer naturally and directly "
            "without mentioning databases, tables, SQL, RAG, schemas, or [n] citation tags."
        )
    if query.unavailable_fields:
        notes.append(
            f"Unavailable metrics requested: {', '.join(query.unavailable_fields)}. "
            "State clearly and naturally that these specific metrics are not included in this news dataset "
            "without inventing figures or sounding robotic."
        )
    if query.corrections:
        notes.append(f"Normalized spelling/terms: {query.corrections}")
    return "\n".join(notes) if notes else None


def _build_abstention_message(language: str) -> str:
    if language in {"hi", "mixed"}:
        return (
            "इस सवाल से जुड़ी कोई मेल खाती जानकारी अभी उपलब्ध नहीं है। "
            "कृपया किसी अन्य जिले, विषय या प्रकाशक के बारे में पूछें।"
        )
    if language == "hinglish":
        return (
            "Is sawal se judi koi matching jaankari abhi uplabdh nahi hai. "
            "Kripya kisi aur district, topic ya publisher ke baare mein poochein."
        )
    return (
        "No matching information was found for your question. "
        "It may not be covered in the available Uttarakhand news articles—feel free to ask about another district, topic, or publisher."
    )


class ChatService:
    """Coordinates query understanding, context resolution, retrieval, LLM, and validation."""

    def __init__(
        self,
        *,
        connector: DatabaseConnector,
        query_processor: QueryProcessor,
        strategy_router: RetrievalStrategyRouter,
        retriever: DataRetriever,
        context_manager: ContextManager,
        llm_provider: LLMProvider,
        response_validator: ResponseValidator,
        conversation_manager: ConversationContextManager | None = None,
        query_analyzer: GeminiQueryAnalyzer | None = None,
        default_temperature: float = 0.1,
    ) -> None:
        self._connector = connector
        self._query_processor = query_processor
        self._strategy_router = strategy_router
        self._retriever = retriever
        self._context_manager = context_manager
        self._llm_provider = llm_provider
        self._response_validator = response_validator
        self._conversation_manager = conversation_manager
        self._query_analyzer = query_analyzer
        self._default_temperature = default_temperature

    def get_readiness(self) -> PipelineReadiness:
        """Evaluate readiness of every component without claiming unverified DB access."""
        database_connected = self._connector.is_connected()
        retriever_ready = self._retriever.is_ready()
        gemini_configured = self._llm_provider.is_configured()
        chatbot_ready = database_connected and retriever_ready and gemini_configured
        return PipelineReadiness(
            application_ready=True,
            database_connected=database_connected,
            retriever_ready=retriever_ready,
            gemini_configured=gemini_configured,
            chatbot_ready=chatbot_ready,
            phase="phase_1_setup" if not (database_connected and retriever_ready) else "active",
        )

    def _sync_schema_catalog(self) -> None:
        setter = getattr(self._query_processor, "set_schema_catalog", None)
        if callable(setter) and self._connector.is_connected():
            current = getattr(self._query_processor, "schema_catalog", None)
            if current is None:
                catalog = self._connector.get_schema_catalog()
                if catalog is not None:
                    setter(catalog)

    async def execute(self, raw_message: str, *, session_id: str | None = None) -> ChatResult:
        """Run all chatbot execution stages with structured telemetry and zero fabrication."""
        started = time.perf_counter()
        request_id = get_request_id()
        active_session_id = (session_id or "").strip() or uuid.uuid4().hex

        logger.info(
            "Pipeline execution started.",
            extra={"event_name": "pipeline_started"},
        )

        self._sync_schema_catalog()

        # Stage 1 & 2: Language Detection, Normalization, Security Screening, Intent & Entities
        processed_query = self._query_processor.process(raw_message)

        # Stage 2.5: Conversational fast-path (avoid unnecessary database retrieval)
        if processed_query.is_conversational and processed_query.conversational_reply:
            if self._conversation_manager is not None:
                self._conversation_manager.record_turn(
                    active_session_id,
                    processed_query,
                    processed_query.conversational_reply,
                    status="conversational",
                )
            logger.info(
                "Returned conversational greeting/help reply without database retrieval.",
                extra={"event_name": "pipeline_conversational_reply"},
            )
            return ChatResult(
                answer=processed_query.conversational_reply,
                sources=[],
                model=self._llm_provider.model_name,
                provider="assistant_nlu",
                status="conversational",
                grounded=False,
                request_id=request_id,
                session_id=active_session_id,
                query_understanding=_summarize_understanding(processed_query, "none"),
            )

        # Stage 3: Conversation Context Resolution & Optional Gemini NLU Disambiguation
        history: list[dict[str, Any]] = []
        if self._conversation_manager is not None:
            processed_query = self._conversation_manager.resolve(active_session_id, processed_query)
            history = self._conversation_manager.get_history_summary(active_session_id)

        if self._query_analyzer is not None and self._connector.is_connected():
            processed_query = await self._query_analyzer.enrich(
                processed_query,
                catalog=self._connector.get_schema_catalog(),
                history=history,
            )

        # Handle ambiguous / underspecified queries cleanly with a clarification prompt
        if processed_query.needs_clarification:
            clarify_msg = (
                processed_query.clarification_question
                or "Could you please clarify your question with more detail (such as a district, topic, or metric)?"
            )
            if self._conversation_manager is not None:
                self._conversation_manager.record_turn(
                    active_session_id,
                    processed_query,
                    clarify_msg,
                    status="clarification_needed",
                )
            logger.info(
                "Returned clarification request for ambiguous query.",
                extra={"event_name": "pipeline_clarification_requested"},
            )
            return ChatResult(
                answer=clarify_msg,
                sources=[],
                model=self._llm_provider.model_name,
                provider="assistant_nlu",
                status="clarification_needed",
                grounded=False,
                request_id=request_id,
                warnings=["Clarification requested because the query was ambiguous or incomplete."],
                session_id=active_session_id,
                query_understanding=_summarize_understanding(processed_query, "clarification"),
            )

        # Stage 4: Readiness Gate & Retrieval Strategy Selection
        readiness = self.get_readiness()
        plan = self._strategy_router.select_plan(self._connector, processed_query)

        if (
            not readiness.database_connected
            or not readiness.retriever_ready
            or plan.strategy == RetrievalStrategy.UNCONFIGURED
        ):
            logger.warning(
                "Pipeline halted at readiness gate: database not connected.",
                extra={
                    "event_name": "pipeline_not_ready",
                    "event_details": {
                        "database_connected": readiness.database_connected,
                        "retriever_ready": readiness.retriever_ready,
                        "gemini_configured": readiness.gemini_configured,
                    },
                },
            )
            raise PipelineNotReadyError(
                "Chatbot is not ready for database-grounded answers yet: no database is connected.",
                readiness=readiness,
            )

        if not readiness.gemini_configured:
            logger.warning(
                "Pipeline halted at readiness gate: Gemini API key is missing.",
                extra={"event_name": "pipeline_llm_unconfigured"},
            )
            raise PipelineNotReadyError(
                "Gemini API key is not configured. Add GEMINI_API_KEY in your local .env file.",
                readiness=readiness,
            )

        # Stage 5: Database Retrieval
        logger.info(
            "Executing database retrieval.",
            extra={
                "event_name": "pipeline_retrieval_start",
                "event_details": {"strategy": plan.strategy.value, "limit": plan.limit},
            },
        )
        records = await self._retriever.retrieve(processed_query, plan)
        logger.info(
            "Database retrieval finished.",
            extra={
                "event_name": "pipeline_retrieval_complete",
                "event_details": {"record_count": len(records)},
            },
        )

        # Stage 6: Context Preparation
        context_bundle = self._context_manager.prepare(processed_query, records)
        if not context_bundle.records:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            abstention_msg = _build_abstention_message(processed_query.language)
            if self._conversation_manager is not None:
                self._conversation_manager.record_turn(
                    active_session_id,
                    processed_query,
                    abstention_msg,
                    status="insufficient_evidence",
                )
            logger.info(
                "No matching records found; returning grounded abstention without LLM call.",
                extra={
                    "event_name": "pipeline_insufficient_evidence",
                    "event_details": {"duration_ms": elapsed_ms},
                },
            )
            return ChatResult(
                answer=abstention_msg,
                sources=[],
                source_summary=build_source_summary([], has_reliable_evidence=False),
                model=self._llm_provider.model_name,
                provider=self._llm_provider.provider_name,
                status="insufficient_evidence",
                grounded=False,
                request_id=request_id,
                warnings=["No database records matched the query."],
                session_id=active_session_id,
                query_understanding=_summarize_understanding(processed_query, "none" if not plan else plan.strategy.value),
            )

        # Stage 7: LLM Generation
        prompt = build_grounded_user_prompt(
            processed_query.normalized_text,
            context_bundle.formatted_context,
            understanding_notes=_build_interpretation_notes(processed_query),
            conversation_history=history,
        )
        llm_response = await self._llm_provider.generate(
            LLMRequest(
                prompt=prompt,
                system_instruction=SYSTEM_GROUNDING_INSTRUCTION,
                temperature=self._default_temperature,
                metadata={"request_id": request_id, "intent": processed_query.intent.value},
            )
        )

        # Stage 8: Post-Generation Validation & Session Recording
        validated = self._response_validator.validate(llm_response, context_bundle)
        public_sources: list[dict[str, Any]] = []
        for src in validated.sources:
            copied = dict(src)
            if not processed_query.asks_technical_details and isinstance(copied.get("metadata"), dict):
                copied["metadata"] = {
                    k: v for k, v in copied["metadata"].items() if k != "sql_queries"
                }
            public_sources.append(copied)

        if self._conversation_manager is not None:
            self._conversation_manager.record_turn(
                active_session_id,
                processed_query,
                validated.answer,
                status=validated.status,
            )

        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "Pipeline execution completed.",
            extra={
                "event_name": "pipeline_complete",
                "event_details": {
                    "duration_ms": elapsed_ms,
                    "status": validated.status,
                    "grounded": validated.grounded,
                    "source_count": len(public_sources),
                    "model": llm_response.model,
                    "resolved_from_context": processed_query.resolved_from_context,
                },
            },
        )
        return ChatResult(
            answer=validated.answer,
            sources=public_sources,
            source_summary=getattr(validated, "source_summary", None)
            or build_source_summary(public_sources, has_reliable_evidence=validated.grounded),
            model=llm_response.model,
            provider=llm_response.provider,
            status=validated.status,
            grounded=validated.grounded,
            request_id=request_id,
            warnings=validated.warnings,
            session_id=active_session_id,
            query_understanding=_summarize_understanding(processed_query, plan.strategy.value),
        )
