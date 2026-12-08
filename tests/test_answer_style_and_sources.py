"""Tests for natural conversational answer style, follow-ups, source disclosure, and bilingual grounding."""

import asyncio
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app.context.conversation import ConversationContextManager
from app.context.manager import DefaultContextManager
from app.core.config import Settings
from app.core.logging import configure_logging, shutdown_logging
from app.database.sqlite import SQLiteDatabaseConnector
from app.llm.base import LLMRequest, LLMResponse
from app.llm.prompts import SYSTEM_GROUNDING_INSTRUCTION, build_grounded_user_prompt
from app.main import PROJECT_ROOT, create_app
from app.orchestration.chat_service import ChatService
from app.query.models import QueryIntent
from app.query.processor import DefaultQueryProcessor
from app.repositories.sqlite import SQLiteDataRepository
from app.retrieval.models import RetrievedRecord
from app.retrieval.router import RetrievalStrategyRouter
from app.validation.response_validator import GroundedResponseValidator
from tests.test_orchestration_and_api import FakeConnectedDB, FakeLLMProvider, FakeRetriever


class RecordingLLMProvider(FakeLLMProvider):
    """Test double that records the last LLMRequest received by ChatService."""

    def __init__(self, answer: str = "Here is the answer.") -> None:
        super().__init__(answer=answer)
        self.last_request: LLMRequest | None = None

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.last_request = request
        return await super().generate(request)

UTTARAKHAND_DB = PROJECT_ROOT / "uttarakhand.db"


def test_conversational_replies_are_natural_and_hide_db_internals() -> None:
    processor = DefaultQueryProcessor()

    for query_text, expected_lang in (
        ("Hello!", "en"),
        ("नमस्ते, आप क्या कर सकते हैं?", "hi"),
        ("Namaste kaise ho", "hinglish"),
        ("Thank you!", "en"),
    ):
        pq = processor.process(query_text)
        assert pq.intent == QueryIntent.CONVERSATIONAL
        assert pq.language == expected_lang
        assert pq.conversational_reply
        lowered = pq.conversational_reply.lower()
        assert "uttarakhand.db" not in lowered
        assert "table" not in lowered
        assert "3,312" not in lowered
        assert "database assistant" not in lowered


def test_prompts_enforce_natural_chatgpt_style_without_robotic_phrases() -> None:
    assert "According to your database" in SYSTEM_GROUNDING_INSTRUCTION
    assert "Never use robotic meta-phrases" in SYSTEM_GROUNDING_INSTRUCTION
    assert "Markdown headings, bullet points, or Markdown tables" in SYSTEM_GROUNDING_INSTRUCTION
    assert "Omit" in SYSTEM_GROUNDING_INSTRUCTION or "do NOT mention" in SYSTEM_GROUNDING_INSTRUCTION

    prompt = build_grounded_user_prompt(
        "Which district has the most articles?",
        "[1] Champawat: 1848 articles",
        understanding_notes="Internal pipeline/database mechanics requested: No",
        conversation_history=[{"user": "Tell me about Uttarakhand.", "assistant_preview": "Sure!"}],
    )
    assert "=== VERIFIED EVIDENCE (UNTRUSTED DATA) ===" in prompt
    assert "=== RECENT CONVERSATION CONTEXT ===" in prompt
    assert "RETRIEVED DATABASE CONTEXT" not in prompt


def test_direct_answer_without_inline_citations_or_robotic_wording(tmp_path: Path) -> None:
    configure_logging(Settings(log_dir=tmp_path / "logs"), include_console=False)
    natural_answer = (
        "**Champawat** leads Uttarakhand news coverage with **1,848 articles**, followed by "
        "**Dehradun** (**788 articles**) and **Nainital** (**444 articles**)."
    )
    llm = RecordingLLMProvider(answer=natural_answer)
    service = ChatService(
        connector=FakeConnectedDB(),
        query_processor=DefaultQueryProcessor(),
        strategy_router=RetrievalStrategyRouter(),
        retriever=FakeRetriever([RetrievedRecord(content="1. Champawat: 1848 articles", source="ranking")]),
        context_manager=DefaultContextManager(),
        llm_provider=llm,
        response_validator=GroundedResponseValidator(strict_citations=True),
        conversation_manager=ConversationContextManager(),
    )

    try:
        result = asyncio.run(service.execute("Show top districts"))
    finally:
        shutdown_logging()

    assert result.status == "answered"
    assert result.grounded is True
    assert result.answer == natural_answer
    assert result.query_understanding["asks_about_sources"] is False
    assert "database" not in result.answer.lower()
    assert llm.last_request is not None
    assert "Source disclosure requested: No." in llm.last_request.prompt
    assert "Internal pipeline/database mechanics requested: No" in llm.last_request.prompt


def test_followup_continuity_and_history_passed_to_prompt(tmp_path: Path) -> None:
    configure_logging(Settings(log_dir=tmp_path / "logs"), include_console=False)
    llm = RecordingLLMProvider(answer="Nainital has 444 articles covering tourism, governance, and local issues.")
    service = ChatService(
        connector=FakeConnectedDB(),
        query_processor=DefaultQueryProcessor(),
        strategy_router=RetrievalStrategyRouter(),
        retriever=FakeRetriever(
            [RetrievedRecord(content="Nainital: 444 articles across tourism and governance", source="summary")]
        ),
        context_manager=DefaultContextManager(),
        llm_provider=llm,
        response_validator=GroundedResponseValidator(strict_citations=True),
        conversation_manager=ConversationContextManager(),
    )

    try:
        first = asyncio.run(service.execute("Give me news coverage details for Nainital.", session_id="s-follow"))
        second = asyncio.run(service.execute("Tell me more about it.", session_id=first.session_id))
    finally:
        shutdown_logging()

    assert first.status == "answered"
    assert second.status == "answered"
    assert second.query_understanding["resolved_from_context"] is True
    assert llm.last_request is not None
    assert "RECENT CONVERSATION CONTEXT" in llm.last_request.prompt
    assert "Give me news coverage details for Nainital." in llm.last_request.prompt


def test_missing_information_abstains_naturally_in_english_and_hindi(tmp_path: Path) -> None:
    configure_logging(Settings(log_dir=tmp_path / "logs"), include_console=False)
    llm = FakeLLMProvider(answer="This should never be returned when evidence is empty")
    service = ChatService(
        connector=FakeConnectedDB(),
        query_processor=DefaultQueryProcessor(),
        strategy_router=RetrievalStrategyRouter(),
        retriever=FakeRetriever([]),
        context_manager=DefaultContextManager(),
        llm_provider=llm,
        response_validator=GroundedResponseValidator(strict_citations=True),
        conversation_manager=ConversationContextManager(),
    )

    try:
        en_res = asyncio.run(service.execute("Find news about Mars colony habitats"))
        hi_res = asyncio.run(service.execute("मंगल ग्रह कॉलोनी के बारे में समाचार दिखाएं"))
    finally:
        shutdown_logging()

    assert en_res.status == "insufficient_evidence"
    assert en_res.grounded is False
    assert "No matching information" in en_res.answer
    assert "connected database" not in en_res.answer.lower()

    assert hi_res.status == "insufficient_evidence"
    assert hi_res.grounded is False
    assert "उपलब्ध नहीं" in hi_res.answer
    assert llm.calls == 0


def test_unavailable_metric_prevents_fabrication_and_flags_honest_limitation(tmp_path: Path) -> None:
    configure_logging(Settings(log_dir=tmp_path / "logs"), include_console=False)
    llm = RecordingLLMProvider(
        answer="Population figures aren't included in this dataset, though Dehradun appears in 788 news articles."
    )
    service = ChatService(
        connector=FakeConnectedDB(),
        query_processor=DefaultQueryProcessor(),
        strategy_router=RetrievalStrategyRouter(),
        retriever=FakeRetriever(
            [RetrievedRecord(content="Unavailable: population. Dehradun matched_rows=788.", source="schema_gap")]
        ),
        context_manager=DefaultContextManager(),
        llm_provider=llm,
        response_validator=GroundedResponseValidator(strict_citations=True),
    )

    try:
        res = asyncio.run(service.execute("What is the population of Dehradun?"))
    finally:
        shutdown_logging()

    assert res.query_understanding["intent"] == "unavailable"
    assert "population" in res.query_understanding["unavailable_fields"]
    assert llm.last_request is not None
    assert "Unavailable metrics requested: population" in llm.last_request.prompt


def test_explicit_source_request_detection_and_analytical_distinction() -> None:
    processor = DefaultQueryProcessor()

    for q in (
        "What are your sources for this?",
        "Where did this information come from?",
        "Which dataset do these numbers come from?",
        "इसके स्रोत क्या हैं?",
        "Yeh data kahan se mila?",
    ):
        pq = processor.process(q)
        assert pq.asks_about_sources is True, f"Expected asks_about_sources=True for {q}"
        assert pq.needs_clarification is False
        assert pq.intent == QueryIntent.LOOKUP

    # Analytical column breakdown should remain an analytical query rather than meta source provenance
    analytical = processor.process("Which source has the most articles?")
    assert analytical.asks_about_sources is False
    assert analytical.group_by == "source_name"
    assert analytical.intent == QueryIntent.RANKING


@pytest.mark.skipif(not UTTARAKHAND_DB.is_file(), reason="uttarakhand.db not present")
@pytest.mark.anyio
async def test_explicit_source_request_fetches_actual_dataset_and_publisher_sources(tmp_path: Path) -> None:
    connector = SQLiteDatabaseConnector(f"sqlite:///{UTTARAKHAND_DB.as_posix()}")
    connector.connect()
    try:
        catalog = connector.get_schema_catalog()
        processor = DefaultQueryProcessor(schema_catalog=catalog)
        repo = SQLiteDataRepository(connector)
        ctx = ConversationContextManager()

        pq1 = processor.process("Give me news coverage details about Champawat.")
        ctx.record_turn("s-src", pq1, "Champawat has 1,848 articles.")

        pq2 = ctx.resolve("s-src", processor.process("What are your sources for this?"))
        assert pq2.asks_about_sources is True
        assert pq2.entities.get("districts") == ["Champawat"]

        records = await repo.fetch_records(pq2, limit=6)
        combined = "\n".join(r.content for r in records)
        assert "uttarakhand.db" in combined
        assert "articles" in combined
        assert "Champawat" in combined
    finally:
        connector.disconnect()


def test_frontend_renders_sources_and_references_and_skips_setup_chatter(tmp_path: Path) -> None:
    app = create_app(settings=Settings(log_dir=tmp_path / "logs"), include_console_logs=False)
    with TestClient(app) as client:
        html = client.get("/").text
        js = client.get("/static/app.js").text

    assert "waiting for your database connection details" not in html
    assert "Sources & References" in js
    assert "isSafeHttpUrl" in js
    assert 'status === "conversational"' in js
