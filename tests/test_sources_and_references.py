"""Tests for always-visible structured Sources & References across the full chatbot pipeline."""

import asyncio
from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import pytest

from app.api.dependencies import clear_container_cache, get_app_container
from app.context.conversation import ConversationContextManager
from app.context.manager import DefaultContextManager
from app.core.config import Settings, clear_settings_cache
from app.core.exceptions import ResponseValidationError
from app.core.logging import configure_logging, shutdown_logging
from app.database.sqlite import SQLiteDatabaseConnector
from app.llm.base import LLMProvider, LLMRequest, LLMResponse
from app.main import PROJECT_ROOT, create_app
from app.orchestration.chat_service import ChatService
from app.query.processor import DefaultQueryProcessor
from app.repositories.sqlite import SQLiteDataRepository
from app.retrieval.models import RetrievedRecord
from app.retrieval.router import RetrievalStrategyRouter
from app.retrieval.sqlite import SQLiteDataRetriever
from app.validation.response_validator import GroundedResponseValidator
from tests.test_orchestration_and_api import FakeConnectedDB, FakeLLMProvider, FakeRetriever

UTTARAKHAND_DB = PROJECT_ROOT / "uttarakhand.db"


class _DynamicMockLLM(LLMProvider):
    """Stub Gemini provider returning deterministic natural answers from evidence."""

    def __init__(self, answer_fn) -> None:  # type: ignore[no-untyped-def]
        self._answer_fn = answer_fn
        self.calls = 0

    @property
    def provider_name(self) -> str:
        return "mock_llm"

    @property
    def model_name(self) -> str:
        return "mock-gemini"

    def is_configured(self) -> bool:
        return True

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        return LLMResponse(
            text=self._answer_fn(request),
            model=self.model_name,
            provider=self.provider_name,
            finish_reason="STOP",
            input_tokens=20,
            output_tokens=15,
        )

    async def count_tokens(self, text: str) -> int:
        return len(text.split())


def _create_partial_metadata_sqlite(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE articles (id TEXT PRIMARY KEY, title TEXT, districts TEXT, sentiment_label TEXT)"
        )
        conn.execute(
            "INSERT INTO articles VALUES ('art-1', 'Chamoli landslide road update', 'Chamoli', 'negative')"
        )
        conn.commit()
    finally:
        conn.close()


def test_single_source_answer_preserves_full_article_metadata(tmp_path: Path) -> None:
    configure_logging(Settings(log_dir=tmp_path / "logs"), include_console=False)
    article_record = RetrievedRecord(
        content="Title: Dehradun rain alert\nPublisher: Amar Ujala",
        source="sqlite:uttarakhand.db.articles",
        metadata={
            "source_type": "article",
            "database": "uttarakhand.db",
            "table": "articles",
            "row_id": "row-101",
            "title": "Dehradun rain alert issued for weekend",
            "publisher": "Amar Ujala",
            "source_name": "amar_ujala_uttarakhand",
            "published_at": "2026-08-14T10:00:00+00:00",
            "url": "https://example.org/dehradun-rain-alert",
            "districts": "Dehradun",
            "language": "en",
        },
        score=0.92,
    )
    service = ChatService(
        connector=FakeConnectedDB(),
        query_processor=DefaultQueryProcessor(),
        strategy_router=RetrievalStrategyRouter(),
        retriever=FakeRetriever([article_record]),
        context_manager=DefaultContextManager(),
        llm_provider=FakeLLMProvider(answer="Authorities issued a weekend rain alert in Dehradun."),
        response_validator=GroundedResponseValidator(strict_citations=True),
    )

    try:
        result = asyncio.run(service.execute("What happened with rain in Dehradun?"))
    finally:
        shutdown_logging()

    assert result.status == "answered"
    assert len(result.sources) == 1
    src = result.sources[0]
    assert src["source_type"] == "article"
    assert src["title"] == "Dehradun rain alert issued for weekend"
    assert src["publisher"] == "Amar Ujala"
    assert src["source_name"] == "amar_ujala_uttarakhand"
    assert src["published_at"] == "2026-08-14T10:00:00+00:00"
    assert src["url"] == "https://example.org/dehradun-rain-alert"
    assert src["database"] == "uttarakhand.db"
    assert src["table"] == "articles"
    assert src["record_id"] == "row-101"
    assert result.source_summary is not None
    assert result.source_summary["article_provenance_available"] is True
    assert result.source_summary["article_count"] == 1


def test_multiple_source_answer_filters_only_cited_articles_when_explicitly_cited(tmp_path: Path) -> None:
    configure_logging(Settings(log_dir=tmp_path / "logs"), include_console=False)
    rec1 = RetrievedRecord(
        content="Title: Story A",
        source="sqlite:uttarakhand.db.articles",
        metadata={
            "source_type": "article",
            "database": "uttarakhand.db",
            "table": "articles",
            "row_id": "id-1",
            "title": "Story A",
            "publisher": "Publisher A",
            "url": "https://example.org/a",
        },
    )
    rec2 = RetrievedRecord(
        content="Title: Story B",
        source="sqlite:uttarakhand.db.articles",
        metadata={
            "source_type": "article",
            "database": "uttarakhand.db",
            "table": "articles",
            "row_id": "id-2",
            "title": "Story B",
            "publisher": "Publisher B",
            "url": "https://example.org/b",
        },
    )
    rec3 = RetrievedRecord(
        content="Title: Unrelated Story C",
        source="sqlite:uttarakhand.db.articles",
        metadata={
            "source_type": "article",
            "database": "uttarakhand.db",
            "table": "articles",
            "row_id": "id-3",
            "title": "Unrelated Story C",
            "publisher": "Publisher C",
            "url": "https://example.org/c",
        },
    )

    # Multi-article cited answer includes all cited contributing articles and excludes uncited noise
    service_multi = ChatService(
        connector=FakeConnectedDB(),
        query_processor=DefaultQueryProcessor(),
        strategy_router=RetrievalStrategyRouter(),
        retriever=FakeRetriever([rec1, rec2, rec3]),
        context_manager=DefaultContextManager(),
        llm_provider=FakeLLMProvider(answer="Updates include Story A [1] and Story B [2]."),
        response_validator=GroundedResponseValidator(strict_citations=True),
    )

    try:
        res_multi = asyncio.run(service_multi.execute("Summarize Dehradun updates"))
    finally:
        shutdown_logging()

    assert len(res_multi.sources) == 2
    assert [s["title"] for s in res_multi.sources] == ["Story A", "Story B"]
    assert res_multi.source_summary is not None
    assert res_multi.source_summary["article_count"] == 2


@pytest.mark.skipif(not UTTARAKHAND_DB.is_file(), reason="uttarakhand.db not present")
def test_aggregate_api_response_includes_supporting_articles_and_db_metadata(tmp_path: Path) -> None:
    clear_container_cache()
    clear_settings_cache()
    settings = Settings(
        log_dir=tmp_path / "logs",
        database_type="sqlite",
        database_uri=f"sqlite:///{UTTARAKHAND_DB.as_posix()}",  # type: ignore[arg-type]
        gemini_api_key="AIzaSyApiTestSecretKey1234567890",  # type: ignore[arg-type]
    )
    app = create_app(settings=settings, include_console_logs=False)
    container = build_with_mock_llm(
        settings,
        lambda _req: "Dehradun has 788 articles across the dataset.",
    )
    app.dependency_overrides[get_app_container] = lambda: container

    with TestClient(app) as client:
        resp = client.post("/api/chat", json={"message": "How many articles mention Dehradun?"})
    assert resp.status_code == 200
    payload = resp.json()

    assert payload["status"] == "answered"
    assert payload["source_summary"]["has_sources"] is True
    assert payload["source_summary"]["article_provenance_available"] is True
    assert payload["source_summary"]["article_count"] >= 2
    assert payload["source_summary"]["database"] == "uttarakhand.db"
    assert payload["source_summary"]["table"] == "articles"

    article_sources = [s for s in payload["sources"] if s["source_type"] == "article"]
    assert len(article_sources) >= 2
    for art in article_sources:
        assert art["title"]
        assert art["publisher"]
        assert art["published_at"]
        assert art["url"] and art["url"].startswith("https://")
        assert art["database"] == "uttarakhand.db"
        assert art["table"] == "articles"
        assert "sql_queries" not in art["metadata"]


def build_with_mock_llm(settings: Settings, answer_fn):  # type: ignore[no-untyped-def]
    from dataclasses import replace

    connector = SQLiteDatabaseConnector(uri=settings.get_database_uri() or "")
    connector.connect()
    repo = SQLiteDataRepository(connector)
    retriever = SQLiteDataRetriever(connector, repo)
    processor = DefaultQueryProcessor(schema_catalog=connector.get_schema_catalog())
    llm = _DynamicMockLLM(answer_fn)
    service = ChatService(
        connector=connector,
        query_processor=processor,
        strategy_router=RetrievalStrategyRouter(),
        retriever=retriever,
        context_manager=DefaultContextManager(max_context_chars=settings.max_context_chars),
        llm_provider=llm,
        response_validator=GroundedResponseValidator(strict_citations=True),
        conversation_manager=ConversationContextManager(),
    )
    from app.api.dependencies import build_app_container

    base = build_app_container(settings)
    return replace(
        base,
        connector=connector,
        repository=repo,
        retriever=retriever,
        query_processor=processor,
        llm_provider=llm,
        chat_service=service,
    )


def test_missing_metadata_fields_and_no_article_provenance_reported_honestly(tmp_path: Path) -> None:
    db_file = tmp_path / "partial.db"
    _create_partial_metadata_sqlite(db_file)
    settings = Settings(
        log_dir=tmp_path / "logs",
        database_type="sqlite",
        database_uri=f"sqlite:///{db_file.as_posix()}",  # type: ignore[arg-type]
        gemini_api_key="AIzaSyApiTestSecretKey1234567890",  # type: ignore[arg-type]
    )
    container = build_with_mock_llm(
        settings,
        lambda req: "Population isn't tracked here."
        if "population" in req.prompt.lower()
        else "Chamoli had a road landslide update.",
    )
    app = create_app(settings=settings, include_console_logs=False)
    app.dependency_overrides[get_app_container] = lambda: container

    with TestClient(app) as client:
        # 1. Partial article row: title preserved cleanly, missing publisher/date/url remain None (never fabricated)
        partial_resp = client.post("/api/chat", json={"message": "Tell me about Chamoli road update"})
        assert partial_resp.status_code == 200
        partial_json = partial_resp.json()
        article_items = [s for s in partial_json["sources"] if s["source_type"] == "article"]
        assert len(article_items) == 1
        assert article_items[0]["title"] == "Chamoli landslide road update"
        assert article_items[0]["publisher"] is None
        assert article_items[0]["published_at"] is None
        assert article_items[0]["url"] is None

        # 2. Schema-only / unavailable concept: explicitly states article-level info unavailable while showing DB
        unavail_resp = client.post("/api/chat", json={"message": "What is the population of Chamoli?"})
        assert unavail_resp.status_code == 200
        unavail_json = unavail_resp.json()
        assert unavail_json["source_summary"]["article_provenance_available"] is False
        assert "Article-level source information is unavailable" in unavail_json["source_summary"]["status_message"]
        assert unavail_json["source_summary"]["database"] == "partial.db"

        # 3. Conversational greeting returns no sources and no error
        greet_resp = client.post("/api/chat", json={"message": "Hello!"})
        assert greet_resp.status_code == 200
        greet_json = greet_resp.json()
        assert greet_json["status"] == "conversational"
        assert greet_json["sources"] == []

        # 4. Zero matching records clearly marks unable to link a reliable source
        empty_resp = client.post("/api/chat", json={"message": "Tell me about Martian spaceports"})
        assert empty_resp.status_code == 200
        empty_json = empty_resp.json()
        assert empty_json["status"] == "insufficient_evidence"
        assert empty_json["sources"] == []
        assert "could not be linked" in empty_json["source_summary"]["status_message"]


def test_validator_blocks_unsupported_claims_and_fabricated_urls() -> None:
    query = DefaultQueryProcessor().process("Show news about Dehradun")
    rec = RetrievedRecord(
        content="Title: Verified Article\nURL: https://example.org/verified",
        source="sqlite:uttarakhand.db.articles",
        metadata={
            "source_type": "article",
            "title": "Verified Article",
            "url": "https://example.org/verified",
        },
    )
    bundle = DefaultContextManager().prepare(query, [rec])
    validator = GroundedResponseValidator(strict_citations=True)

    # Fabricated external URL rejected
    with pytest.raises(ResponseValidationError):
        validator.validate(
            LLMResponse(
                text="Read more at https://fabricated-news.example.com/fake-story.",
                model="mock-gemini",
                provider="mock_llm",
            ),
            bundle,
        )

    # Out-of-range citation rejected
    with pytest.raises(ResponseValidationError):
        validator.validate(
            LLMResponse(
                text="Verified Article says this [4].",
                model="mock-gemini",
                provider="mock_llm",
            ),
            bundle,
        )

    # Verified URL allowed
    ok = validator.validate(
        LLMResponse(
            text="Verified Article reports details at https://example.org/verified.",
            model="mock-gemini",
            provider="mock_llm",
        ),
        bundle,
    )
    assert ok.grounded is True
    assert ok.sources[0]["url"] == "https://example.org/verified"


@pytest.mark.skipif(not UTTARAKHAND_DB.is_file(), reason="uttarakhand.db not present")
def test_hindi_query_returns_hindi_answer_and_real_sources(tmp_path: Path) -> None:
    settings = Settings(
        log_dir=tmp_path / "logs",
        database_type="sqlite",
        database_uri=f"sqlite:///{UTTARAKHAND_DB.as_posix()}",  # type: ignore[arg-type]
        gemini_api_key="AIzaSyApiTestSecretKey1234567890",  # type: ignore[arg-type]
    )
    container = build_with_mock_llm(
        settings,
        lambda _req: "नैनीताल से कुल 444 समाचार लेख दर्ज हैं, जिनमें पर्यटन, शासन और स्थानीय मुद्दे प्रमुख हैं।",
    )
    app = create_app(settings=settings, include_console_logs=False)
    app.dependency_overrides[get_app_container] = lambda: container

    with TestClient(app) as client:
        resp = client.post(
            "/api/chat",
            json={"message": "नैनीताल से जुड़े मुख्य समाचार बताइए"},
        )
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["query_understanding"]["language"] == "hi"
    assert "नैनीताल" in payload["answer"]
    articles = [s for s in payload["sources"] if s["source_type"] == "article"]
    assert len(articles) >= 2
    assert any(a.get("url") and a.get("title") and a.get("publisher") for a in articles)


def test_frontend_always_renders_sources_section_with_safe_links(tmp_path: Path) -> None:
    app = create_app(settings=Settings(log_dir=tmp_path / "logs"), include_console_logs=False)
    with TestClient(app) as client:
        js = client.get("/static/app.js").text
        css = client.get("/static/styles.css").text

    assert "Sources & References" in js
    assert "renderSourcesSection" in js
    assert "isSafeHttpUrl" in js
    assert "noopener noreferrer" in js
    assert 'status === "conversational" || status === "clarification_needed"' in js
    assert "Article-level source information is unavailable" in js
    assert "could not be linked to a specific reliable source" in js
    assert ".sources-list" in css and ".source-link" in css
