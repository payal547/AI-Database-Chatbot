"""Tests for SQLite connector, repository, retriever, and FastAPI dependency wiring."""

from pathlib import Path
import sqlite3

from fastapi.testclient import TestClient
import pytest

from app.api.dependencies import build_app_container
from app.core.config import Settings
from app.core.exceptions import ConfigurationError, DatabaseUnavailableError
from app.database.sqlite import SQLiteDatabaseConnector, resolve_sqlite_path
from app.main import create_app
from app.query.processor import DefaultQueryProcessor
from app.repositories.sqlite import SQLiteDataRepository
from app.retrieval.models import RetrievalStrategy
from app.retrieval.router import RetrievalStrategyRouter
from app.retrieval.sqlite import SQLiteDataRetriever


def _create_temp_sqlite(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(
            "CREATE TABLE articles (id TEXT PRIMARY KEY, title TEXT, districts TEXT, sentiment_label TEXT, published_at TEXT)"
        )
        conn.execute(
            "INSERT INTO articles VALUES ('1', 'Dehradun flood update', 'Dehradun', 'negative', '2026-08-14')"
        )
        conn.execute(
            "INSERT INTO articles VALUES ('2', 'Chamoli highway reopened', 'Chamoli', 'positive', '2026-08-15')"
        )
        conn.commit()
    finally:
        conn.close()


def test_sqlite_connector_rejects_missing_or_memory_uri(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError):
        resolve_sqlite_path("sqlite:///:memory:")

    with pytest.raises(ConfigurationError):
        resolve_sqlite_path("postgresql://localhost:5432/db")

    missing = tmp_path / "does_not_exist.db"
    connector = SQLiteDatabaseConnector(uri=f"sqlite:///{missing.as_posix()}")
    with pytest.raises(DatabaseUnavailableError):
        connector.connect()
    assert not missing.exists()


def test_sqlite_connector_read_only_and_wiring(tmp_path: Path) -> None:
    db_file = tmp_path / "sample.db"
    _create_temp_sqlite(db_file)

    settings = Settings(
        log_dir=tmp_path / "logs",
        database_type="sqlite",
        database_uri=f"sqlite:///{db_file.as_posix()}",  # type: ignore[arg-type]
        gemini_api_key="AIzaSyApiTestSecretKey1234567890",  # type: ignore[arg-type]
    )
    container = build_app_container(settings)
    assert isinstance(container.connector, SQLiteDatabaseConnector)
    assert isinstance(container.repository, SQLiteDataRepository)
    assert isinstance(container.retriever, SQLiteDataRetriever)
    assert container.connector.is_connected() is False

    app = create_app(settings=settings, include_console_logs=False)
    with TestClient(app) as client:
        resp = client.get("/api/health")
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["database"]["connected"] is True
        assert payload["database"]["source_type"] == "sqlite"
        assert payload["chatbot_ready"] is True
        assert payload["phase"] == "active"

        # Verify read-only enforcement prevents writes
        with pytest.raises(sqlite3.OperationalError):
            container = build_app_container(settings)
            container.connector.connect()
            try:
                container.connector.execute_read_only(
                    lambda c: c.execute("DELETE FROM articles")
                )
            finally:
                container.connector.disconnect()


@pytest.mark.anyio
async def test_sqlite_retriever_reads_schema_aggregates_and_rows(tmp_path: Path) -> None:
    db_file = tmp_path / "sample.db"
    _create_temp_sqlite(db_file)

    connector = SQLiteDatabaseConnector(uri=f"sqlite:///{db_file.as_posix()}")
    connector.connect()
    try:
        repo = SQLiteDataRepository(connector=connector)
        retriever = SQLiteDataRetriever(connector=connector, repository=repo)
        assert retriever.is_ready() is True

        query = DefaultQueryProcessor().process("How many negative articles mention Dehradun?")
        plan = RetrievalStrategyRouter().select_plan(connector, query)
        assert plan.strategy == RetrievalStrategy.STRUCTURED

        records = await retriever.retrieve(query, plan)
        assert len(records) >= 3
        combined = "\n".join(rec.content for rec in records)
        assert "articles" in combined
        assert "Dehradun" in combined
        assert "negative: 1" in combined

        empty_query = DefaultQueryProcessor().process("Tell me about Martian spaceports")
        empty_plan = RetrievalStrategyRouter().select_plan(connector, empty_query)
        assert await retriever.retrieve(empty_query, empty_plan) == []
    finally:
        connector.disconnect()
