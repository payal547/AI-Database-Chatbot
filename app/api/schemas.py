"""Pydantic schemas for health-check and chat API endpoints."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class DatabaseHealthResponse(BaseModel):
    """Database connectivity status exposed by the health endpoint."""

    connected: bool
    status: str
    source_type: str | None = None
    message: str


class HealthResponse(BaseModel):
    """Overall service readiness payload distinguishing app, Gemini, DB, and chatbot states."""

    status: Literal["ok"]
    request_id: str
    app_name: str
    environment: str
    phase: str
    application_ready: bool
    gemini_configured: bool
    gemini_model: str
    database: DatabaseHealthResponse
    chatbot_ready: bool
    rag_ready: bool


class ChatRequest(BaseModel):
    """Incoming natural language question from the local chatbot UI."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=4000, description="User question.")
    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional conversation session identifier for follow-up questions.",
    )


class ChatSource(BaseModel):
    """Structured database or article evidence item attached to an answer."""

    index: int | None = None
    source_type: Literal["article", "database", "unavailable", "other"] = "other"
    title: str | None = None
    publisher: str | None = None
    source_name: str | None = None
    published_at: str | None = None
    url: str | None = None
    database: str | None = None
    table: str | None = None
    record_id: str | None = None
    matched_rows: int | None = None
    details: str | None = None
    content: str = ""
    source: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SourceSummary(BaseModel):
    """Summary describing article-level and database-level source availability."""

    has_sources: bool = False
    article_count: int = 0
    database_count: int = 0
    article_provenance_available: bool = False
    status_message: str | None = None
    database: str | None = None
    table: str | None = None


class ChatResponse(BaseModel):
    """Validated chatbot response grounded in retrieved database records."""

    status: Literal["answered", "insufficient_evidence", "clarification_needed", "conversational"]
    answer: str
    sources: list[ChatSource] = Field(default_factory=list)
    source_summary: SourceSummary | None = None
    model: str
    provider: str
    grounded: bool
    request_id: str
    warnings: list[str] = Field(default_factory=list)
    session_id: str | None = None
    query_understanding: dict[str, Any] = Field(default_factory=dict)
