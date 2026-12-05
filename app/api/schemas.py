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
    """Retrieved database evidence item attached to an answer."""

    index: int | None = None
    content: str
    source: str | None = None
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    """Validated chatbot response grounded in retrieved database records."""

    status: Literal["answered", "insufficient_evidence", "clarification_needed", "conversational"]
    answer: str
    sources: list[ChatSource] = Field(default_factory=list)
    model: str
    provider: str
    grounded: bool
    request_id: str
    warnings: list[str] = Field(default_factory=list)
    session_id: str | None = None
    query_understanding: dict[str, Any] = Field(default_factory=dict)
