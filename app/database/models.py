"""Format-agnostic database status, capability, and metadata models."""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DatabaseStatus:
    """Represents the current connection state of the backing database."""

    connected: bool
    status: str
    source_type: str | None
    message: str


@dataclass(frozen=True)
class DatabaseCapabilities:
    """Declares what read-only retrieval operations a connected adapter supports."""

    supports_structured_queries: bool = False
    supports_full_text: bool = False
    supports_semantic_search: bool = False
    is_read_only: bool = True
    max_results_limit: int = 20


@dataclass(frozen=True)
class SourceMetadata:
    """Non-sensitive metadata describing a connected data source."""

    configured: bool
    source_type: str | None = None
    summary: str = "No database configured."
    details: dict[str, Any] = field(default_factory=dict)
