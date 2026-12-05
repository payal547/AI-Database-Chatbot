"""Format-agnostic database connector interface and initial placeholder."""

from abc import ABC, abstractmethod
from typing import Any

from app.core.exceptions import DatabaseUnavailableError
from app.core.logging import get_logger
from app.database.models import DatabaseCapabilities, DatabaseStatus, SourceMetadata
from app.database.schema import SchemaCatalog

logger = get_logger("database.connector")


class DatabaseConnector(ABC):
    """Abstract interface for connecting to any future read-only database backend."""

    @abstractmethod
    def connect(self) -> None:
        """Establish a connection to the backing database."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close any active connection or release resources."""

    @abstractmethod
    def is_connected(self) -> bool:
        """Return True only when an active database connection is verified."""

    @abstractmethod
    def health_check(self) -> DatabaseStatus:
        """Return current database connectivity and status metadata."""

    @abstractmethod
    def capabilities(self) -> DatabaseCapabilities:
        """Describe retrieval capabilities supported by this database adapter."""

    @abstractmethod
    def describe_source(self) -> dict[str, Any]:
        """Return non-sensitive metadata describing the configured data source."""

    def get_schema_catalog(self) -> SchemaCatalog | None:
        """Return dynamically discovered database schema catalog if available."""
        return None


class PlaceholderDatabaseConnector(DatabaseConnector):
    """Safe unconfigured placeholder used before an actual database is provided."""

    def connect(self) -> None:
        logger.warning(
            "Database connect attempted while no database adapter is configured.",
            extra={"event_name": "database_unconfigured"},
        )
        raise DatabaseUnavailableError(
            "No database is configured yet. Implement a concrete DatabaseConnector "
            "after inspecting the actual database."
        )

    def disconnect(self) -> None:
        return None

    def is_connected(self) -> bool:
        return False

    def health_check(self) -> DatabaseStatus:
        return DatabaseStatus(
            connected=False,
            status="not_configured",
            source_type=None,
            message="No database is connected yet (Phase 1 setup complete; awaiting database).",
        )

    def capabilities(self) -> DatabaseCapabilities:
        return DatabaseCapabilities(
            supports_structured_queries=False,
            supports_full_text=False,
            supports_semantic_search=False,
            is_read_only=True,
        )

    def describe_source(self) -> dict[str, Any]:
        meta = SourceMetadata(
            configured=False,
            source_type=None,
            summary="Database format and connection details have not been provided yet.",
        )
        return {
            "configured": meta.configured,
            "source_type": meta.source_type,
            "details": meta.summary,
        }
