"""Database-independent repository interface and unconfigured placeholder."""

from abc import ABC, abstractmethod

from app.core.exceptions import DatabaseUnavailableError
from app.database.connector import DatabaseConnector
from app.database.models import SourceMetadata
from app.query.models import ProcessedQuery
from app.retrieval.models import RetrievedRecord


class DataRepository(ABC):
    """Abstract read-only repository decoupling retrieval from database driver details."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Return True when the repository can read from a connected database."""

    @abstractmethod
    async def fetch_records(self, query: ProcessedQuery, limit: int = 5) -> list[RetrievedRecord]:
        """Fetch relevant read-only records matching the processed query."""

    @abstractmethod
    async def fetch_source_metadata(self) -> SourceMetadata:
        """Return non-sensitive source structure or schema summary."""


class PlaceholderDataRepository(DataRepository):
    """Initial unconfigured repository that performs zero database operations."""

    def __init__(self, connector: DatabaseConnector) -> None:
        self._connector = connector

    def is_ready(self) -> bool:
        return False

    async def fetch_records(self, query: ProcessedQuery, limit: int = 5) -> list[RetrievedRecord]:
        raise DatabaseUnavailableError(
            "Repository cannot fetch records because no database is connected."
        )

    async def fetch_source_metadata(self) -> SourceMetadata:
        info = self._connector.describe_source()
        return SourceMetadata(
            configured=bool(info.get("configured", False)),
            source_type=info.get("source_type"),
            summary=str(info.get("details", "No database configured.")),
        )
