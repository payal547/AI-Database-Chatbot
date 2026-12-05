"""SQLite implementation of the DataRetriever interface."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.core.exceptions import DatabaseUnavailableError
from app.core.logging import get_logger
from app.database.connector import DatabaseConnector
from app.query.models import ProcessedQuery
from app.retrieval.models import RetrievalPlan, RetrievedRecord
from app.retrieval.retriever import DataRetriever

if TYPE_CHECKING:
    from app.repositories.base import DataRepository

logger = get_logger("retrieval.sqlite")


class SQLiteDataRetriever(DataRetriever):
    """Retrieves read-only SQLite evidence records via DataRepository."""

    def __init__(
        self,
        connector: DatabaseConnector,
        repository: DataRepository,
    ) -> None:
        self._connector = connector
        self._repository = repository

    def is_ready(self) -> bool:
        """Return True only when both the SQLite connector and repository are ready."""
        return self._connector.is_connected() and self._repository.is_ready()

    async def retrieve(self, query: ProcessedQuery, plan: RetrievalPlan) -> list[RetrievedRecord]:
        """Retrieve relevant SQLite records matching the query and retrieval plan."""
        if not self.is_ready():
            status = self._connector.health_check().status
            logger.warning(
                "Retrieval requested while SQLite retriever is not ready.",
                extra={
                    "event_name": "retrieval_not_ready",
                    "event_details": {"connector_status": status, "strategy": plan.strategy.value},
                },
            )
            raise DatabaseUnavailableError(
                "SQLite retriever is not available because the database is not connected."
            )

        limit = max(1, plan.limit)
        return await self._repository.fetch_records(query, limit=limit)
