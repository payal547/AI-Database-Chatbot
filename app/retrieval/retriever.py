"""Data retrieval interface and initial unconfigured placeholder."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from app.core.exceptions import DatabaseUnavailableError
from app.core.logging import get_logger
from app.database.connector import DatabaseConnector
from app.query.models import ProcessedQuery
from app.retrieval.models import RetrievalPlan, RetrievedRecord

if TYPE_CHECKING:
    from app.repositories.base import DataRepository

logger = get_logger("retrieval.retriever")


class DataRetriever(ABC):
    """Abstract retriever returning normalized records from any connected data source."""

    @abstractmethod
    def is_ready(self) -> bool:
        """Return True only when retrieval can execute against a connected source."""

    @abstractmethod
    async def retrieve(self, query: ProcessedQuery, plan: RetrievalPlan) -> list[RetrievedRecord]:
        """Retrieve relevant evidence records according to the selected RetrievalPlan."""


class PlaceholderDataRetriever(DataRetriever):
    """Initial unconfigured retriever that never claims connectivity or returns fake data."""

    def __init__(
        self,
        connector: DatabaseConnector,
        repository: DataRepository | None = None,
    ) -> None:
        self._connector = connector
        self._repository = repository

    def is_ready(self) -> bool:
        return False

    async def retrieve(self, query: ProcessedQuery, plan: RetrievalPlan) -> list[RetrievedRecord]:
        status = self._connector.health_check().status
        logger.warning(
            "Retrieval requested while database retriever is not configured.",
            extra={
                "event_name": "retrieval_not_ready",
                "event_details": {"connector_status": status, "strategy": plan.strategy.value},
            },
        )
        raise DatabaseUnavailableError(
            "Data retrieval is not available because no database is connected yet."
        )
