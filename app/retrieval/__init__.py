"""Database-independent retrieval pipeline components."""

from app.retrieval.models import RetrievalPlan, RetrievalStrategy, RetrievedRecord
from app.retrieval.retriever import DataRetriever, PlaceholderDataRetriever
from app.retrieval.router import RetrievalStrategyRouter
from app.retrieval.sqlite import SQLiteDataRetriever

__all__ = [
    "DataRetriever",
    "PlaceholderDataRetriever",
    "RetrievalPlan",
    "RetrievalStrategy",
    "RetrievalStrategyRouter",
    "RetrievedRecord",
    "SQLiteDataRetriever",
]
