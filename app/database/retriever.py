"""Compatibility re-exports delegating database retrieval contracts to app.retrieval."""

from app.retrieval.models import RetrievedRecord
from app.retrieval.retriever import DataRetriever, PlaceholderDataRetriever

__all__ = [
    "DataRetriever",
    "PlaceholderDataRetriever",
    "RetrievedRecord",
]
