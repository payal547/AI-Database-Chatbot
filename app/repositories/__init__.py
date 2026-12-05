"""Repository abstraction layer."""

from app.repositories.base import DataRepository, PlaceholderDataRepository
from app.repositories.sqlite import SQLiteDataRepository

__all__ = [
    "DataRepository",
    "PlaceholderDataRepository",
    "SQLiteDataRepository",
]
