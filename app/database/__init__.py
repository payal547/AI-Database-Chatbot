"""Modular database connection and capability abstractions."""

from app.database.connector import DatabaseConnector, PlaceholderDatabaseConnector
from app.database.models import DatabaseCapabilities, DatabaseStatus, SourceMetadata
from app.database.schema import ColumnProfile, SchemaCatalog, TableProfile
from app.database.sqlite import SQLiteDatabaseConnector

__all__ = [
    "ColumnProfile",
    "DatabaseCapabilities",
    "DatabaseConnector",
    "DatabaseStatus",
    "PlaceholderDatabaseConnector",
    "SQLiteDatabaseConnector",
    "SchemaCatalog",
    "SourceMetadata",
    "TableProfile",
]
