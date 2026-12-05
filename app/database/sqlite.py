"""Read-only SQLite implementation of the DatabaseConnector interface."""

from collections import Counter
from collections.abc import Callable
from pathlib import Path
import sqlite3
import threading
from typing import Any, TypeVar
from urllib.parse import unquote

from pydantic import SecretStr

from app.core.exceptions import ConfigurationError, DatabaseUnavailableError
from app.core.logging import get_logger
from app.core.security import mask_secrets
from app.database.connector import DatabaseConnector
from app.database.models import DatabaseCapabilities, DatabaseStatus, SourceMetadata
from app.database.schema import ColumnProfile, SchemaCatalog, TableProfile

logger = get_logger("database.sqlite")
_T = TypeVar("_T")
_SQLITE_HEADER = b"SQLite format 3\x00"
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_SKIP_DISTINCT_SCAN_COLS = {
    "id", "url", "canonical_url", "title", "summary", "text", "image_url",
    "matched_keywords", "source_name",
}
_PREFERRED_ORDER_COLUMNS = ("published_at", "scraped_at", "created_at", "updated_at", "date")


def _quote_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def build_sqlite_schema_catalog(conn: sqlite3.Connection, db_name: str) -> SchemaCatalog:
    """Inspect tables, column types, ranges, and distinct categorical values read-only."""
    obj_rows = conn.execute(
        "SELECT name, type FROM sqlite_master "
        "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
        "ORDER BY name"
    ).fetchall()

    table_profiles: list[TableProfile] = []
    for table_name, obj_type in obj_rows:
        q_table = _quote_ident(str(table_name))
        row_count = int(conn.execute(f"SELECT COUNT(*) FROM {q_table}").fetchone()[0])
        col_rows = conn.execute(f"PRAGMA table_info({q_table})").fetchall()
        col_names = [str(c[1]) for c in col_rows]
        order_col = next((c for c in _PREFERRED_ORDER_COLUMNS if c in col_names), "rowid")

        columns: list[ColumnProfile] = []
        for col_row in col_rows:
            col_name = str(col_row[1])
            col_type = str(col_row[2] or "ANY")
            upper_type = col_type.upper()
            q_col = _quote_ident(col_name)

            is_pk = bool(col_row[5])
            is_numeric = any(tok in upper_type for tok in ("INT", "REAL", "NUM", "DEC", "FLOAT"))
            is_text = "TEXT" in upper_type or "CHAR" in upper_type or upper_type == "ANY"
            is_date_like = col_name.lower().endswith(("_at", "_date")) or col_name.lower() == "date"

            distinct_values: tuple[str, ...] = ()
            distinct_count = 0
            is_multi_value = False
            delimiter: str | None = None
            min_val: str | float | int | None = None
            max_val: str | float | int | None = None

            if row_count > 0 and (is_numeric or is_date_like):
                bounds = conn.execute(
                    f"SELECT MIN({q_col}), MAX({q_col}) FROM {q_table} "
                    f"WHERE {q_col} IS NOT NULL AND {q_col} != ''"
                ).fetchone()
                if bounds:
                    min_val, max_val = bounds[0], bounds[1]

            if row_count > 0 and is_text and col_name.lower() not in _SKIP_DISTINCT_SCAN_COLS and not is_date_like:
                distinct_count = int(
                    conn.execute(
                        f"SELECT COUNT(DISTINCT {q_col}) FROM {q_table} "
                        f"WHERE {q_col} IS NOT NULL AND {q_col} != ''"
                    ).fetchone()[0]
                )
                sample_piped = conn.execute(
                    f"SELECT 1 FROM {q_table} WHERE {q_col} LIKE '%|%' LIMIT 1"
                ).fetchone()
                if sample_piped is not None:
                    token_counts: Counter[str] = Counter()
                    for (raw_val,) in conn.execute(
                        f"SELECT {q_col} FROM {q_table} WHERE {q_col} IS NOT NULL AND {q_col} != ''"
                    ).fetchall():
                        for part in str(raw_val).split("|"):
                            cleaned = part.strip()
                            if cleaned:
                                token_counts[cleaned] += 1
                    if 0 < len(token_counts) <= 500:
                        is_multi_value = True
                        delimiter = "|"
                        distinct_count = len(token_counts)
                        distinct_values = tuple(tok for tok, _ in token_counts.most_common(150))
                elif 0 < distinct_count <= 200:
                    val_rows = conn.execute(
                        f"SELECT {q_col}, COUNT(*) AS cnt FROM {q_table} "
                        f"WHERE {q_col} IS NOT NULL AND {q_col} != '' "
                        f"GROUP BY {q_col} ORDER BY cnt DESC LIMIT 150"
                    ).fetchall()
                    distinct_values = tuple(str(r[0]) for r in val_rows)

            columns.append(
                ColumnProfile(
                    name=col_name,
                    data_type=col_type,
                    is_primary_key=is_pk,
                    is_numeric=is_numeric,
                    is_text=is_text,
                    is_date_like=is_date_like,
                    is_multi_value=is_multi_value,
                    delimiter=delimiter,
                    distinct_values=distinct_values,
                    distinct_count=distinct_count,
                    min_value=min_val,
                    max_value=max_val,
                )
            )

        table_profiles.append(
            TableProfile(
                name=str(table_name),
                object_type=str(obj_type),
                row_count=row_count,
                columns=tuple(columns),
                order_column=order_col,
            )
        )

    return SchemaCatalog(
        database_name=db_name,
        source_type="sqlite",
        tables=tuple(table_profiles),
    )


def resolve_sqlite_path(raw_uri: str, project_root: Path | None = None) -> Path:
    """Resolve a SQLite DATABASE_URI or filesystem path without creating a file."""
    cleaned = raw_uri.strip()
    if not cleaned:
        raise ConfigurationError("DATABASE_URI must not be empty when DATABASE_TYPE=sqlite.")

    lowered = cleaned.lower()
    if lowered == "sqlite:///:memory:" or lowered == ":memory:":
        raise ConfigurationError(
            "In-memory SQLite URIs are not permitted; provide a real database file path."
        )

    base_dir = project_root or _PROJECT_ROOT
    if lowered.startswith("sqlite:///"):
        raw_path = unquote(cleaned[len("sqlite:///") :])
    elif lowered.startswith("sqlite://"):
        raw_path = unquote(cleaned[len("sqlite://") :])
    elif lowered.startswith("file:"):
        raw_path = unquote(cleaned[len("file:") :].split("?", 1)[0])
        if raw_path.startswith("/") and len(raw_path) > 2 and raw_path[2] == ":":
            raw_path = raw_path[1:]
    elif "://" in cleaned:
        raise ConfigurationError(
            "DATABASE_URI scheme is incompatible with SQLite; expected 'sqlite:///...'."
        )
    else:
        raw_path = cleaned

    if not raw_path:
        raise ConfigurationError("SQLite database path in DATABASE_URI is empty.")

    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = (base_dir / candidate).resolve()
    else:
        candidate = candidate.resolve()
    return candidate


def _validate_sqlite_file(db_path: Path) -> None:
    """Verify the target file exists and starts with a valid SQLite 3 header."""
    if not db_path.exists() or not db_path.is_file():
        raise DatabaseUnavailableError(
            f"SQLite database file does not exist: '{db_path.name}'."
        )
    try:
        with db_path.open("rb") as handle:
            header = handle.read(len(_SQLITE_HEADER))
    except OSError as exc:
        raise DatabaseUnavailableError(
            f"Unable to read SQLite database file '{db_path.name}'."
        ) from exc

    if header != _SQLITE_HEADER:
        raise DatabaseUnavailableError(
            f"File '{db_path.name}' is not a valid SQLite 3 database."
        )


class SQLiteDatabaseConnector(DatabaseConnector):
    """Thread-safe, strictly read-only connector for an existing SQLite database file."""

    def __init__(
        self,
        uri: str | SecretStr,
        *,
        timeout_seconds: float = 3.0,
        project_root: Path | None = None,
    ) -> None:
        raw_uri = uri.get_secret_value() if isinstance(uri, SecretStr) else uri
        self._db_path = resolve_sqlite_path(raw_uri, project_root=project_root)
        self._timeout_seconds = max(0.5, float(timeout_seconds))
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._connected = False
        self._sqlite_version = sqlite3.sqlite_version
        self._last_error: str | None = None
        self._schema_catalog: SchemaCatalog | None = None

    @property
    def database_path(self) -> Path:
        """Return the resolved SQLite database file path."""
        return self._db_path

    @property
    def database_name(self) -> str:
        """Return the SQLite filename for non-sensitive logs and source attribution."""
        return self._db_path.name

    def _safe_error(self, exc: Exception) -> str:
        return mask_secrets(str(exc), [str(self._db_path)])

    def connect(self) -> None:
        """Open a read-only SQLite connection and verify schema readability."""
        with self._lock:
            if self._conn is not None and self._connected:
                return
            try:
                _validate_sqlite_file(self._db_path)
                ro_uri = f"file:{self._db_path.as_posix()}?mode=ro"
                conn = sqlite3.connect(
                    ro_uri,
                    uri=True,
                    timeout=self._timeout_seconds,
                    check_same_thread=False,
                )
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA query_only = ON;")
                tables = [
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master "
                        "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
                        "ORDER BY name"
                    ).fetchall()
                ]
            except DatabaseUnavailableError as exc:
                self._connected = False
                self._last_error = exc.message
                logger.error(
                    "SQLite connection failed: %s",
                    exc.message,
                    extra={
                        "event_name": "database_connect_failed",
                        "event_details": {"source_type": "sqlite", "database": self._db_path.name},
                    },
                )
                raise
            except sqlite3.Error as exc:
                safe_err = self._safe_error(exc)
                self._connected = False
                self._last_error = safe_err
                logger.error(
                    "SQLite connection failed: %s",
                    safe_err,
                    extra={
                        "event_name": "database_connect_failed",
                        "event_details": {"source_type": "sqlite", "database": self._db_path.name},
                    },
                )
                raise DatabaseUnavailableError(
                    f"Unable to open SQLite database '{self._db_path.name}': {safe_err}"
                ) from exc

            self._conn = conn
            self._connected = True
            self._last_error = None
            self._schema_catalog = build_sqlite_schema_catalog(conn, self._db_path.name)
            logger.info(
                "SQLite database connection verified.",
                extra={
                    "event_name": "database_connected",
                    "event_details": {
                        "source_type": "sqlite",
                        "database": self._db_path.name,
                        "sqlite_version": self._sqlite_version,
                        "table_count": len(tables),
                        "read_only": True,
                    },
                },
            )

    def disconnect(self) -> None:
        """Close the active SQLite connection cleanly."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error as exc:
                    logger.warning(
                        "Error closing SQLite connection: %s",
                        self._safe_error(exc),
                        extra={"event_name": "database_disconnect_warning"},
                    )
                finally:
                    self._conn = None
            self._connected = False
            self._schema_catalog = None

    def get_schema_catalog(self) -> SchemaCatalog | None:
        """Return the dynamically inspected SchemaCatalog when connected."""
        with self._lock:
            if self._conn is None or not self._connected:
                return None
            if self._schema_catalog is None:
                self._schema_catalog = build_sqlite_schema_catalog(
                    self._conn, self._db_path.name
                )
            return self._schema_catalog

    def is_connected(self) -> bool:
        """Return True when the SQLite read-only connection is open and verified."""
        with self._lock:
            return self._conn is not None and self._connected

    def execute_read_only(self, operation: Callable[[sqlite3.Connection], _T]) -> _T:
        """Run a read-only database callback under the connector lock."""
        with self._lock:
            if self._conn is None or not self._connected:
                raise DatabaseUnavailableError(
                    "SQLite connector is not connected. Call connect() first."
                )
            return operation(self._conn)

    def health_check(self) -> DatabaseStatus:
        """Verify live SQLite connection and return current status metadata."""
        with self._lock:
            if self._conn is None or not self._connected:
                return DatabaseStatus(
                    connected=False,
                    status="disconnected",
                    source_type="sqlite",
                    message=self._last_error
                    or f"SQLite database '{self._db_path.name}' is not connected yet.",
                )
            try:
                self._conn.execute("SELECT 1").fetchone()
            except sqlite3.Error as exc:
                safe_err = self._safe_error(exc)
                self._connected = False
                self._last_error = safe_err
                return DatabaseStatus(
                    connected=False,
                    status="error",
                    source_type="sqlite",
                    message=f"SQLite health check failed: {safe_err}",
                )

            return DatabaseStatus(
                connected=True,
                status="connected",
                source_type="sqlite",
                message=(
                    f"Connected to SQLite v{self._sqlite_version} "
                    f"({self._db_path.name}, read-only)."
                ),
            )

    def capabilities(self) -> DatabaseCapabilities:
        """Declare read-only SQL structured and text retrieval capabilities."""
        return DatabaseCapabilities(
            supports_structured_queries=True,
            supports_full_text=True,
            supports_semantic_search=False,
            is_read_only=True,
            max_results_limit=20,
        )

    def describe_source(self) -> dict[str, Any]:
        """Return non-sensitive metadata describing the configured SQLite database."""
        tables: list[str] = []
        with self._lock:
            connected = self._conn is not None and self._connected
            if connected and self._conn is not None:
                try:
                    tables = [
                        row[0]
                        for row in self._conn.execute(
                            "SELECT name FROM sqlite_master "
                            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
                            "ORDER BY name"
                        ).fetchall()
                    ]
                except sqlite3.Error:
                    tables = []

        meta = SourceMetadata(
            configured=True,
            source_type="sqlite",
            summary=f"Read-only SQLite database '{self._db_path.name}'",
            details={"database": self._db_path.name, "tables": tables},
        )
        return {
            "configured": meta.configured,
            "source_type": meta.source_type,
            "database": self._db_path.name,
            "connected": connected,
            "tables": tables,
            "details": meta.summary,
        }

    def __repr__(self) -> str:
        return (
            f"SQLiteDatabaseConnector(database={self._db_path.name!r}, "
            f"connected={self.is_connected()!r})"
        )
