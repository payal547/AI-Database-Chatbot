"""Validated, parameterized read-only SQL planning and safety verification helpers."""

from collections import Counter
import re
import sqlite3
from typing import Any

from app.core.exceptions import RetrievalError
from app.database.schema import SchemaCatalog, TableProfile
from app.query.models import ProcessedQuery

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|REINDEX|TRIGGER|EXEC|TRUNCATE)\b",
    re.IGNORECASE,
)
_TABLE_REF_RE = re.compile(r'\b(?:FROM|JOIN)\s+"?([A-Za-z_][A-Za-z0-9_]*)"?', re.IGNORECASE)


def quote_ident(identifier: str) -> str:
    """Safely quote a validated SQLite table or column identifier."""
    return '"' + identifier.replace('"', '""') + '"'


def validate_read_only_sql(sql: str, allowed_tables: set[str]) -> None:
    """Verify generated SQL is a single read-only SELECT querying only known schema tables."""
    cleaned = sql.strip()
    if not cleaned:
        raise RetrievalError("Generated SQL query was empty.")
    if ";" in cleaned or "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise RetrievalError("Generated SQL violated single-statement safety rules.")
    upper = cleaned.upper()
    if not (upper.startswith("SELECT ") or upper.startswith("WITH ")):
        raise RetrievalError("Only read-only SELECT queries are permitted.")
    if _FORBIDDEN_SQL_RE.search(cleaned):
        raise RetrievalError("Generated SQL contained a forbidden write or DDL keyword.")

    referenced_tables = {m.group(1).lower() for m in _TABLE_REF_RE.finditer(cleaned)}
    if allowed_tables and referenced_tables and not referenced_tables.issubset(allowed_tables):
        unknown = sorted(referenced_tables - allowed_tables)
        raise RetrievalError(f"Generated SQL referenced unknown tables: {unknown}")


def build_filter_where_clause(
    table: TableProfile,
    query: ProcessedQuery,
) -> tuple[str, list[Any], list[str]]:
    """Build a parameterized SQL WHERE clause from structured query filters and time range."""
    clauses: list[str] = []
    params: list[Any] = []
    descriptions: list[str] = []

    col_lookup = {c.name.lower(): c for c in table.columns}

    for raw_col, raw_vals in query.filters.items():
        if raw_col == "time_range":
            continue
        col = col_lookup.get(raw_col.lower())
        if col is None:
            continue
        vals = raw_vals if isinstance(raw_vals, list) else [raw_vals]
        vals = [str(v).strip() for v in vals if str(v).strip()]
        if not vals:
            continue

        q_col = quote_ident(col.name)
        if col.is_multi_value and col.delimiter:
            # Exact delimited token match avoiding partial prefix collisions
            delim = col.delimiter
            sub_clauses: list[str] = []
            for val in vals:
                sub_clauses.append(
                    f"(LOWER({q_col}) = ? OR LOWER({q_col}) LIKE ? OR LOWER({q_col}) LIKE ? OR LOWER({q_col}) LIKE ?)"
                )
                lv = val.lower()
                params.extend([lv, f"{lv}{delim}%", f"%{delim}{lv}", f"%{delim}{lv}{delim}%"])
            clauses.append("(" + " OR ".join(sub_clauses) + ")")
            descriptions.append(f"{col.name} IN {vals}")
        elif col.name.lower() == "publisher":
            sub_clauses = [f"LOWER({q_col}) LIKE ?" for _ in vals]
            params.extend([f"%{v.lower()}%" for v in vals])
            clauses.append("(" + " OR ".join(sub_clauses) + ")")
            descriptions.append(f"{col.name} ~ {vals}")
        else:
            placeholders = ", ".join("?" for _ in vals)
            clauses.append(f"LOWER({q_col}) IN ({placeholders})")
            params.extend([v.lower() for v in vals])
            descriptions.append(f"{col.name} IN {vals}")

    # Time range filtering against primary date column
    if query.time_range:
        date_col = next(
            (c for c in ("published_at", "scraped_at", "created_at", "date") if c in col_lookup),
            None,
        )
        if date_col:
            q_date = quote_ident(date_col)
            if "prefix" in query.time_range:
                clauses.append(f"{q_date} LIKE ?")
                params.append(f"{query.time_range['prefix']}%")
                descriptions.append(f"{date_col} starts with {query.time_range['prefix']}")
            elif "month_suffix" in query.time_range:
                clauses.append(f"{q_date} LIKE ?")
                params.append(f"%{query.time_range['month_suffix']}%")
                descriptions.append(f"{date_col} month {query.time_range.get('label')}")

    # Also filter by free-text search terms when combined with aggregation/ranking
    if query.search_terms and (query.requires_aggregation or query.ranking or query.group_by):
        searchable = [
            c.name
            for c in table.columns
            if c.is_text and c.name.lower() not in {"id", "canonical_url", "image_url"}
        ]
        if searchable:
            for term in query.search_terms:
                like_pat = f"%{term}%"
                per_col = " OR ".join(
                    f"LOWER(CAST({quote_ident(c)} AS TEXT)) LIKE ?" for c in searchable
                )
                clauses.append(f"({per_col})")
                params.extend([like_pat] * len(searchable))
                descriptions.append(f"text ~ '{term}'")

    if not clauses:
        return "", [], []
    return "WHERE " + " AND ".join(clauses), params, descriptions


def execute_validated_sql(
    conn: sqlite3.Connection,
    catalog: SchemaCatalog,
    sql: str,
    params: list[Any] | tuple[Any, ...] = (),
) -> list[sqlite3.Row]:
    """Validate read-only SQL against SchemaCatalog and execute safely with bind params."""
    validate_read_only_sql(sql, catalog.all_table_names())
    return conn.execute(sql, tuple(params)).fetchall()


def count_column_distribution(
    conn: sqlite3.Connection,
    catalog: SchemaCatalog,
    table: TableProfile,
    column_name: str,
    *,
    where_sql: str = "",
    params: list[Any] = (),
    order: str = "desc",
    limit: int | None = None,
) -> tuple[list[tuple[str, int]], str]:
    """Compute exact frequency distribution for either scalar or pipe-delimited columns."""
    col = table.get_column(column_name)
    if col is None:
        return [], ""

    q_table = quote_ident(table.name)
    if column_name == "month":
        date_col = next(
            (c for c in ("published_at", "scraped_at", "created_at", "date") if table.get_column(c)),
            None,
        )
        if not date_col:
            return [], ""
        q_date = quote_ident(date_col)
        sql = (
            f"SELECT substr({q_date}, 1, 7) AS bucket, COUNT(*) AS cnt "
            f"FROM {q_table} {where_sql} GROUP BY bucket ORDER BY bucket ASC"
        )
        rows = execute_validated_sql(conn, catalog, sql, params)
        return [(str(r[0]), int(r[1])) for r in rows if r[0]], sql

    q_col = quote_ident(col.name)
    non_empty_cond = f"{q_col} IS NOT NULL AND {q_col} != ''"
    effective_where = f"{where_sql} AND {non_empty_cond}" if where_sql else f"WHERE {non_empty_cond}"

    if col.is_multi_value and col.delimiter:
        sql = f"SELECT {q_col} FROM {q_table} {effective_where}"
        rows = execute_validated_sql(conn, catalog, sql, params)
        counts: Counter[str] = Counter()
        for (raw_val,) in rows:
            for part in str(raw_val).split(col.delimiter):
                cleaned = part.strip()
                if cleaned:
                    counts[cleaned] += 1
        items = sorted(
            counts.items(),
            key=lambda kv: (kv[1], kv[0]) if order == "asc" else (-kv[1], kv[0]),
        )
        if limit is not None:
            items = items[:limit]
        return items, sql

    dir_kw = "ASC" if order == "asc" else "DESC"
    limit_sql = " LIMIT ?" if limit is not None else ""
    sql = (
        f"SELECT {q_col}, COUNT(*) AS cnt FROM {q_table} {effective_where} "
        f"GROUP BY {q_col} ORDER BY cnt {dir_kw}, {q_col} ASC{limit_sql}"
    )
    exec_params = [*params, limit] if limit is not None else list(params)
    rows = execute_validated_sql(conn, catalog, sql, exec_params)
    return [(str(r[0]), int(r[1])) for r in rows], sql
