"""Read-only SQLite implementation of DataRepository with dynamic SQL planning."""

import asyncio
import json
import sqlite3
from typing import Any

from app.core.exceptions import DatabaseUnavailableError, RetrievalError
from app.core.logging import get_logger
from app.core.security import mask_secrets
from app.database.models import SourceMetadata
from app.database.schema import SchemaCatalog, TableProfile
from app.database.sqlite import SQLiteDatabaseConnector, build_sqlite_schema_catalog
from app.query.models import ProcessedQuery, QueryIntent
from app.repositories.base import DataRepository
from app.retrieval.models import RetrievedRecord
from app.retrieval.sql_planner import (
    build_filter_where_clause,
    count_column_distribution,
    execute_validated_sql,
    quote_ident,
)

logger = get_logger("repositories.sqlite")

_SCHEMA_OVERVIEW_WORDS = {
    "table", "tables", "column", "columns", "schema", "database", "db",
    "overview", "structure", "uttarakhand", "complete", "summary", "summarize",
    "जिला", "जिले", "डेटाबेस", "उत्तराखंड",
}

_TEXT_PRIORITY_WEIGHTS = {
    "title": 4.0,
    "districts": 3.5,
    "matched_keywords": 3.0,
    "publisher": 2.5,
    "aspects": 2.5,
    "sentiment_label": 2.0,
    "language": 2.0,
    "summary": 2.0,
    "source_name": 1.5,
    "url": 1.5,
    "text": 1.0,
}

_PREFERRED_DISPLAY_COLUMNS = (
    "id", "title", "publisher", "source_name", "language", "published_at",
    "districts", "aspects", "sentiment_label", "sentiment_score",
    "word_count", "matched_keywords", "summary", "url", "text",
)
_MAX_TEXT_FIELD_CHARS = 450
_MAX_ROW_RECORD_CHARS = 1800


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return mask_secrets(text) if text else None


def _clean_safe_http_url(value: Any) -> str | None:
    text = _clean_optional_str(value)
    if not text:
        return None
    lowered = text.lower()
    if lowered.startswith("http://") or lowered.startswith("https://"):
        return text
    return None


def _build_article_metadata(
    catalog: SchemaCatalog,
    table: TableProfile,
    row_dict: dict[str, Any],
    sql: str,
) -> dict[str, Any]:
    """Extract verified, structured article provenance metadata without inventing missing fields."""
    meta: dict[str, Any] = {
        "source_type": "article",
        "database": catalog.database_name,
        "table": table.name,
        "sql_queries": [sql],
    }
    row_id = _clean_optional_str(row_dict.get("id"))
    if row_id is not None:
        meta["row_id"] = row_id
    for key, fallback in (
        ("title", "headline"),
        ("publisher", "author"),
        ("source_name", "source"),
        ("published_at", "date"),
        ("districts", None),
        ("aspects", None),
        ("language", None),
        ("discovery", None),
    ):
        val = _clean_optional_str(row_dict.get(key))
        if val is None and fallback:
            val = _clean_optional_str(row_dict.get(fallback))
        if val is not None:
            meta[key] = val

    safe_url = _clean_safe_http_url(row_dict.get("url")) or _clean_safe_http_url(
        row_dict.get("canonical_url")
    )
    if safe_url is not None:
        meta["url"] = safe_url
    return meta


def _format_row(row_dict: dict[str, Any]) -> str:
    """Format a SQLite row into compact, secret-scrubbed JSON bounded for context."""
    ordered: dict[str, Any] = {}
    keys = list(row_dict.keys())
    prioritized = [col for col in _PREFERRED_DISPLAY_COLUMNS if col in row_dict]
    remaining = [col for col in keys if col not in prioritized]

    for col in [*prioritized, *remaining]:
        val = row_dict[col]
        if val is None or val == "":
            continue
        if isinstance(val, str):
            scrubbed = mask_secrets(val.strip())
            if len(scrubbed) > _MAX_TEXT_FIELD_CHARS:
                scrubbed = scrubbed[:_MAX_TEXT_FIELD_CHARS] + "...(truncated)"
            ordered[col] = scrubbed
        elif isinstance(val, bytes):
            ordered[col] = f"<bytes:{len(val)}>"
        else:
            ordered[col] = val

    rendered = json.dumps(ordered, ensure_ascii=False, default=str)
    if len(rendered) > _MAX_ROW_RECORD_CHARS:
        return rendered[:_MAX_ROW_RECORD_CHARS] + "...(truncated)"
    return rendered


class SQLiteDataRepository(DataRepository):
    """Read-only SQLite repository executing validated, parameterized SQL queries."""

    def __init__(self, connector: SQLiteDatabaseConnector) -> None:
        self._connector = connector

    def is_ready(self) -> bool:
        """Return True when the SQLite connector is actively connected."""
        return self._connector.is_connected()

    def _get_catalog(self, conn: sqlite3.Connection) -> SchemaCatalog:
        catalog = self._connector.get_schema_catalog()
        if catalog is not None:
            return catalog
        return build_sqlite_schema_catalog(conn, self._connector.database_name)

    def _build_schema_record(self, catalog: SchemaCatalog) -> RetrievedRecord:
        lines = [f"SQLite Database Schema ({catalog.database_name}):"]
        for tbl in catalog.tables:
            col_desc = ", ".join(f"{c.name} ({c.data_type})" for c in tbl.columns)
            lines.append(f"- Table '{tbl.name}': {tbl.row_count} rows; columns: {col_desc}")
        primary_tbl = catalog.primary_table()
        return RetrievedRecord(
            content="\n".join(lines),
            source=f"sqlite:{catalog.database_name}._schema",
            metadata={
                "source_type": "database_schema",
                "database": catalog.database_name,
                "table": primary_tbl.name if primary_tbl else None,
                "row_count": primary_tbl.row_count if primary_tbl else None,
                "tables": {t.name: t.row_count for t in catalog.tables},
            },
            score=0.95,
        )

    def _query_filtered_summary(
        self,
        conn: sqlite3.Connection,
        catalog: SchemaCatalog,
        table: TableProfile,
        where_sql: str,
        params: list[Any],
        filter_descriptions: list[str],
    ) -> tuple[RetrievedRecord, list[str]]:
        q_table = quote_ident(table.name)
        executed_sql: list[str] = []

        count_sql = f"SELECT COUNT(*) FROM {q_table} {where_sql}".strip()
        executed_sql.append(count_sql)
        matched_count = int(execute_validated_sql(conn, catalog, count_sql, params)[0][0])

        lines = [
            f"SQL Aggregation for table '{table.name}'"
            + (f" (filters: {', '.join(filter_descriptions)})" if filter_descriptions else " (all rows)")
            + f": matched_rows={matched_count}"
        ]

        if matched_count > 0:
            for num_col in table.numeric_columns:
                q_num = quote_ident(num_col)
                num_sql = (
                    f"SELECT COUNT({q_num}), MIN({q_num}), MAX({q_num}), AVG({q_num}), SUM({q_num}) "
                    f"FROM {q_table} {where_sql}"
                ).strip()
                executed_sql.append(num_sql)
                stats = execute_validated_sql(conn, catalog, num_sql, params)[0]
                if stats and stats[0]:
                    avg_v = round(float(stats[3]), 4) if stats[3] is not None else None
                    lines.append(
                        f"- {num_col}: count={stats[0]}, min={stats[1]}, max={stats[2]}, "
                        f"avg={avg_v}, sum={stats[4]}"
                    )

            for date_col in table.date_columns[:2]:
                q_d = quote_ident(date_col)
                non_empty = f"{q_d} IS NOT NULL AND {q_d} != ''"
                d_where = f"{where_sql} AND {non_empty}" if where_sql else f"WHERE {non_empty}"
                d_sql = f"SELECT MIN({q_d}), MAX({q_d}) FROM {q_table} {d_where}"
                executed_sql.append(d_sql)
                bounds = execute_validated_sql(conn, catalog, d_sql, params)[0]
                if bounds and (bounds[0] or bounds[1]):
                    lines.append(f"- {date_col} range: {bounds[0]} to {bounds[1]}")

            for dist_col in ("sentiment_label", "language", "districts", "aspects", "publisher"):
                if table.get_column(dist_col) is None:
                    continue
                items, dist_sql = count_column_distribution(
                    conn,
                    catalog,
                    table,
                    dist_col,
                    where_sql=where_sql,
                    params=params,
                    order="desc",
                    limit=15,
                )
                if dist_sql:
                    executed_sql.append(dist_sql)
                if items:
                    col_profile = table.get_column(dist_col)
                    total_distinct = col_profile.distinct_count if (not where_sql and col_profile) else len(items)
                    preview = ", ".join(f"{name}: {cnt}" for name, cnt in items[:10])
                    lines.append(f"- {dist_col} (distinct={total_distinct}): {preview}")

        return (
            RetrievedRecord(
                content="\n".join(lines),
                source=f"sqlite:{catalog.database_name}.{table.name}._aggregates",
                metadata={
                    "source_type": "database_aggregate",
                    "database": catalog.database_name,
                    "table": table.name,
                    "matched_rows": matched_count,
                    "filters": filter_descriptions,
                    "sql_queries": executed_sql,
                },
                score=0.99,
            ),
            executed_sql,
        )

    def _execute_distinct_query(
        self,
        conn: sqlite3.Connection,
        catalog: SchemaCatalog,
        table: TableProfile,
        column_name: str,
        where_sql: str,
        params: list[Any],
    ) -> RetrievedRecord | None:
        items, sql = count_column_distribution(
            conn,
            catalog,
            table,
            column_name,
            where_sql=where_sql,
            params=params,
            order="desc",
            limit=None,
        )
        if not sql:
            return None
        lines = [
            f"Exact distinct values for '{column_name}' in table '{table.name}': total_distinct={len(items)}"
        ]
        if items:
            lines.append(
                "Breakdown (by article count): "
                + ", ".join(f"{val}: {cnt}" for val, cnt in items[:25])
            )
            if len(items) > 25:
                lines.append(f"... (+{len(items) - 25} more distinct values)")
        return RetrievedRecord(
            content="\n".join(lines),
            source=f"sqlite:{catalog.database_name}.{table.name}._distinct_{column_name}",
            metadata={
                "source_type": "database_distinct",
                "database": catalog.database_name,
                "table": table.name,
                "column": column_name,
                "distinct_count": len(items),
                "sql_queries": [sql],
            },
            score=1.0,
        )

    def _execute_ranking_query(
        self,
        conn: sqlite3.Connection,
        catalog: SchemaCatalog,
        table: TableProfile,
        query: ProcessedQuery,
        where_sql: str,
        params: list[Any],
        filter_descriptions: list[str],
        limit: int,
    ) -> list[RetrievedRecord]:
        ranking = query.ranking or {"order": "desc", "limit": 5, "metric": "article_count"}
        order = str(ranking.get("order", "desc")).lower()
        top_n = max(1, min(20, int(ranking.get("limit", 5))))
        metric = str(ranking.get("metric", "article_count"))
        target_col = query.group_by or ranking.get("target")
        filter_note = f" (filters: {', '.join(filter_descriptions)})" if filter_descriptions else ""

        records: list[RetrievedRecord] = []
        if target_col and (target_col == "month" or table.get_column(target_col) is not None):
            items, sql = count_column_distribution(
                conn,
                catalog,
                table,
                target_col,
                where_sql=where_sql,
                params=params,
                order=order,
                limit=top_n,
            )
            direction_label = "lowest/smallest" if order == "asc" else "highest/top"
            lines = [
                f"Ranking top {top_n} ({direction_label}) '{target_col}' by article count in '{table.name}'{filter_note}:"
            ]
            for idx, (val, cnt) in enumerate(items, start=1):
                lines.append(f"{idx}. {val}: {cnt} articles")
            if query.resolved_from_context or "largest" in (query.canonical_text or ""):
                lines.append(
                    "Note: This dataset stores news articles rather than geographical area or population; "
                    "ranking is computed by exact article count."
                )
            records.append(
                RetrievedRecord(
                    content="\n".join(lines),
                    source=f"sqlite:{catalog.database_name}.{table.name}._ranking",
                    metadata={
                        "source_type": "database_ranking",
                        "database": catalog.database_name,
                        "table": table.name,
                        "group_by": target_col,
                        "order": order,
                        "limit": top_n,
                        "filters": filter_descriptions,
                        "sql_queries": [sql],
                    },
                    score=1.0,
                )
            )
            # Include total distinct breakdown for the ranked dimension so multi-part
            # questions ("how many X and which is highest?") can answer both accurately.
            if limit > 1 and not query.filters.get(target_col):
                dist_rec = self._execute_distinct_query(
                    conn, catalog, table, target_col, where_sql, params
                )
                if dist_rec is not None:
                    records.append(dist_rec)

            # Attach supporting articles for top ranked items so aggregate/ranking answers
            # carry verifiable article provenance alongside the count summary.
            if items and len(records) < limit and table.get_column(target_col):
                for top_val, _cnt in items[: min(3, len(items))]:
                    if len(records) >= limit:
                        break
                    row_query = ProcessedQuery(
                        original_text=query.original_text,
                        normalized_text=query.normalized_text,
                        intent=QueryIntent.LOOKUP,
                        filters={**query.filters, target_col: [top_val]},
                    )
                    row_where, row_params, _ = build_filter_where_clause(table, row_query)
                    sample_recs = self._fetch_ranked_rows(
                        conn,
                        catalog,
                        table,
                        row_where,
                        row_params,
                        (),
                        max_rows=min(2, limit - len(records)),
                    )
                    records.extend(sample_recs)
            return records[:limit]

        # Numeric row ranking (e.g. longest articles by word_count or sentiment_score)
        metric_col = metric if table.get_column(metric) else "word_count"
        if table.get_column(metric_col) is not None:
            dir_kw = "ASC" if order == "asc" else "DESC"
            q_table = quote_ident(table.name)
            q_metric = quote_ident(metric_col)
            sql = f"SELECT * FROM {q_table} {where_sql} ORDER BY {q_metric} {dir_kw} LIMIT ?"
            rows = execute_validated_sql(conn, catalog, sql, [*params, min(top_n, limit)])
            for idx, row in enumerate(rows, start=1):
                row_dict = dict(row)
                records.append(
                    RetrievedRecord(
                        content=f"Rank #{idx} by {metric_col} ({row_dict.get(metric_col)}):\n{_format_row(row_dict)}",
                        source=f"sqlite:{catalog.database_name}.{table.name}",
                        metadata=_build_article_metadata(catalog, table, row_dict, sql),
                        score=round(1.0 - idx * 0.02, 3),
                    )
                )
        return records

    def _execute_comparison_query(
        self,
        conn: sqlite3.Connection,
        catalog: SchemaCatalog,
        table: TableProfile,
        query: ProcessedQuery,
        limit: int,
    ) -> list[RetrievedRecord]:
        # Determine which column holds comparison targets
        target_col = "districts"
        targets = list(query.comparison_targets)
        for col_name in ("districts", "publisher", "aspects", "sentiment_label", "language"):
            vals = query.entities.get(col_name, [])
            if len(vals) >= 2:
                target_col = col_name
                targets = vals[:4]
                break

        if len(targets) < 2:
            return []

        q_table = quote_ident(table.name)
        executed_sql: list[str] = []
        lines = [f"Side-by-side SQL comparison in '{table.name}' across {target_col} ({', '.join(targets)}):"]
        sample_rows: list[RetrievedRecord] = []

        for target in targets:
            sub_filters = {k: v for k, v in query.filters.items() if k != target_col}
            sub_filters[target_col] = [target]
            sub_query = ProcessedQuery(
                original_text=query.original_text,
                normalized_text=query.normalized_text,
                intent=QueryIntent.AGGREGATION,
                filters=sub_filters,
                time_range=query.time_range,
            )
            sub_where, sub_params, _ = build_filter_where_clause(table, sub_query)
            agg_sql = (
                f"SELECT COUNT(*), ROUND(AVG(word_count), 2), ROUND(AVG(sentiment_score), 4), "
                f"MIN(published_at), MAX(published_at) FROM {q_table} {sub_where}"
            )
            executed_sql.append(agg_sql)
            cnt, avg_wc, avg_sent, min_pub, max_pub = execute_validated_sql(
                conn, catalog, agg_sql, sub_params
            )[0]

            sent_items, sent_sql = count_column_distribution(
                conn, catalog, table, "sentiment_label", where_sql=sub_where, params=sub_params
            )
            if sent_sql:
                executed_sql.append(sent_sql)
            sent_text = ", ".join(f"{s}: {c}" for s, c in sent_items) if sent_items else "none"

            top_aspects: list[tuple[str, int]] = []
            if target_col != "aspects" and table.get_column("aspects"):
                top_aspects, asp_sql = count_column_distribution(
                    conn, catalog, table, "aspects", where_sql=sub_where, params=sub_params, limit=3
                )
                if asp_sql:
                    executed_sql.append(asp_sql)
            asp_text = ", ".join(f"{a}: {c}" for a, c in top_aspects) if top_aspects else "none"

            lines.append(
                f"- {target}: total_articles={cnt}, avg_word_count={avg_wc}, "
                f"avg_sentiment_score={avg_sent}, sentiment_breakdown=[{sent_text}], "
                f"top_aspects=[{asp_text}], date_range=[{min_pub}..{max_pub}]"
            )
            if limit > len(sample_rows) + 1:
                sample_recs = self._fetch_ranked_rows(
                    conn, catalog, table, sub_where, sub_params, (), max_rows=2
                )
                sample_rows.extend(sample_recs)

        cmp_rec = RetrievedRecord(
            content="\n".join(lines),
            source=f"sqlite:{catalog.database_name}.{table.name}._comparison",
            metadata={
                "source_type": "database_comparison",
                "database": catalog.database_name,
                "table": table.name,
                "comparison_column": target_col,
                "targets": targets,
                "sql_queries": executed_sql,
            },
            score=1.0,
        )
        return [cmp_rec, *sample_rows][:limit]

    def _fetch_ranked_rows(
        self,
        conn: sqlite3.Connection,
        catalog: SchemaCatalog,
        table: TableProfile,
        where_sql: str,
        params: list[Any],
        search_terms: tuple[str, ...],
        *,
        max_rows: int,
    ) -> list[RetrievedRecord]:
        if max_rows <= 0:
            return []

        q_table = quote_ident(table.name)
        q_order = "rowid" if table.order_column == "rowid" else quote_ident(table.order_column)
        searchable = [
            c.name
            for c in table.columns
            if c.is_text and c.name.lower() not in {"id", "canonical_url", "image_url"}
        ]
        effective_terms = [t for t in search_terms if not t.isdigit()] or list(search_terms)

        if not effective_terms or not searchable:
            sql = f"SELECT * FROM {q_table} {where_sql} ORDER BY {q_order} DESC LIMIT ?".strip()
            rows = execute_validated_sql(conn, catalog, sql, [*params, max_rows])
            return [
                RetrievedRecord(
                    content=f"Table '{table.name}' row:\n{_format_row(row_dict)}",
                    source=f"sqlite:{catalog.database_name}.{table.name}",
                    metadata=_build_article_metadata(catalog, table, row_dict, sql),
                    score=0.65,
                )
                for row_dict in (dict(row) for row in rows)
            ]

        term_clauses: list[str] = []
        score_cases: list[str] = []
        score_params: list[Any] = []
        term_where_params: list[Any] = []
        for term in effective_terms:
            like_pat = f"%{term}%"
            per_col = " OR ".join(
                f"LOWER(CAST({quote_ident(c)} AS TEXT)) LIKE ?" for c in searchable
            )
            clause = f"({per_col})"
            term_clauses.append(clause)
            score_cases.append(f"(CASE WHEN {clause} THEN 1 ELSE 0 END)")
            score_params.extend([like_pat] * len(searchable))
            term_where_params.extend([like_pat] * len(searchable))

        match_expr = " + ".join(score_cases)
        term_where = "(" + " OR ".join(term_clauses) + ")"
        full_where = f"{where_sql} AND {term_where}" if where_sql else f"WHERE {term_where}"
        sql = (
            f"SELECT *, ({match_expr}) AS _match_cnt "
            f"FROM {q_table} {full_where} "
            f"ORDER BY _match_cnt DESC, {q_order} DESC LIMIT 40"
        )
        candidate_rows = execute_validated_sql(
            conn, catalog, sql, [*score_params, *params, *term_where_params]
        )

        min_required_terms = (
            1
            if where_sql or len(effective_terms) <= 2
            else max(2, (len(effective_terms) + 1) // 2)
        )

        scored_rows: list[tuple[float, str, dict[str, Any]]] = []
        for row in candidate_rows:
            row_dict = {k: v for k, v in dict(row).items() if k != "_match_cnt"}
            matched_terms = 0
            weight_score = 0.0
            for term in effective_terms:
                term_hit = False
                for col_name, val in row_dict.items():
                    if val is None or col_name in {"id", "canonical_url", "image_url"}:
                        continue
                    if term in str(val).lower():
                        term_hit = True
                        weight_score += _TEXT_PRIORITY_WEIGHTS.get(col_name, 1.0)
                if term_hit:
                    matched_terms += 1
            if matched_terms < min_required_terms:
                continue
            order_val = str(row_dict.get(table.order_column) or "")
            total_score = round(min(0.95, 0.4 + 0.12 * matched_terms + 0.02 * weight_score), 3)
            scored_rows.append((total_score, order_val, row_dict))

        scored_rows.sort(key=lambda item: (-item[0], item[1]), reverse=False)
        return [
            RetrievedRecord(
                content=f"Table '{table.name}' row:\n{_format_row(row_dict)}",
                source=f"sqlite:{catalog.database_name}.{table.name}",
                metadata=_build_article_metadata(catalog, table, row_dict, sql),
                score=score,
            )
            for score, _ord, row_dict in scored_rows[:max_rows]
        ]

    def _fetch_records_sync(
        self, conn: sqlite3.Connection, query: ProcessedQuery, limit: int
    ) -> list[RetrievedRecord]:
        catalog = self._get_catalog(conn)
        table = catalog.primary_table()
        if table is None:
            return []

        where_sql, params, filter_descriptions = build_filter_where_clause(table, query)

        # 1. Unavailable / Out-of-schema metric handling
        if query.intent == QueryIntent.UNAVAILABLE or query.unavailable_fields:
            missing = ", ".join(query.unavailable_fields) or "requested metric"
            gap_lines = [
                f"Schema Availability Notice for '{catalog.database_name}':",
                f"- Requested metric/field(s) NOT available in this database: {missing}.",
                f"- Table '{table.name}' contains news article records ({table.row_count} rows) with columns: {', '.join(table.column_names)}.",
            ]
            recs: list[RetrievedRecord] = [
                RetrievedRecord(
                    content="\n".join(gap_lines),
                    source=f"sqlite:{catalog.database_name}._schema_gap",
                    metadata={
                        "source_type": "database_unavailable_notice",
                        "database": catalog.database_name,
                        "table": table.name,
                        "unavailable_fields": list(query.unavailable_fields),
                    },
                    score=1.0,
                ),
                self._build_schema_record(catalog),
            ]
            if where_sql and limit > 2:
                summary_rec, _ = self._query_filtered_summary(
                    conn, catalog, table, where_sql, params, filter_descriptions
                )
                recs.append(summary_rec)
            return recs[:limit]

        # 2. Comparison queries
        if query.intent == QueryIntent.COMPARISON:
            cmp_recs = self._execute_comparison_query(conn, catalog, table, query, limit)
            if cmp_recs:
                return cmp_recs

        # 3. Ranking queries (top N / highest / lowest)
        if query.intent == QueryIntent.RANKING:
            rank_recs = self._execute_ranking_query(
                conn, catalog, table, query, where_sql, params, filter_descriptions, limit
            )
            if rank_recs:
                return rank_recs

        # 4. Aggregation queries (distinct counts, filtered counts, averages, breakdowns)
        if query.intent == QueryIntent.AGGREGATION or query.requires_aggregation:
            recs = []
            if query.aggregation == "distinct_count" and query.group_by:
                dist_rec = self._execute_distinct_query(
                    conn, catalog, table, query.group_by, where_sql, params
                )
                if dist_rec is not None:
                    recs.append(dist_rec)
            agg_rec, _ = self._query_filtered_summary(
                conn, catalog, table, where_sql, params, filter_descriptions
            )
            recs.append(agg_rec)
            recs.append(self._build_schema_record(catalog))
            if len(recs) < limit:
                recs.extend(
                    self._fetch_ranked_rows(
                        conn,
                        catalog,
                        table,
                        where_sql,
                        params,
                        query.search_terms,
                        max_rows=limit - len(recs),
                    )
                )
            return recs[:limit]

        # 5. Lookup / Exploratory queries
        keywords_lower = {kw.lower() for kw in query.keywords}
        mentions_schema_or_list = (
            bool(keywords_lower & _SCHEMA_OVERVIEW_WORDS)
            or table.name.lower() in keywords_lower
            or bool(query.group_by and not query.search_terms)
            or query.asks_about_sources
            or query.asks_technical_details
        )

        recs = []
        if query.asks_about_sources or query.asks_technical_details:
            recs.append(self._build_schema_record(catalog))

        if query.group_by and not query.search_terms and not query.filters.get(query.group_by):
            # e.g., "UK ke districts batao" -> list all 13 districts!
            dist_rec = self._execute_distinct_query(
                conn, catalog, table, query.group_by, where_sql, params
            )
            if dist_rec is not None:
                recs.append(dist_rec)

        if where_sql or mentions_schema_or_list:
            agg_rec, _ = self._query_filtered_summary(
                conn, catalog, table, where_sql, params, filter_descriptions
            )
            recs.append(agg_rec)
            if (
                keywords_lower & {"table", "tables", "column", "columns", "schema", "database"}
                and not (query.asks_about_sources or query.asks_technical_details)
            ):
                recs.append(self._build_schema_record(catalog))

        remaining = max(0, limit - len(recs))
        row_search_terms = () if (query.asks_about_sources and not query.entities) else query.search_terms
        if remaining > 0 and (where_sql or row_search_terms or mentions_schema_or_list):
            row_recs = self._fetch_ranked_rows(
                conn,
                catalog,
                table,
                where_sql,
                params,
                row_search_terms,
                max_rows=remaining,
            )
            recs.extend(row_recs)

        return recs[:limit]

    async def fetch_records(self, query: ProcessedQuery, limit: int = 5) -> list[RetrievedRecord]:
        """Fetch grounded read-only records and SQL aggregates from SQLite."""
        if not self.is_ready():
            raise DatabaseUnavailableError(
                "SQLite repository cannot fetch records because no database is connected."
            )
        safe_limit = max(1, min(limit, 20))
        try:
            records = await asyncio.to_thread(
                self._connector.execute_read_only,
                lambda conn: self._fetch_records_sync(conn, query, safe_limit),
            )
        except DatabaseUnavailableError:
            raise
        except RetrievalError:
            raise
        except sqlite3.Error as exc:
            logger.error(
                "SQLite query execution failed: %s",
                mask_secrets(str(exc)),
                extra={"event_name": "sqlite_retrieval_error"},
            )
            raise RetrievalError("Failed to retrieve records from SQLite.") from exc

        logger.info(
            "SQLite repository fetched records.",
            extra={
                "event_name": "sqlite_records_fetched",
                "event_details": {
                    "record_count": len(records),
                    "limit": safe_limit,
                    "intent": query.intent.value,
                },
            },
        )
        return records

    async def fetch_source_metadata(self) -> SourceMetadata:
        """Return non-sensitive schema and row count summary from SQLite."""
        if not self.is_ready():
            info = self._connector.describe_source()
            return SourceMetadata(
                configured=bool(info.get("configured", False)),
                source_type="sqlite",
                summary=str(info.get("details", "SQLite is not connected.")),
            )
        try:
            catalog = await asyncio.to_thread(
                self._connector.execute_read_only,
                self._get_catalog,
            )
        except sqlite3.Error as exc:
            raise RetrievalError("Failed to inspect SQLite schema metadata.") from exc

        return SourceMetadata(
            configured=True,
            source_type="sqlite",
            summary=(
                f"Connected to SQLite '{catalog.database_name}' "
                f"({len(catalog.tables)} tables)."
            ),
            details={
                "database": catalog.database_name,
                "tables": {tbl.name: tbl.row_count for tbl in catalog.tables},
            },
        )
