"""Dynamic, read-only schema catalog models discovered from live databases."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ColumnProfile:
    """Profile metadata for a single table column discovered at runtime."""

    name: str
    data_type: str
    is_primary_key: bool = False
    is_numeric: bool = False
    is_text: bool = False
    is_date_like: bool = False
    is_multi_value: bool = False
    delimiter: str | None = None
    distinct_values: tuple[str, ...] = field(default_factory=tuple)
    distinct_count: int = 0
    min_value: str | float | int | None = None
    max_value: str | float | int | None = None


@dataclass(frozen=True)
class TableProfile:
    """Profile metadata for a database table or view."""

    name: str
    object_type: str
    row_count: int
    columns: tuple[ColumnProfile, ...] = field(default_factory=tuple)
    order_column: str = "rowid"

    @property
    def column_names(self) -> tuple[str, ...]:
        """Return all column names in schema order."""
        return tuple(col.name for col in self.columns)

    @property
    def text_columns(self) -> tuple[str, ...]:
        """Return text-compatible column names."""
        return tuple(col.name for col in self.columns if col.is_text)

    @property
    def numeric_columns(self) -> tuple[str, ...]:
        """Return numeric column names."""
        return tuple(col.name for col in self.columns if col.is_numeric)

    @property
    def date_columns(self) -> tuple[str, ...]:
        """Return date/timestamp-like column names."""
        return tuple(col.name for col in self.columns if col.is_date_like)

    def get_column(self, name: str) -> ColumnProfile | None:
        """Lookup a column profile case-insensitively."""
        target = name.lower()
        for col in self.columns:
            if col.name.lower() == target:
                return col
        return None


@dataclass(frozen=True)
class SchemaCatalog:
    """Live database schema and categorical value catalog (no hardcoded schema)."""

    database_name: str
    source_type: str
    tables: tuple[TableProfile, ...] = field(default_factory=tuple)

    def all_table_names(self) -> set[str]:
        """Return lowercase table names for SQL validation."""
        return {table.name.lower() for table in self.tables}

    def get_table(self, name: str) -> TableProfile | None:
        """Lookup a table profile case-insensitively."""
        target = name.lower()
        for table in self.tables:
            if table.name.lower() == target:
                return table
        return None

    def primary_table(self) -> TableProfile | None:
        """Return the largest populated table or first table."""
        if not self.tables:
            return None
        return max(self.tables, key=lambda tbl: tbl.row_count)

    def to_summary_text(self) -> str:
        """Render a concise schema summary suitable for NLU prompts or diagnostics."""
        lines = [f"Database: {self.database_name} ({self.source_type})"]
        for table in self.tables:
            col_parts: list[str] = []
            for col in table.columns:
                extra = ""
                if col.distinct_values and len(col.distinct_values) <= 15:
                    extra = f" values={list(col.distinct_values)}"
                elif col.is_date_like and col.min_value and col.max_value:
                    extra = f" range=[{col.min_value}..{col.max_value}]"
                col_parts.append(f"{col.name}:{col.data_type}{extra}")
            lines.append(
                f"Table '{table.name}' ({table.row_count} rows): " + ", ".join(col_parts)
            )
        return "\n".join(lines)
