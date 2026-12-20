from __future__ import annotations

import asyncio
import logging
import re
from datetime import date, datetime, time
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from uuid import UUID

from langchain_core.tools import tool

from the_last_query.agent.sql_validator import ALLOWED_SCHEMA, validate_sql
from the_last_query.agent.table_config import (
    get_hidden_fields,
    is_table_allowed,
    load_table_config,
)
from the_last_query.agent.table_config import search_allowed_tables as search_allowed_table_names
from the_last_query.deadline import raise_if_expired, remaining_or_none
from the_last_query.llm.errors import LLMTimeoutError

if TYPE_CHECKING:
    from langchain_core.tools.base import BaseTool

logger = logging.getLogger(__name__)

MAX_CELL_STRING_LENGTH = 500
MAX_BYTES_LENGTH = 500
SAFE_TABLE_IDENTIFIER_PATTERN = re.compile(r"^[a-z_][a-z0-9_]*$", re.IGNORECASE)
_MAX_TABLE_NAME_PARTS = 2


def _to_json_safe(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, Decimal):
        return str(value)

    if isinstance(value, (datetime, date, time)):
        return value.isoformat()

    if isinstance(value, UUID):
        return str(value)

    if isinstance(value, bytes):
        decoded = value[:MAX_BYTES_LENGTH].decode("utf-8", errors="replace")
        if len(value) > MAX_BYTES_LENGTH:
            return f"{decoded}...[truncated]"
        return decoded

    if isinstance(value, str):
        if len(value) > MAX_CELL_STRING_LENGTH:
            return f"{value[:MAX_CELL_STRING_LENGTH]}...[truncated]"
        return value

    if isinstance(value, (list, tuple)):
        return [_to_json_safe(item) for item in value]

    return value


async def _await_tool_deadline(awaitable: Any) -> Any:
    remaining = remaining_or_none()
    if remaining is None:
        return await awaitable
    try:
        return await asyncio.wait_for(awaitable, timeout=remaining)
    except TimeoutError as exc:
        raise LLMTimeoutError("LLM request timed out") from exc


def _attribute_type_name(attribute: Any) -> str | None:
    type_info = getattr(attribute, "type", None)
    name = getattr(type_info, "name", None)
    if isinstance(name, str) and name:
        return name
    return None


def _normalize_identifier(value: str | None) -> str | None:
    if not value:
        return None

    return value.strip().strip('"').replace('""', '"').lower()


def _normalize_requested_table(table: str) -> str | None:
    """Accept a bare table name or public.table_name. Reject anything else."""
    value = table.strip()

    if not value:
        return None

    parts = [part.strip() for part in value.split(".")]

    if len(parts) > _MAX_TABLE_NAME_PARTS:
        return None

    if len(parts) == _MAX_TABLE_NAME_PARTS:
        schema_name = _normalize_identifier(parts[0])
        table_name = _normalize_identifier(parts[1])

        if schema_name != ALLOWED_SCHEMA:
            return None
    else:
        table_name = _normalize_identifier(parts[0])

    if not table_name:
        return None

    if not SAFE_TABLE_IDENTIFIER_PATTERN.fullmatch(table_name):
        return None

    return table_name


def _all_hidden_fields() -> set[str]:
    config = load_table_config()
    return {field.field.lower() for rule in config.values() for field in rule.hidden_fields}


def build_tools(pool: Any, row_cap: int, timeout_seconds: int) -> list[BaseTool]:
    @tool
    async def search_allowed_tables(keywords: list[str]) -> list[str]:
        """Search allowed tables whose names or visible columns contain all keywords.

        Keywords are matched case-insensitively. Hidden columns are ignored.
        Use this when the table name is unclear, or when get_schema skips a name.

        Example: keywords=["ship"] may return shipments.
        """
        allowed = [name for name, rule in load_table_config().items() if rule.allowed]
        columns_by_table: dict[str, list[str]] = {name: [] for name in allowed}

        if allowed:
            try:
                async with pool.acquire() as conn:
                    rows = await conn.fetch(
                        """
                        SELECT table_name, column_name
                        FROM information_schema.columns
                        WHERE table_schema = 'public'
                        AND table_name = ANY($1::text[])
                        """,
                        allowed,
                    )
                for row in rows:
                    table = str(row["table_name"])
                    column = str(row["column_name"])
                    if table not in columns_by_table:
                        continue
                    if column.lower() in get_hidden_fields(table):
                        continue
                    columns_by_table[table].append(column)
            except Exception:
                logger.exception("search_allowed_tables column lookup failed")
                columns_by_table = {}

        matches = search_allowed_table_names(keywords, columns_by_table=columns_by_table or None)
        logger.info(
            "search_allowed_tables: keywords=%s matches=%d",
            keywords,
            len(matches),
        )
        return matches

    @tool
    async def get_schema(tables: list[str]) -> str:
        """Return column definitions for requested allowed tables.

        Invalid, blocked, or non-public table names are skipped.
        """
        allowed: list[str] = []
        skipped_count = 0

        for requested_table in tables:
            table = _normalize_requested_table(requested_table)

            if not table or not is_table_allowed(table):
                skipped_count += 1
                continue

            if table not in allowed:
                allowed.append(table)

        if skipped_count:
            logger.info(
                "get_schema: %d inaccessible or invalid table names requested and skipped",
                skipped_count,
            )

        if not allowed:
            return "All requested tables are inaccessible."

        result = []

        async with pool.acquire() as conn:
            for table in allowed:
                hidden = {field.lower() for field in get_hidden_fields(table)}

                rows = await conn.fetch(
                    """
                    SELECT column_name, data_type, is_nullable
                    FROM information_schema.columns
                    WHERE table_schema = 'public'
                    AND table_name = $1
                    ORDER BY ordinal_position
                    """,
                    table,
                )

                if not rows:
                    result.append(f"-- {table}: not found or no columns")
                    continue

                cols = "\n".join(
                    f"  {row['column_name']} {row['data_type']}{'  nullable' if row['is_nullable'] == 'YES' else ''}"
                    for row in rows
                    if str(row["column_name"]).lower() not in hidden
                )
                result.append(f"-- {table}\n{cols}")

        return "\n\n".join(result)

    @tool
    async def get_foreign_keys(table: str) -> list[dict[str, str]]:
        """Return allowed foreign keys for one table.

        Relationships that use a blocked table or a hidden field are omitted.
        """
        normalized_table = _normalize_requested_table(table)

        if not normalized_table or not is_table_allowed(normalized_table):
            return [{"error": "Requested table is not accessible."}]

        source_hidden_fields = {field.lower() for field in get_hidden_fields(normalized_table)}

        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT
                    kcu.column_name,
                    ccu.table_name AS referenced_table,
                    ccu.column_name AS referenced_column
                FROM information_schema.key_column_usage kcu
                JOIN information_schema.referential_constraints rc
                    ON kcu.constraint_name = rc.constraint_name
                JOIN information_schema.constraint_column_usage ccu
                    ON rc.unique_constraint_name = ccu.constraint_name
                WHERE kcu.table_schema = 'public'
                AND kcu.table_name = $1
                """,
                normalized_table,
            )

        safe_relationships: list[dict[str, str]] = []

        for row in rows:
            source_column = str(row["column_name"]).lower()
            referenced_table = str(row["referenced_table"]).lower()
            referenced_column = str(row["referenced_column"]).lower()

            if source_column in source_hidden_fields:
                continue

            if not is_table_allowed(referenced_table):
                continue

            if referenced_column in get_hidden_fields(referenced_table):
                continue

            safe_relationships.append(
                {
                    "column": str(row["column_name"]),
                    "references_table": str(row["referenced_table"]),
                    "references_column": str(row["referenced_column"]),
                }
            )

        return safe_relationships

    @tool
    async def explain_query(sql: str) -> dict[str, int | bool | str | None]:
        """Run EXPLAIN on a validated read-only query.

        Returns the estimated row count and whether it is within the row cap.
        Call this before run_query. If within_cap is false, rewrite the query.
        """
        raise_if_expired()
        validation = validate_sql(sql)

        if not validation.allowed or not validation.sql:
            return {
                "error": validation.reason,
                "estimated_rows": None,
                "within_cap": False,
            }

        clean_sql = validation.sql

        try:

            async def _explain() -> list[Any]:
                async with pool.acquire() as conn, conn.transaction(readonly=True):
                    await conn.execute("SET LOCAL search_path = public")
                    await conn.execute(f"SET LOCAL statement_timeout = '{timeout_seconds * 1000}'")
                    return await conn.fetch(f"EXPLAIN {clean_sql}")

            rows = await _await_tool_deadline(_explain())
        except LLMTimeoutError:
            raise
        except Exception:
            logger.exception("explain_query failed")
            return {
                "error": "Query could not be planned safely.",
                "estimated_rows": None,
                "within_cap": False,
            }

        plan_lines = [row[0] for row in rows]
        first_line = plan_lines[0] if plan_lines else ""

        estimated_rows = None
        for part in first_line.split():
            if part.startswith("rows="):
                try:
                    estimated_rows = int(part.split("=")[1])
                except ValueError:
                    logger.debug("Failed to parse estimated rows from EXPLAIN output part: %r", part)

        within_cap = estimated_rows is not None and estimated_rows <= row_cap

        logger.info(
            "explain_query: estimated_rows=%s, within_cap=%s",
            estimated_rows,
            within_cap,
        )

        return {
            "estimated_rows": estimated_rows,
            "within_cap": within_cap,
            "error": None,
        }

    @tool
    async def run_query(sql: str) -> dict[str, Any]:
        """Execute a validated read-only SQL query.

        Enforces the row cap and statement timeout. Call explain_query first and
        continue only when within_cap is true.

        Returns rows, row_count, columns, column_types, tables, truncated, and error.
        """
        raise_if_expired()
        validation = validate_sql(sql)

        if not validation.allowed or not validation.sql:
            return {
                "rows": [],
                "row_count": 0,
                "columns": [],
                "column_types": {},
                "tables": list(validation.tables),
                "truncated": False,
                "error": validation.reason,
            }

        clean_sql = validation.sql
        capped_sql = f"SELECT * FROM ({clean_sql}) AS _q LIMIT {row_cap + 1}"

        try:

            async def _run() -> tuple[list[str], dict[str, str | None], list[Any]]:
                async with pool.acquire() as conn, conn.transaction(readonly=True):
                    await conn.execute("SET LOCAL search_path = public")
                    await conn.execute(f"SET LOCAL statement_timeout = '{timeout_seconds * 1000}'")
                    statement = await conn.prepare(capped_sql)
                    attributes = statement.get_attributes()
                    keys = [attribute.name for attribute in attributes]
                    column_types = {attribute.name: _attribute_type_name(attribute) for attribute in attributes}
                    raw_rows = await statement.fetch()
                    return keys, column_types, raw_rows

            keys, column_types, raw_rows = await _await_tool_deadline(_run())
        except LLMTimeoutError:
            raise
        except Exception:
            logger.exception("run_query failed")
            return {
                "rows": [],
                "row_count": 0,
                "columns": [],
                "column_types": {},
                "tables": list(validation.tables),
                "truncated": False,
                "error": "Query could not be executed safely.",
            }

        hidden = _all_hidden_fields()
        visible_keys = [key for key in keys if key.lower() not in hidden]
        visible_types = {key: column_types.get(key) for key in visible_keys if column_types.get(key)}

        visible_rows = [
            {key: _to_json_safe(value) for key, value in zip(keys, row, strict=False) if key in visible_keys}
            for row in raw_rows[:row_cap]
        ]

        truncated = len(raw_rows) > row_cap

        logger.info(
            "run_query: returned %d rows, truncated=%s",
            len(visible_rows),
            truncated,
        )

        return {
            "rows": visible_rows,
            "row_count": len(visible_rows),
            "columns": visible_keys,
            "column_types": visible_types,
            "tables": list(validation.tables),
            "truncated": truncated,
            "error": None,
        }

    return [
        search_allowed_tables,
        get_schema,
        get_foreign_keys,
        explain_query,
        run_query,
    ]
