from collections.abc import Sequence
from pathlib import Path

import pytest

from the_last_query.agent import tools as sql_tools
from the_last_query.agent.sql_validator import SQLValidationResult
from the_last_query.agent.table_config import load_table_config
from the_last_query.config import get_settings

EXAMPLE_POLICY = Path(__file__).resolve().parents[1] / "examples" / "table_access.yaml"


class FakeRecord:
    def __init__(self, values: list[object], keys: list[str] | None = None) -> None:
        self._values = list(values)
        self._keys = keys or []

    def keys(self) -> list[str]:
        return self._keys

    def __iter__(self) -> object:
        return iter(self._values)

    def __getitem__(self, index: int | str) -> object:
        if isinstance(index, str):
            return self._values[self._keys.index(index)]
        return self._values[index]


class FakeAttribute:
    def __init__(self, name: str) -> None:
        self.name = name


class FakeStatement:
    def __init__(self, rows: list[FakeRecord], keys: list[str]) -> None:
        self._rows = rows
        self._keys = keys

    def get_attributes(self) -> list[FakeAttribute]:
        return [FakeAttribute(name) for name in self._keys]

    async def fetch(self) -> list[FakeRecord]:
        return self._rows


class FakeTransaction:
    async def __aenter__(self) -> FakeTransaction:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


class QueryConnection:
    def __init__(self, pool: QueryPool) -> None:
        self.pool = pool

    def transaction(self, readonly: bool = False) -> FakeTransaction:
        self.pool.readonly_flags.append(readonly)
        return FakeTransaction()

    async def execute(self, query: str, *args: object) -> str:
        self.pool.executed_statements.append(query)
        if self.pool.raise_on_execute:
            raise RuntimeError(self.pool.error_message)
        return "OK"

    async def fetch(self, query: str, *args: object) -> list[FakeRecord]:
        self.pool.executed_statements.append(query)
        if self.pool.raise_on_execute:
            raise RuntimeError(self.pool.error_message)

        if query.strip().startswith("EXPLAIN "):
            return [FakeRecord(["Seq Scan on orders (cost=0.00..12.50 rows=2 width=64)"])]

        return []

    async def prepare(self, query: str) -> FakeStatement:
        self.pool.executed_statements.append(query)
        if self.pool.raise_on_execute:
            raise RuntimeError(self.pool.error_message)

        if query.strip().startswith("SELECT * FROM ("):
            keys = ["id", "status", "email"]
            rows = [
                FakeRecord([1, "open", "hidden-email"], keys),
                FakeRecord([2, "shipped", "hidden-email"], keys),
            ]
            return FakeStatement(rows, keys)

        return FakeStatement([], [])


class QueryAcquire:
    def __init__(self, pool: QueryPool) -> None:
        self.pool = pool

    async def __aenter__(self) -> QueryConnection:
        self.pool.connect_count += 1
        return QueryConnection(self.pool)

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


class QueryPool:
    def __init__(self, *, raise_on_execute: bool = False, error_message: str = "raw database error") -> None:
        self.connect_count = 0
        self.executed_statements: list[str] = []
        self.readonly_flags: list[bool] = []
        self.raise_on_execute = raise_on_execute
        self.error_message = error_message

    def acquire(self) -> QueryAcquire:
        return QueryAcquire(self)


class CatalogConnection:
    def __init__(self, pool: CatalogPool) -> None:
        self.pool = pool

    async def fetch(self, query: str, *args: object) -> list[dict[str, str]]:
        table = args[0] if args else None
        if "information_schema.columns" in query:
            if isinstance(table, list):
                self.pool.queries.append(("schema_search", tuple(table)))
                rows: list[dict[str, str]] = []
                for name in table:
                    for row in self.pool.schema_rows_by_table.get(str(name), []):
                        rows.append({"table_name": str(name), "column_name": row["column_name"]})
                return rows
            self.pool.queries.append(("schema", table))
            return self.pool.schema_rows_by_table.get(str(table), [])
        if "information_schema.key_column_usage" in query:
            self.pool.queries.append(("foreign_keys", table))
            return self.pool.fk_rows_by_table.get(str(table), [])
        raise AssertionError(f"Unexpected SQL statement: {query}")


class CatalogAcquire:
    def __init__(self, pool: CatalogPool) -> None:
        self.pool = pool

    async def __aenter__(self) -> CatalogConnection:
        self.pool.connect_count += 1
        return CatalogConnection(self.pool)

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> bool:
        return False


class CatalogPool:
    def __init__(
        self,
        *,
        schema_rows_by_table: dict[str, list[dict[str, str]]] | None = None,
        fk_rows_by_table: dict[str, list[dict[str, str]]] | None = None,
    ) -> None:
        self.connect_count = 0
        self.queries: list[tuple[str, object]] = []
        self.schema_rows_by_table = schema_rows_by_table or {}
        self.fk_rows_by_table = fk_rows_by_table or {}

    def acquire(self) -> CatalogAcquire:
        return CatalogAcquire(self)


def _schema_row(column_name: str, data_type: str = "text", is_nullable: str = "NO") -> dict[str, str]:
    return {
        "column_name": column_name,
        "data_type": data_type,
        "is_nullable": is_nullable,
    }


def _fk_row(column_name: str, referenced_table: str, referenced_column: str) -> dict[str, str]:
    return {
        "column_name": column_name,
        "referenced_table": referenced_table,
        "referenced_column": referenced_column,
    }


def _tool_by_name(tool_list: Sequence[object], name: str) -> object:
    return next(tool for tool in tool_list if getattr(tool, "name", None) == name)


def _build_tool(pool: object, name: str, *, row_cap: int = 2, timeout_seconds: int = 5) -> object:
    tool_list = sql_tools.build_tools(pool=pool, row_cap=row_cap, timeout_seconds=timeout_seconds)  # type: ignore[arg-type]
    return _tool_by_name(tool_list, name)


def _allow_sql(clean_sql: str, tables: tuple[str, ...] = ("orders",)) -> SQLValidationResult:
    return SQLValidationResult(allowed=True, sql=clean_sql, reason="", tables=tables)


def _reject_sql(reason: str = "Query rejected by validator.") -> SQLValidationResult:
    return SQLValidationResult(allowed=False, sql=None, reason=reason, tables=())


async def test_search_allowed_tables_uses_the_example_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TABLE_ACCESS_PATH", str(EXAMPLE_POLICY))
    get_settings.cache_clear()
    load_table_config.cache_clear()
    pool = CatalogPool(
        schema_rows_by_table={
            "orders": [_schema_row("id"), _schema_row("status"), _schema_row("email")],
            "shipments": [_schema_row("id"), _schema_row("order_id")],
        }
    )
    search_allowed_tables = _build_tool(pool, "search_allowed_tables")

    result = await search_allowed_tables.ainvoke({"keywords": ["ship"]})  # type: ignore[attr-defined]

    assert result == ["shipments"]
    assert pool.connect_count == 1


async def test_search_allowed_tables_matches_a_visible_column(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TABLE_ACCESS_PATH", str(EXAMPLE_POLICY))
    get_settings.cache_clear()
    load_table_config.cache_clear()
    pool = CatalogPool(
        schema_rows_by_table={
            "orders": [_schema_row("id"), _schema_row("status"), _schema_row("email")],
            "shipments": [_schema_row("id"), _schema_row("tracking_code")],
        }
    )
    search_allowed_tables = _build_tool(pool, "search_allowed_tables")

    result = await search_allowed_tables.ainvoke({"keywords": ["tracking"]})  # type: ignore[attr-defined]

    assert result == ["shipments"]


async def test_search_allowed_tables_ignores_hidden_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TABLE_ACCESS_PATH", str(EXAMPLE_POLICY))
    get_settings.cache_clear()
    load_table_config.cache_clear()
    pool = CatalogPool(
        schema_rows_by_table={
            "orders": [_schema_row("id"), _schema_row("status"), _schema_row("email")],
            "shipments": [_schema_row("id"), _schema_row("order_id")],
        }
    )
    search_allowed_tables = _build_tool(pool, "search_allowed_tables")

    result = await search_allowed_tables.ainvoke({"keywords": ["email"]})  # type: ignore[attr-defined]

    assert result == []


async def test_get_schema_returns_inaccessible_when_no_requested_tables_are_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = CatalogPool()
    monkeypatch.setattr(sql_tools, "is_table_allowed", lambda table_name: False)
    get_schema = _build_tool(pool, "get_schema")

    result = await get_schema.ainvoke(  # type: ignore[attr-defined]
        {
            "tables": [
                "audit_log",
                "private.orders",
                "orders; DROP TABLE shipments",
            ]
        }
    )

    assert result == "All requested tables are inaccessible."
    assert pool.connect_count == 0
    assert pool.queries == []


async def test_get_schema_skips_invalid_tables_and_hidden_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = CatalogPool(
        schema_rows_by_table={
            "orders": [
                _schema_row("id", "uuid"),
                _schema_row("status", "text"),
                _schema_row("email", "text"),
                _schema_row("created_at", "timestamp", "YES"),
            ],
            "shipments": [
                _schema_row("id", "uuid"),
                _schema_row("status", "text"),
                _schema_row("private_ref", "text"),
            ],
        }
    )
    allowed_tables = {"orders", "shipments"}
    hidden_fields_by_table = {
        "orders": {"email"},
        "shipments": {"private_ref"},
    }
    monkeypatch.setattr(sql_tools, "is_table_allowed", lambda table_name: table_name in allowed_tables)
    monkeypatch.setattr(
        sql_tools,
        "get_hidden_fields",
        lambda table_name: hidden_fields_by_table.get(table_name, set()),
    )
    get_schema = _build_tool(pool, "get_schema")

    result = await get_schema.ainvoke(  # type: ignore[attr-defined]
        {
            "tables": [
                "orders",
                "public.orders",
                '"public"."shipments"',
                "private.orders",
                "other_database.public.orders",
                "audit_log",
                "orders; DROP TABLE shipments",
            ]
        }
    )

    assert "-- orders" in result
    assert "id uuid" in result
    assert "status text" in result
    assert "created_at timestamp  nullable" in result
    assert "-- shipments" in result
    assert "email" not in result
    assert "private_ref" not in result
    assert "audit_log" not in result
    assert "private" not in result
    assert "other_database" not in result
    assert "DROP TABLE" not in result
    assert pool.queries == [("schema", "orders"), ("schema", "shipments")]


async def test_get_schema_deduplicates_requested_allowed_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = CatalogPool(schema_rows_by_table={"orders": [_schema_row("id", "uuid")]})
    monkeypatch.setattr(sql_tools, "is_table_allowed", lambda table_name: table_name == "orders")
    monkeypatch.setattr(sql_tools, "get_hidden_fields", lambda table_name: set())
    get_schema = _build_tool(pool, "get_schema")

    result = await get_schema.ainvoke(  # type: ignore[attr-defined]
        {"tables": ["orders", "public.orders", '"public"."orders"']}
    )

    assert result.count("-- orders") == 1
    assert pool.queries == [("schema", "orders")]


async def test_get_foreign_keys_rejects_blocked_table_before_db_access(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = CatalogPool()
    monkeypatch.setattr(sql_tools, "is_table_allowed", lambda table_name: False)
    get_foreign_keys = _build_tool(pool, "get_foreign_keys")

    result = await get_foreign_keys.ainvoke({"table": "audit_log"})  # type: ignore[attr-defined]

    assert result == [{"error": "Requested table is not accessible."}]
    assert pool.connect_count == 0


async def test_get_foreign_keys_rejects_malformed_table_before_db_access(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = CatalogPool()
    monkeypatch.setattr(sql_tools, "is_table_allowed", lambda table_name: table_name == "orders")
    get_foreign_keys = _build_tool(pool, "get_foreign_keys")

    for table in ["private.orders", "other_database.public.orders", "orders; DROP TABLE shipments"]:
        result = await get_foreign_keys.ainvoke({"table": table})  # type: ignore[attr-defined]
        assert result == [{"error": "Requested table is not accessible."}]

    assert pool.connect_count == 0


async def test_get_foreign_keys_filters_blocked_tables_and_hidden_relationships(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = CatalogPool(
        fk_rows_by_table={
            "orders": [
                _fk_row("shipment_id", "shipments", "id"),
                _fk_row("email", "shipments", "id"),
                _fk_row("audit_log_id", "audit_log", "id"),
                _fk_row("account_id", "accounts", "token"),
            ]
        }
    )
    allowed_tables = {"orders", "shipments", "accounts"}
    hidden_fields_by_table = {
        "orders": {"email"},
        "shipments": set[str](),
        "accounts": {"token"},
    }
    monkeypatch.setattr(sql_tools, "is_table_allowed", lambda table_name: table_name in allowed_tables)
    monkeypatch.setattr(
        sql_tools,
        "get_hidden_fields",
        lambda table_name: hidden_fields_by_table.get(table_name, set()),
    )
    get_foreign_keys = _build_tool(pool, "get_foreign_keys")

    result = await get_foreign_keys.ainvoke({"table": '"public"."orders"'})  # type: ignore[attr-defined]

    assert result == [{"column": "shipment_id", "references_table": "shipments", "references_column": "id"}]
    serialized = str(result)
    assert "email" not in serialized
    assert "audit_log" not in serialized
    assert "token" not in serialized
    assert pool.queries == [("foreign_keys", "orders")]


async def test_run_query_rejects_invalid_sql_before_db_access(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = QueryPool()
    monkeypatch.setattr(sql_tools, "validate_sql", lambda sql: _reject_sql("Query references a restricted field."))
    run_query = _build_tool(pool, "run_query")

    result = await run_query.ainvoke({"sql": "SELECT email FROM orders"})  # type: ignore[attr-defined]

    assert result["error"] == "Query references a restricted field."
    assert result["rows"] == []
    assert pool.connect_count == 0
    assert pool.executed_statements == []


async def test_explain_query_rejects_invalid_sql_before_db_access(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = QueryPool()
    monkeypatch.setattr(sql_tools, "validate_sql", lambda sql: _reject_sql("SELECT * is not allowed."))
    explain_query = _build_tool(pool, "explain_query")

    result = await explain_query.ainvoke({"sql": "SELECT * FROM orders"})  # type: ignore[attr-defined]

    assert result == {"error": "SELECT * is not allowed.", "estimated_rows": None, "within_cap": False}
    assert pool.connect_count == 0


async def test_run_query_uses_validated_sql_and_drops_hidden_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = QueryPool()
    monkeypatch.setattr(sql_tools, "validate_sql", lambda sql: _allow_sql("SELECT id, status FROM orders"))
    monkeypatch.setattr(sql_tools, "_all_hidden_fields", lambda: {"email"})
    run_query = _build_tool(pool, "run_query", row_cap=2)

    result = await run_query.ainvoke({"sql": "  SELECT id, status FROM orders;  "})  # type: ignore[attr-defined]

    executed_sql = "\n".join(pool.executed_statements)
    assert pool.readonly_flags == [True]
    assert "SET LOCAL search_path = public" in executed_sql
    assert "SET LOCAL statement_timeout = '5000'" in executed_sql
    assert "SELECT * FROM (SELECT id, status FROM orders) AS _q LIMIT 3" in executed_sql
    assert result["error"] is None
    assert result["columns"] == ["id", "status"]
    assert result["tables"] == ["orders"]
    assert result["rows"] == [{"id": 1, "status": "open"}, {"id": 2, "status": "shipped"}]
    assert "email" not in str(result["rows"])


async def test_explain_query_returns_row_estimate_without_the_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = QueryPool()
    monkeypatch.setattr(sql_tools, "validate_sql", lambda sql: _allow_sql("SELECT id FROM orders"))
    explain_query = _build_tool(pool, "explain_query", row_cap=10)

    result = await explain_query.ainvoke({"sql": "  SELECT id FROM orders;  "})  # type: ignore[attr-defined]

    executed_sql = "\n".join(pool.executed_statements)
    assert "EXPLAIN SELECT id FROM orders" in executed_sql
    assert result == {"estimated_rows": 2, "within_cap": True, "error": None}
    serialized = str(result)
    assert "Seq Scan" not in serialized
    assert "cost=" not in serialized


async def test_run_query_returns_generic_error_when_execution_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = QueryPool(raise_on_execute=True, error_message="syntax error near SELECT email FROM orders")
    monkeypatch.setattr(sql_tools, "validate_sql", lambda sql: _allow_sql("SELECT id FROM orders"))
    run_query = _build_tool(pool, "run_query")

    result = await run_query.ainvoke({"sql": "SELECT id FROM orders"})  # type: ignore[attr-defined]

    assert result["error"] == "Query could not be executed safely."
    assert "SELECT" not in result["error"]
    assert "email" not in result["error"]
    assert "orders" not in result["error"]


async def test_explain_query_returns_generic_error_when_planning_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = QueryPool(raise_on_execute=True, error_message="planning failed for SELECT email FROM orders")
    monkeypatch.setattr(sql_tools, "validate_sql", lambda sql: _allow_sql("SELECT id FROM orders"))
    explain_query = _build_tool(pool, "explain_query")

    result = await explain_query.ainvoke({"sql": "SELECT id FROM orders"})  # type: ignore[attr-defined]

    assert result == {"error": "Query could not be planned safely.", "estimated_rows": None, "within_cap": False}
    assert "email" not in result["error"]


async def test_run_query_enforces_row_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    class CappedConnection(QueryConnection):
        async def prepare(self, query: str) -> FakeStatement:
            self.pool.executed_statements.append(query)
            keys = ["id", "status"]
            rows = [
                FakeRecord([1, "open"], keys),
                FakeRecord([2, "shipped"], keys),
                FakeRecord([3, "cancelled"], keys),
            ]
            return FakeStatement(rows, keys)

    class CappedAcquire(QueryAcquire):
        async def __aenter__(self) -> CappedConnection:
            self.pool.connect_count += 1
            return CappedConnection(self.pool)

    class CappedPool(QueryPool):
        def acquire(self) -> CappedAcquire:
            return CappedAcquire(self)

    pool = CappedPool()
    monkeypatch.setattr(sql_tools, "validate_sql", lambda sql: _allow_sql("SELECT id, status FROM orders"))
    monkeypatch.setattr(sql_tools, "_all_hidden_fields", set)
    run_query = _build_tool(pool, "run_query", row_cap=2)

    result = await run_query.ainvoke({"sql": "SELECT id, status FROM orders"})  # type: ignore[attr-defined]

    assert result["row_count"] == 2
    assert result["truncated"] is True
    assert "LIMIT 3" in "\n".join(pool.executed_statements)
