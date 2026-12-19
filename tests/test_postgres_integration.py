import os
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import asyncpg
import pytest

from the_last_query.agent import table_config
from the_last_query.agent.tools import build_tools
from the_last_query.config import get_settings

EXAMPLE_POLICY = Path(__file__).resolve().parents[1] / "examples" / "table_access.yaml"
ADMIN_URL = os.environ.get("INTEGRATION_ADMIN_URL", "").strip()
READONLY_USER = "investigation_ro"
READONLY_PASSWORD = "readonly"

pytestmark = pytest.mark.skipif(not ADMIN_URL, reason="INTEGRATION_ADMIN_URL is not set")


def _readonly_url(admin_url: str) -> str:
    parsed = urlparse(admin_url)
    host = parsed.hostname or "localhost"
    port = f":{parsed.port}" if parsed.port else ""
    netloc = f"{READONLY_USER}:{READONLY_PASSWORD}@{host}{port}"
    return urlunparse(parsed._replace(netloc=netloc))


@pytest.fixture(autouse=True)
def example_policy(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TABLE_ACCESS_PATH", str(EXAMPLE_POLICY))
    get_settings.cache_clear()
    table_config.load_table_config.cache_clear()
    yield
    get_settings.cache_clear()
    table_config.load_table_config.cache_clear()


@pytest.fixture
async def admin() -> AsyncIterator[asyncpg.Connection]:
    connection = await asyncpg.connect(ADMIN_URL)
    try:
        yield connection
    finally:
        await connection.close()


@pytest.fixture
async def prepared_database(admin: asyncpg.Connection) -> AsyncIterator[None]:
    await admin.execute("DROP TABLE IF EXISTS archive, shipments, orders")
    await admin.execute(
        """
        CREATE TABLE orders (
            id integer PRIMARY KEY,
            status text NOT NULL,
            email text NOT NULL
        )
        """
    )
    await admin.execute(
        """
        CREATE TABLE shipments (
            id integer PRIMARY KEY,
            order_id integer NOT NULL REFERENCES orders (id),
            tracking_code text NOT NULL
        )
        """
    )
    await admin.execute("CREATE TABLE archive (id integer PRIMARY KEY, note text NOT NULL)")
    await admin.executemany(
        "INSERT INTO orders (id, status, email) VALUES ($1, $2, $3)",
        [(index, "open", f"user{index}@example.test") for index in range(1, 6)],
    )
    await admin.execute("INSERT INTO shipments (id, order_id, tracking_code) VALUES (1, 1, 'track-1')")
    await admin.execute("INSERT INTO archive (id, note) VALUES (1, 'stored')")

    role_exists = await admin.fetchval("SELECT 1 FROM pg_roles WHERE rolname = $1", READONLY_USER)
    if role_exists is None:
        await admin.execute(f"CREATE ROLE {READONLY_USER} LOGIN PASSWORD '{READONLY_PASSWORD}'")
    else:
        await admin.execute(f"ALTER ROLE {READONLY_USER} LOGIN PASSWORD '{READONLY_PASSWORD}'")

    database_name = await admin.fetchval("SELECT current_database()")
    await admin.execute(f'GRANT CONNECT ON DATABASE "{database_name}" TO {READONLY_USER}')
    await admin.execute(f"GRANT USAGE ON SCHEMA public TO {READONLY_USER}")
    await admin.execute(f"REVOKE ALL ON TABLE orders, shipments, archive FROM {READONLY_USER}")
    await admin.execute(f"GRANT SELECT ON TABLE orders, shipments TO {READONLY_USER}")
    yield


@pytest.fixture
async def readonly_pool(prepared_database: None) -> AsyncIterator[asyncpg.Pool]:
    pool = await asyncpg.create_pool(_readonly_url(ADMIN_URL), min_size=1, max_size=2)
    if pool is None:
        raise RuntimeError("Read-only pool was not created")
    try:
        yield pool
    finally:
        await pool.close()


def _tool(pool: asyncpg.Pool, name: str, *, row_cap: int = 2, timeout_seconds: int = 2) -> object:
    tools = build_tools(pool=pool, row_cap=row_cap, timeout_seconds=timeout_seconds)
    return next(tool for tool in tools if tool.name == name)


async def test_readonly_role_can_select_allowed_tables(readonly_pool: asyncpg.Pool) -> None:
    async with readonly_pool.acquire() as connection:
        count = await connection.fetchval("SELECT COUNT(*) FROM orders")
    assert count == 5


async def test_readonly_role_cannot_write_or_read_blocked_tables(readonly_pool: asyncpg.Pool) -> None:
    async with readonly_pool.acquire() as connection:
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await connection.execute("INSERT INTO orders (id, status, email) VALUES (99, 'open', 'x@example.test')")
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await connection.fetch("SELECT id FROM archive")


async def test_run_query_enforces_the_row_cap(readonly_pool: asyncpg.Pool) -> None:
    run_query = _tool(readonly_pool, "run_query", row_cap=2)
    result = await run_query.ainvoke({"sql": "SELECT id, status FROM orders ORDER BY id"})  # type: ignore[attr-defined]

    assert result["error"] is None
    assert result["row_count"] == 2
    assert result["truncated"] is True
    assert result["columns"] == ["id", "status"]


async def test_run_query_rejects_a_hidden_field(readonly_pool: asyncpg.Pool) -> None:
    run_query = _tool(readonly_pool, "run_query")
    result = await run_query.ainvoke({"sql": "SELECT id, email FROM orders"})  # type: ignore[attr-defined]

    assert result["rows"] == []
    assert result["error"] == "Query references a restricted field."
    assert "email" not in str(result["error"])


async def test_run_query_enforces_the_statement_timeout(readonly_pool: asyncpg.Pool) -> None:
    run_query = _tool(readonly_pool, "run_query", timeout_seconds=1)
    result = await run_query.ainvoke({"sql": "SELECT id, pg_sleep(2) FROM orders WHERE id = 1"})  # type: ignore[attr-defined]

    assert result["rows"] == []
    assert result["error"] == "Query could not be executed safely."


async def test_run_query_hides_database_errors(readonly_pool: asyncpg.Pool) -> None:
    run_query = _tool(readonly_pool, "run_query")
    result = await run_query.ainvoke({"sql": "SELECT missing_column FROM orders"})  # type: ignore[attr-defined]

    assert result["rows"] == []
    assert result["error"] == "Query could not be executed safely."
    assert "missing_column" not in str(result["error"])
