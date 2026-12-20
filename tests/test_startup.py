from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from the_last_query.agent import table_config
from the_last_query.config import get_settings
from the_last_query.llm import registry
from the_last_query.main import create_app
from the_last_query.startup import verify_runtime

EXAMPLE_POLICY = Path(__file__).resolve().parents[1] / "examples" / "table_access.yaml"
EXAMPLE_MODELS = Path(__file__).resolve().parents[1] / "examples" / "models.yml"
_APP_TABLES = [
    {"tablename": "callers"},
    {"tablename": "sql_conversations"},
    {"tablename": "sql_conversation_turns"},
    {"tablename": "sql_conversation_audit"},
    {"tablename": "sql_turn_audit"},
]


class _FakeConnection:
    def __init__(self) -> None:
        self.queries: list[str] = []

    async def fetchval(self, query: str) -> int:
        self.queries.append(query)
        return 1


class _Acquire:
    def __init__(self, connection: _FakeConnection) -> None:
        self._connection = connection

    async def __aenter__(self) -> _FakeConnection:
        return self._connection

    async def __aexit__(self, *_args: object) -> None:
        return None


class _FakePool:
    def __init__(self) -> None:
        self.connection = _FakeConnection()

    def acquire(self) -> _Acquire:
        return _Acquire(self.connection)


class _AppConnection:
    def __init__(self, tables: list[dict[str, str]]) -> None:
        self._tables = tables

    async def fetchval(self, query: str) -> int:
        return 1

    async def fetch(self, query: str) -> list[dict[str, str]]:
        return self._tables


class _AppAcquire:
    def __init__(self, tables: list[dict[str, str]]) -> None:
        self._tables = tables

    async def __aenter__(self) -> _AppConnection:
        return _AppConnection(self._tables)

    async def __aexit__(self, *_args: object) -> None:
        return None


class _AppPool:
    def __init__(self, tables: list[dict[str, str]]) -> None:
        self._tables = tables

    def acquire(self) -> _AppAcquire:
        return _AppAcquire(self._tables)

    async def close(self) -> None:
        return None


async def _migrated_pool(*_args: object, **_kwargs: object) -> _AppPool:
    return _AppPool(_APP_TABLES)


@pytest.fixture(autouse=True)
def clear_startup_caches(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TABLE_ACCESS_PATH", str(EXAMPLE_POLICY))
    monkeypatch.setenv("MODELS_PATH", str(EXAMPLE_MODELS))
    monkeypatch.setenv("DATABASE_URL", "postgresql://readonly:readonly@localhost:5432/app")
    monkeypatch.setenv("APP_DATABASE_URL", "postgresql://app:app@localhost:5432/app")
    get_settings.cache_clear()
    table_config.load_table_config.cache_clear()
    registry.load_model_registry.cache_clear()
    yield
    get_settings.cache_clear()
    table_config.load_table_config.cache_clear()
    registry.load_model_registry.cache_clear()


async def test_verify_runtime_loads_the_allowlist_and_pings_the_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = _FakePool()

    async def _init() -> _FakePool:
        return pool

    monkeypatch.setattr("the_last_query.startup.init_db_pool", _init)
    monkeypatch.setattr("the_last_query.startup.asyncpg.create_pool", _migrated_pool)

    await verify_runtime()

    assert pool.connection.queries == ["SELECT 1"]
    assert table_config.is_table_allowed("orders") is True


async def test_verify_runtime_requires_app_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", "  ")
    get_settings.cache_clear()

    with pytest.raises(RuntimeError, match="APP_DATABASE_URL is not set"):
        await verify_runtime()


async def test_verify_runtime_requires_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "  ")
    get_settings.cache_clear()

    with pytest.raises(RuntimeError, match="DATABASE_URL is not set"):
        await verify_runtime()


async def test_verify_runtime_requires_a_readable_allowlist(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TABLE_ACCESS_PATH", str(tmp_path / "missing.yaml"))
    get_settings.cache_clear()
    table_config.load_table_config.cache_clear()

    with pytest.raises(FileNotFoundError):
        await verify_runtime()


async def test_verify_runtime_rejects_an_invalid_allowlist(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "table_access.yaml"
    path.write_text("tables: []\n")
    monkeypatch.setenv("TABLE_ACCESS_PATH", str(path))
    get_settings.cache_clear()
    table_config.load_table_config.cache_clear()

    with pytest.raises(ValueError, match="key 'tables' must be a mapping"):
        await verify_runtime()


async def test_verify_runtime_fails_when_the_database_login_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _init() -> _FakePool:
        raise OSError("connection refused")

    monkeypatch.setattr("the_last_query.startup.init_db_pool", _init)
    monkeypatch.setattr("the_last_query.startup.get_llm_config", lambda: object())

    with pytest.raises(OSError, match="connection refused"):
        await verify_runtime()


async def test_verify_runtime_rejects_an_unmigrated_app_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", "postgresql://app:app@localhost:5432/app")
    get_settings.cache_clear()

    class _AppConnection:
        async def fetchval(self, query: str) -> int:
            return 1

        async def fetch(self, query: str) -> list[object]:
            return []

    class _AppAcquire:
        async def __aenter__(self) -> _AppConnection:
            return _AppConnection()

        async def __aexit__(self, *_args: object) -> None:
            return None

    class _AppPool:
        def acquire(self) -> _AppAcquire:
            return _AppAcquire()

        async def close(self) -> None:
            return None

    async def _init() -> _FakePool:
        return _FakePool()

    async def _create_pool(*_args: object, **_kwargs: object) -> _AppPool:
        return _AppPool()

    monkeypatch.setattr("the_last_query.startup.init_db_pool", _init)
    monkeypatch.setattr("the_last_query.startup.asyncpg.create_pool", _create_pool)

    with pytest.raises(RuntimeError, match="not migrated"):
        await verify_runtime()


async def test_verify_runtime_rejects_an_invalid_alias(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", "postgresql://app:app@localhost:5432/app")
    monkeypatch.setenv("SQL_AGENT__MODEL", "missing-alias")
    get_settings.cache_clear()

    async def _init() -> _FakePool:
        return _FakePool()

    monkeypatch.setattr("the_last_query.startup.init_db_pool", _init)

    with pytest.raises(ValueError, match="not registered"):
        await verify_runtime()


def test_startup_stops_the_server_when_runtime_checks_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fail() -> None:
        raise RuntimeError("DATABASE_URL is not set")

    monkeypatch.setattr("the_last_query.main.verify_runtime", _fail)
    monkeypatch.setenv("APP_DATABASE_URL", "")
    get_settings.cache_clear()

    with pytest.raises(RuntimeError, match="DATABASE_URL is not set"):
        with TestClient(create_app()):
            pass

    get_settings.cache_clear()
