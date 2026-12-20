import asyncpg

from the_last_query.agent.table_config import load_table_config
from the_last_query.config import get_settings
from the_last_query.db.pool import init_db_pool
from the_last_query.llm.registry import get_llm_config

_REQUIRED_APP_TABLES = frozenset(
    {
        "callers",
        "sql_conversations",
        "sql_conversation_turns",
        "sql_conversation_audit",
        "sql_turn_audit",
    }
)


def _dsn(url: str) -> str:
    for prefix in ("postgresql+psycopg2://", "postgresql+asyncpg://"):
        if url.startswith(prefix):
            return f"postgresql://{url.removeprefix(prefix)}"
    return url


async def verify_runtime() -> None:
    """Fail startup when the allowlist, databases, or model registry is unusable."""
    settings = get_settings()
    if not settings.database_url.strip():
        raise RuntimeError("DATABASE_URL is not set")
    if not settings.app_database_url.strip():
        raise RuntimeError("APP_DATABASE_URL is not set")

    load_table_config()
    get_llm_config()

    pool = await init_db_pool()
    async with pool.acquire() as connection:
        await connection.fetchval("SELECT 1")

    app_pool = await asyncpg.create_pool(dsn=_dsn(settings.app_database_url), min_size=1, max_size=1)
    if app_pool is None:
        raise RuntimeError("App database pool is not initialized")
    try:
        async with app_pool.acquire() as connection:
            await connection.fetchval("SELECT 1")
            rows = await connection.fetch("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
            present = {str(row["tablename"]) for row in rows}
            missing = sorted(_REQUIRED_APP_TABLES - present)
            if missing:
                raise RuntimeError("App database is not migrated")
    finally:
        await app_pool.close()
