from the_last_query.agent.table_config import load_table_config
from the_last_query.config import get_settings
from the_last_query.db.pool import init_db_pool


async def verify_runtime() -> None:
    """Fail startup when the allowlist or the investigation database is unusable."""
    settings = get_settings()
    if not settings.database_url.strip():
        raise RuntimeError("DATABASE_URL is not set")

    load_table_config()

    pool = await init_db_pool()
    async with pool.acquire() as connection:
        await connection.fetchval("SELECT 1")
