import asyncio
import logging

import asyncpg

from the_last_query.config import get_settings

logger = logging.getLogger(__name__)


class _PoolState:
    instance: asyncpg.Pool | None = None
    lock: asyncio.Lock | None = None


_state = _PoolState()


def _dsn(url: str) -> str:
    for prefix in ("postgresql+psycopg2://", "postgresql+asyncpg://"):
        if url.startswith(prefix):
            return f"postgresql://{url.removeprefix(prefix)}"
    return url


def _lock() -> asyncio.Lock:
    if _state.lock is None:
        _state.lock = asyncio.Lock()
    return _state.lock


async def init_db_pool() -> asyncpg.Pool:
    """Create the read-only investigation pool on first use."""
    if _state.instance is not None:
        return _state.instance

    async with _lock():
        if _state.instance is not None:
            return _state.instance

        settings = get_settings()
        pool = await asyncpg.create_pool(
            dsn=_dsn(settings.database_url),
            min_size=1,
            max_size=10,
            statement_cache_size=0,
        )
        if pool is None:
            raise RuntimeError("Investigation database pool is not initialized")

        _state.instance = pool
        return pool


def get_db_pool() -> asyncpg.Pool:
    if _state.instance is None:
        raise RuntimeError("Investigation database pool is not initialized")
    return _state.instance


async def close_db_pool() -> None:
    pool, _state.instance = _state.instance, None
    _state.lock = None
    if pool is not None:
        await pool.close()
