import logging
import traceback
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import asyncpg

from the_last_query.db.context import DatabaseContext

logger = logging.getLogger(__name__)


def _dsn(url: str) -> str:
    for prefix in ("postgresql+psycopg2://", "postgresql+asyncpg://"):
        if url.startswith(prefix):
            return f"postgresql://{url.removeprefix(prefix)}"
    return url


def _failure_message(exc: BaseException) -> str:
    """Name the failure and its stack. Leave the driver message out of the log."""
    summary = (
        "Postgres transaction failed "
        f"error={type(exc).__name__} sqlstate={getattr(exc, 'sqlstate', None)} "
        f"table={getattr(exc, 'table_name', None)} column={getattr(exc, 'column_name', None)} "
        f"constraint={getattr(exc, 'constraint_name', None)}"
    )
    frames = "".join(traceback.format_list(traceback.extract_tb(exc.__traceback__))).rstrip()
    if not frames:
        return summary
    return f"{summary}\n{frames}"


class PostgresTransactionManager:
    """asyncpg transaction manager for the app database."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    @classmethod
    async def create(
        cls,
        database_url: str,
        *,
        min_size: int = 1,
        max_size: int = 10,
        max_inactive_connection_lifetime: float = 300.0,
        acquire_timeout: float = 10.0,
        command_timeout: float = 30.0,
    ) -> PostgresTransactionManager:
        pool = await asyncpg.create_pool(
            dsn=_dsn(database_url),
            min_size=min_size,
            max_size=max_size,
            max_inactive_connection_lifetime=max_inactive_connection_lifetime,
            timeout=acquire_timeout,
            command_timeout=command_timeout,
        )
        if pool is None:
            raise RuntimeError("App database pool is not initialized")
        return cls(pool)

    async def close(self) -> None:
        await self._pool.close()

    @asynccontextmanager
    async def transaction(self) -> AsyncGenerator[DatabaseContext]:
        async with self._pool.acquire() as connection:
            transaction = connection.transaction()
            await transaction.start()
            try:
                yield DatabaseContext(connection=connection)
            except Exception as exc:
                await transaction.rollback()
                logger.error("%s", _failure_message(exc))
                raise
            else:
                await transaction.commit()
