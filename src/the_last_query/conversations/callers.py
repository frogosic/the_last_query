from datetime import datetime
from enum import StrEnum
from uuid import UUID

from pydantic import BaseModel

from the_last_query.db.context import DatabaseContext


class CallerStatus(StrEnum):
    ACTIVE = "active"
    LOCKED = "locked"


class Caller(BaseModel):
    id: UUID
    status: CallerStatus
    status_changed_at: datetime


class PostgresCallerRepository:
    """Caller standing in the app database."""

    async def get(self, ctx: DatabaseContext, caller_id: UUID) -> Caller | None:
        row = await ctx.connection.fetchrow(
            "SELECT id, status, status_changed_at FROM callers WHERE id = $1",
            caller_id,
        )
        if row is None:
            return None
        return Caller(id=row["id"], status=CallerStatus(row["status"]), status_changed_at=row["status_changed_at"])

    async def lock_if_active(self, ctx: DatabaseContext, caller_id: UUID, at: datetime) -> Caller | None:
        row = await ctx.connection.fetchrow(
            """
            UPDATE callers
            SET status = 'locked', status_changed_at = $2
            WHERE id = $1 AND status = 'active'
            RETURNING id, status, status_changed_at
            """,
            caller_id,
            at,
        )
        if row is None:
            return None
        return Caller(id=row["id"], status=CallerStatus(row["status"]), status_changed_at=row["status_changed_at"])
