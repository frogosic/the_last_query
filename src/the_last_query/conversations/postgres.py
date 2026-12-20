from datetime import datetime
from typing import Any
from uuid import UUID

from asyncpg import UniqueViolationError

from the_last_query.agent.signals import Signal
from the_last_query.conversations.models import SqlConversation, SqlConversationTurn
from the_last_query.conversations.repo import SqlConversationRepository
from the_last_query.db.context import DatabaseContext

_CONVERSATION_COLUMNS = "id, caller_id, client_session_id, title, created_at, last_activity_at"
_TURN_COLUMNS = (
    "id, conversation_id, caller_id, request_id, question, question_chars, "
    "answer, outcome, signal, stored_truncated, created_at"
)


def _conversation(row: Any) -> SqlConversation:
    return SqlConversation(
        id=row["id"],
        caller_id=row["caller_id"],
        client_session_id=row["client_session_id"],
        title=row["title"],
        created_at=row["created_at"],
        last_activity_at=row["last_activity_at"],
    )


def _turn(row: Any) -> SqlConversationTurn:
    return SqlConversationTurn(
        id=row["id"],
        conversation_id=row["conversation_id"],
        caller_id=row["caller_id"],
        request_id=row["request_id"],
        question=row["question"],
        question_chars=row["question_chars"],
        answer=row["answer"],
        outcome=row["outcome"],
        signal=Signal(row["signal"]),
        stored_truncated=row["stored_truncated"],
        created_at=row["created_at"],
    )


class PostgresSqlConversationRepository(SqlConversationRepository[DatabaseContext]):
    """Public turns in the app database."""

    async def delete_idle_for_active_callers(self, ctx: DatabaseContext, cutoff: datetime) -> None:
        await ctx.connection.execute(
            """
            UPDATE sql_conversation_audit AS audit
            SET removed_at = CURRENT_TIMESTAMP
            FROM sql_conversations AS conversations
            JOIN callers ON callers.id = conversations.caller_id
            WHERE audit.id = conversations.id
              AND callers.status = 'active'
              AND conversations.last_activity_at < $1
              AND audit.removed_at IS NULL
            """,
            cutoff,
        )
        await ctx.connection.execute(
            """
            DELETE FROM sql_conversations AS conversations
            USING callers
            WHERE conversations.caller_id = callers.id
              AND callers.status = 'active'
              AND conversations.last_activity_at < $1
            """,
            cutoff,
        )

    async def get_by_client_session(
        self,
        ctx: DatabaseContext,
        caller_id: UUID,
        client_session_id: str,
    ) -> SqlConversation | None:
        row = await ctx.connection.fetchrow(
            f"""
            SELECT {_CONVERSATION_COLUMNS}
            FROM sql_conversations
            WHERE caller_id = $1 AND client_session_id = $2
            """,
            caller_id,
            client_session_id,
        )
        if row is None:
            return None
        return _conversation(row)

    async def count_open(self, ctx: DatabaseContext, caller_id: UUID) -> int:
        value = await ctx.connection.fetchval(
            "SELECT COUNT(*) FROM sql_conversations WHERE caller_id = $1",
            caller_id,
        )
        return int(value or 0)

    async def count_turns(self, ctx: DatabaseContext, conversation_id: UUID) -> int:
        value = await ctx.connection.fetchval(
            "SELECT COUNT(*) FROM sql_conversation_turns WHERE conversation_id = $1",
            conversation_id,
        )
        return int(value or 0)

    async def count_turns_since(self, ctx: DatabaseContext, caller_id: UUID, since: datetime) -> int:
        value = await ctx.connection.fetchval(
            """
            SELECT COUNT(*)
            FROM sql_turn_audit
            WHERE caller_id = $1 AND created_at > $2
            """,
            caller_id,
            since,
        )
        return int(value or 0)

    async def create_conversation(
        self,
        ctx: DatabaseContext,
        caller_id: UUID,
        client_session_id: str,
    ) -> SqlConversation:
        try:
            row = await ctx.connection.fetchrow(
                f"""
                INSERT INTO sql_conversations (caller_id, client_session_id)
                VALUES ($1, $2)
                RETURNING {_CONVERSATION_COLUMNS}
                """,
                caller_id,
                client_session_id,
            )
        except UniqueViolationError:
            existing = await self.get_by_client_session(ctx, caller_id, client_session_id)
            if existing is None:
                raise
            await self._insert_conversation_audit(ctx, existing)
            return existing
        conversation = _conversation(row)
        await self._insert_conversation_audit(ctx, conversation)
        return conversation

    async def touch(self, ctx: DatabaseContext, conversation_id: UUID, at: datetime) -> None:
        await ctx.connection.execute(
            "UPDATE sql_conversations SET last_activity_at = $2 WHERE id = $1",
            conversation_id,
            at,
        )
        await ctx.connection.execute(
            "UPDATE sql_conversation_audit SET last_activity_at = $2 WHERE id = $1",
            conversation_id,
            at,
        )

    async def lock_call_budget(self, ctx: DatabaseContext, caller_id: UUID) -> None:
        await ctx.connection.execute(
            "SELECT pg_advisory_xact_lock(hashtext($1::text))",
            str(caller_id),
        )

    async def insert_audit_turn(
        self,
        ctx: DatabaseContext,
        *,
        turn_id: UUID,
        conversation_id: UUID,
        caller_id: UUID,
        request_id: UUID,
        question: str | None,
        question_chars: int,
        answer: str | None,
        outcome: str,
        signal: str,
        stored_truncated: bool,
        created_at: datetime,
    ) -> SqlConversationTurn:
        row = await ctx.connection.fetchrow(
            f"""
            INSERT INTO sql_turn_audit (
                id, conversation_id, caller_id, request_id, question, question_chars,
                answer, outcome, signal, stored_truncated, created_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            RETURNING {_TURN_COLUMNS}
            """,
            turn_id,
            conversation_id,
            caller_id,
            request_id,
            question,
            question_chars,
            answer,
            outcome,
            signal,
            stored_truncated,
            created_at,
        )
        return _turn(row)

    async def insert_live_turn(
        self,
        ctx: DatabaseContext,
        *,
        turn_id: UUID,
        conversation_id: UUID,
        caller_id: UUID,
        request_id: UUID,
        question: str | None,
        question_chars: int,
        answer: str | None,
        outcome: str,
        signal: str,
        stored_truncated: bool,
    ) -> SqlConversationTurn:
        row = await ctx.connection.fetchrow(
            f"""
            INSERT INTO sql_conversation_turns (
                id, conversation_id, caller_id, request_id, question, question_chars,
                answer, outcome, signal, stored_truncated
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
            ON CONFLICT (id) DO NOTHING
            RETURNING {_TURN_COLUMNS}
            """,
            turn_id,
            conversation_id,
            caller_id,
            request_id,
            question,
            question_chars,
            answer,
            outcome,
            signal,
            stored_truncated,
        )
        if row is None:
            existing = await ctx.connection.fetchrow(
                f"SELECT {_TURN_COLUMNS} FROM sql_conversation_turns WHERE id = $1",
                turn_id,
            )
            return _turn(existing)
        return _turn(row)

    async def finish_audit_turn(
        self,
        ctx: DatabaseContext,
        turn_id: UUID,
        *,
        answer: str | None,
        outcome: str,
        signal: str,
        stored_truncated: bool,
    ) -> None:
        await ctx.connection.execute(
            """
            UPDATE sql_turn_audit
            SET answer = $2, outcome = $3, signal = $4, stored_truncated = $5
            WHERE id = $1 AND outcome = 'reserved'
            """,
            turn_id,
            answer,
            outcome,
            signal,
            stored_truncated,
        )

    async def get_audit_turn(self, ctx: DatabaseContext, turn_id: UUID) -> SqlConversationTurn | None:
        row = await ctx.connection.fetchrow(
            f"SELECT {_TURN_COLUMNS} FROM sql_turn_audit WHERE id = $1",
            turn_id,
        )
        if row is None:
            return None
        return _turn(row)

    async def list_stale_reserved_turns(
        self,
        ctx: DatabaseContext,
        caller_id: UUID,
        cutoff: datetime,
    ) -> list[SqlConversationTurn]:
        rows = await ctx.connection.fetch(
            f"""
            SELECT {_TURN_COLUMNS}
            FROM sql_turn_audit
            WHERE caller_id = $1 AND outcome = 'reserved' AND created_at < $2
            ORDER BY created_at ASC
            """,
            caller_id,
            cutoff,
        )
        return [_turn(row) for row in rows]

    async def insert_turn(
        self,
        ctx: DatabaseContext,
        *,
        conversation_id: UUID,
        caller_id: UUID,
        request_id: UUID,
        question: str | None,
        question_chars: int,
        answer: str | None,
        outcome: str,
        signal: str,
        stored_truncated: bool,
    ) -> SqlConversationTurn:
        row = await ctx.connection.fetchrow(
            f"""
            INSERT INTO sql_conversation_turns (
                conversation_id, caller_id, request_id, question, question_chars,
                answer, outcome, signal, stored_truncated
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            RETURNING {_TURN_COLUMNS}
            """,
            conversation_id,
            caller_id,
            request_id,
            question,
            question_chars,
            answer,
            outcome,
            signal,
            stored_truncated,
        )
        turn = _turn(row)
        await ctx.connection.execute(
            """
            INSERT INTO sql_turn_audit (
                id, conversation_id, caller_id, request_id, question, question_chars,
                answer, outcome, signal, stored_truncated, created_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
            """,
            turn.id,
            turn.conversation_id,
            turn.caller_id,
            turn.request_id,
            turn.question,
            turn.question_chars,
            turn.answer,
            turn.outcome.value,
            turn.signal.value,
            turn.stored_truncated,
            turn.created_at,
        )
        return turn

    async def count_signals(
        self,
        ctx: DatabaseContext,
        caller_id: UUID,
        signals: frozenset[Signal],
        since: datetime,
    ) -> int:
        value = await ctx.connection.fetchval(
            """
            SELECT COUNT(*)
            FROM sql_turn_audit
            WHERE caller_id = $1
              AND signal = ANY($2::text[])
              AND created_at > $3
            """,
            caller_id,
            [signal.value for signal in signals],
            since,
        )
        return int(value or 0)

    async def list_conversations(self, ctx: DatabaseContext, caller_id: UUID) -> list[SqlConversation]:
        rows = await ctx.connection.fetch(
            f"""
            SELECT {_CONVERSATION_COLUMNS}
            FROM sql_conversations
            WHERE caller_id = $1
            ORDER BY last_activity_at DESC
            """,
            caller_id,
        )
        return [_conversation(row) for row in rows]

    async def get_conversation(self, ctx: DatabaseContext, conversation_id: UUID) -> SqlConversation | None:
        row = await ctx.connection.fetchrow(
            f"""
            SELECT {_CONVERSATION_COLUMNS}
            FROM sql_conversations
            WHERE id = $1
            """,
            conversation_id,
        )
        if row is None:
            return None
        return _conversation(row)

    async def list_turns(self, ctx: DatabaseContext, conversation_id: UUID) -> list[SqlConversationTurn]:
        rows = await ctx.connection.fetch(
            f"""
            SELECT {_TURN_COLUMNS}
            FROM sql_conversation_turns
            WHERE conversation_id = $1
            ORDER BY created_at ASC
            """,
            conversation_id,
        )
        return [_turn(row) for row in rows]

    async def fill_title(self, ctx: DatabaseContext, conversation_id: UUID, title: str) -> None:
        await ctx.connection.execute(
            "UPDATE sql_conversations SET title = $2 WHERE id = $1 AND title IS NULL",
            conversation_id,
            title,
        )
        await ctx.connection.execute(
            "UPDATE sql_conversation_audit SET title = $2 WHERE id = $1 AND title IS NULL",
            conversation_id,
            title,
        )

    async def rename(
        self,
        ctx: DatabaseContext,
        conversation_id: UUID,
        caller_id: UUID,
        title: str,
    ) -> SqlConversation | None:
        row = await ctx.connection.fetchrow(
            f"""
            UPDATE sql_conversations
            SET title = $3
            WHERE id = $1 AND caller_id = $2
            RETURNING {_CONVERSATION_COLUMNS}
            """,
            conversation_id,
            caller_id,
            title,
        )
        if row is None:
            return None
        await ctx.connection.execute(
            "UPDATE sql_conversation_audit SET title = $2 WHERE id = $1",
            conversation_id,
            title,
        )
        return _conversation(row)

    async def delete_owned(self, ctx: DatabaseContext, conversation_id: UUID, caller_id: UUID) -> bool:
        row = await ctx.connection.fetchrow(
            """
            WITH doomed AS (
                SELECT id
                FROM sql_conversations
                WHERE id = $1 AND caller_id = $2
            ),
            stamped AS (
                UPDATE sql_conversation_audit
                SET removed_at = CURRENT_TIMESTAMP
                WHERE id IN (SELECT id FROM doomed)
                  AND removed_at IS NULL
                RETURNING id
            )
            DELETE FROM sql_conversations
            WHERE id IN (SELECT id FROM doomed)
               OR id IN (SELECT id FROM stamped)
            RETURNING id
            """,
            conversation_id,
            caller_id,
        )
        return row is not None

    async def _insert_conversation_audit(self, ctx: DatabaseContext, conversation: SqlConversation) -> None:
        await ctx.connection.execute(
            """
            INSERT INTO sql_conversation_audit (
                id, caller_id, client_session_id, title, created_at, last_activity_at
            )
            VALUES ($1, $2, $3, $4, $5, $6)
            ON CONFLICT (id) DO NOTHING
            """,
            conversation.id,
            conversation.caller_id,
            conversation.client_session_id,
            conversation.title,
            conversation.created_at,
            conversation.last_activity_at,
        )
