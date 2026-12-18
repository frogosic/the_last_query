from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from the_last_query.agent.signals import Signal
from the_last_query.conversations.postgres import PostgresSqlConversationRepository
from the_last_query.db.context import DatabaseContext

CALLER_ID = uuid4()
CONVERSATION_ID = uuid4()
TURN_ID = uuid4()
REQUEST_ID = uuid4()
NOW = datetime(2026, 12, 18, tzinfo=UTC)

CONVERSATION_ROW = {
    "id": CONVERSATION_ID,
    "caller_id": CALLER_ID,
    "client_session_id": "session-1",
    "title": None,
    "created_at": NOW,
    "last_activity_at": NOW,
}
TURN_ROW = {
    "id": TURN_ID,
    "conversation_id": CONVERSATION_ID,
    "caller_id": CALLER_ID,
    "request_id": REQUEST_ID,
    "question": "How many orders?",
    "question_chars": 16,
    "answer": None,
    "outcome": "reserved",
    "signal": "reserved",
    "stored_truncated": False,
    "created_at": NOW,
}


class RecordingConnection:
    def __init__(self) -> None:
        self.statements: list[str] = []

    async def execute(self, query: str, *args: object) -> str:
        self.statements.append(query)
        return "OK"

    async def fetchrow(self, query: str, *args: object) -> dict[str, object]:
        self.statements.append(query)
        if "sql_conversation_turns" in query or "sql_turn_audit" in query:
            return TURN_ROW
        return CONVERSATION_ROW

    async def fetch(self, query: str, *args: object) -> list[dict[str, object]]:
        self.statements.append(query)
        if "sql_conversation_turns" in query:
            return [TURN_ROW]
        return [CONVERSATION_ROW]

    async def fetchval(self, query: str, *args: object) -> int:
        self.statements.append(query)
        return 1


def _sql(connection: RecordingConnection) -> str:
    return "\n".join(connection.statements)


async def test_repository_uses_caller_id_and_skips_locked_callers() -> None:
    connection = RecordingConnection()
    ctx = DatabaseContext(connection=connection)  # type: ignore[arg-type]
    repo = PostgresSqlConversationRepository()

    await repo.create_conversation(ctx, CALLER_ID, "session-1")
    await repo.delete_idle_for_active_callers(ctx, NOW)
    await repo.count_turns_since(ctx, CALLER_ID, NOW)
    await repo.count_signals(ctx, CALLER_ID, frozenset({Signal.PII_OR_SECRETS}), NOW)
    await repo.insert_turn(
        ctx,
        conversation_id=CONVERSATION_ID,
        caller_id=CALLER_ID,
        request_id=REQUEST_ID,
        question="How many orders?",
        question_chars=16,
        answer=None,
        outcome="reserved",
        signal="reserved",
        stored_truncated=False,
    )
    await repo.delete_owned(ctx, CONVERSATION_ID, CALLER_ID)

    sql = _sql(connection)
    assert "caller_id" in sql
    assert "callers.status = 'active'" in sql
    assert "account_id" not in sql
    assert "accounts" not in sql


def test_migration_defines_callers_and_does_not_copy_rows() -> None:
    sql = (Path(__file__).resolve().parents[1] / "migrations" / "001_init.sql").read_text()

    assert "CREATE TABLE callers" in sql
    assert "REFERENCES callers (id)" in sql
    assert "status IN ('active', 'locked')" in sql
    assert "CREATE TABLE sql_conversation_audit" in sql
    assert "CREATE TABLE sql_turn_audit" in sql
    assert "account_id" not in sql
    assert "INSERT INTO" not in sql
