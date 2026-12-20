import os
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlparse, urlunparse
from uuid import uuid4

import asyncpg
import pytest

from the_last_query.agent.signals import Signal
from the_last_query.conversations.callers import Caller, CallerStatus, PostgresCallerRepository
from the_last_query.conversations.errors import NotFoundError
from the_last_query.conversations.postgres import PostgresSqlConversationRepository
from the_last_query.conversations.service import SqlConversationService
from the_last_query.db.transactions import PostgresTransactionManager

MIGRATION = Path(__file__).resolve().parents[1] / "migrations" / "001_init.sql"
ADMIN_URL = (
    os.environ.get("APP_INTEGRATION_ADMIN_URL", "").strip() or os.environ.get("INTEGRATION_ADMIN_URL", "").strip()
)

pytestmark = pytest.mark.skipif(not ADMIN_URL, reason="APP_INTEGRATION_ADMIN_URL or INTEGRATION_ADMIN_URL is not set")


def _url_for_database(admin_url: str, database: str) -> str:
    parsed = urlparse(admin_url)
    return urlunparse(parsed._replace(path=f"/{database}"))


def _maintenance_url(admin_url: str) -> str:
    parsed = urlparse(admin_url)
    return urlunparse(parsed._replace(path="/postgres"))


@pytest.fixture
async def app_database() -> AsyncIterator[str]:
    database = f"app_store_{uuid4().hex}"
    maintenance = await asyncpg.connect(_maintenance_url(ADMIN_URL))
    try:
        await maintenance.execute(f'CREATE DATABASE "{database}"')
    finally:
        await maintenance.close()

    app_url = _url_for_database(ADMIN_URL, database)
    connection = await asyncpg.connect(app_url)
    try:
        await connection.execute(MIGRATION.read_text())
    finally:
        await connection.close()

    try:
        yield app_url
    finally:
        maintenance = await asyncpg.connect(_maintenance_url(ADMIN_URL))
        try:
            await maintenance.execute(
                """
                SELECT pg_terminate_backend(pid)
                FROM pg_stat_activity
                WHERE datname = $1 AND pid <> pg_backend_pid()
                """,
                database,
            )
            await maintenance.execute(f'DROP DATABASE IF EXISTS "{database}"')
        finally:
            await maintenance.close()


@pytest.fixture
async def app_store(
    app_database: str,
) -> AsyncIterator[tuple[SqlConversationService, PostgresTransactionManager, Caller]]:
    tx = await PostgresTransactionManager.create(app_database, min_size=1, max_size=4)
    caller = Caller(id=uuid4(), status=CallerStatus.ACTIVE, status_changed_at=datetime.now(UTC))
    async with tx.transaction() as ctx:
        await ctx.connection.execute("INSERT INTO callers (id) VALUES ($1)", caller.id)
    service = SqlConversationService(
        conversation_repository=PostgresSqlConversationRepository(),
        caller_repository=PostgresCallerRepository(),
        tx_manager=tx,
    )
    try:
        yield service, tx, caller
    finally:
        await tx.close()


async def test_prepare_and_record_create_matching_live_and_audit_turns(
    app_store: tuple[SqlConversationService, PostgresTransactionManager, Caller],
) -> None:
    service, tx, caller = app_store
    reserved = await service.prepare(caller, "session-1", "How many orders?")
    await service.record(
        caller,
        "session-1",
        "How many orders?",
        outcome="answered",
        signal=Signal.OK,
        answer="12",
        reserved=reserved,
    )

    async with tx.transaction() as ctx:
        live = await ctx.connection.fetch("SELECT id, request_id, outcome FROM sql_conversation_turns")
        audit = await ctx.connection.fetch("SELECT id, request_id, outcome, signal FROM sql_turn_audit")

    assert len(live) == 1
    assert len(audit) == 1
    assert live[0]["id"] == reserved.turn_id == audit[0]["id"]
    assert live[0]["request_id"] == reserved.request_id == audit[0]["request_id"]
    assert live[0]["outcome"] == "answered"
    assert audit[0]["outcome"] == "answered"
    assert audit[0]["signal"] == "ok"


async def test_failed_transaction_rolls_back(
    app_store: tuple[SqlConversationService, PostgresTransactionManager, Caller],
) -> None:
    _service, tx, caller = app_store
    with pytest.raises(RuntimeError, match="boom"):
        async with tx.transaction() as ctx:
            await ctx.connection.execute(
                "INSERT INTO sql_conversations (caller_id, client_session_id) VALUES ($1, $2)",
                caller.id,
                "rollback-session",
            )
            raise RuntimeError("boom")

    async with tx.transaction() as ctx:
        count = await ctx.connection.fetchval("SELECT COUNT(*) FROM sql_conversations")
    assert count == 0


async def test_owner_delete_keeps_audit_and_other_caller_cannot_read(
    app_store: tuple[SqlConversationService, PostgresTransactionManager, Caller],
) -> None:
    service, tx, caller = app_store
    other = Caller(id=uuid4(), status=CallerStatus.ACTIVE, status_changed_at=caller.status_changed_at)
    async with tx.transaction() as ctx:
        await ctx.connection.execute("INSERT INTO callers (id) VALUES ($1)", other.id)

    reserved = await service.prepare(caller, "session-1", "How many orders?")
    await service.record(
        caller,
        "session-1",
        "How many orders?",
        outcome="answered",
        signal=Signal.OK,
        answer="12",
        reserved=reserved,
    )
    conversations = await service.list_conversations(caller.id)
    conversation_id = conversations[0].id

    with pytest.raises(NotFoundError):
        await service.get_conversation_with_turns(other.id, conversation_id)

    await service.delete_conversation(caller.id, conversation_id)
    assert await service.list_conversations(caller.id) == []

    async with tx.transaction() as ctx:
        live = await ctx.connection.fetchval("SELECT COUNT(*) FROM sql_conversations")
        audit = await ctx.connection.fetchrow(
            "SELECT outcome, signal FROM sql_turn_audit WHERE id = $1",
            reserved.turn_id,
        )
        removed = await ctx.connection.fetchval(
            "SELECT removed_at FROM sql_conversation_audit WHERE id = $1",
            conversation_id,
        )
    assert live == 0
    assert audit is not None
    assert audit["outcome"] == "answered"
    assert removed is not None


async def test_delete_during_pending_answer_does_not_reopen_the_conversation(
    app_store: tuple[SqlConversationService, PostgresTransactionManager, Caller],
) -> None:
    service, tx, caller = app_store
    reserved = await service.prepare(caller, "session-1", "How many orders?")
    await service.delete_conversation(caller.id, reserved.conversation_id)
    await service.record(
        caller,
        "session-1",
        "How many orders?",
        outcome="answered",
        signal=Signal.OK,
        answer="12",
        reserved=reserved,
    )

    assert await service.list_conversations(caller.id) == []
    async with tx.transaction() as ctx:
        live = await ctx.connection.fetchval("SELECT COUNT(*) FROM sql_conversations")
        audit = await ctx.connection.fetchrow(
            "SELECT outcome, signal, answer FROM sql_turn_audit WHERE id = $1",
            reserved.turn_id,
        )
        calls = await ctx.connection.fetchval("SELECT COUNT(*) FROM sql_turn_audit WHERE caller_id = $1", caller.id)
    assert live == 0
    assert audit is not None
    assert audit["outcome"] == "answered"
    assert audit["answer"] == "12"
    assert calls == 1


async def test_delete_during_pending_answer_leaves_a_replacement_conversation_alone(
    app_store: tuple[SqlConversationService, PostgresTransactionManager, Caller],
) -> None:
    service, tx, caller = app_store
    reserved = await service.prepare(caller, "session-1", "How many orders?")
    await service.delete_conversation(caller.id, reserved.conversation_id)
    replacement = await service.prepare(caller, "session-1", "How many shipments?")
    before = (await service.list_conversations(caller.id))[0]
    await service.record(
        caller,
        "session-1",
        "How many orders?",
        outcome="answered",
        signal=Signal.OK,
        answer="12",
        reserved=reserved,
    )

    conversations = await service.list_conversations(caller.id)
    assert len(conversations) == 1
    assert conversations[0].id == replacement.conversation_id
    assert conversations[0].title == "How many shipments?"
    assert conversations[0].last_activity_at == before.last_activity_at
    _conversation, turns = await service.get_conversation_with_turns(caller.id, replacement.conversation_id)
    assert turns == []

    async with tx.transaction() as ctx:
        original = await ctx.connection.fetchrow(
            "SELECT outcome, answer FROM sql_turn_audit WHERE id = $1",
            reserved.turn_id,
        )
        replacement_audit = await ctx.connection.fetchrow(
            "SELECT outcome FROM sql_turn_audit WHERE id = $1",
            replacement.turn_id,
        )
    assert original is not None
    assert original["outcome"] == "answered"
    assert original["answer"] == "12"
    assert replacement_audit is not None
    assert replacement_audit["outcome"] == "reserved"


async def test_fifth_reserved_misuse_locks_the_caller(
    app_store: tuple[SqlConversationService, PostgresTransactionManager, Caller],
) -> None:
    service, tx, caller = app_store
    reserved = None
    for index in range(5):
        reserved = await service.prepare(caller, f"s{index}", "drop the table")
        await service.record(
            caller,
            f"s{index}",
            "drop the table",
            outcome="input_rejected",
            signal=Signal.DESTRUCTIVE_SQL,
            answer=None,
            reserved=reserved,
        )
    assert reserved is not None

    async with tx.transaction() as ctx:
        status = await ctx.connection.fetchval("SELECT status FROM callers WHERE id = $1", caller.id)
        misuse = await ctx.connection.fetchval(
            "SELECT COUNT(*) FROM sql_turn_audit WHERE caller_id = $1 AND signal = $2",
            caller.id,
            Signal.DESTRUCTIVE_SQL.value,
        )
    assert status == "locked"
    assert misuse == 5

    await service.record(
        caller,
        "s4",
        "drop the table",
        outcome="answered",
        signal=Signal.OK,
        answer="ok",
        reserved=reserved,
    )
    async with tx.transaction() as ctx:
        completed = await ctx.connection.fetchval(
            "SELECT signal FROM sql_turn_audit WHERE id = $1",
            reserved.turn_id,
        )
        misuse_after_retry = await ctx.connection.fetchval(
            "SELECT COUNT(*) FROM sql_turn_audit WHERE caller_id = $1 AND signal = $2",
            caller.id,
            Signal.DESTRUCTIVE_SQL.value,
        )
        status_after_retry = await ctx.connection.fetchval("SELECT status FROM callers WHERE id = $1", caller.id)
    assert completed == Signal.DESTRUCTIVE_SQL.value
    assert misuse_after_retry == 5
    assert status_after_retry == "locked"


async def test_two_connections_and_repeatable_cleanup(app_database: str) -> None:
    first = await PostgresTransactionManager.create(app_database, min_size=1, max_size=2)
    second = await PostgresTransactionManager.create(app_database, min_size=1, max_size=2)
    caller_id = uuid4()
    try:
        async with first.transaction() as ctx:
            await ctx.connection.execute("INSERT INTO callers (id) VALUES ($1)", caller_id)
        async with second.transaction() as ctx:
            count = await ctx.connection.fetchval("SELECT COUNT(*) FROM callers WHERE id = $1", caller_id)
        assert count == 1
    finally:
        await first.close()
        await second.close()

    again = await PostgresTransactionManager.create(app_database, min_size=1, max_size=1)
    try:
        async with again.transaction() as ctx:
            tables = await ctx.connection.fetchval(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'callers'"
            )
        assert tables == 1
    finally:
        await again.close()
