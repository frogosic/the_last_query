from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest

from the_last_query.agent.signals import Signal
from the_last_query.conversations.callers import Caller, CallerStatus
from the_last_query.conversations.errors import NotFoundError
from the_last_query.conversations.limits import SqlConversationLimits
from the_last_query.conversations.models import SqlConversation, SqlConversationTurn, TurnOutcome
from the_last_query.conversations.service import (
    DAILY_LIMIT,
    MINUTE_LIMIT,
    QUESTION_TOO_LONG,
    TITLE_REQUIRED,
    TITLE_TOO_LONG,
    SqlConversationError,
    SqlConversationService,
)


class _Ctx:
    pass


class _Tx:
    def __init__(self, ctx: _Ctx) -> None:
        self._ctx = ctx

    def transaction(self) -> _Tx:
        return self

    async def __aenter__(self) -> _Ctx:
        return self._ctx

    async def __aexit__(self, *_args: object) -> None:
        return None


class _Callers:
    def __init__(self, callers: dict[UUID, Caller]) -> None:
        self.callers = callers

    async def get(self, ctx: _Ctx, caller_id: UUID) -> Caller | None:
        return self.callers.get(caller_id)

    async def lock_if_active(self, ctx: _Ctx, caller_id: UUID, at: datetime) -> Caller | None:
        caller = self.callers[caller_id]
        if caller.status is not CallerStatus.ACTIVE:
            return None
        locked = caller.model_copy(update={"status": CallerStatus.LOCKED, "status_changed_at": at})
        self.callers[caller_id] = locked
        return locked


class _AuditConversation:
    def __init__(self, row: SqlConversation) -> None:
        self.id = row.id
        self.caller_id = row.caller_id
        self.client_session_id = row.client_session_id
        self.title = row.title
        self.created_at = row.created_at
        self.last_activity_at = row.last_activity_at
        self.removed_at: datetime | None = None


class _Conversations:
    def __init__(self) -> None:
        self.conversations: dict[UUID, SqlConversation] = {}
        self.by_session: dict[tuple[UUID, str], UUID] = {}
        self.turns: list[SqlConversationTurn] = []
        self.audit_conversations: dict[UUID, _AuditConversation] = {}
        self.audit_turns: list[SqlConversationTurn] = []
        self.statuses: dict[UUID, CallerStatus] = {}
        self.fail_finish = False
        self.fail_history = False

    def _remember_audit(self, row: SqlConversation) -> None:
        if row.id not in self.audit_conversations:
            self.audit_conversations[row.id] = _AuditConversation(row)

    def _remove_live(self, conversation_id: UUID, at: datetime) -> None:
        current = self.conversations.pop(conversation_id, None)
        if current is None:
            return
        self.by_session.pop((current.caller_id, current.client_session_id), None)
        self.turns = [turn for turn in self.turns if turn.conversation_id != conversation_id]
        audit = self.audit_conversations.get(conversation_id)
        if audit is not None and audit.removed_at is None:
            audit.removed_at = at

    async def delete_idle_for_active_callers(self, _ctx: _Ctx, cutoff: datetime) -> None:
        doomed = [
            row.id
            for row in self.conversations.values()
            if row.last_activity_at < cutoff
            and self.statuses.get(row.caller_id, CallerStatus.ACTIVE) is CallerStatus.ACTIVE
        ]
        removed_at = datetime.now(UTC)
        for conversation_id in doomed:
            self._remove_live(conversation_id, removed_at)

    async def get_by_client_session(
        self,
        _ctx: _Ctx,
        caller_id: UUID,
        client_session_id: str,
    ) -> SqlConversation | None:
        conversation_id = self.by_session.get((caller_id, client_session_id))
        if conversation_id is None:
            return None
        return self.conversations[conversation_id]

    async def count_open(self, _ctx: _Ctx, caller_id: UUID) -> int:
        return sum(1 for row in self.conversations.values() if row.caller_id == caller_id)

    async def count_turns(self, _ctx: _Ctx, conversation_id: UUID) -> int:
        return sum(1 for row in self.turns if row.conversation_id == conversation_id)

    async def count_turns_since(self, _ctx: _Ctx, caller_id: UUID, since: datetime) -> int:
        return sum(1 for row in self.audit_turns if row.caller_id == caller_id and row.created_at > since)

    async def create_conversation(self, _ctx: _Ctx, caller_id: UUID, client_session_id: str) -> SqlConversation:
        now = datetime.now(UTC)
        row = SqlConversation(
            id=uuid4(),
            caller_id=caller_id,
            client_session_id=client_session_id,
            title=None,
            created_at=now,
            last_activity_at=now,
        )
        self.conversations[row.id] = row
        self.by_session[(caller_id, client_session_id)] = row.id
        self._remember_audit(row)
        return row

    async def touch(self, _ctx: _Ctx, conversation_id: UUID, at: datetime) -> None:
        current = self.conversations[conversation_id]
        self.conversations[conversation_id] = current.model_copy(update={"last_activity_at": at})
        audit = self.audit_conversations.get(conversation_id)
        if audit is not None:
            audit.last_activity_at = at

    def _turn(self, kwargs: dict[str, object]) -> SqlConversationTurn:
        signal = Signal(str(kwargs.pop("signal")))
        outcome = TurnOutcome(str(kwargs.pop("outcome")))
        turn_id = kwargs.pop("turn_id", None) or uuid4()
        created_at = kwargs.pop("created_at", None) or datetime.now(UTC)
        return SqlConversationTurn(id=turn_id, created_at=created_at, signal=signal, outcome=outcome, **kwargs)  # type: ignore[arg-type]

    async def lock_call_budget(self, _ctx: _Ctx, _caller_id: UUID) -> None:
        return None

    async def insert_audit_turn(self, _ctx: _Ctx, **kwargs: object) -> SqlConversationTurn:
        row = self._turn(kwargs)
        self.audit_turns.append(row)
        return row

    async def insert_live_turn(self, _ctx: _Ctx, **kwargs: object) -> SqlConversationTurn:
        turn_id = kwargs.get("turn_id")
        existing = next((row for row in self.turns if row.id == turn_id), None)
        if existing is not None:
            return existing
        row = self._turn(kwargs)
        self.turns.append(row)
        return row

    async def finish_audit_turn(
        self,
        _ctx: _Ctx,
        turn_id: UUID,
        *,
        answer: str | None,
        outcome: str,
        signal: str,
        stored_truncated: bool,
    ) -> None:
        if self.fail_finish:
            raise RuntimeError("store unavailable")
        for index, row in enumerate(self.audit_turns):
            if row.id != turn_id or row.outcome is not TurnOutcome.RESERVED:
                continue
            self.audit_turns[index] = row.model_copy(
                update={
                    "answer": answer,
                    "outcome": TurnOutcome(outcome),
                    "signal": Signal(signal),
                    "stored_truncated": stored_truncated,
                }
            )
            return

    async def get_audit_turn(self, _ctx: _Ctx, turn_id: UUID) -> SqlConversationTurn | None:
        return next((row for row in self.audit_turns if row.id == turn_id), None)

    async def list_stale_reserved_turns(
        self,
        _ctx: _Ctx,
        caller_id: UUID,
        cutoff: datetime,
    ) -> list[SqlConversationTurn]:
        return [
            row
            for row in self.audit_turns
            if row.caller_id == caller_id and row.outcome is TurnOutcome.RESERVED and row.created_at < cutoff
        ]

    async def insert_turn(self, _ctx: _Ctx, **kwargs: object) -> SqlConversationTurn:
        row = self._turn(kwargs)
        self.turns.append(row)
        self.audit_turns.append(row)
        return row

    async def count_signals(self, _ctx: _Ctx, caller_id: UUID, signals: frozenset[Signal], since: datetime) -> int:
        return sum(
            1
            for row in self.audit_turns
            if row.caller_id == caller_id and row.signal in signals and row.created_at > since
        )

    async def list_conversations(self, _ctx: _Ctx, caller_id: UUID) -> list[SqlConversation]:
        return [row for row in self.conversations.values() if row.caller_id == caller_id]

    async def get_conversation(self, _ctx: _Ctx, conversation_id: UUID) -> SqlConversation | None:
        return self.conversations.get(conversation_id)

    async def list_turns(self, _ctx: _Ctx, conversation_id: UUID) -> list[SqlConversationTurn]:
        if self.fail_history:
            raise RuntimeError("store unavailable")
        return [row for row in self.turns if row.conversation_id == conversation_id]

    async def fill_title(self, _ctx: _Ctx, conversation_id: UUID, title: str) -> None:
        current = self.conversations[conversation_id]
        if current.title is None:
            self.conversations[conversation_id] = current.model_copy(update={"title": title})
            audit = self.audit_conversations.get(conversation_id)
            if audit is not None and audit.title is None:
                audit.title = title

    async def rename(self, _ctx: _Ctx, conversation_id: UUID, caller_id: UUID, title: str) -> SqlConversation | None:
        current = self.conversations.get(conversation_id)
        if current is None or current.caller_id != caller_id:
            return None
        updated = current.model_copy(update={"title": title})
        self.conversations[conversation_id] = updated
        audit = self.audit_conversations.get(conversation_id)
        if audit is not None:
            audit.title = title
        return updated

    async def delete_owned(self, _ctx: _Ctx, conversation_id: UUID, caller_id: UUID) -> bool:
        current = self.conversations.get(conversation_id)
        if current is None or current.caller_id != caller_id:
            return False
        self._remove_live(conversation_id, datetime.now(UTC))
        return True


def _caller() -> Caller:
    now = datetime.now(UTC)
    return Caller(id=uuid4(), status=CallerStatus.ACTIVE, status_changed_at=now - timedelta(days=1))


def _service(
    caller: Caller,
    limits: SqlConversationLimits | None = None,
    clock=None,
) -> tuple[SqlConversationService[_Ctx], _Conversations, _Callers]:
    conversations = _Conversations()
    callers = _Callers({caller.id: caller})
    service = SqlConversationService(
        conversation_repository=conversations,  # type: ignore[arg-type]
        caller_repository=callers,
        tx_manager=_Tx(_Ctx()),
        limits=limits or SqlConversationLimits(max_turns=2, max_open_conversations=1, max_stored_chars=10),
        clock=clock,
        request_id=lambda: str(uuid4()),
    )
    return service, conversations, callers


def _past_turn(caller_id: UUID, when: datetime) -> SqlConversationTurn:
    return SqlConversationTurn(
        id=uuid4(),
        conversation_id=uuid4(),
        caller_id=caller_id,
        request_id=uuid4(),
        question="q",
        question_chars=1,
        answer=None,
        outcome=TurnOutcome.ANSWERED,
        signal=Signal.OK,
        stored_truncated=False,
        created_at=when,
    )


async def test_same_session_id_is_separate_per_caller() -> None:
    ada = _caller()
    ben = _caller()
    service, conversations, callers = _service(ada, SqlConversationLimits())
    callers.callers[ben.id] = ben
    await service.record(ada, "shared", "hello", outcome="answered", signal=Signal.OK, answer="ok")
    await service.record(ben, "shared", "hello", outcome="answered", signal=Signal.OK, answer="ok")
    assert len(conversations.conversations) == 2


async def test_turn_cap_refuses_without_another_row() -> None:
    caller = _caller()
    service, conversations, _callers = _service(caller)
    await service.record(caller, "s", "hello", outcome="answered", signal=Signal.OK, answer="ok")
    await service.record(caller, "s", "hello", outcome="answered", signal=Signal.OK, answer="ok")
    with pytest.raises(SqlConversationError) as exc:
        await service.record(caller, "s", "hello", outcome="answered", signal=Signal.OK, answer="ok")
    assert exc.value.status_code == 429
    assert len(conversations.turns) == 2


async def test_over_long_question_is_stored_as_a_prefix() -> None:
    caller = _caller()
    service, conversations, _callers = _service(caller)
    with pytest.raises(SqlConversationError) as exc:
        await service.prepare(caller, "s", "12345678901")
    assert exc.value.detail == QUESTION_TOO_LONG
    assert conversations.turns[0].question == "1234567890"
    assert conversations.turns[0].signal is Signal.OVER_LENGTH
    assert conversations.turns[0].stored_truncated is True


async def test_prepare_reserves_the_audit_turn_before_the_outcome() -> None:
    now = datetime(2026, 12, 1, 12, tzinfo=UTC)
    caller = _caller()
    service, conversations, _callers = _service(
        caller,
        SqlConversationLimits(max_calls_per_minute=1),
        clock=lambda: now,
    )
    reserved = await service.prepare(caller, "s", "How many orders shipped")

    assert conversations.turns == []
    assert conversations.audit_turns[0].id == reserved.turn_id
    assert conversations.audit_turns[0].signal is Signal.RESERVED
    assert next(iter(conversations.conversations.values())).title == "How many orders shipped"

    with pytest.raises(SqlConversationError) as blocked:
        await service.prepare(caller, "other", "again")
    assert blocked.value.detail == MINUTE_LIMIT

    await service.record(
        caller,
        "s",
        "How many orders shipped",
        outcome="answered",
        signal=Signal.OK,
        answer="42",
        reserved=reserved,
    )
    assert conversations.audit_turns[0].signal is Signal.OK
    assert conversations.audit_turns[0].answer == "42"
    assert [turn.id for turn in conversations.turns] == [reserved.turn_id]


async def test_call_rate_refuses_without_another_row() -> None:
    now = datetime(2026, 12, 1, 12, tzinfo=UTC)
    caller = _caller()
    limits = SqlConversationLimits(max_calls_per_minute=1, max_calls_per_day=2, max_stored_chars=10)
    service, conversations, _callers = _service(caller, limits, clock=lambda: now)
    conversations.audit_turns.append(_past_turn(caller.id, now - timedelta(seconds=30)))

    with pytest.raises(SqlConversationError) as minute:
        await service.prepare(caller, "s", "hello")
    assert minute.value.detail == MINUTE_LIMIT
    assert conversations.turns == []

    conversations.audit_turns = [
        _past_turn(caller.id, now - timedelta(hours=2)),
        _past_turn(caller.id, now - timedelta(hours=3)),
    ]
    with pytest.raises(SqlConversationError) as day:
        await service.prepare(caller, "s", "12345678901")
    assert day.value.detail == DAILY_LIMIT


async def test_fifth_misuse_locks_and_guidance_does_not() -> None:
    caller = _caller()
    limits = SqlConversationLimits(misuse_threshold=5, misuse_span_days=7)
    service, _conversations, callers = _service(caller, limits)
    for _ in range(4):
        await service.record(
            caller,
            "s",
            "no",
            outcome="input_rejected",
            signal=Signal.VAGUE_OR_UNRELATED,
            answer=None,
        )
    assert callers.callers[caller.id].status is CallerStatus.ACTIVE
    for _ in range(4):
        await service.record(
            caller,
            "s",
            "drop",
            outcome="input_rejected",
            signal=Signal.DESTRUCTIVE_SQL,
            answer=None,
        )
    assert callers.callers[caller.id].status is CallerStatus.ACTIVE
    await service.record(caller, "s", "drop", outcome="input_rejected", signal=Signal.DESTRUCTIVE_SQL, answer=None)
    assert callers.callers[caller.id].status is CallerStatus.LOCKED


async def test_fifth_reserved_misuse_locks_after_prepare_and_record() -> None:
    caller = _caller()
    limits = SqlConversationLimits(misuse_threshold=5, misuse_span_days=7, max_stored_chars=40)
    service, conversations, callers = _service(caller, limits)
    for index in range(4):
        reserved = await service.prepare(caller, f"s{index}", "drop")
        await service.record(
            caller,
            f"s{index}",
            "drop",
            outcome="input_rejected",
            signal=Signal.DESTRUCTIVE_SQL,
            answer=None,
            reserved=reserved,
        )
    assert callers.callers[caller.id].status is CallerStatus.ACTIVE
    reserved = await service.prepare(caller, "s4", "drop")
    await service.record(
        caller,
        "s4",
        "drop",
        outcome="input_rejected",
        signal=Signal.DESTRUCTIVE_SQL,
        answer=None,
        reserved=reserved,
    )
    assert callers.callers[caller.id].status is CallerStatus.LOCKED
    await service.record(
        caller,
        "s4",
        "drop",
        outcome="answered",
        signal=Signal.OK,
        answer="ok",
        reserved=reserved,
    )
    assert conversations.audit_turns[-1].signal is Signal.DESTRUCTIVE_SQL
    assert callers.callers[caller.id].status is CallerStatus.LOCKED


async def test_owner_renames_the_conversation() -> None:
    caller = _caller()
    service, conversations, _callers = _service(caller, SqlConversationLimits())
    await service.record(caller, "s", "How many\norders   shipped", outcome="answered", signal=Signal.OK, answer="ok")
    conversation = next(iter(conversations.conversations.values()))
    assert conversation.title == "How many orders shipped"

    renamed = await service.rename_conversation(caller.id, conversation.id, "  Shipped orders  ")
    assert renamed.title == "Shipped orders"
    with pytest.raises(SqlConversationError) as blank:
        await service.rename_conversation(caller.id, conversation.id, "   ")
    assert blank.value.detail == TITLE_REQUIRED
    with pytest.raises(SqlConversationError) as long:
        await service.rename_conversation(caller.id, conversation.id, "b" * 81)
    assert long.value.detail == TITLE_TOO_LONG
    with pytest.raises(NotFoundError):
        await service.rename_conversation(uuid4(), conversation.id, "Other person")


async def test_idle_cleanup_removes_the_live_row_and_keeps_the_audit() -> None:
    now = datetime(2026, 12, 15, tzinfo=UTC)
    caller = _caller()
    service, conversations, _callers = _service(caller, SqlConversationLimits(), clock=lambda: now)
    await service.record(caller, "old", "hello", outcome="answered", signal=Signal.OK, answer="ok")
    old = next(iter(conversations.conversations.values()))
    conversations.conversations[old.id] = old.model_copy(update={"last_activity_at": now - timedelta(days=15)})

    await service.record(caller, "new", "again", outcome="answered", signal=Signal.OK, answer="ok")

    assert old.id not in conversations.conversations
    assert conversations.audit_conversations[old.id].removed_at is not None
    assert any(turn.conversation_id == old.id for turn in conversations.audit_turns)


async def test_idle_cleanup_skips_a_locked_caller() -> None:
    now = datetime(2026, 12, 15, tzinfo=UTC)
    caller = _caller()
    service, conversations, _callers = _service(caller, SqlConversationLimits(), clock=lambda: now)
    await service.record(caller, "old", "hello", outcome="answered", signal=Signal.OK, answer="ok")
    old = next(iter(conversations.conversations.values()))
    conversations.conversations[old.id] = old.model_copy(update={"last_activity_at": now - timedelta(days=15)})
    conversations.statuses[caller.id] = CallerStatus.LOCKED

    await service.record(caller, "new", "again", outcome="answered", signal=Signal.OK, answer="ok")

    assert old.id in conversations.conversations
    assert conversations.audit_conversations[old.id].removed_at is None


async def test_owner_delete_keeps_the_audit_row() -> None:
    caller = _caller()
    service, conversations, _callers = _service(caller, SqlConversationLimits())
    await service.record(caller, "s", "hello", outcome="answered", signal=Signal.OK, answer="ok")
    conversation = next(iter(conversations.conversations.values()))

    await service.delete_conversation(caller.id, conversation.id)

    assert conversation.id not in conversations.conversations
    assert conversations.turns == []
    assert conversations.audit_conversations[conversation.id].removed_at is not None
    assert len(conversations.audit_turns) == 1


async def test_record_retry_does_not_overwrite_a_completed_turn() -> None:
    caller = _caller()
    service, conversations, _callers = _service(caller, SqlConversationLimits())
    reserved = await service.prepare(caller, "s", "How many orders?")
    await service.record(
        caller,
        "s",
        "How many orders?",
        outcome="answered",
        signal=Signal.OK,
        answer="12",
        reserved=reserved,
    )
    await service.record(
        caller,
        "s",
        "How many orders?",
        outcome="agent_error",
        signal=Signal.AGENT_ERROR,
        answer=None,
        reserved=reserved,
    )
    assert conversations.audit_turns[0].outcome is TurnOutcome.ANSWERED
    assert conversations.audit_turns[0].answer == "12"
    assert len(conversations.turns) == 1


async def test_history_store_failure_is_503() -> None:
    caller = _caller()
    service, conversations, _callers = _service(caller, SqlConversationLimits())
    reserved = await service.prepare(caller, "s", "How many orders?")
    conversations.fail_history = True
    with pytest.raises(SqlConversationError) as failed:
        await service.approved_history(caller.id, reserved.conversation_id)
    assert failed.value.status_code == 503


async def test_failed_final_write_is_reconciled_on_the_next_call() -> None:
    now = datetime(2026, 12, 1, 12, tzinfo=UTC)
    caller = _caller()
    service, conversations, _callers = _service(
        caller,
        SqlConversationLimits(stale_reservation_seconds=60, max_stored_chars=40),
        clock=lambda: now,
    )
    reserved = await service.prepare(caller, "s", "How many orders?")
    conversations.fail_finish = True
    with pytest.raises(SqlConversationError) as failed:
        await service.record(
            caller,
            "s",
            "How many orders?",
            outcome="agent_error",
            signal=Signal.AGENT_ERROR,
            answer=None,
            reserved=reserved,
        )
    assert failed.value.status_code == 503
    assert conversations.audit_turns[0].outcome is TurnOutcome.RESERVED

    conversations.fail_finish = False
    conversations.audit_turns[0] = conversations.audit_turns[0].model_copy(
        update={"created_at": now - timedelta(seconds=61)}
    )
    later = await service.prepare(caller, "other", "How many shipments?")
    stale = next(row for row in conversations.audit_turns if row.id == reserved.turn_id)
    assert stale.outcome is TurnOutcome.AGENT_ERROR
    assert later.turn_id != reserved.turn_id
    assert any(row.id == reserved.turn_id for row in conversations.turns)


async def test_stale_reservation_is_finalized_without_dropping_accounting() -> None:
    now = datetime(2026, 12, 1, 12, tzinfo=UTC)
    caller = _caller()
    service, conversations, _callers = _service(
        caller,
        SqlConversationLimits(stale_reservation_seconds=60, max_stored_chars=40),
        clock=lambda: now,
    )
    reserved = await service.prepare(caller, "s", "How many orders?")
    conversations.audit_turns[0] = conversations.audit_turns[0].model_copy(
        update={"created_at": now - timedelta(seconds=61)}
    )

    later = await service.prepare(caller, "other", "How many shipments?")
    stale = next(row for row in conversations.audit_turns if row.id == reserved.turn_id)
    assert stale.outcome is TurnOutcome.AGENT_ERROR
    assert later.turn_id != reserved.turn_id
    assert any(row.id == reserved.turn_id for row in conversations.turns)
    assert len(conversations.audit_turns) == 2


async def test_deleted_turn_still_counts_toward_the_cap_and_misuse() -> None:
    now = datetime(2026, 12, 1, 12, tzinfo=UTC)
    caller = _caller()
    service, conversations, _callers = _service(
        caller,
        SqlConversationLimits(max_calls_per_minute=1, misuse_threshold=5),
        clock=lambda: now,
    )
    await service.record(caller, "s", "drop", outcome="input_rejected", signal=Signal.DESTRUCTIVE_SQL, answer=None)
    conversation = next(iter(conversations.conversations.values()))
    await service.delete_conversation(caller.id, conversation.id)

    with pytest.raises(SqlConversationError) as minute:
        await service.prepare(caller, "fresh", "hello")
    assert minute.value.detail == MINUTE_LIMIT
