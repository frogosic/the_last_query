from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol
from uuid import UUID, uuid4

from the_last_query.agent.signals import MISUSE_SIGNALS, Signal
from the_last_query.conversations.callers import Caller
from the_last_query.conversations.errors import NotFoundError
from the_last_query.conversations.limits import (
    DEFAULT_SQL_CONVERSATION_LIMITS,
    SqlConversationLimits,
    misuse_limit_reached,
)
from the_last_query.conversations.models import SqlConversation, SqlConversationTurn, TurnOutcome
from the_last_query.conversations.repo import SqlConversationRepository

SESSION_ID_TOO_LONG = "Session id is too long"
QUESTION_TOO_LONG = "Question is too long"
CONVERSATION_LIMIT = "Conversation limit reached"
DAILY_LIMIT = "Daily limit reached"
MINUTE_LIMIT = "Minute limit reached"
RECORD_FAILED = "Could not record the request"
TITLE_REQUIRED = "Title is required"
TITLE_TOO_LONG = "Title is too long"


@dataclass(frozen=True)
class ReservedCall:
    """One call whose audit row is already counted. The live turn is written later."""

    turn_id: UUID
    request_id: UUID
    conversation_id: UUID


class SqlConversationError(Exception):
    """A stored-conversation failure the router turns into an HTTP error."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class CallerRepository[ContextType](Protocol):
    async def get(self, ctx: ContextType, caller_id: UUID) -> Caller | None: ...

    async def lock_if_active(self, ctx: ContextType, caller_id: UUID, at: datetime) -> Caller | None: ...


class TransactionManager[ContextType](Protocol):
    def transaction(self) -> AbstractAsyncContextManager[ContextType]: ...


class SqlConversationService[ContextType]:
    """Writes public turns and reads them back for the caller who owns them."""

    def __init__(
        self,
        conversation_repository: SqlConversationRepository[ContextType],
        caller_repository: CallerRepository[ContextType],
        tx_manager: TransactionManager[ContextType],
        limits: SqlConversationLimits | None = None,
        clock: Callable[[], datetime] | None = None,
        request_id: Callable[[], str] | None = None,
    ) -> None:
        self._conversations = conversation_repository
        self._callers = caller_repository
        self._tx_manager = tx_manager
        self._limits = limits or DEFAULT_SQL_CONVERSATION_LIMITS
        self._clock = clock or (lambda: datetime.now(UTC))
        self._request_id = request_id or (lambda: str(uuid4()))

    async def prepare(self, caller: Caller, session_id: str, question: str) -> ReservedCall:
        """Reserve a call before the model runs. An over-long question is stored and refused."""
        if len(session_id) > self._limits.max_client_session_id_chars:
            raise SqlConversationError(400, SESSION_ID_TOO_LONG)
        too_long = len(question) > self._limits.max_stored_chars
        try:
            reserved = await self._prepare_locked(caller, session_id, question, too_long=too_long)
        except SqlConversationError:
            raise
        except Exception as exc:
            raise SqlConversationError(503, RECORD_FAILED) from exc
        if too_long or reserved is None:
            raise SqlConversationError(400 if too_long else 503, QUESTION_TOO_LONG if too_long else RECORD_FAILED)
        return reserved

    async def _prepare_locked(
        self,
        caller: Caller,
        session_id: str,
        question: str,
        *,
        too_long: bool,
    ) -> ReservedCall | None:
        async with self._tx_manager.transaction() as ctx:
            await self._conversations.lock_call_budget(ctx, caller.id)
            await self._reconcile_stale_reservations(ctx, caller)
            await self._reject_if_over_cap(ctx, caller.id)
            if too_long:
                await self._write_turn(
                    ctx,
                    caller,
                    session_id,
                    question=question[: self._limits.max_stored_chars],
                    source_question=question,
                    question_chars=len(question),
                    answer=None,
                    outcome=TurnOutcome.OVER_LENGTH.value,
                    signal=Signal.OVER_LENGTH,
                    stored_truncated=True,
                    count_misuse=False,
                )
                return None
            return await self._reserve_call(ctx, caller, session_id, question)

    async def record(
        self,
        caller: Caller,
        session_id: str,
        question: str,
        *,
        outcome: str,
        signal: Signal,
        answer: str | None,
        reserved: ReservedCall | None = None,
    ) -> None:
        """Store one public turn. A failed insert becomes an error the router maps to HTTP 503."""
        stored_question, question_truncated = _stored_question(question, self._limits.max_stored_chars)
        stored_answer, answer_truncated = _stored_answer(answer, self._limits.max_stored_chars)
        await self._record(
            caller,
            session_id,
            question=stored_question,
            source_question=question,
            question_chars=len(question),
            answer=stored_answer,
            outcome=outcome,
            signal=signal,
            stored_truncated=question_truncated or answer_truncated,
            count_misuse=signal in MISUSE_SIGNALS,
            reserved=reserved,
        )

    async def list_conversations(self, caller_id: UUID) -> list[SqlConversation]:
        async with self._tx_manager.transaction() as ctx:
            await self._require_caller(ctx, caller_id)
            return await self._conversations.list_conversations(ctx, caller_id)

    async def approved_history(self, caller_id: UUID, conversation_id: UUID) -> list[SqlConversationTurn]:
        """Approved live turns for model context. A missing conversation starts fresh."""
        try:
            conversation, turns = await self.get_conversation_with_turns(caller_id, conversation_id)
        except NotFoundError:
            return []
        except Exception as exc:
            raise SqlConversationError(503, RECORD_FAILED) from exc
        if conversation.caller_id != caller_id:
            return []
        return turns

    async def get_conversation_with_turns(
        self,
        caller_id: UUID,
        conversation_id: UUID,
    ) -> tuple[SqlConversation, list[SqlConversationTurn]]:
        """One conversation and its turns. Another caller's row is not found."""
        async with self._tx_manager.transaction() as ctx:
            conversation = await self._conversations.get_conversation(ctx, conversation_id)
            if conversation is None or conversation.caller_id != caller_id:
                raise NotFoundError("SqlConversation", str(conversation_id))
            turns = await self._conversations.list_turns(ctx, conversation_id)
            return conversation, turns

    async def rename_conversation(self, caller_id: UUID, conversation_id: UUID, title: str) -> SqlConversation:
        cleaned = _editable_title(title, self._limits.max_title_chars)
        async with self._tx_manager.transaction() as ctx:
            updated = await self._conversations.rename(ctx, conversation_id, caller_id, cleaned)
        if updated is None:
            raise NotFoundError("SqlConversation", str(conversation_id))
        return updated

    async def delete_conversation(self, caller_id: UUID, conversation_id: UUID) -> None:
        """Remove one live conversation. The audit rows stay."""
        async with self._tx_manager.transaction() as ctx:
            deleted = await self._conversations.delete_owned(ctx, conversation_id, caller_id)
        if not deleted:
            raise NotFoundError("SqlConversation", str(conversation_id))

    async def _reconcile_stale_reservations(self, ctx: ContextType, caller: Caller) -> None:
        """Finish reserved turns left by a crash or outage. Do not overwrite a completed turn."""
        cutoff = self._clock() - timedelta(seconds=self._limits.stale_reservation_seconds)
        stale = await self._conversations.list_stale_reserved_turns(ctx, caller.id, cutoff)
        for turn in stale:
            reserved = ReservedCall(turn_id=turn.id, request_id=turn.request_id, conversation_id=turn.conversation_id)
            await self._finish_reserved(
                ctx,
                caller,
                "",
                reserved,
                question=turn.question,
                source_question=turn.question or "",
                question_chars=turn.question_chars,
                answer=None,
                outcome=TurnOutcome.AGENT_ERROR.value,
                signal=Signal.AGENT_ERROR,
                stored_truncated=turn.stored_truncated,
                count_misuse=False,
            )

    async def _reject_if_over_cap(self, ctx: ContextType, caller_id: UUID) -> None:
        now = self._clock()
        minute = await self._conversations.count_turns_since(ctx, caller_id, now - timedelta(minutes=1))
        if minute >= self._limits.max_calls_per_minute:
            raise SqlConversationError(429, MINUTE_LIMIT)
        day = await self._conversations.count_turns_since(ctx, caller_id, now - timedelta(hours=24))
        if day >= self._limits.max_calls_per_day:
            raise SqlConversationError(429, DAILY_LIMIT)

    async def _reserve_call(self, ctx: ContextType, caller: Caller, session_id: str, question: str) -> ReservedCall:
        conversation = await self._open(ctx, caller.id, session_id)
        now = self._clock()
        reserved = ReservedCall(turn_id=uuid4(), request_id=UUID(self._request_id()), conversation_id=conversation.id)
        await self._conversations.insert_audit_turn(
            ctx,
            turn_id=reserved.turn_id,
            conversation_id=conversation.id,
            caller_id=caller.id,
            request_id=reserved.request_id,
            question=question,
            question_chars=len(question),
            answer=None,
            outcome=TurnOutcome.RESERVED.value,
            signal=Signal.RESERVED.value,
            stored_truncated=False,
            created_at=now,
        )
        await self._conversations.touch(ctx, conversation.id, now)
        if conversation.title is None:
            title = _title_from_question(question, self._limits.max_title_chars)
            if title is not None:
                await self._conversations.fill_title(ctx, conversation.id, title)
        return reserved

    async def _record(
        self,
        caller: Caller,
        session_id: str,
        *,
        question: str | None,
        source_question: str,
        question_chars: int,
        answer: str | None,
        outcome: str,
        signal: Signal,
        stored_truncated: bool,
        count_misuse: bool,
        reserved: ReservedCall | None = None,
    ) -> None:
        try:
            async with self._tx_manager.transaction() as ctx:
                if reserved is None:
                    await self._write_turn(
                        ctx,
                        caller,
                        session_id,
                        question=question,
                        source_question=source_question,
                        question_chars=question_chars,
                        answer=answer,
                        outcome=outcome,
                        signal=signal,
                        stored_truncated=stored_truncated,
                        count_misuse=count_misuse,
                    )
                else:
                    await self._finish_reserved(
                        ctx,
                        caller,
                        session_id,
                        reserved,
                        question=question,
                        source_question=source_question,
                        question_chars=question_chars,
                        answer=answer,
                        outcome=outcome,
                        signal=signal,
                        stored_truncated=stored_truncated,
                        count_misuse=count_misuse,
                    )
        except SqlConversationError:
            raise
        except Exception as exc:
            raise SqlConversationError(503, RECORD_FAILED) from exc

    async def _write_turn(
        self,
        ctx: ContextType,
        caller: Caller,
        session_id: str,
        *,
        question: str | None,
        source_question: str,
        question_chars: int,
        answer: str | None,
        outcome: str,
        signal: Signal,
        stored_truncated: bool,
        count_misuse: bool,
    ) -> None:
        conversation = await self._open(ctx, caller.id, session_id)
        now = self._clock()
        await self._conversations.insert_turn(
            ctx,
            conversation_id=conversation.id,
            caller_id=caller.id,
            request_id=UUID(self._request_id()),
            question=question,
            question_chars=question_chars,
            answer=answer,
            outcome=outcome,
            signal=signal.value,
            stored_truncated=stored_truncated,
        )
        await self._remember_turn(ctx, caller, conversation, source_question, now, count_misuse)

    async def _finish_reserved(
        self,
        ctx: ContextType,
        caller: Caller,
        session_id: str,
        reserved: ReservedCall,
        *,
        question: str | None,
        source_question: str,
        question_chars: int,
        answer: str | None,
        outcome: str,
        signal: Signal,
        stored_truncated: bool,
        count_misuse: bool,
    ) -> None:
        now = self._clock()
        audit = await self._conversations.get_audit_turn(ctx, reserved.turn_id)
        if audit is not None and audit.outcome is not TurnOutcome.RESERVED:
            return
        conversation = await self._conversations.get_conversation(ctx, reserved.conversation_id)
        await self._conversations.finish_audit_turn(
            ctx,
            reserved.turn_id,
            answer=answer,
            outcome=outcome,
            signal=signal.value,
            stored_truncated=stored_truncated,
        )
        if conversation is not None and conversation.caller_id == caller.id:
            await self._conversations.insert_live_turn(
                ctx,
                turn_id=reserved.turn_id,
                conversation_id=reserved.conversation_id,
                caller_id=caller.id,
                request_id=reserved.request_id,
                question=question,
                question_chars=question_chars,
                answer=answer,
                outcome=outcome,
                signal=signal.value,
                stored_truncated=stored_truncated,
            )
            await self._remember_turn(ctx, caller, conversation, source_question, now, count_misuse)
        elif count_misuse:
            await self._maybe_lock(ctx, caller, now)

    async def _remember_turn(
        self,
        ctx: ContextType,
        caller: Caller,
        conversation: SqlConversation,
        source_question: str,
        now: datetime,
        count_misuse: bool,
    ) -> None:
        await self._conversations.touch(ctx, conversation.id, now)
        if conversation.title is None:
            title = _title_from_question(source_question, self._limits.max_title_chars)
            if title is not None:
                await self._conversations.fill_title(ctx, conversation.id, title)
        if count_misuse:
            await self._maybe_lock(ctx, caller, now)

    async def _maybe_lock(self, ctx: ContextType, caller: Caller, now: datetime) -> None:
        since = _window_start(caller.status_changed_at, now, self._limits.misuse_span_days)
        count = await self._conversations.count_signals(ctx, caller.id, MISUSE_SIGNALS, since)
        if not misuse_limit_reached(count, self._limits):
            return
        await self._callers.lock_if_active(ctx, caller.id, now)

    async def _open(
        self,
        ctx: ContextType,
        caller_id: UUID,
        session_id: str,
        *,
        enforce_caps: bool = True,
    ) -> SqlConversation:
        cutoff = self._clock() - timedelta(days=self._limits.inactivity_days)
        await self._conversations.delete_idle_for_active_callers(ctx, cutoff)
        existing = await self._conversations.get_by_client_session(ctx, caller_id, session_id)
        if existing is not None:
            turns = await self._conversations.count_turns(ctx, existing.id)
            if enforce_caps and turns >= self._limits.max_turns:
                raise SqlConversationError(429, CONVERSATION_LIMIT)
            return existing
        open_count = await self._conversations.count_open(ctx, caller_id)
        if enforce_caps and open_count >= self._limits.max_open_conversations:
            raise SqlConversationError(429, CONVERSATION_LIMIT)
        return await self._conversations.create_conversation(ctx, caller_id, session_id)

    async def _require_caller(self, ctx: ContextType, caller_id: UUID) -> Caller:
        caller = await self._callers.get(ctx, caller_id)
        if caller is None:
            raise NotFoundError("Caller", str(caller_id))
        return caller


def _window_start(status_changed_at: datetime, now: datetime, span_days: int) -> datetime:
    span_start = now - timedelta(days=span_days)
    if status_changed_at > span_start:
        return status_changed_at
    return span_start


def _title_from_question(question: str, limit: int) -> str | None:
    text = " ".join(question.split())
    if not text:
        return None
    return text[:limit]


def _editable_title(title: str, limit: int) -> str:
    text = " ".join(title.split())
    if not text:
        raise SqlConversationError(400, TITLE_REQUIRED)
    if len(text) > limit:
        raise SqlConversationError(400, TITLE_TOO_LONG)
    return text


def _stored_question(question: str, limit: int) -> tuple[str, bool]:
    if len(question) <= limit:
        return question, False
    return question[:limit], True


def _stored_answer(answer: str | None, limit: int) -> tuple[str | None, bool]:
    if answer is None or len(answer) <= limit:
        return answer, False
    return answer[:limit], True
