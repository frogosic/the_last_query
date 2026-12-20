import asyncio
import logging
from collections.abc import Awaitable
from time import perf_counter
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response

from the_last_query.agent.history import history_from_turns
from the_last_query.agent.runner import (
    SQLAgentInvalidResponseError,
    SQLAgentNoResponseError,
    SQLAgentResult,
    run_agent_query,
)
from the_last_query.agent.signals import Signal
from the_last_query.agent.sql_input_guard import validate_query
from the_last_query.api.deps import get_conversation_service, get_current_caller, require_token
from the_last_query.api.schemas import (
    ConversationDetail,
    ConversationSummary,
    ConversationTitleResponse,
    ConversationTurn,
    QueryRequest,
    QueryResponse,
    RenameConversationRequest,
    build_sql_query_response,
)
from the_last_query.config import Settings, get_settings
from the_last_query.conversations.callers import Caller, CallerStatus
from the_last_query.conversations.errors import NotFoundError
from the_last_query.conversations.models import SqlConversationTurn, TurnOutcome
from the_last_query.conversations.service import ReservedCall, SqlConversationError, SqlConversationService
from the_last_query.deadline import question_deadline, raise_if_expired, remaining_seconds
from the_last_query.llm.errors import LLMError, LLMTimeoutError, LLMUnavailableError
from the_last_query.log_text import sanitize_for_log

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require_token)])

ConversationService = Annotated[SqlConversationService, Depends(get_conversation_service)]
CurrentCaller = Annotated[Caller, Depends(get_current_caller)]


def _active(caller: Caller) -> Caller:
    if caller.status is CallerStatus.LOCKED:
        raise HTTPException(status_code=403, detail="Caller locked")
    return caller


def _owner_turn(turn: SqlConversationTurn) -> ConversationTurn:
    return ConversationTurn(
        id=turn.id,
        question=turn.question,
        answer=turn.answer,
        outcome=turn.outcome.value,
        created_at=turn.created_at,
    )


def _signal_of(verdict: object) -> Signal:
    raw = getattr(verdict, "category", Signal.OK)
    if isinstance(raw, Signal):
        return raw
    try:
        return Signal(str(raw))
    except ValueError:
        return Signal.UNCLASSIFIED


def _http_error(exc: SqlConversationError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=exc.detail)


def _not_found(exc: NotFoundError) -> HTTPException:
    return HTTPException(status_code=404, detail=str(exc))


async def _record(
    conversations: SqlConversationService,
    caller: Caller,
    session_id: str,
    question: str,
    *,
    outcome: TurnOutcome,
    signal: Signal,
    answer: str | None,
    reserved: ReservedCall,
) -> None:
    try:
        await conversations.record(
            caller,
            session_id,
            question,
            outcome=outcome.value,
            signal=signal,
            answer=answer,
            reserved=reserved,
        )
    except SqlConversationError as exc:
        raise _http_error(exc) from exc
    logger.info("sql conversation recorded outcome=%s signal=%s", outcome.value, signal.value)


async def _record_failure(
    conversations: SqlConversationService,
    caller: Caller,
    request: QueryRequest,
    reserved: ReservedCall,
) -> None:
    await _record(
        conversations,
        caller,
        request.session_id,
        request.question,
        outcome=TurnOutcome.AGENT_ERROR,
        signal=Signal.AGENT_ERROR,
        answer=None,
        reserved=reserved,
    )


_GENERIC_FAILURE = "The request could not be completed."


def _close_awaitable(awaitable: Awaitable[object]) -> None:
    close = getattr(awaitable, "close", None)
    if callable(close):
        close()


async def _await_with_deadline[T](awaitable: Awaitable[T]) -> T:
    remaining = remaining_seconds()
    if remaining is not None and remaining <= 0:
        _close_awaitable(awaitable)
        raise LLMTimeoutError("LLM request timed out")
    if remaining is None:
        return await awaitable
    try:
        return await asyncio.wait_for(awaitable, timeout=remaining)
    except TimeoutError as exc:
        raise LLMTimeoutError("LLM request timed out") from exc


async def _finish_failed_turn(
    conversations: SqlConversationService,
    caller: Caller,
    request: QueryRequest,
    reserved: ReservedCall,
) -> None:
    try:
        await _record_failure(conversations, caller, request, reserved)
    except HTTPException:
        raise
    except Exception:
        logger.exception("failed to record a query failure")
        raise HTTPException(status_code=503, detail="Could not record the request") from None


async def _execute_query(
    request: QueryRequest,
    settings: Settings,
    caller: Caller,
    conversations: SqlConversationService,
    *,
    include_data: bool = False,
) -> SQLAgentResult:
    _active(caller)
    try:
        reserved = await conversations.prepare(caller, request.session_id, request.question)
    except SqlConversationError as exc:
        raise _http_error(exc) from exc

    recorded = False
    budget = max(settings.question_timeout_seconds - settings.question_record_reserve_seconds, 0.1)
    try:
        with question_deadline(budget):
            try:
                turns = await _await_with_deadline(conversations.approved_history(caller.id, reserved.conversation_id))
                raise_if_expired()
                verdict = await _await_with_deadline(asyncio.to_thread(validate_query, request.question, turns))
                raise_if_expired()
            except LLMTimeoutError as exc:
                await _finish_failed_turn(conversations, caller, request, reserved)
                recorded = True
                raise HTTPException(status_code=504, detail="LLM request timed out; please retry.") from exc
            except (LLMUnavailableError, LLMError) as exc:
                await _finish_failed_turn(conversations, caller, request, reserved)
                recorded = True
                raise HTTPException(status_code=502, detail="LLM request failed.") from exc
            except SqlConversationError as exc:
                await _finish_failed_turn(conversations, caller, request, reserved)
                recorded = True
                raise _http_error(exc) from exc
            except asyncio.CancelledError:
                await _finish_failed_turn(conversations, caller, request, reserved)
                recorded = True
                raise
            except Exception as exc:
                await _finish_failed_turn(conversations, caller, request, reserved)
                recorded = True
                raise HTTPException(status_code=500, detail=_GENERIC_FAILURE) from exc

            if not verdict.allowed:
                await _record(
                    conversations,
                    caller,
                    request.session_id,
                    request.question,
                    outcome=TurnOutcome.INPUT_REJECTED,
                    signal=_signal_of(verdict),
                    answer=None,
                    reserved=reserved,
                )
                recorded = True
                raise HTTPException(status_code=400, detail=verdict.reason)

            try:
                result = await _await_with_deadline(
                    run_agent_query(
                        question=request.question,
                        session_id=request.session_id,
                        settings=settings,
                        include_data=include_data,
                        history=history_from_turns(turns),
                    )
                )
                raise_if_expired()
            except LLMTimeoutError as exc:
                await _finish_failed_turn(conversations, caller, request, reserved)
                recorded = True
                raise HTTPException(status_code=504, detail="LLM request timed out; please retry.") from exc
            except (LLMUnavailableError, LLMError) as exc:
                await _finish_failed_turn(conversations, caller, request, reserved)
                recorded = True
                raise HTTPException(status_code=502, detail="LLM request failed.") from exc
            except (SQLAgentNoResponseError, SQLAgentInvalidResponseError) as exc:
                await _finish_failed_turn(conversations, caller, request, reserved)
                recorded = True
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            except SqlConversationError as exc:
                await _finish_failed_turn(conversations, caller, request, reserved)
                recorded = True
                raise _http_error(exc) from exc
            except asyncio.CancelledError:
                await _finish_failed_turn(conversations, caller, request, reserved)
                recorded = True
                raise
            except Exception as exc:
                await _finish_failed_turn(conversations, caller, request, reserved)
                recorded = True
                raise HTTPException(status_code=500, detail=_GENERIC_FAILURE) from exc

        outcome = TurnOutcome.OUTPUT_REPLACED if result.output_replaced else TurnOutcome.ANSWERED
        signal = Signal.OUTPUT_REPLACED if result.output_replaced else Signal.OK
        await _record(
            conversations,
            caller,
            request.session_id,
            request.question,
            outcome=outcome,
            signal=signal,
            answer=result.answer,
            reserved=reserved,
        )
        recorded = True
        return result
    except HTTPException:
        raise
    except asyncio.CancelledError:
        if not recorded:
            await _finish_failed_turn(conversations, caller, request, reserved)
        raise
    except SqlConversationError as exc:
        raise _http_error(exc) from exc


@router.post("/query/markdown", response_class=Response)
async def query_markdown(
    request: QueryRequest,
    caller: CurrentCaller,
    conversations: ConversationService,
    settings: Annotated[Settings, Depends(get_settings)],
) -> Response:
    """Run a question and return only the markdown answer."""
    logger.info("sql markdown query request: session_id=%s", sanitize_for_log(request.session_id))
    result = await _execute_query(request, settings, caller, conversations, include_data=False)
    return Response(content=result.answer, media_type="text/markdown")


@router.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    caller: CurrentCaller,
    conversations: ConversationService,
    settings: Annotated[Settings, Depends(get_settings)],
    include_data: Annotated[bool, Query()] = False,
) -> QueryResponse:
    """Run a question. Result rows are included only when include_data is true."""
    start = perf_counter()
    logger.info(
        "sql query request: session_id=%s include_data=%s",
        sanitize_for_log(request.session_id),
        include_data,
    )
    result = await _execute_query(request, settings, caller, conversations, include_data=include_data)
    return build_sql_query_response(
        session_id=request.session_id,
        answer=result.answer,
        analysis=result.analysis,
        duration_ms=int((perf_counter() - start) * 1000),
        include_data=include_data,
    )


@router.get("/conversations", response_model=list[ConversationSummary])
async def list_conversations(caller: CurrentCaller, conversations: ConversationService) -> list[ConversationSummary]:
    _active(caller)
    try:
        rows = await conversations.list_conversations(caller.id)
    except NotFoundError as exc:
        raise _not_found(exc) from exc
    return [
        ConversationSummary(
            id=row.id,
            title=row.title,
            client_session_id=row.client_session_id,
            created_at=row.created_at,
            last_activity_at=row.last_activity_at,
        )
        for row in rows
    ]


@router.get("/conversations/{conversation_id}", response_model=ConversationDetail)
async def get_conversation(
    conversation_id: UUID,
    caller: CurrentCaller,
    conversations: ConversationService,
) -> ConversationDetail:
    _active(caller)
    try:
        conversation, turns = await conversations.get_conversation_with_turns(caller.id, conversation_id)
    except NotFoundError as exc:
        raise _not_found(exc) from exc
    return ConversationDetail(
        id=conversation.id,
        title=conversation.title,
        client_session_id=conversation.client_session_id,
        created_at=conversation.created_at,
        last_activity_at=conversation.last_activity_at,
        turns=[_owner_turn(turn) for turn in turns],
    )


@router.patch("/conversations/{conversation_id}", response_model=ConversationTitleResponse)
async def rename_conversation(
    conversation_id: UUID,
    request: RenameConversationRequest,
    caller: CurrentCaller,
    conversations: ConversationService,
) -> ConversationTitleResponse:
    _active(caller)
    try:
        updated = await conversations.rename_conversation(caller.id, conversation_id, request.title)
    except SqlConversationError as exc:
        raise _http_error(exc) from exc
    except NotFoundError as exc:
        raise _not_found(exc) from exc
    return ConversationTitleResponse(id=updated.id, title=updated.title or "")


@router.delete("/conversations/{conversation_id}", status_code=204)
async def delete_conversation(
    conversation_id: UUID,
    caller: CurrentCaller,
    conversations: ConversationService,
) -> Response:
    _active(caller)
    try:
        await conversations.delete_conversation(caller.id, conversation_id)
    except NotFoundError as exc:
        raise _not_found(exc) from exc
    return Response(status_code=204)
