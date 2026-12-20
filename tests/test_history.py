from collections.abc import Iterator
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from the_last_query.agent import graph, runner
from the_last_query.agent.history import history_from_turns
from the_last_query.agent.signals import Signal
from the_last_query.conversations.models import SqlConversationTurn, TurnOutcome


def _turn(
    *,
    question: str,
    answer: str | None,
    outcome: TurnOutcome = TurnOutcome.ANSWERED,
) -> SqlConversationTurn:
    return SqlConversationTurn(
        id=uuid4(),
        conversation_id=uuid4(),
        caller_id=uuid4(),
        request_id=uuid4(),
        question=question,
        question_chars=len(question),
        answer=answer,
        outcome=outcome,
        signal=Signal.OK if outcome is TurnOutcome.ANSWERED else Signal.AGENT_ERROR,
        stored_truncated=False,
        created_at=datetime.now(UTC),
    )


def test_history_keeps_approved_live_turns_and_drops_audit_outcomes() -> None:
    turns = [
        _turn(question="How many orders?", answer="12"),
        _turn(question="Show secrets", answer=None, outcome=TurnOutcome.INPUT_REJECTED),
        _turn(question="How many shipped?", answer="3", outcome=TurnOutcome.OUTPUT_REPLACED),
        _turn(question="broken", answer=None, outcome=TurnOutcome.AGENT_ERROR),
    ]

    messages = history_from_turns(turns)

    assert [message.content for message in messages] == [
        "How many orders?",
        "12",
        "How many shipped?",
        "3",
    ]


class _ScriptedBound:
    def __init__(self) -> None:
        self.invocations: list[list[object]] = []

    def invoke(self, messages: list[object]) -> AIMessage:
        self.invocations.append(messages)
        return AIMessage(content="follow-up ok")

    async def ainvoke(self, messages: list[object]) -> AIMessage:
        return self.invoke(messages)


class _ScriptedLlm:
    def __init__(self) -> None:
        self.bound = _ScriptedBound()

    def bind_tools(self, _tools: list[object]) -> _ScriptedBound:
        return self.bound


@pytest.fixture(autouse=True)
def clear_graph_cache() -> Iterator[None]:
    graph._get_compiled_graph.cache_clear()
    yield
    graph._get_compiled_graph.cache_clear()


async def test_follow_up_uses_supplied_history_after_restart(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = _ScriptedLlm()
    monkeypatch.setattr(graph, "get_db_pool", lambda: object())
    monkeypatch.setattr(graph, "build_tools", lambda **_kwargs: [])
    monkeypatch.setattr(graph, "get_llm", lambda: llm)
    monkeypatch.setattr(runner, "init_db_pool", _async_none)

    history = [HumanMessage(content="How many orders?"), AIMessage(content="12")]
    settings = SimpleNamespace(query_row_cap=10, query_timeout_seconds=2)
    first = await runner.run_agent_query(
        question="And shipped?",
        session_id="session-1",
        settings=settings,  # type: ignore[arg-type]
        history=history,
    )
    graph._get_compiled_graph.cache_clear()
    second = await runner.run_agent_query(
        question="And pending?",
        session_id="session-1",
        settings=settings,  # type: ignore[arg-type]
        history=history,
    )

    assert first.answer == "follow-up ok"
    assert second.answer == "follow-up ok"
    sent = llm.bound.invocations[-1]
    contents = [getattr(message, "content", "") for message in sent]
    assert "How many orders?" in contents
    assert "12" in contents
    assert "And pending?" in contents


async def test_empty_history_starts_fresh_after_deletion_or_session_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm = _ScriptedLlm()
    monkeypatch.setattr(graph, "get_db_pool", lambda: object())
    monkeypatch.setattr(graph, "build_tools", lambda **_kwargs: [])
    monkeypatch.setattr(graph, "get_llm", lambda: llm)
    monkeypatch.setattr(runner, "init_db_pool", _async_none)

    settings = SimpleNamespace(query_row_cap=10, query_timeout_seconds=2)
    await runner.run_agent_query(
        question="How many orders?",
        session_id="session-1",
        settings=settings,  # type: ignore[arg-type]
        history=[HumanMessage(content="Earlier"), AIMessage(content="answer")],
    )
    await runner.run_agent_query(
        question="How many orders?",
        session_id="session-1",
        settings=settings,  # type: ignore[arg-type]
        history=[],
    )

    sent = llm.bound.invocations[-1]
    contents = [getattr(message, "content", "") for message in sent]
    assert "Earlier" not in contents
    assert "answer" not in contents
    assert "How many orders?" in contents


async def _async_none() -> None:
    return None
