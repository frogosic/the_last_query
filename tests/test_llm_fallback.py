from __future__ import annotations

import logging
from typing import Any

import httpx
import openai
import pytest

from the_last_query.llm.errors import LLMTimeoutError, LLMUnavailableError
from the_last_query.llm.fallback import (
    BreakerState,
    ChainMember,
    FallbackChatModel,
    ModelHealth,
    classify_llm_error,
)


def _status_error(status_code: int) -> openai.APIStatusError:
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    response: Any = httpx.Response(status_code, request=request)
    if status_code == 429:
        return openai.RateLimitError("throttled", response=response, body=None)
    if status_code == 400:
        return openai.BadRequestError("invalid", response=response, body=None)
    return openai.InternalServerError("unavailable", response=response, body=None)


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _Client:
    def __init__(self, *, fail: BaseException | None = None, result: str = "ok") -> None:
        self.fail = fail
        self.result = result
        self.calls = 0
        self.bound_tools: list | None = None

    def invoke(self, _input, config=None, **kwargs):
        self.calls += 1
        if self.fail is not None:
            raise self.fail
        return self.result

    async def ainvoke(self, _input, config=None, **kwargs):
        return self.invoke(_input, config=config, **kwargs)

    def bind_tools(self, tools, **kwargs):
        bound = _Client(fail=self.fail, result=self.result)
        bound.bound_tools = list(tools)
        return bound


def _member(name: str, client: _Client) -> ChainMember:
    return ChainMember(name=name, model_id=f"id-{name}", vendor=name, client=client)


def test_classify_fallback_and_fatal_errors():
    assert classify_llm_error(_status_error(429)) == "fallback"
    assert classify_llm_error(_status_error(400)) == "fatal"
    assert classify_llm_error(httpx.ReadTimeout("timed out")) == "fallback"
    assert classify_llm_error(RuntimeError("bug")) == "other"


def test_fallback_order_on_availability_error():
    primary = _Client(fail=_status_error(429))
    second = _Client(result="from-second")
    third = _Client(result="from-third")
    health = ModelHealth(failure_threshold=10)
    llm = FallbackChatModel(
        [_member("a", primary), _member("b", second), _member("c", third)],
        agent_name="sql_agent",
        total_timeout_s=30,
        health=health,
    )

    assert llm.invoke([]) == "from-second"
    assert primary.calls == 1
    assert second.calls == 1
    assert third.calls == 0


def test_no_fallback_on_fatal_error():
    primary = _Client(fail=_status_error(400))
    second = _Client(result="unused")
    llm = FallbackChatModel(
        [_member("a", primary), _member("b", second)],
        agent_name="sql_agent",
        total_timeout_s=30,
        health=ModelHealth(),
    )

    with pytest.raises(openai.BadRequestError):
        llm.invoke([])
    assert second.calls == 0


def test_exhausted_read_timeout_is_a_timeout():
    client = _Client(fail=httpx.ReadTimeout("timed out"))
    llm = FallbackChatModel(
        [_member("a", client)],
        agent_name="sql_agent",
        total_timeout_s=30,
        health=ModelHealth(failure_threshold=10),
    )

    with pytest.raises(LLMTimeoutError):
        llm.invoke([])


@pytest.mark.asyncio
async def test_exhausted_async_read_timeout_is_a_timeout():
    client = _Client(fail=httpx.ReadTimeout("timed out"))
    llm = FallbackChatModel(
        [_member("a", client)],
        agent_name="sql_agent",
        total_timeout_s=30,
        health=ModelHealth(failure_threshold=10),
    )

    with pytest.raises(LLMTimeoutError):
        await llm.ainvoke([])


def test_all_unavailable_raises():
    primary = _Client(fail=_status_error(429))
    second = _Client(fail=_status_error(503))
    llm = FallbackChatModel(
        [_member("a", primary), _member("b", second)],
        agent_name="sql_agent",
        total_timeout_s=30,
        health=ModelHealth(failure_threshold=10),
    )

    with pytest.raises(LLMUnavailableError):
        llm.invoke([])


def test_late_success_is_rejected_after_the_budget():
    clock = _FakeClock()

    class _Late(_Client):
        def invoke(self, _input, config=None, **kwargs):
            clock.advance(3)
            return super().invoke(_input, config=config, **kwargs)

    client = _Late(result="too-late")
    llm = FallbackChatModel(
        [_member("a", client)],
        agent_name="sql_agent",
        total_timeout_s=1,
        health=ModelHealth(),
        clock=clock,
    )

    with pytest.raises(LLMTimeoutError):
        llm.invoke([])
    assert client.calls == 1


def test_slow_failure_does_not_start_the_next_attempt():
    clock = _FakeClock()

    class _SlowFail(_Client):
        def invoke(self, _input, config=None, **kwargs):
            clock.advance(3)
            return super().invoke(_input, config=config, **kwargs)

    first = _SlowFail(fail=_status_error(429))
    second = _Client(result="unused")
    llm = FallbackChatModel(
        [_member("a", first), _member("b", second)],
        agent_name="sql_agent",
        total_timeout_s=1,
        health=ModelHealth(failure_threshold=10),
        clock=clock,
    )

    with pytest.raises(LLMUnavailableError):
        llm.invoke([])
    assert first.calls == 1
    assert second.calls == 0


def test_deadline_stops_chain():
    clock = _FakeClock()

    class _Slow(_Client):
        def invoke(self, _input, config=None, **kwargs):
            clock.advance(5)
            return super().invoke(_input, config=config, **kwargs)

    first = _Slow(fail=_status_error(429))
    second = _Slow(result="late")
    llm = FallbackChatModel(
        [_member("a", first), _member("b", second)],
        agent_name="sql_agent",
        total_timeout_s=4,
        health=ModelHealth(failure_threshold=10),
        clock=clock,
    )

    with pytest.raises(LLMUnavailableError):
        llm.invoke([])
    assert second.calls == 0


def test_breaker_skips_open_model_then_recovers():
    clock = _FakeClock()
    health = ModelHealth(failure_threshold=1, window_s=60, cooldown_s=10, clock=clock)
    primary = _Client(fail=_status_error(429))
    second = _Client(result="backup")

    llm = FallbackChatModel(
        [_member("a", primary), _member("b", second)],
        agent_name="sql_agent",
        total_timeout_s=30,
        health=health,
        clock=clock,
    )
    assert llm.invoke([]) == "backup"
    snaps = {s.model_id: s for s in health.snapshot()}
    assert snaps["id-a"].state is BreakerState.OPEN

    # While open, skip primary.
    primary.fail = None
    primary.result = "primary-recovered"
    assert llm.invoke([]) == "backup"
    assert primary.calls == 1  # only the first failing call

    clock.advance(10)
    assert llm.invoke([]) == "primary-recovered"
    assert {s.model_id: s.state for s in health.snapshot()}["id-a"] is BreakerState.CLOSED


def test_all_open_still_tries_in_order():
    clock = _FakeClock()
    health = ModelHealth(failure_threshold=1, window_s=60, cooldown_s=100, clock=clock)
    a = _Client(fail=_status_error(429))
    b = _Client(result="ok")
    llm = FallbackChatModel(
        [_member("a", a), _member("b", b)],
        agent_name="sql_agent",
        total_timeout_s=30,
        health=health,
        clock=clock,
    )
    assert llm.invoke([]) == "ok"
    # Force both open via recorded failures already; reopen a by another fail path.
    health.record_failure("id-b", error_code="ThrottlingException")
    assert all(s.state is BreakerState.OPEN for s in health.snapshot())
    b.result = "still-ok"
    assert llm.invoke([]) == "still-ok"


def test_bind_tools_reaches_every_member():
    a = _Client()
    b = _Client()
    llm = FallbackChatModel(
        [_member("a", a), _member("b", b)],
        agent_name="sql_agent",
        total_timeout_s=30,
        health=ModelHealth(),
    )
    bound = llm.bind_tools(["tool-x"])
    assert bound.members[0].client.bound_tools == ["tool-x"]
    assert bound.members[1].client.bound_tools == ["tool-x"]


@pytest.mark.asyncio
async def test_ainvoke_matches_invoke():
    primary = _Client(fail=_status_error(500))
    second = _Client(result="async-ok")
    llm = FallbackChatModel(
        [_member("a", primary), _member("b", second)],
        agent_name="sql_agent",
        total_timeout_s=30,
        health=ModelHealth(failure_threshold=10),
    )
    assert await llm.ainvoke([]) == "async-ok"


def _served(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.getMessage().startswith("LLM served")]


def test_llm_served_logs_each_successful_call(caplog: pytest.LogCaptureFixture):
    client = _Client()
    llm = FallbackChatModel(
        [_member("a", client)],
        agent_name="sql_agent",
        total_timeout_s=30,
        health=ModelHealth(),
    )

    with caplog.at_level(logging.INFO, logger="the_last_query.llm.fallback"):
        llm.invoke([])
        llm.invoke([])

    served = _served(caplog)
    assert served == [
        "LLM served agent=sql_agent turns=1 model=id-a vendor=a",
        "LLM served agent=sql_agent turns=1 model=id-a vendor=a",
    ]
