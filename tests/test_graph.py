import asyncio
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from the_last_query.agent import graph


@pytest.fixture(autouse=True)
def clear_graph_cache() -> Iterator[None]:
    graph._get_compiled_graph.cache_clear()
    yield
    graph._get_compiled_graph.cache_clear()


class _FakeBoundLlm:
    def __init__(self) -> None:
        self.invocations: list[list[BaseMessage]] = []

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.invocations.append(messages)
        return AIMessage(content="ok")

    async def ainvoke(self, messages: list[BaseMessage]) -> AIMessage:
        return self.invoke(messages)


class _FakeLlm:
    def __init__(self) -> None:
        self.bound_tools: list[list[object]] = []
        self.bound = _FakeBoundLlm()

    def bind_tools(self, tools: list[object]) -> _FakeBoundLlm:
        self.bound_tools.append(tools)
        return self.bound


class _FakeStateGraph:
    last_instance: _FakeStateGraph | None = None

    def __init__(self, state_cls: type[object]) -> None:
        self.state_cls = state_cls
        self.nodes: dict[str, Callable[..., Any]] = {}
        self.entry_point: str | None = None
        self.conditional_edges: dict[str, Any] = {}
        self.edges: list[tuple[str, str]] = []
        self.checkpointer: object | None = None
        _FakeStateGraph.last_instance = self

    def add_node(self, name: str, node: Callable[..., Any]) -> None:
        self.nodes[name] = node

    def set_entry_point(self, name: str) -> None:
        self.entry_point = name

    def add_conditional_edges(
        self,
        source: str,
        router_fn: Callable[..., Any],
        mapping: dict[object, object],
    ) -> None:
        self.conditional_edges = {"source": source, "router_fn": router_fn, "mapping": mapping}

    def add_edge(self, src: str, dst: str) -> None:
        self.edges.append((src, dst))

    def compile(self, checkpointer: object | None = None) -> _FakeStateGraph:
        self.checkpointer = checkpointer
        return self


async def test_compiled_graph_wires_the_tool_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pool = object()
    fake_tools = [object(), object()]
    fake_llm = _FakeLlm()
    seen: dict[str, Any] = {"db": 0, "build_tools": [], "llm_calls": 0}

    monkeypatch.setattr(graph, "StateGraph", _FakeStateGraph)
    monkeypatch.setattr(graph, "ToolNode", lambda tools: {"tools": tools})
    monkeypatch.setattr(graph, "get_db_pool", lambda: seen.__setitem__("db", seen["db"] + 1) or fake_pool)

    def _fake_build_tools(*, pool: object, row_cap: int, timeout_seconds: int) -> list[object]:
        seen["build_tools"].append((pool, row_cap, timeout_seconds))
        return fake_tools

    def _fake_get_llm() -> _FakeLlm:
        seen["llm_calls"] += 1
        return fake_llm

    monkeypatch.setattr(graph, "build_tools", _fake_build_tools)
    monkeypatch.setattr(graph, "get_llm", _fake_get_llm)

    compiled = graph._get_compiled_graph(row_cap=123, timeout_seconds=7)
    built = _FakeStateGraph.last_instance
    assert built is not None
    assert built is compiled
    assert seen["db"] == 1
    assert seen["build_tools"] == [(fake_pool, 123, 7)]
    assert seen["llm_calls"] == 1
    assert fake_llm.bound_tools == [fake_tools]
    assert set(built.nodes) == {"call_model", "call_tools", "increment_tool_count", "cap_exceeded"}
    assert built.entry_point == "call_model"
    assert built.edges == [
        ("call_tools", "increment_tool_count"),
        ("increment_tool_count", "call_model"),
        ("cap_exceeded", graph.END),
    ]

    call_model = built.nodes["call_model"]
    out = await call_model({"messages": [HumanMessage(content="question")]})
    assert isinstance(out["messages"][0], AIMessage)
    sent = fake_llm.bound.invocations[0]
    assert sent[0].content == graph.SYSTEM_PROMPT
    assert sent[1].content == "question"

    increment_tool_count = built.nodes["increment_tool_count"]
    assert increment_tool_count({}) == {"tool_call_count": 1}
    assert increment_tool_count({"tool_call_count": 5}) == {"tool_call_count": 6}

    cap_message = built.nodes["cap_exceeded"]({"messages": []})
    assert cap_message["messages"][0].content == graph.SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE

    should_continue = built.conditional_edges["router_fn"]
    tool_call = AIMessage(
        content="",
        tool_calls=[{"name": "run_query", "args": {"sql": "SELECT 1"}, "id": "tc-1", "type": "tool_call"}],
    )
    assert should_continue({"messages": [tool_call], "tool_call_count": 0}) == "call_tools"
    assert should_continue({"messages": [tool_call], "tool_call_count": graph.TOOL_CALL_CAP - 1}) == "call_tools"
    assert should_continue({"messages": [tool_call], "tool_call_count": graph.TOOL_CALL_CAP}) == "cap_exceeded"
    assert should_continue({"messages": [HumanMessage(content="done")]}) == graph.END
    assert built.checkpointer is None


def test_compiled_graph_is_cached_for_the_same_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, int]] = []

    monkeypatch.setattr(graph, "StateGraph", _FakeStateGraph)
    monkeypatch.setattr(graph, "ToolNode", lambda tools: {"tools": tools})
    monkeypatch.setattr(graph, "get_db_pool", lambda: object())
    monkeypatch.setattr(graph, "get_llm", lambda: _FakeLlm())

    def _fake_build_tools(*, pool: object, row_cap: int, timeout_seconds: int) -> list[object]:
        calls.append((row_cap, timeout_seconds))
        return [object()]

    monkeypatch.setattr(graph, "build_tools", _fake_build_tools)

    first = graph._get_compiled_graph(row_cap=50, timeout_seconds=5)
    second = graph._get_compiled_graph(row_cap=50, timeout_seconds=5)

    assert first is second
    assert calls == [(50, 5)]


async def test_slow_in_flight_model_call_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    from the_last_query.deadline import question_deadline
    from the_last_query.llm.errors import LLMTimeoutError

    class _SlowBound:
        async def ainvoke(self, _messages: list[object]) -> AIMessage:
            await asyncio.sleep(0.2)
            return AIMessage(content="late")

        def invoke(self, _messages: list[object]) -> AIMessage:
            return AIMessage(content="late")

    class _SlowLlm:
        def bind_tools(self, _tools: list[object]) -> _SlowBound:
            return _SlowBound()

    monkeypatch.setattr(graph, "get_db_pool", lambda: object())
    monkeypatch.setattr(graph, "build_tools", lambda **_kwargs: [])
    monkeypatch.setattr(graph, "get_llm", lambda: _SlowLlm())
    built = graph._get_compiled_graph(row_cap=10, timeout_seconds=2)

    with question_deadline(0.05):
        with pytest.raises(LLMTimeoutError):
            await built.ainvoke({"messages": [HumanMessage(content="question")], "tool_call_count": 0})


def test_build_agent_uses_settings_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = object()
    seen: list[tuple[int, int]] = []

    def _fake_get_compiled_graph(*, row_cap: int, timeout_seconds: int) -> object:
        seen.append((row_cap, timeout_seconds))
        return sentinel

    monkeypatch.setattr(graph, "_get_compiled_graph", _fake_get_compiled_graph)
    settings = SimpleNamespace(query_row_cap=777, query_timeout_seconds=9)

    assert graph.build_agent(settings) is sentinel  # type: ignore[arg-type]
    assert seen == [(777, 9)]
