from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.tools import tool

from the_last_query import main as app_main
from the_last_query.agent import graph, runner, table_config
from the_last_query.agent.signals import Signal
from the_last_query.api import router as api_router
from the_last_query.api.deps import get_conversation_service, get_current_caller
from the_last_query.config import get_settings
from the_last_query.conversations.callers import Caller, CallerStatus
from the_last_query.conversations.service import ReservedCall
from the_last_query.main import create_app

NOW = datetime(2026, 12, 20, tzinfo=UTC)
EXAMPLE_POLICY = Path(__file__).resolve().parents[1] / "examples" / "table_access.yaml"
TABLE_ANSWER = "| Status |\n| --- |\n| open |\n| shipped |"
ROWS = [{"status": "open"}, {"status": "shipped"}]


@tool("run_query")
async def fake_run_query(sql: str) -> dict[str, object]:
    """Return two synthetic order rows."""
    return {
        "rows": ROWS,
        "row_count": 2,
        "columns": ["status"],
        "tables": ["orders"],
        "truncated": False,
        "error": None,
    }


class _TableBound:
    def invoke(self, messages: list[object]) -> AIMessage:
        last = messages[-1] if messages else None
        if getattr(last, "type", "") != "tool":
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "run_query",
                        "args": {"sql": "SELECT status FROM orders"},
                        "id": "tc-1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content=TABLE_ANSWER)

    async def ainvoke(self, messages: list[object]) -> AIMessage:
        return self.invoke(messages)


class _TableLlm:
    def __init__(self) -> None:
        self.bound = _TableBound()

    def bind_tools(self, _tools: list[object]) -> _TableBound:
        return self.bound


class _Conversations:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    async def prepare(self, *_args: object, **_kwargs: object) -> ReservedCall:
        return ReservedCall(turn_id=uuid4(), request_id=uuid4(), conversation_id=uuid4())

    async def approved_history(self, *_args: object, **_kwargs: object) -> list[object]:
        return []

    async def record(self, *_args: object, **kwargs: object) -> None:
        self.records.append(kwargs)


def _caller() -> Caller:
    return Caller(id=uuid4(), status=CallerStatus.ACTIVE, status_changed_at=NOW)


async def _ready() -> None:
    return None


def _allow(_question: str, *_args: object, **_kwargs: object) -> object:
    return type("Verdict", (), {"allowed": True, "reason": "", "category": Signal.OK})()


@pytest.fixture(autouse=True)
def scripted_graph(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    llm = _TableLlm()
    monkeypatch.setenv("TABLE_ACCESS_PATH", str(EXAMPLE_POLICY))
    get_settings.cache_clear()
    table_config.load_table_config.cache_clear()
    graph._get_compiled_graph.cache_clear()
    monkeypatch.setattr(graph, "get_db_pool", lambda: object())
    monkeypatch.setattr(graph, "build_tools", lambda **_kwargs: [fake_run_query])
    monkeypatch.setattr(graph, "get_llm", lambda: llm)
    monkeypatch.setattr(runner, "init_db_pool", _ready)
    yield
    graph._get_compiled_graph.cache_clear()
    get_settings.cache_clear()
    table_config.load_table_config.cache_clear()


async def test_runner_hides_a_model_written_table_unless_rows_are_requested() -> None:
    settings = SimpleNamespace(query_row_cap=10, query_timeout_seconds=2)
    hidden = await runner.run_agent_query(
        question="List the item codes",
        session_id="s1",
        settings=settings,  # type: ignore[arg-type]
        include_data=False,
    )
    shown = await runner.run_agent_query(
        question="List the item codes",
        session_id="s2",
        settings=settings,  # type: ignore[arg-type]
        include_data=True,
    )

    assert "| " not in hidden.answer
    assert "open" not in hidden.answer
    assert hidden.analysis.result_sets[0].rows == ROWS
    assert shown.analysis.result_sets[0].rows == ROWS


def test_default_json_and_markdown_store_a_summary_not_a_model_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", "")
    monkeypatch.setenv("API_TOKEN", "")
    monkeypatch.setattr(app_main, "verify_runtime", _ready)
    get_settings.cache_clear()
    conversations = _Conversations()
    app = create_app()
    app.dependency_overrides[get_current_caller] = lambda: _caller()
    app.dependency_overrides[get_conversation_service] = lambda: conversations
    monkeypatch.setattr(api_router, "validate_query", _allow)

    with TestClient(app) as client:
        json_response = client.post("/api/v1/query", json={"question": "List the item codes", "session_id": "s1"})
        markdown = client.post(
            "/api/v1/query/markdown",
            json={"question": "List the item codes", "session_id": "s2"},
        )
        opted_in = client.post(
            "/api/v1/query?include_data=true",
            json={"question": "List the item codes", "session_id": "s3"},
        )

    assert json_response.status_code == 200
    body = json_response.json()
    assert "| " not in body["answer"]
    assert "open" not in body["answer"]
    assert body["data"] is None
    assert markdown.status_code == 200
    assert "| " not in markdown.text
    assert "open" not in markdown.text
    assert conversations.records[0]["answer"] == body["answer"]
    assert conversations.records[1]["answer"] == markdown.text
    assert opted_in.status_code == 200
    opted_body = opted_in.json()
    assert opted_body["data"]["result_sets"][0]["rows"] == ROWS
    get_settings.cache_clear()
