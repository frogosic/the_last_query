import asyncio
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from the_last_query import main as app_main
from the_last_query.agent.analysis_schemas import AnalysisStatus, SqlAnalysisPayload
from the_last_query.agent.runner import SQLAgentResult
from the_last_query.agent.signals import Signal
from the_last_query.api import router as api_router
from the_last_query.api.deps import get_conversation_service, get_current_caller
from the_last_query.config import get_settings
from the_last_query.conversations.callers import Caller, CallerStatus
from the_last_query.conversations.errors import NotFoundError
from the_last_query.conversations.models import SqlConversation, SqlConversationTurn, TurnOutcome
from the_last_query.conversations.service import ReservedCall, SqlConversationError
from the_last_query.main import create_app

NOW = datetime(2026, 12, 18, tzinfo=UTC)


class FakeConversations:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []
        self.prepare_error: SqlConversationError | None = None
        self.record_error: SqlConversationError | None = None
        self.rows: list[SqlConversation] = []
        self.turns: list[SqlConversationTurn] = []

    async def prepare(self, *_args: object, **_kwargs: object) -> ReservedCall:
        if self.prepare_error is not None:
            raise self.prepare_error
        return ReservedCall(turn_id=uuid4(), request_id=uuid4(), conversation_id=uuid4())

    async def approved_history(self, *_args: object, **_kwargs: object) -> list[object]:
        return []

    async def record(self, *_args: object, **kwargs: object) -> None:
        if self.record_error is not None:
            raise self.record_error
        self.records.append(kwargs)

    async def list_conversations(self, _caller_id: object) -> list[SqlConversation]:
        return self.rows

    async def get_conversation_with_turns(self, _caller_id: object, conversation_id: object):
        row = next((item for item in self.rows if item.id == conversation_id), None)
        if row is None:
            raise NotFoundError("SqlConversation", str(conversation_id))
        return row, self.turns

    async def rename_conversation(self, _caller_id: object, conversation_id: object, title: str) -> SqlConversation:
        row = next((item for item in self.rows if item.id == conversation_id), None)
        if row is None:
            raise NotFoundError("SqlConversation", str(conversation_id))
        updated = row.model_copy(update={"title": title})
        self.rows = [updated if item.id == conversation_id else item for item in self.rows]
        return updated

    async def delete_conversation(self, _caller_id: object, conversation_id: object) -> None:
        if not any(item.id == conversation_id for item in self.rows):
            raise NotFoundError("SqlConversation", str(conversation_id))
        self.rows = [item for item in self.rows if item.id != conversation_id]


def _caller(status: CallerStatus = CallerStatus.ACTIVE) -> Caller:
    return Caller(id=uuid4(), status=status, status_changed_at=NOW)


def _result() -> SQLAgentResult:
    return SQLAgentResult(
        answer="12 orders",
        analysis=SqlAnalysisPayload(status=AnalysisStatus.COMPLETE, question="How many orders?"),
        output_replaced=False,
    )


def _allow(question: str):
    return type("Verdict", (), {"allowed": True, "reason": "", "category": Signal.OK})()


async def _ready() -> None:
    return None


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, Caller, FakeConversations]]:
    monkeypatch.setenv("APP_DATABASE_URL", "")
    monkeypatch.setenv("API_TOKEN", "")
    monkeypatch.setattr(app_main, "verify_runtime", _ready)
    get_settings.cache_clear()
    caller = _caller()
    conversations = FakeConversations()
    app = create_app()
    app.dependency_overrides[get_current_caller] = lambda: caller
    app.dependency_overrides[get_conversation_service] = lambda: conversations
    monkeypatch.setattr(api_router, "validate_query", _allow)
    monkeypatch.setattr(api_router, "run_agent_query", _async_result)
    with TestClient(app) as client:
        yield client, caller, conversations
    get_settings.cache_clear()


async def _async_result(**_kwargs: object) -> SQLAgentResult:
    return _result()


def test_query_returns_the_answer_without_rows_by_default(api: tuple[TestClient, Caller, FakeConversations]) -> None:
    client, _caller_row, conversations = api
    response = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "12 orders"
    assert body["status"] == "success"
    assert body["analysis_status"] == "complete"
    assert body["data"] is None
    assert conversations.records[0]["signal"] is Signal.OK
    assert conversations.records[0]["answer"] == "12 orders"


@pytest.mark.parametrize(
    ("status", "truncated", "answer", "output_replaced"),
    [
        (AnalysisStatus.COMPLETE, False, "Found 1 order.", False),
        (AnalysisStatus.ERROR, False, "The query could not be completed.", False),
        (AnalysisStatus.PARTIAL, True, "Results were truncated.", False),
        (AnalysisStatus.PARTIAL, False, "I could not return the generated answer safely.", True),
        (
            AnalysisStatus.BLOCKED,
            False,
            "The query returned 1 row. Ask again with include_data=true to see the values.",
            False,
        ),
    ],
)
def test_query_envelope_markdown_and_persisted_answer(
    api: tuple[TestClient, Caller, FakeConversations],
    monkeypatch: pytest.MonkeyPatch,
    status: AnalysisStatus,
    truncated: bool,
    answer: str,
    output_replaced: bool,
) -> None:
    client, _caller_row, conversations = api

    async def _run(**_kwargs: object) -> SQLAgentResult:
        return SQLAgentResult(
            answer=answer,
            analysis=SqlAnalysisPayload(status=status, question="How many orders?", truncated=truncated),
            output_replaced=output_replaced,
        )

    monkeypatch.setattr(api_router, "run_agent_query", _run)
    json_response = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})
    markdown = client.post("/api/v1/query/markdown", json={"question": "How many orders?", "session_id": "s2"})

    assert json_response.status_code == 200
    body = json_response.json()
    assert body["status"] == "success"
    assert body["analysis_status"] == status.value
    assert body["answer"] == answer
    assert body["data"] is None
    assert "| " not in body["answer"]
    assert markdown.status_code == 200
    assert markdown.text == answer
    assert conversations.records[0]["answer"] == answer
    assert conversations.records[1]["answer"] == answer


def test_query_includes_rows_when_requested(api: tuple[TestClient, Caller, FakeConversations]) -> None:
    client, _caller_row, _conversations = api
    response = client.post("/api/v1/query?include_data=true", json={"question": "How many orders?", "session_id": "s1"})
    assert response.status_code == 200
    assert response.json()["data"]["result_sets"] == []


def test_markdown_route_returns_text(api: tuple[TestClient, Caller, FakeConversations]) -> None:
    client, _caller_row, conversations = api
    response = client.post("/api/v1/query/markdown", json={"question": "How many orders?", "session_id": "s1"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/markdown")
    assert response.text == "12 orders"
    assert "| " not in response.text
    assert conversations.records[0]["answer"] == "12 orders"


def test_rejected_input_is_400(
    api: tuple[TestClient, Caller, FakeConversations],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _caller_row, conversations = api

    def _reject(_question: str):
        return type("Verdict", (), {"allowed": False, "reason": "Too broad.", "category": Signal.UNBOUNDED_DUMP})()

    monkeypatch.setattr(api_router, "validate_query", _reject)
    response = client.post("/api/v1/query", json={"question": "Show all fields", "session_id": "s1"})
    assert response.status_code == 400
    assert response.json()["detail"] == "Too broad."
    assert conversations.records[0]["signal"] is Signal.UNBOUNDED_DUMP


def test_locked_caller_is_403_before_the_model_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", "")
    monkeypatch.setenv("API_TOKEN", "")
    monkeypatch.setattr(app_main, "verify_runtime", _ready)
    get_settings.cache_clear()
    called = False

    async def _run(**_kwargs: object) -> SQLAgentResult:
        nonlocal called
        called = True
        return _result()

    monkeypatch.setattr(api_router, "run_agent_query", _run)
    app = create_app()
    app.dependency_overrides[get_current_caller] = lambda: _caller(CallerStatus.LOCKED)
    app.dependency_overrides[get_conversation_service] = lambda: FakeConversations()
    with TestClient(app) as client:
        response = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})
    assert response.status_code == 403
    assert called is False
    get_settings.cache_clear()


def test_minute_limit_is_429(api: tuple[TestClient, Caller, FakeConversations]) -> None:
    client, _caller_row, conversations = api
    conversations.prepare_error = SqlConversationError(429, "Minute limit reached")
    response = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})
    assert response.status_code == 429
    assert response.json()["detail"] == "Minute limit reached"


def test_model_failure_is_502(
    api: tuple[TestClient, Caller, FakeConversations],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _caller_row, conversations = api

    async def _fail(**_kwargs: object) -> SQLAgentResult:
        raise api_router.LLMError("down")

    monkeypatch.setattr(api_router, "run_agent_query", _fail)
    response = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})
    assert response.status_code == 502
    assert conversations.records[0]["outcome"] == "agent_error"


def test_model_timeout_is_504(
    api: tuple[TestClient, Caller, FakeConversations],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _caller_row, _conversations = api

    async def _fail(**_kwargs: object) -> SQLAgentResult:
        raise api_router.LLMTimeoutError("slow")

    monkeypatch.setattr(api_router, "run_agent_query", _fail)
    response = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})
    assert response.status_code == 504


def test_validation_timeout_is_504(
    api: tuple[TestClient, Caller, FakeConversations],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _caller_row, conversations = api

    def _fail(_question: str):
        raise api_router.LLMTimeoutError("slow")

    monkeypatch.setattr(api_router, "validate_query", _fail)
    response = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})
    assert response.status_code == 504
    assert conversations.records[0]["outcome"] == "agent_error"


def test_validation_provider_failure_is_502(
    api: tuple[TestClient, Caller, FakeConversations],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _caller_row, conversations = api

    def _fail(_question: str):
        raise api_router.LLMError("down")

    monkeypatch.setattr(api_router, "validate_query", _fail)
    response = client.post("/api/v1/query/markdown", json={"question": "How many orders?", "session_id": "s1"})
    assert response.status_code == 502
    assert conversations.records[0]["outcome"] == "agent_error"


def test_unexpected_agent_failure_is_generic_500(
    api: tuple[TestClient, Caller, FakeConversations],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _caller_row, conversations = api

    async def _fail(**_kwargs: object) -> SQLAgentResult:
        raise RuntimeError("secret boom")

    monkeypatch.setattr(api_router, "run_agent_query", _fail)
    response = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})
    assert response.status_code == 500
    assert response.json()["detail"] == "The request could not be completed."
    assert "secret boom" not in response.text
    assert conversations.records[0]["outcome"] == "agent_error"


def test_store_failure_is_503(api: tuple[TestClient, Caller, FakeConversations]) -> None:
    client, _caller_row, conversations = api
    conversations.record_error = SqlConversationError(503, "Could not record the request")
    response = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})
    assert response.status_code == 503
    assert "12 orders" not in response.text


def test_local_mode_accepts_a_request_without_a_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", "")
    monkeypatch.setenv("API_TOKEN", "")
    monkeypatch.setattr(app_main, "verify_runtime", _ready)
    get_settings.cache_clear()
    monkeypatch.setattr(api_router, "validate_query", _allow)
    monkeypatch.setattr(api_router, "run_agent_query", _async_result)
    app = create_app()
    app.dependency_overrides[get_current_caller] = lambda: _caller()
    app.dependency_overrides[get_conversation_service] = lambda: FakeConversations()
    with TestClient(app) as client:
        response = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})
    assert response.status_code == 200
    get_settings.cache_clear()


def test_shared_mode_requires_a_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", "")
    monkeypatch.setenv("API_TOKEN", "shared-token")
    monkeypatch.setattr(app_main, "verify_runtime", _ready)
    get_settings.cache_clear()
    monkeypatch.setattr(api_router, "validate_query", _allow)
    monkeypatch.setattr(api_router, "run_agent_query", _async_result)
    app = create_app()
    app.dependency_overrides[get_current_caller] = lambda: _caller()
    app.dependency_overrides[get_conversation_service] = lambda: FakeConversations()
    with TestClient(app) as client:
        missing = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})
        accepted = client.post(
            "/api/v1/query",
            json={"question": "How many orders?", "session_id": "s1"},
            headers={"Authorization": "Bearer shared-token"},
        )
    assert missing.status_code == 401
    assert accepted.status_code == 200
    get_settings.cache_clear()


def test_examples_do_not_contain_real_credentials() -> None:
    text = (Path(__file__).resolve().parents[1] / "examples" / ".env.example").read_text()
    assert "API_TOKEN=" not in text or "# API_TOKEN=" in text
    assert "sk-" not in text
    assert "password" not in text.lower()


def test_bearer_token_is_required_only_when_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", "")
    monkeypatch.setenv("API_TOKEN", "local-token")
    monkeypatch.setattr(app_main, "verify_runtime", _ready)
    get_settings.cache_clear()
    monkeypatch.setattr(api_router, "validate_query", _allow)
    monkeypatch.setattr(api_router, "run_agent_query", _async_result)
    app = create_app()
    app.dependency_overrides[get_current_caller] = lambda: _caller()
    app.dependency_overrides[get_conversation_service] = lambda: FakeConversations()
    with TestClient(app) as client:
        missing = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})
        accepted = client.post(
            "/api/v1/query",
            json={"question": "How many orders?", "session_id": "s1"},
            headers={"Authorization": "Bearer local-token"},
        )
    assert missing.status_code == 401
    assert accepted.status_code == 200
    get_settings.cache_clear()


def test_conversation_routes(api: tuple[TestClient, Caller, FakeConversations]) -> None:
    client, caller, conversations = api
    conversation = SqlConversation(
        id=uuid4(),
        caller_id=caller.id,
        client_session_id="s1",
        title="Orders",
        created_at=NOW,
        last_activity_at=NOW,
    )
    conversations.rows = [conversation]
    conversations.turns = [
        SqlConversationTurn(
            id=uuid4(),
            conversation_id=conversation.id,
            caller_id=caller.id,
            request_id=uuid4(),
            question="How many orders?",
            question_chars=16,
            answer="12",
            outcome=TurnOutcome.ANSWERED,
            signal=Signal.OK,
            stored_truncated=False,
            created_at=NOW,
        )
    ]

    listed = client.get("/api/v1/conversations")
    assert listed.status_code == 200
    assert listed.json()[0]["title"] == "Orders"

    detail = client.get(f"/api/v1/conversations/{conversation.id}")
    assert detail.status_code == 200
    assert detail.json()["turns"][0]["answer"] == "12"

    missing = client.get(f"/api/v1/conversations/{uuid4()}")
    assert missing.status_code == 404

    renamed = client.patch(f"/api/v1/conversations/{conversation.id}", json={"title": "Shipped"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Shipped"

    deleted = client.delete(f"/api/v1/conversations/{conversation.id}")
    assert deleted.status_code == 204
    assert client.delete(f"/api/v1/conversations/{conversation.id}").status_code == 404


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_validation_and_agent_share_one_question_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = _Clock()
    monkeypatch.setattr("the_last_query.deadline.monotonic", clock)
    monkeypatch.setenv("APP_DATABASE_URL", "")
    monkeypatch.setenv("API_TOKEN", "")
    monkeypatch.setenv("QUESTION_TIMEOUT_SECONDS", "10")
    monkeypatch.setenv("QUESTION_RECORD_RESERVE_SECONDS", "1")
    monkeypatch.setattr(app_main, "verify_runtime", _ready)
    get_settings.cache_clear()
    conversations = FakeConversations()

    def _validate(_question: str):
        clock.advance(7)
        return _allow(_question)

    async def _run(**_kwargs: object) -> SQLAgentResult:
        clock.advance(7)
        return _result()

    monkeypatch.setattr(api_router, "validate_query", _validate)
    monkeypatch.setattr(api_router, "run_agent_query", _run)
    app = create_app()
    app.dependency_overrides[get_current_caller] = lambda: _caller()
    app.dependency_overrides[get_conversation_service] = lambda: conversations
    with TestClient(app) as client:
        response = client.post("/api/v1/query", json={"question": "How many orders?", "session_id": "s1"})

    assert response.status_code == 504
    assert len(conversations.records) == 1
    assert conversations.records[0]["outcome"] == "agent_error"
    get_settings.cache_clear()


@pytest.mark.asyncio
async def test_cancelled_question_records_one_terminal_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_DATABASE_URL", "")
    monkeypatch.setenv("API_TOKEN", "")
    monkeypatch.setattr(app_main, "verify_runtime", _ready)
    get_settings.cache_clear()
    conversations = FakeConversations()
    started = asyncio.Event()

    async def _run(**_kwargs: object) -> SQLAgentResult:
        started.set()
        await asyncio.sleep(30)
        return _result()

    monkeypatch.setattr(api_router, "validate_query", _allow)
    monkeypatch.setattr(api_router, "run_agent_query", _run)
    task = asyncio.create_task(
        api_router._execute_query(
            api_router.QueryRequest(question="How many orders?", session_id="s1"),
            get_settings(),
            _caller(),
            conversations,  # type: ignore[arg-type]
        )
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(conversations.records) == 1
    assert conversations.records[0]["outcome"] == "agent_error"
    get_settings.cache_clear()
