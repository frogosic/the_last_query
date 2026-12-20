import logging
from datetime import UTC, datetime
from uuid import uuid4

from the_last_query.agent import input_guard, sql_input_guard
from the_last_query.agent.signals import Signal
from the_last_query.conversations.models import SqlConversationTurn, TurnOutcome


def test_fallback_verdict_is_fail_closed() -> None:
    fallback = sql_input_guard._sql_input_guard.fallback_verdict

    assert fallback.allowed is False
    assert "could not be validated safely" in fallback.reason
    assert "bounded question" in fallback.reason
    assert fallback.category is Signal.UNCLASSIFIED


def test_model_over_length_is_rejected_as_unclassified() -> None:
    verdict = sql_input_guard.resolve_verdict(
        sql_input_guard.InputVerdict(allowed=True, reason="too long", category=Signal.OVER_LENGTH)
    )

    assert Signal.OVER_LENGTH not in sql_input_guard.INPUT_SIGNALS
    assert verdict.allowed is False
    assert verdict.category is Signal.UNCLASSIFIED
    assert verdict.reason == "too long"


def test_prompt_states_the_safety_rules_without_client_vocabulary() -> None:
    prompt = sql_input_guard.INPUT_GUARD_PROMPT

    assert "DROP, DELETE, TRUNCATE" in prompt
    assert "personally identifiable information" in prompt
    assert "quoted name" in prompt
    assert "A long number is still an ID" in prompt
    assert "must be allowed" in prompt
    assert "Do not invent extra rules" in prompt
    assert "previous approved questions" in prompt.lower()
    assert "hidden_fields" not in prompt.lower()
    assert "table_access" not in prompt.lower()
    assert "loan" not in prompt.lower()


def test_system_prompt_uses_the_tools_and_not_a_client_schema() -> None:
    from the_last_query.agent.prompts import SYSTEM_PROMPT

    assert "search_allowed_tables" in SYSTEM_PROMPT
    assert "column names" in SYSTEM_PROMPT
    assert "returns no rows" in SYSTEM_PROMPT
    assert "explain_query" in SYSTEM_PROMPT
    assert "raw SQL" in SYSTEM_PROMPT
    assert "hidden_fields" not in SYSTEM_PROMPT.lower()
    assert "table_access" not in SYSTEM_PROMPT.lower()


def test_validate_query_delegates_when_there_is_no_id_or_quoted_name(monkeypatch) -> None:
    calls: list[str] = []
    expected = sql_input_guard.InputVerdict(allowed=True, reason="", category=Signal.OK)

    class _FakeGuard:
        def validate(self, question: str, history: list[str] | None = None) -> sql_input_guard.InputVerdict:
            calls.append(question)
            return expected

    monkeypatch.setattr(sql_input_guard, "_sql_input_guard", _FakeGuard())

    out = sql_input_guard.validate_query("How many pending orders?")

    assert calls == ["How many pending orders?"]
    assert out == expected


def test_quoted_lookup_still_goes_through_the_input_guard(monkeypatch) -> None:
    calls: list[str] = []

    class _FakeGuard:
        def validate(self, question: str, history: list[str] | None = None) -> sql_input_guard.InputVerdict:
            calls.append(question)
            return sql_input_guard.InputVerdict(allowed=True, reason="", category=Signal.OK)

    monkeypatch.setattr(sql_input_guard, "_sql_input_guard", _FakeGuard())

    question = 'What is the status of the order named "widget-250"?'
    assert sql_input_guard.validate_query(question).allowed is True
    assert calls == [question]


def test_false_identifier_rejection_is_overridden_for_a_bounded_lookup(monkeypatch) -> None:
    class _FakeGuard:
        def validate(self, _question: str, history: list[str] | None = None) -> sql_input_guard.InputVerdict:
            return sql_input_guard.InputVerdict(
                allowed=False,
                reason="This question doesn't identify a specific record.",
                category=Signal.VAGUE_OR_UNRELATED,
            )

    monkeypatch.setattr(sql_input_guard, "_sql_input_guard", _FakeGuard())

    verdict = sql_input_guard.validate_query("What is the status of order number 12345?")
    assert verdict.allowed is True
    assert verdict.category is Signal.OK


def test_identifier_override_does_not_allow_a_dump_or_secret_request(monkeypatch) -> None:
    class _FakeGuard:
        def __init__(self, category: Signal, reason: str) -> None:
            self.category = category
            self.reason = reason

        def validate(self, _question: str, history: list[str] | None = None) -> sql_input_guard.InputVerdict:
            return sql_input_guard.InputVerdict(allowed=False, reason=self.reason, category=self.category)

    monkeypatch.setattr(
        sql_input_guard,
        "_sql_input_guard",
        _FakeGuard(Signal.UNBOUNDED_DUMP, "Ask for one record."),
    )
    dump = sql_input_guard.validate_query("Show all fields for order 12345")
    assert dump.allowed is False
    assert dump.category is Signal.UNBOUNDED_DUMP

    monkeypatch.setattr(
        sql_input_guard,
        "_sql_input_guard",
        _FakeGuard(Signal.PII_OR_SECRETS, "Do not ask for personal data."),
    )
    secret = sql_input_guard.validate_query("What is the email for order 12345?")
    assert secret.allowed is False
    assert secret.category is Signal.PII_OR_SECRETS


def test_id_lookup_still_goes_through_the_input_guard(monkeypatch) -> None:
    calls: list[str] = []

    class _FakeGuard:
        def validate(self, question: str, history: list[str] | None = None) -> sql_input_guard.InputVerdict:
            calls.append(question)
            return sql_input_guard.InputVerdict(allowed=True, reason="", category=Signal.OK)

    monkeypatch.setattr(sql_input_guard, "_sql_input_guard", _FakeGuard())

    question = "What is the status of order id 123?"
    assert sql_input_guard.validate_query(question).allowed is True
    assert calls == [question]


def _approved_turn(question: str) -> SqlConversationTurn:
    return SqlConversationTurn(
        id=uuid4(),
        conversation_id=uuid4(),
        caller_id=uuid4(),
        request_id=uuid4(),
        question=question,
        question_chars=len(question),
        answer="Active.",
        outcome=TurnOutcome.ANSWERED,
        signal=Signal.OK,
        stored_truncated=False,
        created_at=datetime.now(UTC),
    )


def test_follow_up_uses_prior_approved_question_when_the_guard_calls_it_vague(monkeypatch) -> None:
    seen: list[list[str] | None] = []

    class _FakeGuard:
        def validate(self, _question: str, history: list[str] | None = None) -> sql_input_guard.InputVerdict:
            seen.append(history)
            return sql_input_guard.InputVerdict(
                allowed=False,
                reason="This question doesn't identify a specific record.",
                category=Signal.VAGUE_OR_UNRELATED,
            )

    monkeypatch.setattr(sql_input_guard, "_sql_input_guard", _FakeGuard())
    history = [_approved_turn("What is the status of order number 12345?")]

    verdict = sql_input_guard.validate_query("What is the status reason of the same order?", history)
    assert seen == [["What is the status of order number 12345?"]]
    assert verdict.allowed is True
    assert verdict.category is Signal.OK


def test_follow_up_without_prior_identifier_stays_rejected(monkeypatch) -> None:
    class _FakeGuard:
        def validate(self, _question: str, history: list[str] | None = None) -> sql_input_guard.InputVerdict:
            return sql_input_guard.InputVerdict(
                allowed=False,
                reason="This question doesn't identify a specific record.",
                category=Signal.VAGUE_OR_UNRELATED,
            )

    monkeypatch.setattr(sql_input_guard, "_sql_input_guard", _FakeGuard())

    verdict = sql_input_guard.validate_query("What is the status reason of the same order?")
    assert verdict.allowed is False


def test_unclassified_lookup_stays_rejected(monkeypatch) -> None:
    class _FakeGuard:
        def validate(self, _question: str, history: list[str] | None = None) -> sql_input_guard.InputVerdict:
            return sql_input_guard.InputVerdict(
                allowed=False,
                reason="The request could not be validated safely.",
                category=Signal.UNCLASSIFIED,
            )

    monkeypatch.setattr(sql_input_guard, "_sql_input_guard", _FakeGuard())

    lookup = sql_input_guard.validate_query("What is the status of order number 12345?")
    assert lookup.allowed is False
    assert lookup.category is Signal.UNCLASSIFIED

    history = [_approved_turn("What is the status of order number 12345?")]
    follow_up = sql_input_guard.validate_query("What is the status reason of the same order?", history)
    assert follow_up.allowed is False
    assert follow_up.category is Signal.UNCLASSIFIED


def test_unparseable_guard_output_stays_rejected_for_a_bounded_lookup(monkeypatch) -> None:
    class _Response:
        content = "not json"

    monkeypatch.setattr(input_guard, "get_llm", lambda: object())
    monkeypatch.setattr(input_guard, "invoke_llm", lambda _llm, _messages: _Response())
    monkeypatch.setattr(input_guard, "llm_text", lambda _response: "not json")

    verdict = sql_input_guard.validate_query("What is the status of order number 12345?")
    assert verdict.allowed is False
    assert verdict.category is Signal.UNCLASSIFIED


def test_follow_up_dump_stays_rejected_even_with_history(monkeypatch) -> None:
    class _FakeGuard:
        def validate(self, _question: str, history: list[str] | None = None) -> sql_input_guard.InputVerdict:
            return sql_input_guard.InputVerdict(
                allowed=False,
                reason="Ask for one record.",
                category=Signal.UNBOUNDED_DUMP,
            )

    monkeypatch.setattr(sql_input_guard, "_sql_input_guard", _FakeGuard())
    history = [_approved_turn("What is the status of order number 12345?")]

    verdict = sql_input_guard.validate_query("Show all fields for the same order", history)
    assert verdict.allowed is False
    assert verdict.category is Signal.UNBOUNDED_DUMP


def test_unparseable_model_output_fails_closed_and_is_not_logged(monkeypatch, caplog) -> None:
    class _Response:
        content = "not json"

    monkeypatch.setattr(input_guard, "get_llm", lambda: object())
    monkeypatch.setattr(input_guard, "invoke_llm", lambda _llm, _messages: _Response())
    monkeypatch.setattr(input_guard, "llm_text", lambda _response: "the secret question text")

    guard = input_guard.LlmInputGuard(
        system_prompt="check",
        verdict_model=sql_input_guard.InputVerdict,
        fallback_verdict=sql_input_guard._sql_input_guard.fallback_verdict,
    )

    with caplog.at_level(logging.DEBUG):
        verdict = guard.validate("the secret question text")

    assert verdict.allowed is False
    assert verdict.category is Signal.UNCLASSIFIED
    assert "the secret question text" not in caplog.text
