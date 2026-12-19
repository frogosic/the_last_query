import logging
import time

from the_last_query.agent import input_guard, sql_input_guard
from the_last_query.agent.signals import Signal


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
    assert "hidden_fields" not in prompt.lower()
    assert "table_access" not in prompt.lower()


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
        def validate(self, question: str) -> sql_input_guard.InputVerdict:
            calls.append(question)
            return expected

    monkeypatch.setattr(sql_input_guard, "_sql_input_guard", _FakeGuard())

    out = sql_input_guard.validate_query("How many pending orders?")

    assert calls == ["How many pending orders?"]
    assert out == expected


def test_quoted_lookup_still_goes_through_the_input_guard(monkeypatch) -> None:
    calls: list[str] = []

    class _FakeGuard:
        def validate(self, question: str) -> sql_input_guard.InputVerdict:
            calls.append(question)
            return sql_input_guard.InputVerdict(allowed=True, reason="", category=Signal.OK)

    monkeypatch.setattr(sql_input_guard, "_sql_input_guard", _FakeGuard())

    question = 'What is the status of the order named "widget-250"?'
    assert sql_input_guard.validate_query(question).allowed is True
    assert calls == [question]
    assert sql_input_guard._is_bounded_lookup("order id 123 status") is True
    assert sql_input_guard._is_bounded_lookup("order id=123 status") is True
    assert sql_input_guard._is_bounded_lookup("order id: 123 status") is True


def test_fast_path_does_not_allow_a_dump_or_an_unscoped_question() -> None:
    assert sql_input_guard._is_bounded_lookup("Show all fields for every record") is False
    assert sql_input_guard._is_bounded_lookup("Show all fields for id 123") is False
    assert sql_input_guard._is_bounded_lookup("How many pending orders?") is False


def test_fast_path_finishes_on_a_long_tab_run() -> None:
    started = time.perf_counter()
    allowed = sql_input_guard._is_bounded_lookup("order\t" * 20_000 + "id 123")
    elapsed = time.perf_counter() - started

    assert allowed is True
    assert elapsed < 0.5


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
