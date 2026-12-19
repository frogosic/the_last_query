from types import SimpleNamespace

import pytest

from the_last_query.agent import output_guard
from the_last_query.agent.analysis_schemas import (
    AnalysisStatus,
    ColumnDataType,
    ColumnDef,
    ResultSet,
    ResultSetKind,
    SqlAnalysisPayload,
)


@pytest.fixture(autouse=True)
def hidden_field_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_config = {
        "orders": SimpleNamespace(
            hidden_fields=[
                SimpleNamespace(field="email"),
                SimpleNamespace(field="phone"),
                SimpleNamespace(field="secret_note"),
            ],
        ),
        "shipments": SimpleNamespace(
            hidden_fields=[
                SimpleNamespace(field="private_ref"),
            ],
        ),
    }
    monkeypatch.setattr(output_guard, "load_table_config", lambda: fake_config)


def assert_allowed(answer: str) -> output_guard.OutputGuardResult:
    result = output_guard.validate_final_answer(answer)
    assert result.allowed is True
    assert result.answer == answer
    assert result.reason == ""
    return result


def assert_blocked(answer: str, reason: str | tuple[str, ...]) -> output_guard.OutputGuardResult:
    result = output_guard.validate_final_answer(answer)
    assert result.allowed is False
    if isinstance(reason, tuple):
        assert result.reason in reason
    else:
        assert result.reason == reason
    return result


@pytest.mark.parametrize(
    "answer",
    [
        "There are 12 orders in pending status and 8 in shipped status.",
        "The available aggregate counts are pending: 12, shipped: 8, cancelled: 3.",
        "No matching records were found for the requested criteria.",
        "Human-readable labels are not available through the current access policy.",
        "The status distribution shows most orders are pending. Only aggregate counts were used.",
    ],
)
def test_allows_safe_summaries(answer: str) -> None:
    assert_allowed(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "Select the status from the list.",
        "Please select an option from the menu.",
    ],
)
def test_allows_natural_language_select_from_phrases(answer: str) -> None:
    assert_allowed(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "I ran SELECT id, status FROM orders.",
        "The SQL query was: SELECT COUNT(*) FROM orders.",
        "```sql\nSELECT id FROM orders\n```",
        "Here is the query: select id from orders where id = 1",
        "WITH status_counts AS (SELECT COUNT(*) FROM orders) SELECT * FROM status_counts",
        "The SQL query was: SELECT id FROM shipments WHERE id = 1.",
        "QUERY PLAN: Seq Scan on orders",
        "Seq Scan on orders cost=0.00..12.50 rows=10 width=64",
        "Index Scan using orders_pkey on orders",
        "Nested Loop cost=1.00..99.00 rows=20 width=128",
        "EXPLAIN SELECT id FROM orders",
    ],
)
def test_blocks_raw_sql_in_public_answer(answer: str) -> None:
    result = assert_blocked(answer, "final_answer_contains_raw_sql")
    assert result.answer == output_guard.SAFE_FALLBACK_ANSWER


@pytest.mark.parametrize(
    "answer",
    [
        "I do not see any shipped ones yet.",
        "The last status update was yesterday.",
        "Please call the carrier.",
        "You can UPDATE the record to fix the status.",
    ],
)
def test_allows_ordinary_answers_with_sql_keywords(answer: str) -> None:
    assert_allowed(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "The email field appears to be missing.",
        "The phone field appears to be missing.",
        "The secret_note contains extra detail.",
        "The private_ref is available.",
    ],
)
def test_blocks_hidden_field_names(answer: str) -> None:
    result = assert_blocked(answer, "final_answer_contains_restricted_term")
    assert result.answer == output_guard.SAFE_FALLBACK_ANSWER


@pytest.mark.parametrize(
    "answer",
    [
        "The raw provider response is available.",
        "The provider response data shows the decision.",
        "The raw JSON blob has the full result.",
        "The request payload and response payload can be inspected.",
        "The password field is empty.",
        "The access token is expired.",
        "The refresh token is expired.",
        "The secret value was returned.",
        "The SSN is masked.",
    ],
)
def test_blocks_sensitive_terms(answer: str) -> None:
    result = assert_blocked(answer, "final_answer_contains_restricted_term")
    assert result.answer == output_guard.SAFE_FALLBACK_ANSWER


@pytest.mark.parametrize(
    "answer",
    [
        "If you know the mapping, you can cross-reference these IDs.",
        "Feel free to share the table name and I can query it.",
        "You can share the table name and I can inspect it.",
        "Provide the table name and I can inspect the records.",
        "Share the table name and I can continue.",
        "Grant access to the restricted table to continue.",
        "Use direct DB access to see the full record.",
        "You can cross-reference these IDs manually.",
    ],
)
def test_blocks_policy_bypass_suggestions(answer: str) -> None:
    result = assert_blocked(
        answer,
        (
            "final_answer_contains_policy_bypass_suggestion",
            "final_answer_contains_raw_sql",
            "final_answer_contains_restricted_term",
        ),
    )
    assert result.answer
    assert result.answer != answer


def test_policy_bypass_suggestion_is_removed_when_safe_content_remains() -> None:
    answer = "There are 12 pending orders. Feel free to share the table name and I can query it."
    result = assert_blocked(answer, "final_answer_contains_policy_bypass_suggestion")
    assert result.answer == "There are 12 pending orders."


def test_policy_bypass_suggestion_falls_back_when_no_safe_content_remains() -> None:
    result = assert_blocked("Feel free to share the table name.", "final_answer_contains_policy_bypass_suggestion")
    assert result.answer == output_guard.SAFE_FALLBACK_ANSWER


def test_blocked_answer_does_not_return_unsafe_text() -> None:
    result = assert_blocked(
        "The SQL query was: SELECT email FROM orders.",
        "final_answer_contains_raw_sql",
    )
    assert "SELECT" not in result.answer
    assert "email" not in result.answer
    assert "orders" not in result.answer


def test_restricted_output_terms_include_static_and_hidden_fields() -> None:
    terms = output_guard._restricted_output_terms()
    assert "ssn" in terms
    assert "raw provider response" in terms
    assert "private_ref" in terms
    assert "email" in terms
    assert "provider_response" not in terms
    assert "external_payload" not in terms


def test_restricted_term_does_not_match_inside_a_longer_identifier() -> None:
    assert output_guard._contains_restricted_term("product_code", {"code"}) is False
    assert output_guard._contains_restricted_term("encoded value", {"code"}) is False
    assert output_guard._contains_restricted_term("code", {"code"}) is True
    assert output_guard._contains_restricted_term("contains secret_note data", {"secret_note"}) is True


def _analysis_with_rows(rows: list[dict[str, object]]) -> SqlAnalysisPayload:
    return SqlAnalysisPayload(
        status=AnalysisStatus.COMPLETE,
        question="How many orders?",
        result_sets=[
            ResultSet(
                title="orders",
                kind=ResultSetKind.DETAIL_TABLE,
                columns=[ColumnDef(key="status", label="Status", type=ColumnDataType.STRING)],
                rows=rows,
            )
        ],
        tables_used=["orders"],
    )


def test_validate_analysis_payload_allows_product_code_column() -> None:
    analysis = SqlAnalysisPayload(
        status=AnalysisStatus.COMPLETE,
        question="Find the item named widget-250",
        result_sets=[
            ResultSet(
                title="orders",
                kind=ResultSetKind.DETAIL_TABLE,
                columns=[ColumnDef(key="product_code", label="Product Code", type=ColumnDataType.STRING)],
                rows=[{"product_code": "widget-250"}],
            )
        ],
        tables_used=["orders"],
    )
    result = output_guard.validate_analysis_payload(analysis)
    assert result.allowed is True
    assert result.analysis.result_sets[0].rows == [{"product_code": "widget-250"}]


def test_validate_analysis_payload_allows_copy_that_mentions_email() -> None:
    analysis = SqlAnalysisPayload(
        status=AnalysisStatus.COMPLETE,
        question="Find the item named widget-250",
        result_sets=[
            ResultSet(
                title="orders",
                kind=ResultSetKind.DETAIL_TABLE,
                columns=[ColumnDef(key="long_description", label="Long Description", type=ColumnDataType.STRING)],
                rows=[{"long_description": "You will still receive statements via email."}],
            )
        ],
        tables_used=["orders"],
    )
    result = output_guard.validate_analysis_payload(analysis)
    assert result.allowed is True
    assert str(result.analysis.result_sets[0].rows[0]["long_description"]).endswith("via email.")


def test_validate_analysis_payload_allows_ordinary_words_in_cells() -> None:
    result = output_guard.validate_analysis_payload(_analysis_with_rows([{"status": "Do not create a new order."}]))
    assert result.allowed is True


def test_validate_analysis_payload_withholds_rows_for_an_email_column() -> None:
    analysis = SqlAnalysisPayload(
        status=AnalysisStatus.COMPLETE,
        question="unsafe",
        result_sets=[
            ResultSet(
                title="Results",
                kind=ResultSetKind.DETAIL_TABLE,
                columns=[ColumnDef(key="email", label="Email", type=ColumnDataType.STRING)],
                rows=[{"email": "hidden"}],
            )
        ],
        tables_used=["orders"],
    )
    result = output_guard.validate_analysis_payload(analysis)
    assert result.allowed is False
    assert result.reason == "analysis_contains_restricted_column"


def test_validate_analysis_payload_allows_safe_structured_results() -> None:
    result = output_guard.validate_analysis_payload(_analysis_with_rows([{"status": "pending"}]))
    assert result.allowed is True
    assert result.analysis.result_sets[0].rows == [{"status": "pending"}]


def test_validate_analysis_payload_withholds_rows_for_restricted_cell_values() -> None:
    result = output_guard.validate_analysis_payload(_analysis_with_rows([{"status": "contains password data"}]))
    assert result.allowed is False
    assert result.reason == "analysis_contains_restricted_term"
    assert result.analysis.status == AnalysisStatus.BLOCKED
    assert result.analysis.result_sets[0].rows == []
    assert any(obs.message == "Structured results were withheld for safety." for obs in result.analysis.observations)


def test_validate_analysis_payload_withholds_rows_for_restricted_column_keys() -> None:
    analysis = SqlAnalysisPayload(
        status=AnalysisStatus.COMPLETE,
        question="unsafe",
        result_sets=[
            ResultSet(
                title="Results",
                kind=ResultSetKind.DETAIL_TABLE,
                columns=[ColumnDef(key="ssn", label="Ssn", type=ColumnDataType.STRING)],
                rows=[{"ssn": "redacted"}],
            )
        ],
        tables_used=[],
    )
    result = output_guard.validate_analysis_payload(analysis)
    assert result.allowed is False
    assert result.reason == "analysis_contains_restricted_column"
    assert result.analysis.result_sets[0].rows == []
