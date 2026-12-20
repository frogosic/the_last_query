from the_last_query.agent.analysis_builder import build_sql_analysis, resolve_public_answer
from the_last_query.agent.analysis_schemas import (
    AnalysisStatus,
    ColumnDataType,
    ColumnDef,
    ResultSet,
    ResultSetKind,
)
from the_last_query.agent.execution_harvest import ExecutionHarvest, RunQueryExecution
from the_last_query.agent.output_guard import SAFE_FALLBACK_ANSWER, OutputGuardResult
from the_last_query.agent.prompts import SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE
from the_last_query.api.schemas import build_sql_query_response


def _guard(
    allowed: bool = True,
    answer: str = "There are 12 pending orders.",
    reason: str = "",
) -> OutputGuardResult:
    return OutputGuardResult(allowed=allowed, answer=answer, reason=reason)


def test_build_sql_analysis_from_successful_run_query() -> None:
    harvest = ExecutionHarvest(
        run_queries=[
            RunQueryExecution(
                sql="SELECT count(*) AS total FROM orders",
                result={
                    "rows": [{"total": 12}],
                    "row_count": 1,
                    "columns": ["total"],
                    "truncated": False,
                    "error": None,
                },
            )
        ]
    )

    analysis = build_sql_analysis(
        question="How many orders?",
        harvest=harvest,
        guarded_answer="There are **12** orders.",
        guard_result=_guard(answer="There are **12** orders."),
    )

    assert analysis.status == AnalysisStatus.COMPLETE
    assert analysis.result_sets[0].kind == ResultSetKind.METRIC_SUMMARY
    assert analysis.result_sets[0].rows == [{"total": 12}]


def test_build_sql_analysis_marks_partial_when_truncated() -> None:
    harvest = ExecutionHarvest(
        run_queries=[
            RunQueryExecution(
                sql="SELECT id FROM orders",
                result={
                    "rows": [{"id": 1}],
                    "row_count": 1,
                    "columns": ["id"],
                    "truncated": True,
                    "error": None,
                },
            )
        ]
    )

    analysis = build_sql_analysis(
        question="List orders",
        harvest=harvest,
        guarded_answer="Found orders.",
        guard_result=_guard(answer="Found orders."),
    )

    assert analysis.status == AnalysisStatus.PARTIAL
    assert any("truncated" in obs.message.lower() for obs in analysis.observations)


def test_build_sql_analysis_marks_blocked_when_output_guard_fails() -> None:
    analysis = build_sql_analysis(
        question="unsafe",
        harvest=ExecutionHarvest(run_queries=[]),
        guarded_answer="I could not return the generated answer safely.",
        guard_result=_guard(allowed=False, answer="I could not return the generated answer safely."),
    )

    assert analysis.status == AnalysisStatus.BLOCKED


def test_build_sql_analysis_partial_when_prose_guard_fails_but_results_exist() -> None:
    harvest = ExecutionHarvest(
        run_queries=[
            RunQueryExecution(
                sql="SELECT id, name FROM orders WHERE name = 'widget-250'",
                result={
                    "rows": [{"id": 10516, "name": "widget-250"}],
                    "row_count": 1,
                    "columns": ["id", "name"],
                    "tables": ["orders"],
                    "truncated": False,
                    "error": None,
                },
            )
        ]
    )

    analysis = build_sql_analysis(
        question="How is widget-250 configured?",
        harvest=harvest,
        guarded_answer="I could not return the generated answer safely.",
        guard_result=_guard(allowed=False, answer="I could not return the generated answer safely."),
    )

    assert analysis.status == AnalysisStatus.PARTIAL
    answer = resolve_public_answer(
        guarded_answer="I could not return the generated answer safely.",
        guard_result=_guard(
            allowed=False,
            answer="I could not return the generated answer safely.",
            reason="final_answer_contains_raw_sql",
        ),
        result_sets=analysis.result_sets,
        include_data=True,
    )
    assert "widget-250" in answer


def test_public_answer_omits_row_tables_unless_include_data() -> None:
    result_sets = [
        ResultSet(
            title="orders",
            kind=ResultSetKind.DETAIL_TABLE,
            columns=[ColumnDef(key="item_code", label="Item Code", type=ColumnDataType.STRING)],
            rows=[{"item_code": "widget-250"}],
        )
    ]
    analysis = build_sql_analysis(
        question="List orders",
        harvest=ExecutionHarvest(
            run_queries=[
                RunQueryExecution(
                    sql="SELECT item_code FROM orders",
                    result={
                        "rows": [{"item_code": "widget-250"}],
                        "row_count": 1,
                        "columns": ["item_code"],
                        "tables": ["orders"],
                        "truncated": False,
                        "error": None,
                    },
                )
            ],
            cap_exceeded=True,
        ),
        guarded_answer=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE,
        guard_result=_guard(answer=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE),
    )
    hidden = resolve_public_answer(
        guarded_answer=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE,
        guard_result=_guard(answer=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE),
        result_sets=result_sets,
        include_data=False,
    )
    shown = resolve_public_answer(
        guarded_answer=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE,
        guard_result=_guard(answer=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE),
        result_sets=result_sets,
        include_data=True,
    )
    hidden_response = build_sql_query_response(
        session_id="s1",
        answer=hidden,
        analysis=analysis,
        duration_ms=1,
        include_data=False,
    )
    shown_response = build_sql_query_response(
        session_id="s1",
        answer=shown,
        analysis=analysis,
        duration_ms=1,
        include_data=True,
    )

    assert "| " not in hidden
    assert "widget-250" not in hidden
    assert hidden_response.status == "success"
    assert hidden_response.analysis_status == AnalysisStatus.PARTIAL
    assert hidden_response.data is None
    assert shown_response.data is not None
    assert shown_response.analysis_status == AnalysisStatus.PARTIAL


def test_resolve_public_answer_keeps_rows_when_tool_cap_stopped_the_narrative() -> None:
    result_sets = [
        ResultSet(
            title="orders",
            kind=ResultSetKind.DETAIL_TABLE,
            columns=[ColumnDef(key="item_code", label="Item Code", type=ColumnDataType.STRING)],
            rows=[{"item_code": "widget-250"}],
        )
    ]

    answer = resolve_public_answer(
        guarded_answer=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE,
        guard_result=_guard(answer=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE),
        result_sets=result_sets,
        include_data=True,
    )

    assert "widget-250" in answer
    assert "Item Code" in answer


def test_resolve_public_answer_keeps_narrative_that_quotes_an_allowed_reason() -> None:
    reason = "Notify by email"
    narrative = f"Moved to review: {reason}."
    result_sets = [
        ResultSet(
            title="order_status_history",
            kind=ResultSetKind.TIMELINE,
            columns=[
                ColumnDef(key="status", label="Status", type=ColumnDataType.STRING),
                ColumnDef(key="reason", label="Reason", type=ColumnDataType.STRING),
            ],
            rows=[{"status": "review", "reason": reason}],
        )
    ]

    answer = resolve_public_answer(
        guarded_answer=SAFE_FALLBACK_ANSWER,
        guard_result=_guard(
            allowed=False,
            answer=SAFE_FALLBACK_ANSWER,
            reason="final_answer_contains_restricted_term",
        ),
        result_sets=result_sets,
        original_answer=narrative,
    )

    assert answer == narrative


def test_resolve_public_answer_uses_rows_when_narrative_adds_a_restricted_term() -> None:
    result_sets = [
        ResultSet(
            title="order_status_history",
            kind=ResultSetKind.TIMELINE,
            columns=[ColumnDef(key="status", label="Status", type=ColumnDataType.STRING)],
            rows=[{"status": "review"}],
        )
    ]

    answer = resolve_public_answer(
        guarded_answer=SAFE_FALLBACK_ANSWER,
        guard_result=_guard(
            allowed=False,
            answer=SAFE_FALLBACK_ANSWER,
            reason="final_answer_contains_restricted_term",
        ),
        result_sets=result_sets,
        original_answer="The ssn is 123-45-6789.",
        include_data=True,
    )

    assert "review" in answer
    assert "ssn" not in answer.lower()


def test_resolve_public_answer_preserves_markdown() -> None:
    markdown = "## Item\n\nFound **widget-250** with 12 options."

    assert (
        resolve_public_answer(
            guarded_answer=markdown,
            guard_result=_guard(answer=markdown),
            result_sets=[],
        )
        == markdown
    )


def test_structured_rows_keep_exact_values_and_types() -> None:
    harvest = ExecutionHarvest(
        run_queries=[
            RunQueryExecution(
                sql="SELECT item_code, amount, total, quantity, active, note FROM orders",
                result={
                    "rows": [
                        {
                            "item_code": "00042",
                            "amount": "0.00001",
                            "total": "1.123456789012345678",
                            "quantity": 12,
                            "active": True,
                            "note": None,
                        }
                    ],
                    "row_count": 1,
                    "columns": ["item_code", "amount", "total", "quantity", "active", "note"],
                    "column_types": {
                        "item_code": "text",
                        "amount": "numeric",
                        "total": "numeric",
                        "quantity": "int4",
                        "active": "bool",
                        "note": "text",
                    },
                    "tables": ["orders"],
                    "truncated": False,
                    "error": None,
                },
            )
        ]
    )

    analysis = build_sql_analysis(
        question="values",
        harvest=harvest,
        guarded_answer="See results.",
        guard_result=_guard(answer="See results."),
    )
    response = build_sql_query_response(
        session_id="s1",
        answer="See results.",
        analysis=analysis,
        duration_ms=1,
        include_data=True,
    )

    assert response.data is not None
    row = response.data.result_sets[0].rows[0]
    assert row["item_code"] == "00042"
    assert row["amount"] == "0.00001"
    assert row["total"] == "1.123456789012345678"
    assert row["quantity"] == 12
    assert type(row["quantity"]) is int
    assert row["active"] is True
    assert row["note"] is None
    types = {column.key: column.type for column in response.data.result_sets[0].columns}
    assert types["item_code"] == ColumnDataType.STRING
    assert types["amount"] == ColumnDataType.DECIMAL
    assert types["quantity"] == ColumnDataType.INTEGER
    assert types["active"] == ColumnDataType.BOOLEAN


def test_tool_limit_fallback_keeps_exact_structured_values() -> None:
    rows = [
        {
            "item_code": "00042",
            "amount": "0.00001",
            "total": "1234567890123456789012345.125",
        }
    ]
    harvest = ExecutionHarvest(
        run_queries=[
            RunQueryExecution(
                sql="SELECT item_code, amount, total FROM orders",
                result={
                    "rows": rows,
                    "row_count": 1,
                    "columns": ["item_code", "amount", "total"],
                    "tables": ["orders"],
                    "truncated": False,
                    "error": None,
                },
            )
        ],
        cap_exceeded=True,
    )
    analysis = build_sql_analysis(
        question="values",
        harvest=harvest,
        guarded_answer=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE,
        guard_result=_guard(answer=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE),
    )
    answer = resolve_public_answer(
        guarded_answer=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE,
        guard_result=_guard(answer=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE),
        result_sets=analysis.result_sets,
        include_data=True,
    )
    response = build_sql_query_response(
        session_id="s1",
        answer=answer,
        analysis=analysis,
        duration_ms=1,
        include_data=True,
    )

    assert response.data is not None
    assert response.data.result_sets[0].rows == rows
    assert "00042" in answer
    assert "0.00001" in answer
    assert "1234567890123456789012345.125" in answer
    assert "42" not in answer.replace("00042", "")
    assert response.answer == answer


def test_build_sql_analysis_normalizes_decimal_row_values() -> None:
    harvest = ExecutionHarvest(
        run_queries=[
            RunQueryExecution(
                sql="SELECT term, rate, amount FROM orders",
                result={
                    "rows": [
                        {
                            "term": "67.0000000000000000",
                            "rate": "0.1799000000000000",
                            "amount": "0E-16",
                        }
                    ],
                    "row_count": 1,
                    "columns": ["term", "rate", "amount"],
                    "tables": ["orders"],
                    "truncated": False,
                    "error": None,
                },
            )
        ]
    )

    analysis = build_sql_analysis(
        question="values",
        harvest=harvest,
        guarded_answer="See results.",
        guard_result=_guard(answer="See results."),
    )

    assert analysis.result_sets[0].rows[0] == {
        "term": "67.0000000000000000",
        "rate": "0.1799000000000000",
        "amount": "0E-16",
    }


def _array_harvest(rows: list[dict[str, object]], columns: list[str]) -> ExecutionHarvest:
    return ExecutionHarvest(
        run_queries=[
            RunQueryExecution(
                sql="SELECT tags FROM orders",
                result={
                    "rows": rows,
                    "row_count": len(rows),
                    "columns": columns,
                    "tables": ["orders"],
                    "truncated": False,
                    "error": None,
                },
            )
        ]
    )


def test_array_valued_rows_do_not_break_duplicate_detection() -> None:
    cases = [
        ([{"id": 1, "tags": ["a", "b"]}, {"id": 2, "tags": ["a", "b"]}], ["id", "tags"]),
        ([{"id": 1, "tags": ["a"]}, {"id": 2, "tags": ["b"]}], ["id", "tags"]),
        ([{"tags": ["a"]}, {"tags": ["a"]}], ["tags"]),
        ([{"status": "open"}, {"status": "open"}], ["status"]),
    ]
    for rows, columns in cases:
        analysis = build_sql_analysis(
            question="duplicates",
            harvest=_array_harvest(rows, columns),
            guarded_answer="See results.",
            guard_result=_guard(answer="See results."),
        )
        for include_data in (False, True):
            response = build_sql_query_response(
                session_id="s1",
                answer="See results.",
                analysis=analysis,
                duration_ms=1,
                include_data=include_data,
            )
            assert response.status == "success"
            if include_data:
                assert response.data is not None
                assert response.data.result_sets[0].rows == rows
            else:
                assert response.data is None

    scalar = build_sql_analysis(
        question="duplicates",
        harvest=_array_harvest([{"id": 1, "term": 60}, {"id": 2, "term": 60}], ["id", "term"]),
        guarded_answer="See results.",
        guard_result=_guard(answer="See results."),
    )
    assert any("appear duplicated in the selected fields" in obs.message for obs in scalar.observations)


def test_build_sql_analysis_adds_duplicate_row_observation() -> None:
    harvest = ExecutionHarvest(
        run_queries=[
            RunQueryExecution(
                sql="SELECT id, term FROM orders",
                result={
                    "rows": [{"id": 1, "term": 60}, {"id": 2, "term": 60}],
                    "row_count": 2,
                    "columns": ["id", "term"],
                    "tables": ["orders"],
                    "truncated": False,
                    "error": None,
                },
            )
        ]
    )

    analysis = build_sql_analysis(
        question="duplicates",
        harvest=harvest,
        guarded_answer="See results.",
        guard_result=_guard(answer="See results."),
    )

    assert any("appear duplicated in the selected fields" in obs.message for obs in analysis.observations)


def test_build_sql_analysis_marks_error_when_all_queries_fail() -> None:
    harvest = ExecutionHarvest(
        run_queries=[
            RunQueryExecution(
                sql="SELECT id FROM orders",
                result={
                    "rows": [],
                    "row_count": 0,
                    "columns": [],
                    "truncated": False,
                    "error": "Query could not be executed safely.",
                },
            )
        ]
    )

    analysis = build_sql_analysis(
        question="List orders",
        harvest=harvest,
        guarded_answer="",
        guard_result=_guard(answer=""),
    )

    assert analysis.status == AnalysisStatus.ERROR
    assert analysis.result_sets == []


def test_resolve_public_answer_falls_back_when_empty() -> None:
    assert (
        resolve_public_answer(
            guarded_answer="",
            guard_result=_guard(answer=""),
            result_sets=[],
        )
        == SAFE_FALLBACK_ANSWER
    )
