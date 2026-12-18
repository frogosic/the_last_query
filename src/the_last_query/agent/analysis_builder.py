from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from the_last_query.agent.analysis_schemas import (
    AnalysisStatus,
    ColumnDataType,
    ColumnDef,
    Observation,
    ObservationSeverity,
    ResultSet,
    ResultSetKind,
    SqlAnalysisPayload,
)
from the_last_query.agent.output_guard import (
    SAFE_FALLBACK_ANSWER,
    OutputGuardResult,
    restricted_terms_are_covered_by_text,
)
from the_last_query.agent.prompts import SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE
from the_last_query.agent.sql_validator import validate_sql
from the_last_query.agent.value_normalizer import normalize_row

if TYPE_CHECKING:
    from the_last_query.agent.execution_harvest import (
        ExecutionHarvest,
        RunQueryExecution,
    )

_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DATETIME_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T")
_DEFAULT_RESULT_TITLE = "Results"
_METRIC_RESULT_TITLE = "Summary"
_ENTITY_SUMMARY_MAX_COLUMNS = 6
_MIN_DUPLICATE_ROW_COUNT = 2


def build_sql_analysis(
    *,
    question: str,
    harvest: ExecutionHarvest,
    guarded_answer: str,
    guard_result: OutputGuardResult,
) -> SqlAnalysisPayload:
    """Builds the deterministic SQL analysis payload from execution history."""
    result_sets, tables_used, truncated = _build_result_sets(harvest.run_queries)
    observations = _build_observations(
        harvest=harvest,
        guard_result=guard_result,
        truncated=truncated,
        result_sets=result_sets,
    )
    status = _derive_status(
        harvest=harvest,
        result_sets=result_sets,
        truncated=truncated,
        guard_result=guard_result,
        guarded_answer=guarded_answer,
    )

    return SqlAnalysisPayload(
        status=status,
        question=question,
        result_sets=result_sets,
        observations=observations,
        tables_used=sorted(tables_used),
        truncated=truncated,
    )


def resolve_public_answer(
    *,
    guarded_answer: str,
    guard_result: OutputGuardResult,
    result_sets: list[ResultSet],
    original_answer: str = "",
) -> str:
    """Returns the primary markdown answer for the public API envelope."""
    cleaned = guarded_answer.strip()
    original = original_answer.strip()

    if cleaned == SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE and _result_sets_have_rows(result_sets):
        return _markdown_from_result_sets(result_sets)

    if guard_result.allowed and cleaned:
        return cleaned

    if guard_result.reason == "final_answer_contains_restricted_term" and _narrative_quotes_allowed_rows(
        original,
        result_sets,
    ):
        return original

    if (
        guard_result.reason == "final_answer_contains_policy_bypass_suggestion"
        and cleaned
        and cleaned != SAFE_FALLBACK_ANSWER
    ):
        return cleaned

    if _result_sets_have_rows(result_sets):
        return _markdown_from_result_sets(result_sets)

    if cleaned:
        return cleaned

    return SAFE_FALLBACK_ANSWER


def _narrative_quotes_allowed_rows(answer: str, result_sets: list[ResultSet]) -> bool:
    if not answer:
        return False

    values = [
        str(value)
        for result_set in result_sets
        for row in result_set.rows
        for value in row.values()
        if value is not None
    ]
    return restricted_terms_are_covered_by_text(answer, "\n".join(values))


def _result_sets_have_rows(result_sets: list[ResultSet]) -> bool:
    return any(result_set.rows for result_set in result_sets)


def _markdown_from_result_sets(result_sets: list[ResultSet]) -> str:
    """Render safe rows when the model did not leave a usable narrative."""
    parts: list[str] = []
    for result_set in result_sets:
        if not result_set.rows:
            continue
        columns = result_set.columns[:_ENTITY_SUMMARY_MAX_COLUMNS]
        header = "| " + " | ".join(column.label for column in columns) + " |"
        separator = "| " + " | ".join("---" for _ in columns) + " |"
        lines = [header, separator]
        for row in result_set.rows[:10]:
            cells = [str(row.get(column.key, "") if row.get(column.key) is not None else "") for column in columns]
            lines.append("| " + " | ".join(cells) + " |")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _build_result_sets(
    executions: list[RunQueryExecution],
) -> tuple[list[ResultSet], set[str], bool]:
    result_sets: list[ResultSet] = []
    tables_used: set[str] = set()
    truncated_any = False

    for execution in executions:
        result = execution.result
        if result.get("error"):
            continue

        columns = result.get("columns") or []
        rows = result.get("rows") or []
        if not isinstance(columns, list) or not isinstance(rows, list):
            continue

        column_keys = [str(key) for key in columns]
        safe_rows = [row for row in rows if isinstance(row, dict)]
        normalized_rows = [normalize_row(row) for row in safe_rows]

        tables = _tables_for_execution(execution)
        tables_used.update(tables)

        truncated = bool(result.get("truncated"))
        truncated_any = truncated_any or truncated

        kind = _infer_result_set_kind(execution.sql, len(normalized_rows), column_keys)
        title = _infer_result_set_title(kind, tables, execution.sql)
        column_defs = _build_columns(column_keys, normalized_rows)

        result_sets.append(
            ResultSet(
                title=title,
                kind=kind,
                columns=column_defs,
                rows=normalized_rows,
            )
        )

    return result_sets, tables_used, truncated_any


def _tables_for_execution(execution: RunQueryExecution) -> tuple[str, ...]:
    tool_tables = execution.result.get("tables")
    if isinstance(tool_tables, list):
        normalized = sorted({str(table) for table in tool_tables if table})
        if normalized:
            return tuple(normalized)

    return validate_sql(execution.sql).tables


def _build_columns(keys: list[str], rows: list[dict[str, Any]]) -> list[ColumnDef]:
    columns: list[ColumnDef] = []

    for key in keys:
        values = [row.get(key) for row in rows]
        columns.append(
            ColumnDef(
                key=key,
                label=_humanize_column_label(key),
                type=_infer_column_type(values),
                unit=None,
            )
        )

    return columns


def _humanize_column_label(key: str) -> str:
    return key.replace("_", " ").strip().title()


def _infer_column_type(values: list[Any]) -> ColumnDataType:
    non_null = [value for value in values if value is not None]
    if not non_null:
        return ColumnDataType.UNKNOWN

    if all(isinstance(value, bool) for value in non_null):
        return ColumnDataType.BOOLEAN

    if all(isinstance(value, int) and not isinstance(value, bool) for value in non_null):
        return ColumnDataType.INTEGER

    if all(_is_decimal_like(value) for value in non_null):
        return ColumnDataType.DECIMAL

    if all(isinstance(value, str) for value in non_null):
        if all(_DATE_PATTERN.match(value) for value in non_null):
            return ColumnDataType.DATE
        if all(_DATETIME_PATTERN.match(value) for value in non_null):
            return ColumnDataType.DATETIME
        if all(_is_int_string(value) for value in non_null):
            return ColumnDataType.INTEGER
        if all(_is_decimal_string(value) for value in non_null):
            return ColumnDataType.DECIMAL
        return ColumnDataType.STRING

    return ColumnDataType.UNKNOWN


def _is_decimal_like(value: Any) -> bool:
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


def _is_int_string(value: str) -> bool:
    try:
        int(value)
    except ValueError:
        return False
    return True


def _is_decimal_string(value: str) -> bool:
    try:
        Decimal(value)
    except (InvalidOperation, ValueError):
        return False
    return True


def _infer_result_set_kind(
    sql: str,
    row_count: int,
    columns: list[str],
) -> ResultSetKind:
    try:
        tree = parse_one(sql, read="postgres")
    except ParseError:
        return ResultSetKind.DETAIL_TABLE

    if not isinstance(tree, exp.Select):
        return ResultSetKind.DETAIL_TABLE

    if tree.find(exp.Group):
        return ResultSetKind.GROUPED_SUMMARY

    if _looks_like_timeline(tree, columns):
        return ResultSetKind.TIMELINE

    if row_count <= 1 and _has_aggregate_projection(tree):
        return ResultSetKind.METRIC_SUMMARY

    if row_count == 1 and len(columns) <= _ENTITY_SUMMARY_MAX_COLUMNS:
        return ResultSetKind.ENTITY_SUMMARY

    return ResultSetKind.DETAIL_TABLE


def _has_aggregate_projection(tree: exp.Select) -> bool:
    aggregate_types = (
        exp.Count,
        exp.Sum,
        exp.Avg,
        exp.Min,
        exp.Max,
    )
    return any(tree.find(node_type) for node_type in aggregate_types)


def _looks_like_timeline(tree: exp.Select, columns: list[str]) -> bool:
    time_markers = ("date", "time", "timestamp", "created", "updated", "at")
    normalized = [column.lower() for column in columns]
    if not any(any(marker in column for marker in time_markers) for column in normalized):
        return False

    order = tree.args.get("order")
    if order is None:
        return False

    for ordered in order.expressions:
        column = ordered.this if hasattr(ordered, "this") else ordered
        if isinstance(column, exp.Column) and column.name:
            name = column.name.lower()
            if any(marker in name for marker in time_markers):
                return True

    return False


def _primary_table_from_sql(sql: str) -> str | None:
    try:
        tree = parse_one(sql, read="postgres")
    except ParseError:
        return None

    if not isinstance(tree, exp.Select):
        return None

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE) if cte.alias_or_name}

    for table in tree.find_all(exp.Table):
        table_name = table.name
        if not table_name:
            continue

        normalized = table_name.lower()
        if table.db and table.db.lower() != "public":
            continue

        if normalized in cte_names and not table.db:
            continue

        return normalized

    return None


def _infer_result_set_title(
    kind: ResultSetKind,
    tables: tuple[str, ...],
    sql: str,
) -> str:
    if kind == ResultSetKind.METRIC_SUMMARY:
        return _METRIC_RESULT_TITLE

    primary_table = _primary_table_from_sql(sql)
    if primary_table:
        return primary_table

    if len(tables) == 1:
        return tables[0]

    if tables:
        return tables[-1]

    return _DEFAULT_RESULT_TITLE


def _build_observations(
    *,
    harvest: ExecutionHarvest,
    guard_result: OutputGuardResult,
    truncated: bool,
    result_sets: list[ResultSet],
) -> list[Observation]:
    observations: list[Observation] = []

    if truncated:
        observations.append(
            Observation(
                severity=ObservationSeverity.WARNING,
                message="Results were truncated to the row cap.",
            )
        )

    if harvest.cap_exceeded:
        observations.append(
            Observation(
                severity=ObservationSeverity.WARNING,
                message="Tool call limit reached before completing analysis.",
            )
        )

    for execution in harvest.run_queries:
        error = execution.result.get("error")
        if error:
            observations.append(
                Observation(
                    severity=ObservationSeverity.ERROR,
                    message=str(error),
                )
            )

    if not guard_result.allowed and not _result_sets_have_rows(result_sets):
        observations.append(
            Observation(
                severity=ObservationSeverity.WARNING,
                message="Final answer was adjusted for safety.",
            )
        )

    if not result_sets and harvest.run_queries and not harvest.cap_exceeded:
        observations.append(
            Observation(
                severity=ObservationSeverity.INFO,
                message="No query results were returned.",
            )
        )

    observations.extend(_duplicate_row_observations(result_sets))

    return observations


def _duplicate_row_observations(result_sets: list[ResultSet]) -> list[Observation]:
    observations: list[Observation] = []

    for result_set in result_sets:
        if len(result_set.rows) < _MIN_DUPLICATE_ROW_COUNT:
            continue

        if _rows_duplicate_except_id(result_set):
            observations.append(
                Observation(
                    severity=ObservationSeverity.INFO,
                    message=(
                        f"{_friendly_result_set_title(result_set.title)}: rows appear "
                        "duplicated in the selected fields; additional unselected or "
                        "hidden columns may explain the difference."
                    ),
                )
            )
            continue

        if _rows_fully_duplicated(result_set):
            observations.append(
                Observation(
                    severity=ObservationSeverity.INFO,
                    message=(
                        f"{_friendly_result_set_title(result_set.title)}: multiple rows "
                        "share identical values in the returned fields."
                    ),
                )
            )

    return observations


def _rows_duplicate_except_id(result_set: ResultSet) -> bool:
    compare_keys = [column.key for column in result_set.columns if column.key != "id"]
    if not compare_keys:
        return False

    seen: dict[tuple[Any, ...], Any] = {}
    for row in result_set.rows:
        signature = tuple(row.get(key) for key in compare_keys)
        row_id = row.get("id")
        if signature in seen and row_id != seen[signature]:
            return True
        seen[signature] = row_id

    return False


def _rows_fully_duplicated(result_set: ResultSet) -> bool:
    keys = [column.key for column in result_set.columns]
    signatures = [tuple(row.get(key) for key in keys) for row in result_set.rows]
    return len(signatures) != len(set(signatures))


def _friendly_result_set_title(title: str) -> str:
    return title.replace("_", " ")


def _derive_status(
    *,
    harvest: ExecutionHarvest,
    result_sets: list[ResultSet],
    truncated: bool,
    guard_result: OutputGuardResult,
    guarded_answer: str,
) -> AnalysisStatus:
    if not guard_result.allowed and not result_sets:
        return AnalysisStatus.BLOCKED

    if harvest.cap_exceeded and not result_sets:
        return AnalysisStatus.BLOCKED

    if harvest.run_queries and all(execution.result.get("error") for execution in harvest.run_queries):
        return AnalysisStatus.ERROR

    if not result_sets and not guarded_answer.strip():
        return AnalysisStatus.ERROR

    if not guard_result.allowed or harvest.cap_exceeded or truncated:
        return AnalysisStatus.PARTIAL

    if not result_sets and guarded_answer.strip():
        return AnalysisStatus.PARTIAL

    return AnalysisStatus.COMPLETE
