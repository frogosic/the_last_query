import re
from dataclasses import dataclass

from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from the_last_query.agent.table_config import get_hidden_fields, is_table_allowed

ALLOWED_SCHEMA = "public"

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b("
    r"ALTER|ANALYZE|CALL|COPY|CREATE|DELETE|DO|DROP|EXECUTE|GRANT|"
    r"INSERT|LOCK|MERGE|REINDEX|RESET|REVOKE|SET|TRUNCATE|UPDATE|VACUUM"
    r")\b",
    re.IGNORECASE,
)

UNSAFE_FUNCTIONS = {
    "row_to_json",
    "to_json",
    "to_jsonb",
    "json_build_object",
    "jsonb_build_object",
}


@dataclass(frozen=True)
class SQLValidationResult:
    allowed: bool
    sql: str | None
    reason: str
    tables: tuple[str, ...] = ()


def validate_sql(sql: str) -> SQLValidationResult:
    """Validate generated SQL before EXPLAIN or execution.

    Tool code must not execute SQL unless this returns allowed=True.
    """
    cleaned = _normalize_sql(_strip_sql_comments(sql))

    if not cleaned:
        return _reject("Query is empty.")

    if ";" in cleaned:
        return _reject("Only a single SQL statement is allowed.")

    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        return _reject("Only read-only SELECT queries are allowed.")

    if re.search(r"\bSELECT\b[\s\S]*\bINTO\b", cleaned, re.IGNORECASE):
        return _reject("SELECT INTO is not allowed.")

    try:
        tree = parse_one(cleaned, read="postgres")
    except ParseError:
        return _reject("Query could not be parsed safely.")

    if not isinstance(tree, exp.Select):
        return _reject("Only SELECT queries are allowed.")

    mutation_error = _validate_no_mutation_nodes(tree)
    if mutation_error:
        return _reject(mutation_error)

    star_error = _validate_no_select_star(tree)
    if star_error:
        return _reject(star_error)

    unsafe_function_error = _validate_no_unsafe_functions(tree)
    if unsafe_function_error:
        return _reject(unsafe_function_error)

    table_result = _validate_tables(tree)
    if not table_result.allowed:
        return table_result

    hidden_alias_error = _validate_no_hidden_field_aliases(
        tree=tree,
        referenced_tables=table_result.tables,
    )
    if hidden_alias_error:
        return _reject(hidden_alias_error)

    field_error = _validate_hidden_fields(
        tree=tree,
        alias_to_table=_build_alias_to_table(tree),
        referenced_tables=table_result.tables,
    )
    if field_error:
        return _reject(field_error)

    return SQLValidationResult(
        allowed=True,
        sql=cleaned,
        reason="",
        tables=table_result.tables,
    )


def _reject(reason: str) -> SQLValidationResult:
    return SQLValidationResult(
        allowed=False,
        sql=None,
        reason=reason,
        tables=(),
    )


def _strip_sql_comments(sql: str) -> str:
    sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.DOTALL)
    sql = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
    return sql


def _normalize_sql(sql: str) -> str:
    return sql.strip().rstrip(";").strip()


def _normalize_identifier(value: str | None) -> str | None:
    if not value:
        return None

    return value.strip('"').replace('""', '"').lower()


def _cte_names(tree: exp.Select) -> set[str]:
    return {
        normalized
        for cte in tree.find_all(exp.CTE)
        if cte.alias_or_name
        for normalized in [_normalize_identifier(cte.alias_or_name)]
        if normalized is not None
    }


def _build_alias_to_table(tree: exp.Select) -> dict[str, str]:
    cte_names = _cte_names(tree)
    alias_to_table: dict[str, str] = {}

    for table in tree.find_all(exp.Table):
        table_name = _normalize_identifier(table.name)
        schema_name = _normalize_identifier(table.db)

        if not table_name:
            continue

        if table_name in cte_names and not schema_name:
            continue

        alias = _normalize_identifier(table.alias_or_name)

        alias_to_table[table_name] = table_name

        if alias:
            alias_to_table[alias] = table_name

    return alias_to_table


def _validate_no_mutation_nodes(tree: exp.Select) -> str | None:
    """Reject writable operations nested under a SELECT, including writable CTE bodies."""
    if any(tree.find_all(exp.Insert)):
        return "Only read-only SELECT queries are allowed."

    if any(tree.find_all(exp.Update)):
        return "Only read-only SELECT queries are allowed."

    if any(tree.find_all(exp.Delete)):
        return "Only read-only SELECT queries are allowed."

    return None


def _validate_no_select_star(tree: exp.Select) -> str | None:
    for select in tree.find_all(exp.Select):
        for projection in select.expressions:
            node = projection.this if isinstance(projection, exp.Alias) else projection

            if isinstance(node, exp.Star):
                return "SELECT * is not allowed."

            if isinstance(node, exp.Column) and isinstance(node.this, exp.Star):
                return "SELECT table.* is not allowed."

    return None


def _validate_no_unsafe_functions(tree: exp.Select) -> str | None:
    for function in tree.find_all(exp.Func):
        function_name = _normalize_identifier(function.sql_name())

        if isinstance(function, exp.Anonymous) and (not function_name or function_name == "anonymous"):
            function_name = _normalize_identifier(function.name)

        if function_name in UNSAFE_FUNCTIONS:
            return "Query uses a restricted function."

    return None


def _validate_tables(tree: exp.Select) -> SQLValidationResult:
    cte_names = _cte_names(tree)
    referenced_tables: list[str] = []

    for table in tree.find_all(exp.Table):
        table_name = _normalize_identifier(table.name)
        schema_name = _normalize_identifier(table.db)
        catalog_name = _normalize_identifier(table.catalog)

        if not table_name:
            return _reject("Query references an invalid table.")

        if table_name in cte_names and not schema_name:
            continue

        if catalog_name:
            return _reject("Cross-database references are not allowed.")

        if schema_name and schema_name != ALLOWED_SCHEMA:
            return _reject("Only the approved database schema may be queried.")

        if not is_table_allowed(table_name):
            return _reject("Query references a table that is not accessible.")

        referenced_tables.append(table_name)

    if not referenced_tables:
        return _reject("Query does not reference an approved table.")

    return SQLValidationResult(
        allowed=True,
        sql=None,
        reason="",
        tables=tuple(sorted(set(referenced_tables))),
    )


def _validate_no_hidden_field_aliases(
    tree: exp.Select,
    referenced_tables: tuple[str, ...],
) -> str | None:
    hidden_fields = {field for table_name in referenced_tables for field in get_hidden_fields(table_name)}

    if not hidden_fields:
        return None

    for alias in tree.find_all(exp.Alias):
        alias_name = _normalize_identifier(alias.alias)

        if alias_name in hidden_fields:
            return "Query uses a restricted field alias."

    return None


def _validate_hidden_fields(
    tree: exp.Select,
    alias_to_table: dict[str, str],
    referenced_tables: tuple[str, ...],
) -> str | None:
    for column in tree.find_all(exp.Column):
        if isinstance(column.this, exp.Star):
            continue

        field_name = _normalize_identifier(column.name)
        qualifier = _normalize_identifier(column.table)

        if not field_name:
            continue

        if qualifier:
            table_name = alias_to_table.get(qualifier)

            if not table_name:
                return "Query references an unknown table or alias."

            if field_name in get_hidden_fields(table_name):
                return "Query references a restricted field."

            continue

        for table_name in referenced_tables:
            if field_name in get_hidden_fields(table_name):
                return "Query references a restricted field."

    return None
