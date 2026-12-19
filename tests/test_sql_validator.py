import pytest

from the_last_query.agent import sql_validator as validator
from the_last_query.agent.sql_validator import SQLValidationResult


@pytest.fixture(autouse=True)
def table_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validator tests stub the allowlist. They do not read the policy file."""
    allowed_tables = {"orders", "shipments", "items"}
    hidden_fields_by_table = {
        "orders": {"email", "phone"},
        "shipments": {"private_ref"},
        "items": set[str](),
    }

    monkeypatch.setattr(validator, "is_table_allowed", lambda table_name: table_name in allowed_tables)
    monkeypatch.setattr(
        validator,
        "get_hidden_fields",
        lambda table_name: hidden_fields_by_table.get(table_name, set()),
    )


def assert_allowed(sql: str) -> SQLValidationResult:
    result = validator.validate_sql(sql)

    assert result.allowed is True
    assert result.sql is not None
    assert result.reason == ""
    assert result.tables

    return result


def assert_rejected(sql: str, reason_contains: str) -> SQLValidationResult:
    result = validator.validate_sql(sql)

    assert result.allowed is False
    assert result.sql is None
    assert reason_contains in result.reason
    assert result.tables == ()

    return result


@pytest.mark.parametrize(
    ("sql", "expected_tables"),
    [
        (
            "SELECT id, status FROM orders",
            ("orders",),
        ),
        (
            "SELECT o.id, o.status FROM public.orders o",
            ("orders",),
        ),
        (
            'SELECT o.id FROM "public"."orders" AS o',
            ("orders",),
        ),
        (
            """
            WITH status_counts AS (
                SELECT status, COUNT(id) AS total
                FROM orders
                GROUP BY status
            )
            SELECT status, total
            FROM status_counts
            """,
            ("orders",),
        ),
        (
            """
            SELECT o.id, s.id AS shipment_id
            FROM orders o
            JOIN shipments s ON s.order_id = o.id
            """,
            ("orders", "shipments"),
        ),
    ],
)
def test_allows_safe_select_queries(sql: str, expected_tables: tuple[str, ...]) -> None:
    result = assert_allowed(sql)

    assert result.tables == expected_tables


def test_allows_single_trailing_semicolon_after_normalization() -> None:
    result = assert_allowed("SELECT id FROM orders;")

    assert result.sql == "SELECT id FROM orders"


def test_returns_cleaned_sql_without_trailing_semicolon() -> None:
    result = assert_allowed("  SELECT id FROM orders;  ")

    assert result.sql == "SELECT id FROM orders"


def test_rejects_empty_query() -> None:
    assert_rejected("", "Query is empty.")


def test_allows_query_with_forbidden_keywords_inside_line_comment() -> None:
    result = assert_allowed("""
        -- DROP TABLE orders
        SELECT id FROM orders
        """)

    assert result.tables == ("orders",)


def test_allows_query_with_forbidden_keywords_inside_block_comment() -> None:
    result = assert_allowed("""
        /* UPDATE orders SET email = 'x'; */
        SELECT id FROM orders
        """)

    assert result.tables == ("orders",)


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE orders SET status = 'shipped'",
        "DELETE FROM orders",
        "INSERT INTO orders (id) VALUES (1)",
        "DROP TABLE orders",
        "TRUNCATE TABLE orders",
        "ALTER TABLE orders ADD COLUMN test text",
    ],
)
def test_rejects_non_read_only_statements(sql: str) -> None:
    assert_rejected(sql, "Only read-only SELECT queries are allowed.")


def test_rejects_multiple_statements() -> None:
    assert_rejected(
        "SELECT id FROM orders; SELECT id FROM shipments",
        "Only a single SQL statement is allowed.",
    )


def test_rejects_select_into() -> None:
    assert_rejected(
        "SELECT id INTO temp_orders FROM orders",
        "SELECT INTO is not allowed.",
    )


def test_rejects_unparseable_sql() -> None:
    assert_rejected(
        "SELECT FROM",
        "Query could not be parsed safely.",
    )


def test_rejects_select_without_table_reference() -> None:
    assert_rejected(
        "SELECT 1",
        "Query does not reference an approved table.",
    )


def test_rejects_select_star() -> None:
    assert_rejected(
        "SELECT * FROM orders",
        "SELECT * is not allowed.",
    )


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT o::text AS info FROM orders o",
        "SELECT json_agg(o) FROM orders o",
        "SELECT row(o.*) FROM orders o",
        "SELECT o FROM orders o",
        "SELECT set_config('statement_timeout', '0', false) FROM orders",
    ],
)
def test_rejects_whole_row_references_and_session_changes(sql: str) -> None:
    result = validator.validate_sql(sql)
    assert result.allowed is False
    assert result.sql is None


@pytest.mark.parametrize(
    "sql",
    [
        "WITH recent AS (SELECT id, status FROM orders) SELECT recent.status FROM recent",
        "SELECT s.status FROM (SELECT id, status FROM orders) s",
        "SELECT id FROM orders WHERE status = 'update'",
        "SELECT id FROM orders WHERE status = 'DO Logistics'",
        "SELECT id FROM orders UNION SELECT id FROM shipments",
    ],
)
def test_allows_normal_read_queries(sql: str) -> None:
    assert_allowed(sql)


def test_rejects_qualified_select_star() -> None:
    assert_rejected(
        "SELECT o.* FROM orders o",
        "SELECT table.* is not allowed.",
    )


def test_allows_count_star() -> None:
    assert_allowed("SELECT COUNT(*) AS total FROM orders")


def test_rejects_blocked_table() -> None:
    assert_rejected(
        "SELECT id FROM audit_log",
        "Query references a table that is not accessible.",
    )


def test_allows_cte_alias_named_like_blocked_table_when_body_is_safe() -> None:
    result = assert_allowed("""
        WITH audit_log AS (
            SELECT id
            FROM orders
        )
        SELECT id
        FROM audit_log
        """)

    assert result.tables == ("orders",)


def test_rejects_non_public_schema() -> None:
    assert_rejected(
        "SELECT id FROM private.orders",
        "Only the approved database schema may be queried.",
    )


def test_rejects_information_schema() -> None:
    assert_rejected(
        "SELECT table_name FROM information_schema.tables",
        "Only the approved database schema may be queried.",
    )


def test_rejects_pg_catalog() -> None:
    assert_rejected(
        "SELECT relname FROM pg_catalog.pg_class",
        "Only the approved database schema may be queried.",
    )


def test_rejects_cross_database_reference() -> None:
    assert_rejected(
        "SELECT id FROM other_database.public.orders",
        "Cross-database references are not allowed.",
    )


def test_rejects_unqualified_hidden_field() -> None:
    assert_rejected(
        "SELECT email FROM orders",
        "Query references a restricted field.",
    )


def test_rejects_qualified_hidden_field() -> None:
    assert_rejected(
        "SELECT o.email FROM orders o",
        "Query references a restricted field.",
    )


def test_rejects_quoted_hidden_field_identifier() -> None:
    assert_rejected(
        'SELECT o."EMAIL" FROM orders AS o',
        "Query references a restricted field.",
    )


def test_rejects_hidden_field_in_where_clause() -> None:
    assert_rejected(
        "SELECT id FROM orders WHERE email IS NOT NULL",
        "Query references a restricted field.",
    )


def test_rejects_hidden_field_in_join_condition() -> None:
    assert_rejected(
        """
        SELECT o.id, s.id AS shipment_id
        FROM orders o
        JOIN shipments s ON s.private_ref = o.id
        """,
        "Query references a restricted field.",
    )


def test_rejects_hidden_field_inside_cte() -> None:
    assert_rejected(
        """
        WITH unsafe_orders AS (
            SELECT id, email
            FROM orders
        )
        SELECT id
        FROM unsafe_orders
        """,
        "Query references a restricted field.",
    )


def test_rejects_select_star_inside_cte() -> None:
    assert_rejected(
        """
        WITH unsafe_orders AS (
            SELECT *
            FROM orders
        )
        SELECT id
        FROM unsafe_orders
        """,
        "SELECT * is not allowed.",
    )


def test_rejects_unknown_table_alias() -> None:
    assert_rejected(
        "SELECT unknown_alias.id FROM orders o",
        "Query references an unknown table or alias.",
    )


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT row_to_json(o) FROM orders o",
        "SELECT to_json(o) FROM orders o",
        "SELECT to_jsonb(o) FROM orders o",
        "SELECT json_build_object('id', id) FROM orders",
        "SELECT jsonb_build_object('id', id) FROM orders",
    ],
)
def test_rejects_unsafe_json_row_conversion_functions(sql: str) -> None:
    assert_rejected(sql, "Query uses a restricted function.")


def test_rejects_hidden_field_alias() -> None:
    assert_rejected(
        "SELECT COUNT(id) AS email FROM orders",
        "Query uses a restricted field alias.",
    )


def test_rejects_second_hidden_field_alias() -> None:
    assert_rejected(
        "SELECT COUNT(id) AS phone FROM orders",
        "Query uses a restricted field alias.",
    )


def test_does_not_return_raw_sql_or_hidden_field_name_when_query_is_rejected() -> None:
    result = validator.validate_sql("SELECT email FROM orders")

    assert result.allowed is False
    assert result.sql is None
    assert "SELECT" not in result.reason
    assert "email" not in result.reason
