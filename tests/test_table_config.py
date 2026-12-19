from collections.abc import Iterator
from pathlib import Path

import pytest

from the_last_query.agent import table_config
from the_last_query.config import get_settings

EXAMPLE_POLICY = Path(__file__).resolve().parents[1] / "examples" / "table_access.yaml"


@pytest.fixture(autouse=True)
def clear_table_config_cache(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TABLE_ACCESS_PATH", str(EXAMPLE_POLICY))
    get_settings.cache_clear()
    table_config.load_table_config.cache_clear()
    yield
    get_settings.cache_clear()
    table_config.load_table_config.cache_clear()


def test_example_policy_allows_two_tables_and_hides_email() -> None:
    config = table_config.load_table_config()

    assert set(config) == {"orders", "shipments"}
    assert table_config.is_table_allowed("orders") is True
    assert table_config.is_table_allowed("shipments") is True
    assert table_config.is_table_allowed("payments") is False
    assert table_config.get_hidden_fields("orders") == {"email"}
    assert table_config.get_hidden_fields("shipments") == set()
    assert table_config.get_hidden_fields("payments") == set()


def test_search_allowed_tables_matches_case_and_spaces() -> None:
    assert table_config.search_allowed_tables(["ship"]) == ["shipments"]
    assert table_config.search_allowed_tables(["Ship"]) == ["shipments"]


def test_search_allowed_tables_returns_empty_for_empty_keywords() -> None:
    assert table_config.search_allowed_tables([]) == []
    assert table_config.search_allowed_tables(["  "]) == []


def test_search_allowed_tables_matches_visible_column_names() -> None:
    assert table_config.search_allowed_tables(
        ["email"],
        columns_by_table={"orders": ["id", "status"], "shipments": ["id", "contact_email"]},
    ) == ["shipments"]


def test_search_allowed_tables_skips_blocked_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        table_config.yaml,
        "safe_load",
        lambda _text: {
            "tables": {
                "orders": {"allowed": True, "hidden_fields": []},
                "order_secrets": {"allowed": False, "hidden_fields": []},
            }
        },
    )

    assert table_config.search_allowed_tables(["order"]) == ["orders"]


def test_load_table_config_rejects_non_mapping_table_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        table_config.yaml,
        "safe_load",
        lambda _text: {"tables": {"orders": [{"field": "email", "reason": "PII"}]}},
    )

    with pytest.raises(ValueError, match="orders"):
        table_config.load_table_config()


def test_load_table_config_rejects_missing_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        table_config.yaml,
        "safe_load",
        lambda _text: {"tables": {"orders": {"hidden_fields": []}}},
    )

    with pytest.raises(ValueError, match="missing required key 'allowed'"):
        table_config.load_table_config()


def test_load_table_config_rejects_missing_hidden_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        table_config.yaml,
        "safe_load",
        lambda _text: {"tables": {"orders": {"allowed": True}}},
    )

    with pytest.raises(ValueError, match="missing required key 'hidden_fields'"):
        table_config.load_table_config()


def test_load_table_config_rejects_non_boolean_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        table_config.yaml,
        "safe_load",
        lambda _text: {"tables": {"orders": {"allowed": "true", "hidden_fields": []}}},
    )

    with pytest.raises(ValueError, match="'allowed' must be a boolean"):
        table_config.load_table_config()


def test_load_table_config_rejects_non_list_hidden_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        table_config.yaml,
        "safe_load",
        lambda _text: {"tables": {"orders": {"allowed": True, "hidden_fields": "email"}}},
    )

    with pytest.raises(ValueError, match="'hidden_fields' must be a list"):
        table_config.load_table_config()


def test_load_table_config_rejects_blank_hidden_field(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        table_config.yaml,
        "safe_load",
        lambda _text: {
            "tables": {
                "orders": {
                    "allowed": True,
                    "hidden_fields": [{"field": "", "reason": "PII"}],
                }
            }
        },
    )

    with pytest.raises(ValueError, match=r"hidden_fields\[0\]\.field"):
        table_config.load_table_config()


def test_load_table_config_rejects_blank_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        table_config.yaml,
        "safe_load",
        lambda _text: {
            "tables": {
                "orders": {
                    "allowed": True,
                    "hidden_fields": [{"field": "email", "reason": "  "}],
                }
            }
        },
    )

    with pytest.raises(ValueError, match=r"hidden_fields\[0\]\.reason"):
        table_config.load_table_config()


def test_load_table_config_rejects_non_mapping_document(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(table_config.yaml, "safe_load", lambda _text: ["orders"])

    with pytest.raises(ValueError, match="top-level YAML must be a mapping"):
        table_config.load_table_config()
