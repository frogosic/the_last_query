from functools import lru_cache
from typing import Any, NamedTuple

import yaml

from the_last_query.config import get_settings


class FieldRule(NamedTuple):
    field: str
    reason: str


class TableRule(NamedTuple):
    allowed: bool
    hidden_fields: list[FieldRule]


def _validate_hidden_field_rule(table: str, index: int, rule: Any) -> FieldRule:
    if not isinstance(rule, dict):
        raise ValueError(f"Invalid table access file: table '{table}' hidden_fields[{index}] must be a mapping")

    field = rule.get("field")
    reason = rule.get("reason")

    if not isinstance(field, str) or not field.strip():
        raise ValueError(
            f"Invalid table access file: table '{table}' hidden_fields[{index}].field must be a non-empty string"
        )

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            f"Invalid table access file: table '{table}' hidden_fields[{index}].reason must be a non-empty string"
        )

    return FieldRule(field=field, reason=reason)


def _validate_table_rule(table: str, config: Any) -> TableRule:
    if not isinstance(config, dict):
        raise ValueError(
            f"Invalid table access file: table '{table}' must map to an object with 'allowed' and 'hidden_fields'"
        )

    if "allowed" not in config:
        raise ValueError(f"Invalid table access file: table '{table}' is missing required key 'allowed'")

    if "hidden_fields" not in config:
        raise ValueError(f"Invalid table access file: table '{table}' is missing required key 'hidden_fields'")

    allowed = config["allowed"]
    hidden_fields_raw = config["hidden_fields"]

    if not isinstance(allowed, bool):
        raise ValueError(f"Invalid table access file: table '{table}' key 'allowed' must be a boolean")

    if not isinstance(hidden_fields_raw, list):
        raise ValueError(f"Invalid table access file: table '{table}' key 'hidden_fields' must be a list")

    hidden_fields = [_validate_hidden_field_rule(table, index, rule) for index, rule in enumerate(hidden_fields_raw)]

    return TableRule(allowed=allowed, hidden_fields=hidden_fields)


@lru_cache
def load_table_config() -> dict[str, TableRule]:
    """Load the operator's table policy. Unlisted tables are denied by callers."""
    path = get_settings().table_access_path
    raw = yaml.safe_load(path.read_text()) or {}

    if not isinstance(raw, dict):
        raise ValueError("Invalid table access file: top-level YAML must be a mapping with key 'tables'")

    tables = raw.get("tables")
    if not isinstance(tables, dict):
        raise ValueError("Invalid table access file: key 'tables' must be a mapping of table names to policy objects")

    result: dict[str, TableRule] = {}
    for table, config in tables.items():
        if not isinstance(table, str) or not table.strip():
            raise ValueError("Invalid table access file: each table key under 'tables' must be a non-empty string")
        result[table] = _validate_table_rule(table, config)

    return result


def is_table_allowed(table: str) -> bool:
    return load_table_config().get(table, TableRule(allowed=False, hidden_fields=[])).allowed


def get_hidden_fields(table: str) -> set[str]:
    rule = load_table_config().get(table)
    if rule is None:
        return set()
    return {field.field.lower() for field in rule.hidden_fields}


def _normalize_search_token(keyword: str) -> str:
    return keyword.strip().lower().replace(" ", "_").replace("-", "_")


def _table_matches(name: str, tokens: list[str], columns: list[str]) -> bool:
    haystacks = [name, *(column.lower() for column in columns)]
    return all(any(token in haystack for haystack in haystacks) for token in tokens)


def search_allowed_tables(
    keywords: list[str],
    *,
    columns_by_table: dict[str, list[str]] | None = None,
    limit: int = 25,
) -> list[str]:
    """Return allowed tables whose names or visible columns contain every keyword."""
    tokens = [_normalize_search_token(keyword) for keyword in keywords]
    tokens = [token for token in tokens if token]

    if not tokens:
        return []

    config = load_table_config()
    visible_columns = columns_by_table or {}
    matches = [
        name
        for name, rule in sorted(config.items())
        if rule.allowed and _table_matches(name, tokens, visible_columns.get(name, []))
    ]
    return matches[:limit]
