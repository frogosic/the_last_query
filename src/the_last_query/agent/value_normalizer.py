from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any

_NUMERIC_STRING_PATTERN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Format one row for markdown display. Structured rows keep the original values."""
    return {key: normalize_display_value(value) for key, value in row.items()}


def normalize_display_value(value: Any) -> Any:
    """
    Formats numeric-looking values for markdown display only.

    Structured result rows must keep the original machine-readable value.
    Examples:
    - "67.0000000000000000" -> 67
    - "0E-16" -> 0
    - "0.1799000000000000" -> 0.1799
    """
    if value is None or isinstance(value, bool):
        return value

    if isinstance(value, str) and not _NUMERIC_STRING_PATTERN.match(value.strip()):
        return value

    decimal_value = _parse_decimal(value)
    if decimal_value is None:
        return value

    if decimal_value.is_zero():
        return 0

    normalized = decimal_value.normalize()
    if normalized == normalized.to_integral_value():
        return int(normalized)

    rounded = normalized.quantize(Decimal("0.0001")).normalize()
    if rounded == rounded.to_integral_value():
        return int(rounded)
    return float(rounded)


def _parse_decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool):
        return None

    if isinstance(value, int):
        return Decimal(value)

    if isinstance(value, float):
        return Decimal(str(value))

    if isinstance(value, Decimal):
        return value

    if isinstance(value, str):
        try:
            return Decimal(value.strip())
        except InvalidOperation, ValueError:
            return None

    return None
