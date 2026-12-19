import pytest

from the_last_query.agent.value_normalizer import normalize_display_value, normalize_row


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("67.0000000000000000", 67),
        ("0E-16", 0),
        ("0", 0),
        ("0.1799000000000000", 0.1799),
        ("widget-250", "widget-250"),
        (True, True),
    ],
)
def test_normalize_display_value(value: object, expected: object) -> None:
    assert normalize_display_value(value) == expected


def test_normalize_row_normalizes_all_columns() -> None:
    row = normalize_row(
        {
            "term": "67.0000000000000000",
            "rate": "0.1799000000000000",
            "name": "widget-250",
        }
    )

    assert row == {
        "term": 67,
        "rate": 0.1799,
        "name": "widget-250",
    }
