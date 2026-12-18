import re


def sanitize_for_log(value: str) -> str:
    """Keep a log value on one line and drop control characters."""
    sanitized = value.replace("\r", " ").replace("\n", " ")
    return re.sub(r"[\x00-\x1f\x7f]", "", sanitized)
