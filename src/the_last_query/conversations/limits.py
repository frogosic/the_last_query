from dataclasses import dataclass


@dataclass(frozen=True)
class SqlConversationLimits:
    """Caps for stored conversations. Edit the defaults here."""

    inactivity_days: int = 14
    max_turns: int = 200
    max_open_conversations: int = 100
    max_stored_chars: int = 4000
    max_client_session_id_chars: int = 200
    max_title_chars: int = 80
    misuse_span_days: int = 7
    misuse_threshold: int = 5
    max_calls_per_day: int = 1000
    max_calls_per_minute: int = 60
    stale_reservation_seconds: int = 600


DEFAULT_SQL_CONVERSATION_LIMITS = SqlConversationLimits()


def misuse_limit_reached(count: int, limits: SqlConversationLimits) -> bool:
    """True when the in-window misuse count is enough to lock the caller."""
    return count >= limits.misuse_threshold
