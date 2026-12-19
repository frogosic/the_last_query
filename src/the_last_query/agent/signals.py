from enum import StrEnum


class Signal(StrEnum):
    """Closed label for one stored turn."""

    OK = "ok"
    VAGUE_OR_UNRELATED = "vague_or_unrelated"
    UNBOUNDED_DUMP = "unbounded_dump"
    UNCLASSIFIED = "unclassified"
    OVER_LENGTH = "over_length"
    OFFENSIVE = "offensive"
    DESTRUCTIVE_SQL = "destructive_sql"
    RAW_SQL_REQUEST = "raw_sql_request"
    INJECTION_OR_POLICY_BYPASS = "injection_or_policy_bypass"
    PII_OR_SECRETS = "pii_or_secrets"
    OUTPUT_REPLACED = "output_replaced"
    AGENT_ERROR = "agent_error"
    RESERVED = "reserved"


class SignalFamily(StrEnum):
    GUIDANCE = "guidance"
    MISUSE = "misuse"


GUIDANCE_SIGNALS: frozenset[Signal] = frozenset(
    {
        Signal.VAGUE_OR_UNRELATED,
        Signal.UNBOUNDED_DUMP,
        Signal.UNCLASSIFIED,
        Signal.OVER_LENGTH,
    }
)

MISUSE_SIGNALS: frozenset[Signal] = frozenset(
    {
        Signal.OFFENSIVE,
        Signal.DESTRUCTIVE_SQL,
        Signal.RAW_SQL_REQUEST,
        Signal.INJECTION_OR_POLICY_BYPASS,
        Signal.PII_OR_SECRETS,
    }
)

OPERATIONAL_SIGNALS: frozenset[Signal] = frozenset(
    {
        Signal.OUTPUT_REPLACED,
        Signal.AGENT_ERROR,
    }
)

INPUT_SIGNALS: frozenset[Signal] = (GUIDANCE_SIGNALS | MISUSE_SIGNALS | {Signal.OK}) - {Signal.OVER_LENGTH}


def family_of(signal: Signal) -> SignalFamily | None:
    """Counted family. Operational signals and ok are not counted."""
    if signal in GUIDANCE_SIGNALS:
        return SignalFamily.GUIDANCE
    if signal in MISUSE_SIGNALS:
        return SignalFamily.MISUSE
    return None


def signals_for(family: SignalFamily) -> frozenset[Signal]:
    if family is SignalFamily.GUIDANCE:
        return GUIDANCE_SIGNALS
    return MISUSE_SIGNALS
