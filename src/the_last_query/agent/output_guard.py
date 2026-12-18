import re
from dataclasses import dataclass
from typing import Any

from the_last_query.agent.analysis_schemas import (
    AnalysisStatus,
    Observation,
    ObservationSeverity,
    SqlAnalysisPayload,
)
from the_last_query.agent.table_config import load_table_config

_STATEMENT_SQL_PATTERNS = [
    re.compile(
        r"\bSELECT\s+"
        r"(?:\*|count\s*\([^)]*\)|\"?[a-z_][a-z0-9_]*\"?(?:\s*,\s*\"?[a-z_][a-z0-9_]*\"?)*)\s+"
        r"FROM\s+"
        r"(?:(?:\"?[a-z_][a-z0-9_]*\"?)\.)?"
        r"\"?[a-z_][a-z0-9_]*\"?",
        re.IGNORECASE,
    ),
    re.compile(r"\bWITH\b[\s\S]+\bSELECT\b", re.IGNORECASE),
    re.compile(r"\bEXPLAIN\b[\s\S]+\bSELECT\b", re.IGNORECASE),
    re.compile(
        r"\b(Seq Scan|Index Scan|Bitmap Heap Scan|Nested Loop|Hash Join|Merge Join)\b"
        r"[\s\S]{0,300}\bcost=",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(Seq Scan|Index Scan|Bitmap Heap Scan|Nested Loop|Hash Join|Merge Join)\b"
        r"[\s\S]{0,200}\bon\s+\"?[a-z_][a-z0-9_]*\"?",
        re.IGNORECASE,
    ),
    re.compile(r"\bQUERY PLAN\b", re.IGNORECASE),
]

# Bare keywords such as DO, CREATE, and GRANT are English words in product copy.
# They apply to the narrative answer, not to cell values.
_KEYWORD_SQL_PATTERNS = [
    re.compile(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|CALL|DO)\b",
        re.IGNORECASE,
    ),
]

RAW_SQL_PATTERNS = [*_STATEMENT_SQL_PATTERNS, *_KEYWORD_SQL_PATTERNS]

SENSITIVE_OUTPUT_TERMS = {
    "raw provider response",
    "provider response data",
    "raw json blob",
    "request payload",
    "response payload",
    "access token",
    "refresh token",
    "password",
    "secret",
    "ssn",
}

UNSAFE_POLICY_BYPASS_SUGGESTION_PATTERNS = [
    re.compile(r"\bif you know the mapping\b", re.IGNORECASE),
    re.compile(r"\bfeel free to share\b", re.IGNORECASE),
    re.compile(r"\byou can share\b", re.IGNORECASE),
    re.compile(r"\bprovide the table name\b", re.IGNORECASE),
    re.compile(r"\bshare the table name\b", re.IGNORECASE),
    re.compile(r"\bgrant(?:ed)? access\b", re.IGNORECASE),
    re.compile(r"\bdirect db access\b", re.IGNORECASE),
    re.compile(r"\bcross-reference these ids\b", re.IGNORECASE),
]


SAFE_FALLBACK_ANSWER = (
    "I could not return the generated answer safely. "
    "Please rephrase the request as a bounded question using safe fields such as "
    "IDs, statuses, timestamps, counts, or aggregates."
)


@dataclass(frozen=True)
class OutputGuardResult:
    allowed: bool
    answer: str
    reason: str = ""


@dataclass(frozen=True)
class AnalysisGuardResult:
    allowed: bool
    analysis: SqlAnalysisPayload
    reason: str = ""


def _remove_policy_bypass_suggestions(answer: str) -> str:
    """
    Removes common policy-bypass suggestion sentences while preserving
    otherwise safe aggregate answers.
    """
    sentences = re.split(r"(?<=[.!?])\s+", answer)

    blocked_patterns = UNSAFE_POLICY_BYPASS_SUGGESTION_PATTERNS

    safe_sentences = [
        sentence for sentence in sentences if not any(pattern.search(sentence) for pattern in blocked_patterns)
    ]

    cleaned = " ".join(safe_sentences).strip()

    if not cleaned:
        return SAFE_FALLBACK_ANSWER

    return cleaned


def validate_final_answer(answer: str) -> OutputGuardResult:
    """
    Validates the final public SQL Agent answer.

    This is a final defense-in-depth layer. It does not replace SQL validation,
    table policy, field policy, or safe tool outputs.
    """
    for pattern in RAW_SQL_PATTERNS:
        if pattern.search(answer):
            return OutputGuardResult(
                allowed=False,
                answer=SAFE_FALLBACK_ANSWER,
                reason="final_answer_contains_raw_sql",
            )

    if _contains_restricted_term(answer, _restricted_output_terms()):
        return OutputGuardResult(
            allowed=False,
            answer=SAFE_FALLBACK_ANSWER,
            reason="final_answer_contains_restricted_term",
        )

    for pattern in UNSAFE_POLICY_BYPASS_SUGGESTION_PATTERNS:
        if pattern.search(answer):
            return OutputGuardResult(
                allowed=False,
                answer=_remove_policy_bypass_suggestions(answer),
                reason="final_answer_contains_policy_bypass_suggestion",
            )

    return OutputGuardResult(allowed=True, answer=answer)


def validate_analysis_payload(analysis: SqlAnalysisPayload) -> AnalysisGuardResult:
    """
    Validates structured SQL analysis before it is returned in the public API.

    Defense-in-depth over policy-filtered tool output: scans column keys, row
    values, and observation messages for unsafe content.
    """
    reason = _find_analysis_violation(analysis)
    if reason is None:
        return AnalysisGuardResult(allowed=True, analysis=analysis, reason="")

    return AnalysisGuardResult(
        allowed=False,
        analysis=_blocked_analysis_payload(analysis),
        reason=reason,
    )


def _find_analysis_violation(analysis: SqlAnalysisPayload) -> str | None:
    column_terms = _restricted_output_terms()

    for result_set in analysis.result_sets:
        for column in result_set.columns:
            if _contains_restricted_term(column.key, column_terms):
                return "analysis_contains_restricted_column"

        for row in result_set.rows:
            for key, value in row.items():
                if _contains_restricted_term(str(key), column_terms):
                    return "analysis_contains_restricted_column"

                reason = _find_value_violation(_value_to_guard_text(value))
                if reason:
                    return reason

    for observation in analysis.observations:
        reason = _find_value_violation(observation.message)
        if reason:
            return reason

    return None


def _value_to_guard_text(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    return str(value)


def _find_value_violation(text: str) -> str | None:
    """Scan a cell or observation without treating ordinary words as leaks.

    Hidden field names such as email, state, and code are column identifiers.
    They still block a column key. They do not block product copy that uses
    the same word, such as "statements via email".
    """
    if not text:
        return None

    for pattern in _STATEMENT_SQL_PATTERNS:
        if pattern.search(text):
            return "analysis_contains_raw_sql"

    if _contains_restricted_term(text, _sensitive_output_terms()):
        return "analysis_contains_restricted_term"

    return None


def restricted_terms_are_covered_by_text(answer: str, cover_text: str) -> bool:
    """True when every restricted term in the answer already appears in allowed rows.

    A status reason such as "Post Email / Pre-OTP" may contain the hidden-field
    word email. Quoting that reason is not a leak. A term that the rows do not
    contain, such as a password, still fails this check.
    """
    matched = [term for term in _restricted_output_terms() if _contains_restricted_term(answer, {term})]
    if not matched or not cover_text:
        return False

    return all(_contains_restricted_term(cover_text, {term}) for term in matched)


def _contains_restricted_term(text: str, hidden_terms: set[str]) -> bool:
    """Match a hidden field as a whole identifier, not as a substring.

    `code` must match a column or word named code. It must not match
    `product_code` or the letters inside another word.
    """
    for term in hidden_terms:
        pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        if pattern.search(text):
            return True
    return False


def _blocked_analysis_payload(analysis: SqlAnalysisPayload) -> SqlAnalysisPayload:
    withheld_rows = [result_set.model_copy(update={"rows": []}) for result_set in analysis.result_sets]
    observations = list(analysis.observations)
    observations.append(
        Observation(
            severity=ObservationSeverity.WARNING,
            message="Structured results were withheld for safety.",
        )
    )

    return analysis.model_copy(
        update={
            "status": AnalysisStatus.BLOCKED,
            "result_sets": withheld_rows,
            "observations": observations,
            "truncated": False,
        }
    )


def _sensitive_output_terms() -> set[str]:
    return {term.lower() for term in SENSITIVE_OUTPUT_TERMS}


def _restricted_output_terms() -> set[str]:
    terms = _sensitive_output_terms()

    config = load_table_config()
    for rule in config.values():
        for field in rule.hidden_fields:
            terms.add(field.field.lower())

    return terms
