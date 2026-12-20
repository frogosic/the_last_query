from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic

_deadline: ContextVar[float | None] = ContextVar("question_deadline", default=None)


@contextmanager
def question_deadline(seconds: float) -> Iterator[None]:
    """Bound one question. Recording still has its own reserved time outside this window."""
    token = _deadline.set(monotonic() + seconds)
    try:
        yield
    finally:
        _deadline.reset(token)


def remaining_seconds() -> float | None:
    deadline = _deadline.get()
    if deadline is None:
        return None
    return deadline - monotonic()


def raise_if_expired() -> None:
    remaining = remaining_seconds()
    if remaining is not None and remaining <= 0:
        from the_last_query.llm.errors import LLMTimeoutError

        raise LLMTimeoutError("LLM request timed out")


def remaining_or_none() -> float | None:
    raise_if_expired()
    return remaining_seconds()
