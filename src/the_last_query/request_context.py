from contextvars import ContextVar, Token
from uuid import uuid4

_request_id: ContextVar[str | None] = ContextVar("request_id", default=None)


def request_id_for_response() -> str:
    """Return this request's id, or a fresh id outside a request."""
    current = _request_id.get()
    if current:
        return current
    return str(uuid4())


def set_request_id(request_id: str) -> Token[str | None]:
    return _request_id.set(request_id)


def reset_request_id(token: Token[str | None]) -> None:
    _request_id.reset(token)
