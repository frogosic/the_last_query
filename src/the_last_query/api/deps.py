from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from the_last_query.config import Settings, get_settings
from the_last_query.conversations.callers import Caller
from the_last_query.conversations.service import SqlConversationService

_bearer = HTTPBearer(auto_error=False)


async def require_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> None:
    """Gate every agent route on API_TOKEN.

    Local use leaves API_TOKEN unset. The routes then accept calls with no
    Authorization header. Set the token before this process is reachable by
    anyone else. A missing or wrong bearer token is HTTP 401.
    """
    expected = settings.api_token
    if expected is None:
        return
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Unauthorized")
    if credentials.credentials != expected.get_secret_value():
        raise HTTPException(status_code=401, detail="Unauthorized")


def get_conversation_service(request: Request) -> SqlConversationService:
    service = getattr(request.app.state, "conversations", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Conversation store is not configured")
    return service


async def get_current_caller(request: Request) -> Caller:
    callers = getattr(request.app.state, "callers", None)
    tx = getattr(request.app.state, "tx", None)
    if callers is None or tx is None:
        raise HTTPException(status_code=503, detail="Caller store is not configured")
    async with tx.transaction() as ctx:
        caller = await callers.get(ctx, get_settings().caller_id)
    if caller is None:
        raise HTTPException(status_code=503, detail="Caller is not configured")
    return caller
