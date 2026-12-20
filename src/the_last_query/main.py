from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request
from starlette.responses import Response

from the_last_query.api.router import router
from the_last_query.config import get_settings
from the_last_query.conversations.callers import PostgresCallerRepository
from the_last_query.conversations.limits import SqlConversationLimits
from the_last_query.conversations.postgres import PostgresSqlConversationRepository
from the_last_query.conversations.service import SqlConversationService
from the_last_query.db.pool import close_db_pool
from the_last_query.db.transactions import PostgresTransactionManager
from the_last_query.request_context import request_id_for_response, reset_request_id, set_request_id
from the_last_query.startup import verify_runtime


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    tx: PostgresTransactionManager | None = None
    try:
        await verify_runtime()
        if settings.app_database_url:
            tx = await PostgresTransactionManager.create(
                settings.app_database_url,
                min_size=settings.app_db_pool_min_size,
                max_size=settings.app_db_pool_max_size,
                max_inactive_connection_lifetime=settings.app_db_pool_max_inactive_connection_lifetime,
                acquire_timeout=settings.app_db_pool_acquire_timeout,
                command_timeout=settings.app_db_command_timeout,
            )
            callers = PostgresCallerRepository()
            app.state.tx = tx
            app.state.callers = callers
            app.state.conversations = SqlConversationService(
                conversation_repository=PostgresSqlConversationRepository(),
                caller_repository=callers,
                tx_manager=tx,
                limits=SqlConversationLimits(
                    inactivity_days=settings.conversation_inactivity_days,
                    max_turns=settings.conversation_max_turns,
                    max_open_conversations=settings.conversation_max_open,
                    max_stored_chars=settings.conversation_max_stored_chars,
                    misuse_span_days=settings.conversation_misuse_span_days,
                    misuse_threshold=settings.conversation_misuse_threshold,
                    max_calls_per_day=settings.conversation_max_calls_per_day,
                    max_calls_per_minute=settings.conversation_max_calls_per_minute,
                    stale_reservation_seconds=settings.conversation_stale_reservation_seconds,
                ),
                request_id=request_id_for_response,
            )
            async with tx.transaction() as ctx:
                await ctx.connection.execute(
                    "INSERT INTO callers (id) VALUES ($1) ON CONFLICT (id) DO NOTHING",
                    settings.caller_id,
                )
        yield
    finally:
        if tx is not None:
            await tx.close()
        await close_db_pool()


async def request_id_middleware(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    request_id = request.headers.get("x-request-id") or str(uuid4())
    token = set_request_id(request_id)
    try:
        response = await call_next(request)
    finally:
        reset_request_id(token)
    response.headers["x-request-id"] = request_id
    return response


def create_app() -> FastAPI:
    app = FastAPI(title="the last query", lifespan=lifespan)
    app.middleware("http")(request_id_middleware)
    app.include_router(router, prefix="/api/v1")
    return app


app = create_app()
