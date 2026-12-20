"""Ordered model fallback with a per-model circuit breaker."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, NoReturn

import anthropic
import httpx
import openai
from langchain_core.runnables import Runnable

from the_last_query.config import get_settings
from the_last_query.deadline import raise_if_expired, remaining_seconds
from the_last_query.llm.errors import LLMTimeoutError, LLMUnavailableError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

logger = logging.getLogger(__name__)


_FALLBACK_ERRORS = (
    TimeoutError,
    httpx.TimeoutException,
    httpx.NetworkError,
    anthropic.APITimeoutError,
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.RateLimitError,
    openai.InternalServerError,
)

_FATAL_ERRORS = (
    anthropic.BadRequestError,
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
    openai.BadRequestError,
    openai.AuthenticationError,
    openai.PermissionDeniedError,
    openai.NotFoundError,
)

_TIMEOUT_ERRORS = (
    TimeoutError,
    httpx.TimeoutException,
    anthropic.APITimeoutError,
    openai.APITimeoutError,
)


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class BreakerSnapshot:
    model_id: str
    state: BreakerState
    failure_count: int
    last_error_code: str | None
    open_until: float | None


@dataclass
class _BreakerEntry:
    failures: list[float] = field(default_factory=list)
    state: BreakerState = BreakerState.CLOSED
    open_until: float | None = None
    last_error_code: str | None = None
    half_open_probe_in_flight: bool = False


class ModelHealth:
    """Process-wide circuit breaker registry keyed by Bedrock model id."""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        window_s: float = 60.0,
        cooldown_s: float = 120.0,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self._failure_threshold = failure_threshold
        self._window_s = window_s
        self._cooldown_s = cooldown_s
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._entries: dict[str, _BreakerEntry] = {}

    def _entry(self, model_id: str) -> _BreakerEntry:
        entry = self._entries.get(model_id)
        if entry is None:
            entry = _BreakerEntry()
            self._entries[model_id] = entry
        return entry

    def _prune(self, entry: _BreakerEntry, now: float) -> None:
        cutoff = now - self._window_s
        entry.failures = [t for t in entry.failures if t >= cutoff]

    def _transition(self, model_id: str, entry: _BreakerEntry, new_state: BreakerState) -> None:
        if entry.state == new_state:
            return
        logger.warning(
            "LLM breaker state change model_id=%s from=%s to=%s last_error=%s",
            model_id,
            entry.state.value,
            new_state.value,
            entry.last_error_code,
        )
        entry.state = new_state

    def should_skip(self, model_id: str) -> bool:
        """True when the breaker is open (skip this model if another is available)."""
        now = self._clock()
        with self._lock:
            entry = self._entry(model_id)
            if entry.state is BreakerState.OPEN:
                if entry.open_until is not None and now >= entry.open_until:
                    self._transition(model_id, entry, BreakerState.HALF_OPEN)
                    entry.half_open_probe_in_flight = False
                    return False
                return True
            if entry.state is BreakerState.HALF_OPEN:
                if entry.half_open_probe_in_flight:
                    return True
                entry.half_open_probe_in_flight = True
                return False
            return False

    def record_success(self, model_id: str) -> None:
        with self._lock:
            entry = self._entry(model_id)
            entry.failures.clear()
            entry.open_until = None
            entry.half_open_probe_in_flight = False
            entry.last_error_code = None
            self._transition(model_id, entry, BreakerState.CLOSED)

    def record_failure(self, model_id: str, *, error_code: str | None = None) -> None:
        now = self._clock()
        with self._lock:
            entry = self._entry(model_id)
            entry.last_error_code = error_code
            if entry.state is BreakerState.HALF_OPEN:
                entry.open_until = now + self._cooldown_s
                entry.half_open_probe_in_flight = False
                self._transition(model_id, entry, BreakerState.OPEN)
                return

            self._prune(entry, now)
            entry.failures.append(now)
            if len(entry.failures) >= self._failure_threshold:
                entry.open_until = now + self._cooldown_s
                entry.half_open_probe_in_flight = False
                self._transition(model_id, entry, BreakerState.OPEN)

    def snapshot(self) -> list[BreakerSnapshot]:
        now = self._clock()
        with self._lock:
            out: list[BreakerSnapshot] = []
            for model_id, entry in sorted(self._entries.items()):
                state = entry.state
                if state is BreakerState.OPEN and entry.open_until is not None and now >= entry.open_until:
                    state = BreakerState.HALF_OPEN
                out.append(
                    BreakerSnapshot(
                        model_id=model_id,
                        state=state,
                        failure_count=len(entry.failures),
                        last_error_code=entry.last_error_code,
                        open_until=entry.open_until,
                    )
                )
            return out

    def reset(self) -> None:
        with self._lock:
            self._entries.clear()


class _HealthHolder:
    """Mutable holder so we avoid a module-level `global` statement."""

    instance: ModelHealth | None = None
    lock = threading.Lock()


def get_model_health() -> ModelHealth:
    with _HealthHolder.lock:
        if _HealthHolder.instance is None:
            settings = get_settings()
            _HealthHolder.instance = ModelHealth(
                failure_threshold=settings.llm_breaker_failure_threshold,
                window_s=settings.llm_breaker_window_s,
                cooldown_s=settings.llm_breaker_cooldown_s,
            )
        return _HealthHolder.instance


def reset_model_health_for_tests(health: ModelHealth | None = None) -> None:
    with _HealthHolder.lock:
        _HealthHolder.instance = health


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, _TIMEOUT_ERRORS):
        return True
    cause = getattr(exc, "__cause__", None)
    if cause is not None and cause is not exc:
        return _is_timeout_error(cause)
    return False


def classify_llm_error(exc: BaseException) -> str:
    """Return 'fallback', 'fatal', or 'other' for fallback decisions."""
    if isinstance(exc, _FATAL_ERRORS):
        return "fatal"
    if isinstance(exc, _FALLBACK_ERRORS):
        return "fallback"
    cause = getattr(exc, "__cause__", None)
    if cause is not None and cause is not exc:
        nested = classify_llm_error(cause)
        if nested != "other":
            return nested
    return "other"


def error_code_for_log(exc: BaseException) -> str:
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return f"{type(exc).__name__}:{status_code}"
    return type(exc).__name__


@dataclass(frozen=True)
class ChainMember:
    name: str
    model_id: str
    vendor: str
    client: Any


class FallbackChatModel(Runnable[Any, Any]):
    """Try members in order; fall back only on availability errors."""

    def __init__(
        self,
        members: Sequence[ChainMember],
        *,
        agent_name: str,
        total_timeout_s: float,
        health: ModelHealth | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if not members:
            raise ValueError("FallbackChatModel requires at least one member")
        if total_timeout_s <= 0:
            raise ValueError("total_timeout_s must be > 0")
        self._members = list(members)
        self._agent_name = agent_name
        self._total_timeout_s = total_timeout_s
        self._health = health or get_model_health()
        self._clock = clock or time.monotonic

    @property
    def members(self) -> list[ChainMember]:
        return list(self._members)

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> FallbackChatModel:
        bound: list[ChainMember] = []
        for member in self._members:
            client = member.client.bind_tools(tools, **kwargs)
            bound.append(
                ChainMember(
                    name=member.name,
                    model_id=member.model_id,
                    vendor=member.vendor,
                    client=client,
                )
            )
        return FallbackChatModel(
            bound,
            agent_name=self._agent_name,
            total_timeout_s=self._total_timeout_s,
            health=self._health,
            clock=self._clock,
        )

    def invoke(self, input: Any, config: Any | None = None, **kwargs: Any) -> Any:
        deadline = self._attempt_deadline()
        last_exc: BaseException | None = None
        members = self._ordered_members()

        for index, member in enumerate(members):
            remaining = deadline - self._clock()
            if remaining <= 0:
                break
            try:
                result = member.client.invoke(input, config=config, **kwargs)
            except Exception as exc:
                kind = classify_llm_error(exc)
                code = error_code_for_log(exc)
                last_exc = exc
                if kind == "fatal":
                    raise
                if kind != "fallback":
                    raise
                self._health.record_failure(member.model_id, error_code=code)
                next_member = members[index + 1] if index + 1 < len(members) else None
                if next_member is None:
                    break
                logger.warning(
                    "LLM fallback agent=%s failed_model=%s next_model=%s code=%s",
                    self._agent_name,
                    member.model_id,
                    next_member.model_id,
                    code,
                )
                continue

            if self._clock() >= deadline:
                raise LLMTimeoutError("LLM request timed out")
            self._health.record_success(member.model_id)
            _record_llm_served(self._agent_name, member.model_id, member.vendor)
            return result

        self._raise_exhausted(last_exc, deadline)

    async def ainvoke(self, input: Any, config: Any | None = None, **kwargs: Any) -> Any:
        return await self._run_async(input=input, config=config, **kwargs)

    def _ordered_members(self) -> list[ChainMember]:
        preferred = [m for m in self._members if not self._health.should_skip(m.model_id)]
        if preferred:
            return preferred
        # Advisory only: if every breaker is open, still try in order.
        return list(self._members)

    async def _run_async(self, *, input: Any, config: Any | None, **kwargs: Any) -> Any:
        deadline = self._attempt_deadline()
        last_exc: BaseException | None = None
        members = self._ordered_members()

        for index, member in enumerate(members):
            remaining = deadline - self._clock()
            question_remaining = remaining_seconds()
            if question_remaining is not None:
                remaining = min(remaining, question_remaining)
            if remaining <= 0:
                break
            try:
                result = await asyncio.wait_for(
                    member.client.ainvoke(input, config=config, **kwargs),
                    timeout=remaining,
                )
            except TimeoutError as exc:
                raise LLMTimeoutError("LLM request timed out") from exc
            except Exception as exc:
                kind = classify_llm_error(exc)
                code = error_code_for_log(exc)
                last_exc = exc
                if kind == "fatal":
                    raise
                if kind != "fallback":
                    raise
                self._health.record_failure(member.model_id, error_code=code)
                next_member = members[index + 1] if index + 1 < len(members) else None
                if next_member is None:
                    break
                logger.warning(
                    "LLM fallback agent=%s failed_model=%s next_model=%s code=%s",
                    self._agent_name,
                    member.model_id,
                    next_member.model_id,
                    code,
                )
                continue

            if self._clock() >= deadline:
                raise LLMTimeoutError("LLM request timed out")
            self._health.record_success(member.model_id)
            _record_llm_served(self._agent_name, member.model_id, member.vendor)
            return result

        self._raise_exhausted(last_exc, deadline)

    def _raise_exhausted(self, last_exc: BaseException | None, deadline: float) -> NoReturn:
        if last_exc is None and self._clock() >= deadline:
            raise LLMTimeoutError("LLM request timed out")
        if last_exc is not None and _is_timeout_error(last_exc):
            raise LLMTimeoutError("LLM request timed out") from last_exc
        raise LLMUnavailableError("All LLM models unavailable or total timeout exceeded") from last_exc

    def _attempt_deadline(self) -> float:
        raise_if_expired()
        deadline = self._clock() + self._total_timeout_s
        question_remaining = remaining_seconds()
        if question_remaining is None:
            return deadline
        return min(deadline, self._clock() + question_remaining)


def _record_llm_served(agent_name: str, model_id: str, vendor: str) -> None:
    logger.info(
        "LLM served agent=%s turns=1 model=%s vendor=%s",
        agent_name,
        model_id,
        vendor,
    )
