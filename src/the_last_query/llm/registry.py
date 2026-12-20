from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, NoReturn

import anthropic
import httpx
import openai
import yaml
from langchain_anthropic import ChatAnthropic
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator

from the_last_query.config import LLMProvider, Settings, get_settings
from the_last_query.llm.errors import LLMError, LLMTimeoutError
from the_last_query.llm.fallback import ChainMember, FallbackChatModel

logger = logging.getLogger(__name__)

LLMClient = FallbackChatModel
AGENT_NAME = "sql_agent"
MIN_FALLBACKS = 2


class ModelSpec(BaseModel):
    """One registered concrete model."""

    model_config = ConfigDict(extra="forbid")

    name: str = ""
    id: str
    provider: LLMProvider
    vendor: str
    tools: bool = False
    max_output_tokens: int = Field(gt=0)

    @field_validator("id", "vendor")
    @classmethod
    def not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be empty")
        return value


class AliasChain(BaseModel):
    """Ordered primary and fallbacks for one alias."""

    model_config = ConfigDict(extra="forbid")

    primary: str
    fallbacks: list[str]

    @field_validator("primary")
    @classmethod
    def primary_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("primary must not be empty")
        return value


class ModelRegistry(BaseModel):
    """Concrete models and alias chains."""

    model_config = ConfigDict(extra="forbid")

    models: dict[str, ModelSpec]
    aliases: dict[str, AliasChain]

    @field_validator("models")
    @classmethod
    def models_valid(cls, models: dict[str, ModelSpec]) -> dict[str, ModelSpec]:
        if not models:
            raise ValueError("model registry must register at least one model")
        for name, spec in models.items():
            if not name.strip():
                raise ValueError("model name must not be empty")
            if not spec.name:
                models[name] = spec.model_copy(update={"name": name})
        return models

    def model_post_init(self, __context: Any) -> None:
        if not self.aliases:
            raise ValueError("model registry must define at least one alias")

        for alias, chain in self.aliases.items():
            if not alias.strip():
                raise ValueError("alias must not be empty")
            if len(chain.fallbacks) < MIN_FALLBACKS:
                raise ValueError(
                    f"alias {alias!r} must declare at least {MIN_FALLBACKS} fallbacks, got {len(chain.fallbacks)}"
                )
            members = [chain.primary, *chain.fallbacks]
            if len(set(members)) != len(members):
                raise ValueError(f"alias {alias!r} has duplicate members: {members}")
            for member in members:
                if member not in self.models:
                    registered = ", ".join(sorted(self.models))
                    raise ValueError(
                        f"alias {alias!r} references unknown model {member!r}. Registered models: {registered}"
                    )

            primary_vendor = self.models[chain.primary].vendor
            fallback_vendors = [self.models[name].vendor for name in chain.fallbacks]
            for name, vendor in zip(chain.fallbacks, fallback_vendors, strict=True):
                if vendor == primary_vendor:
                    raise ValueError(
                        f"alias {alias!r}: fallback {name!r} vendor {vendor!r} must differ from primary vendor"
                    )
            if len(set(fallback_vendors)) != len(fallback_vendors):
                raise ValueError(f"alias {alias!r}: fallback vendors must be distinct, got {fallback_vendors}")


class LLMConfig(BaseModel):
    """Resolved model settings. The YAML names an alias; the registry supplies the chain."""

    model_config = ConfigDict(extra="forbid")

    provider: LLMProvider
    model: str
    max_tokens: int = Field(gt=0, le=200_000)
    streaming: bool = True
    timeout_s: float = Field(gt=0, default=60.0)
    max_retries: int = Field(ge=0, default=2)
    fallback_max_retries: int = Field(ge=0, default=1)
    total_timeout_s: float | None = Field(default=None, gt=0)
    requires_tools: bool = False
    chain: list[ModelSpec] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)

    @field_validator("model")
    @classmethod
    def model_not_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("model must not be empty")
        return value

    def resolved_total_timeout_s(self) -> float:
        if self.total_timeout_s is not None:
            return self.total_timeout_s
        member_count = max(1, len(self.chain))
        return max(self.timeout_s * member_count, self.timeout_s)


def _agent_yaml_path() -> Path:
    return Path(__file__).resolve().parents[1] / "agent" / "llm.yaml"


def _load_yaml() -> dict[str, Any]:
    path = _agent_yaml_path()
    if not path.is_file():
        raise FileNotFoundError(f"No llm.yaml found at {path}")
    data: object = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    return data


def _coerce(value: str, target_type: type) -> Any:
    if target_type is bool:
        return value.lower() in {"1", "true", "yes", "on"}
    if target_type is int:
        return int(value)
    if target_type is float:
        return float(value)
    return value


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """Overlay SQL_AGENT__FIELD environment variables onto the agent YAML."""
    prefix = f"{AGENT_NAME.upper()}__"
    field_types: dict[str, Any] = {name: info.annotation for name, info in LLMConfig.model_fields.items()}

    for env_key, env_val in os.environ.items():
        if not env_key.startswith(prefix):
            continue
        field_name = env_key[len(prefix) :].lower()
        if field_name not in field_types or field_name in {"extra", "chain"}:
            continue
        try:
            data[field_name] = _coerce(env_val, field_types[field_name])
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid env override {env_key}={env_val!r}: {exc}") from exc

    return data


@lru_cache(maxsize=1)
def load_model_registry() -> ModelRegistry:
    path = get_settings().models_path
    if not path.is_file():
        raise FileNotFoundError(f"No model registry found at {path}")
    data: object = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    return ModelRegistry.model_validate(data)


def _require_alias(registry: ModelRegistry, alias: object) -> AliasChain:
    if not isinstance(alias, str) or not alias.strip():
        raise ValueError(f"{AGENT_NAME}: model must be a registered model alias")
    chain = registry.aliases.get(alias)
    if chain is None:
        registered = ", ".join(sorted(registry.aliases))
        raise ValueError(f"{AGENT_NAME}: model alias {alias!r} is not registered. Registered aliases: {registered}")
    return chain


def _chain_specs(registry: ModelRegistry, chain: AliasChain) -> list[ModelSpec]:
    return [registry.models[name] for name in [chain.primary, *chain.fallbacks]]


def _resolve_model_refs(data: dict[str, Any]) -> dict[str, Any]:
    if "provider" in data:
        raise ValueError(
            f"{AGENT_NAME}: provider comes from the model registry; remove it from llm.yaml or SQL_AGENT__PROVIDER"
        )

    registry = load_model_registry()
    resolved = dict(data)
    chain = _require_alias(registry, resolved.get("model"))
    agent_chain = _chain_specs(registry, chain)

    if bool(resolved.get("requires_tools", False)):
        missing = [spec.name for spec in agent_chain if not spec.tools]
        if missing:
            raise ValueError(f"{AGENT_NAME}: requires_tools=true but these chain members lack tools: {missing}")

    primary = agent_chain[0]
    resolved["model"] = primary.id
    resolved["provider"] = primary.provider
    resolved["chain"] = agent_chain
    return resolved


def get_llm_config() -> LLMConfig:
    raw = _apply_env_overrides(_load_yaml())
    return LLMConfig.model_validate(_resolve_model_refs(raw))


def _require_anthropic_api_key(settings: Settings) -> str:
    api_key = settings.anthropic_api_key
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY not set in environment")
    return api_key.get_secret_value()


def _require_openai_api_key(settings: Settings) -> str:
    api_key = settings.openai_api_key
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set in environment")
    return api_key.get_secret_value()


class _LazyProviderClient:
    """Build a provider client on the first call, after tools are bound.

    API keys are read at that moment. A fallback that is never reached does not
    require its key.
    """

    def __init__(
        self,
        factory: Callable[[], Any],
        *,
        tools: Sequence[Any] | None = None,
        bind_kwargs: dict[str, Any] | None = None,
    ) -> None:
        self._factory = factory
        self._tools = tools
        self._bind_kwargs = bind_kwargs
        self._client: Any = None

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> _LazyProviderClient:
        return _LazyProviderClient(self._factory, tools=tools, bind_kwargs=kwargs)

    def _materialize(self) -> Any:
        if self._client is None:
            client = self._factory()
            if self._tools is not None:
                client = client.bind_tools(self._tools, **(self._bind_kwargs or {}))
            self._client = client
        return self._client

    def invoke(self, input: Any, config: Any | None = None, **kwargs: Any) -> Any:
        return self._materialize().invoke(input, config=config, **kwargs)

    async def ainvoke(self, input: Any, config: Any | None = None, **kwargs: Any) -> Any:
        return await self._materialize().ainvoke(input, config=config, **kwargs)


def _build_single_client(
    spec: ModelSpec,
    *,
    max_tokens: int,
    streaming: bool,
    timeout_s: float,
    max_retries: int,
    extra: dict[str, Any],
) -> Any:
    """Build the chat client for the provider named on the model."""
    settings = get_settings()
    clamped = min(max_tokens, spec.max_output_tokens)

    if spec.provider == LLMProvider.ANTHROPIC:
        return ChatAnthropic(
            model_name=spec.id,
            api_key=SecretStr(_require_anthropic_api_key(settings)),
            max_tokens_to_sample=clamped,
            streaming=streaming,
            timeout=timeout_s,
            max_retries=max_retries,
            **extra,
        )

    if spec.provider == LLMProvider.OPENAI:
        return ChatOpenAI(
            model=spec.id,
            api_key=SecretStr(_require_openai_api_key(settings)),
            max_completion_tokens=clamped,
            streaming=streaming,
            timeout=timeout_s,
            max_retries=max_retries,
            **extra,
        )

    if spec.provider == LLMProvider.OLLAMA:
        return ChatOllama(
            model=spec.id,
            base_url=settings.ollama_base_url,
            num_predict=clamped,
            **extra,
        )

    raise ValueError(f"Unknown provider: {spec.provider!r}")


def _client_factory(config: LLMConfig, spec: ModelSpec, *, is_primary: bool) -> Callable[[], Any]:
    def build() -> Any:
        return _build_single_client(
            spec,
            max_tokens=config.max_tokens,
            streaming=config.streaming,
            timeout_s=config.timeout_s,
            max_retries=config.max_retries if is_primary else config.fallback_max_retries,
            extra=config.extra if is_primary else {},
        )

    return build


def _build_client(config: LLMConfig) -> FallbackChatModel:
    chain = config.chain or [
        ModelSpec(
            name=config.model,
            id=config.model,
            provider=config.provider,
            vendor=config.provider.value,
            tools=True,
            max_output_tokens=config.max_tokens,
        )
    ]
    members: list[ChainMember] = []
    for index, spec in enumerate(chain):
        is_primary = index == 0
        members.append(
            ChainMember(
                name=spec.name,
                model_id=spec.id,
                vendor=spec.vendor,
                client=_LazyProviderClient(
                    _client_factory(
                        config,
                        spec,
                        is_primary=is_primary,
                    )
                ),
            )
        )
    return FallbackChatModel(
        members,
        agent_name=AGENT_NAME,
        total_timeout_s=config.resolved_total_timeout_s(),
    )


@lru_cache(maxsize=1)
def get_llm() -> LLMClient:
    """Return the cached fallback client for the SQL agent."""
    config = get_llm_config()
    logger.info(
        "Building LLM client provider=%s model=%s chain=%s",
        config.provider,
        config.model,
        [spec.name for spec in config.chain],
    )
    return _build_client(config)


def llm_text(response: Any) -> str:
    """Flatten a chat response to text. Thinking and tool blocks are dropped."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
                continue
            text = getattr(block, "text", None)
            if getattr(block, "type", None) == "text" and isinstance(text, str):
                parts.append(text)
        return "".join(parts)

    return str(content or "")


def invoke_llm(llm: LLMClient, messages: list[Any]) -> Any:
    """Call the model and map provider errors onto LLMError."""
    try:
        return llm.invoke(messages)
    except LLMError:
        raise
    except Exception as exc:
        _reraise_as_llm_error(exc)


async def ainvoke_llm(llm: LLMClient, messages: list[Any]) -> Any:
    """Call the model asynchronously and map provider errors onto LLMError."""
    try:
        return await llm.ainvoke(messages)
    except LLMError:
        raise
    except Exception as exc:
        _reraise_as_llm_error(exc)


def _reraise_as_llm_error(exc: BaseException) -> NoReturn:
    if _is_timeout(exc):
        raise LLMTimeoutError("LLM request timed out") from exc
    if _is_api_error(exc):
        raise LLMError("LLM request failed") from exc
    raise exc


def _is_timeout(exc: BaseException) -> bool:
    if isinstance(
        exc,
        (
            TimeoutError,
            anthropic.APITimeoutError,
            anthropic.APIConnectionError,
            httpx.TimeoutException,
            openai.APITimeoutError,
            openai.APIConnectionError,
        ),
    ):
        return True
    cause = getattr(exc, "__cause__", None)
    if cause is not None and cause is not exc:
        return _is_timeout(cause)
    return False


def _is_api_error(exc: BaseException) -> bool:
    if isinstance(exc, (anthropic.APIError, openai.APIError)):
        return True
    cause = getattr(exc, "__cause__", None)
    if cause is not None and cause is not exc:
        return _is_api_error(cause)
    return False
