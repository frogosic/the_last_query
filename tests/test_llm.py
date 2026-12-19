from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from the_last_query.config import LLMProvider, get_settings
from the_last_query.llm import registry

EXAMPLE_MODELS = Path(__file__).resolve().parents[1] / "examples" / "models.yml"


@pytest.fixture(autouse=True)
def example_registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("MODELS_PATH", str(EXAMPLE_MODELS))
    get_settings.cache_clear()
    registry.load_model_registry.cache_clear()
    registry.get_llm.cache_clear()
    yield
    get_settings.cache_clear()
    registry.load_model_registry.cache_clear()
    registry.get_llm.cache_clear()


def test_example_registry_resolves_balanced() -> None:
    primary = yaml.safe_load(EXAMPLE_MODELS.read_text())["models"]["balanced_primary"]
    config = registry.get_llm_config()

    assert config.provider == LLMProvider(primary["provider"])
    assert config.model == primary["id"]
    assert config.max_tokens == 4096
    assert config.streaming is False
    assert config.requires_tools is True
    assert [spec.name for spec in config.chain] == [
        "balanced_primary",
        "balanced_fallback_openai",
        "balanced_fallback_ollama",
    ]


def test_env_model_override_rejects_unregistered_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SQL_AGENT__MODEL", "some-raw-model-id")

    with pytest.raises(ValueError, match="not registered"):
        registry.get_llm_config()


def test_provider_env_override_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SQL_AGENT__PROVIDER", "openai")

    with pytest.raises(ValueError, match="provider comes from the model registry"):
        registry.get_llm_config()


def test_provider_in_agent_yaml_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        registry,
        "_load_yaml",
        lambda: {"provider": "openai", "model": "balanced", "max_tokens": 256},
    )

    with pytest.raises(ValueError, match="provider comes from the model registry"):
        registry.get_llm_config()


def test_invalid_env_override_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SQL_AGENT__MAX_TOKENS", "not-an-int")

    with pytest.raises(ValueError, match="Invalid env override SQL_AGENT__MAX_TOKENS"):
        registry.get_llm_config()


def test_registry_rejects_fewer_than_two_fallbacks() -> None:
    with pytest.raises(ValidationError, match="at least 2 fallbacks"):
        registry.ModelRegistry.model_validate(
            {
                "models": {
                    "a": _model("id-a", "anthropic"),
                    "b": _model("id-b", "openai"),
                },
                "aliases": {"balanced": {"primary": "a", "fallbacks": ["b"]}},
            }
        )


def test_registry_rejects_same_vendor_fallback() -> None:
    with pytest.raises(ValidationError, match="must differ from primary vendor"):
        registry.ModelRegistry.model_validate(
            {
                "models": {
                    "a": _model("id-a", "anthropic"),
                    "b": _model("id-b", "anthropic"),
                    "c": _model("id-c", "openai"),
                },
                "aliases": {"balanced": {"primary": "a", "fallbacks": ["b", "c"]}},
            }
        )


def test_registry_rejects_duplicate_fallback_vendors() -> None:
    with pytest.raises(ValidationError, match="fallback vendors must be distinct"):
        registry.ModelRegistry.model_validate(
            {
                "models": {
                    "a": _model("id-a", "anthropic"),
                    "b": _model("id-b", "openai"),
                    "c": _model("id-c", "openai"),
                },
                "aliases": {"balanced": {"primary": "a", "fallbacks": ["b", "c"]}},
            }
        )


def test_requires_tools_rejects_a_member_without_tools(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "models.yml"
    path.write_text(
        """
models:
  a:
    id: id-a
    provider: anthropic
    vendor: anthropic
    tools: false
    max_output_tokens: 100
  b:
    id: id-b
    provider: openai
    vendor: openai
    tools: true
    max_output_tokens: 100
  c:
    id: id-c
    provider: ollama
    vendor: ollama
    tools: true
    max_output_tokens: 100
aliases:
  balanced:
    primary: a
    fallbacks: [b, c]
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("MODELS_PATH", str(path))
    get_settings.cache_clear()
    registry.load_model_registry.cache_clear()
    monkeypatch.setattr(
        registry,
        "_load_yaml",
        lambda: {"model": "balanced", "requires_tools": True, "max_tokens": 256},
    )

    with pytest.raises(ValueError, match="lack tools"):
        registry.get_llm_config()


def test_missing_registry_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MODELS_PATH", str(tmp_path / "missing.yml"))
    get_settings.cache_clear()
    registry.load_model_registry.cache_clear()

    with pytest.raises(FileNotFoundError, match="No model registry"):
        registry.get_llm_config()


def test_anthropic_client_requires_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    get_settings.cache_clear()
    spec = registry.ModelSpec(
        name="primary",
        id="replace-me",
        provider=LLMProvider.ANTHROPIC,
        vendor="anthropic",
        tools=True,
        max_output_tokens=100,
    )

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        registry._build_single_client(spec, max_tokens=100, streaming=False, timeout_s=1, max_retries=0, extra={})


class _RecordingChat:
    def __init__(self, provider: str, constructed: list[str], **_kwargs: object) -> None:
        constructed.append(provider)
        self.provider = provider

    def bind_tools(self, _tools: object, **_kwargs: object) -> _RecordingChat:
        return self

    def invoke(self, _input: object, config: object = None, **_kwargs: object) -> str:
        return self.provider

    async def ainvoke(self, _input: object, config: object = None, **_kwargs: object) -> str:
        return self.invoke(_input, config=config)


def _chain_config() -> registry.LLMConfig:
    return registry.LLMConfig(
        provider=LLMProvider.ANTHROPIC,
        model="primary-id",
        max_tokens=100,
        chain=[
            registry.ModelSpec(
                name="primary",
                id="primary-id",
                provider=LLMProvider.ANTHROPIC,
                vendor="anthropic",
                tools=True,
                max_output_tokens=100,
            ),
            registry.ModelSpec(
                name="fallback",
                id="fallback-id",
                provider=LLMProvider.OPENAI,
                vendor="openai",
                tools=True,
                max_output_tokens=100,
            ),
        ],
    )


def test_unused_provider_key_is_not_required(monkeypatch: pytest.MonkeyPatch) -> None:
    constructed: list[str] = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "anthropic-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_settings.cache_clear()
    monkeypatch.setattr(
        registry,
        "ChatAnthropic",
        lambda **kwargs: _RecordingChat("anthropic", constructed, **kwargs),
    )
    monkeypatch.setattr(
        registry,
        "ChatOpenAI",
        lambda **kwargs: _RecordingChat("openai", constructed, **kwargs),
    )

    client = registry._build_client(_chain_config())
    client.bind_tools([])
    assert constructed == []
    assert client.invoke([]) == "anthropic"
    assert constructed == ["anthropic"]


def test_called_provider_requires_its_own_key(monkeypatch: pytest.MonkeyPatch) -> None:
    constructed: list[str] = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()
    monkeypatch.setattr(
        registry,
        "ChatOpenAI",
        lambda **kwargs: _RecordingChat("openai", constructed, **kwargs),
    )

    client = registry._build_client(_chain_config())

    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        client.invoke([])
    assert constructed == []


def test_llm_text_flattens_string_and_blocks() -> None:
    assert registry.llm_text("plain") == "plain"
    assert registry.llm_text(type("Response", (), {"content": [{"type": "text", "text": "hi"}]})()) == "hi"


def _model(model_id: str, vendor: str) -> dict[str, object]:
    return {
        "id": model_id,
        "provider": vendor,
        "vendor": vendor,
        "tools": True,
        "max_output_tokens": 100,
    }
