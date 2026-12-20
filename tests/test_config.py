from uuid import UUID

from pydantic_settings import SettingsConfigDict

from the_last_query.config import Settings


class EnvFreeSettings(Settings):
    """Settings that ignore a local .env file."""

    model_config = SettingsConfigDict(env_file=None)


def test_defaults_match_the_local_operator_setup() -> None:
    settings = EnvFreeSettings()

    assert settings.database_url == ""
    assert settings.app_database_url == ""
    assert settings.query_row_cap == 500
    assert settings.query_timeout_seconds == 120
    assert settings.question_timeout_seconds == 240.0
    assert settings.question_record_reserve_seconds == 5.0
    assert settings.conversation_max_calls_per_minute == 60
    assert settings.conversation_max_calls_per_day == 1000
    assert settings.conversation_max_open == 100
    assert settings.conversation_max_turns == 200
    assert settings.table_access_path.as_posix() == "examples/table_access.yaml"
    assert settings.models_path.as_posix() == "examples/models.yml"
    assert settings.caller_id == UUID("00000000-0000-4000-8000-000000000001")
    assert settings.api_token is None
    assert settings.openai_api_key is None
    assert settings.anthropic_api_key is None
    assert settings.ollama_base_url == "http://localhost:11434"


def test_blank_secrets_are_unset(monkeypatch) -> None:
    monkeypatch.setenv("API_TOKEN", "")
    monkeypatch.setenv("OPENAI_API_KEY", "  ")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")

    settings = EnvFreeSettings()

    assert settings.api_token is None
    assert settings.openai_api_key is None
    assert settings.anthropic_api_key is None


def test_environment_overrides_defaults(monkeypatch) -> None:
    monkeypatch.setenv("QUERY_ROW_CAP", "10")
    monkeypatch.setenv("CONVERSATION_MAX_OPEN", "12")
    monkeypatch.setenv("API_TOKEN", "local-token")
    monkeypatch.setenv("CALLER_ID", "11111111-1111-4111-8111-111111111111")

    settings = EnvFreeSettings()

    assert settings.query_row_cap == 10
    assert settings.conversation_max_open == 12
    assert settings.api_token is not None
    assert settings.api_token.get_secret_value() == "local-token"
    assert settings.caller_id == UUID("11111111-1111-4111-8111-111111111111")
