from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from uuid import UUID

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMProvider(StrEnum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    OLLAMA = "ollama"


class Settings(BaseSettings):
    """Process settings. Values come from the environment or a local .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = ""
    app_database_url: str = ""
    query_row_cap: int = 500
    query_timeout_seconds: int = 120
    question_timeout_seconds: float = 240.0
    question_record_reserve_seconds: float = 5.0
    conversation_inactivity_days: int = 14
    conversation_max_turns: int = 200
    conversation_max_open: int = 100
    conversation_max_stored_chars: int = 4000
    conversation_max_calls_per_day: int = 1000
    conversation_max_calls_per_minute: int = 60
    conversation_misuse_threshold: int = 5
    conversation_misuse_span_days: int = 7
    conversation_stale_reservation_seconds: int = 600

    table_access_path: Path = Path("examples/table_access.yaml")
    models_path: Path = Path("examples/models.yml")

    caller_id: UUID = UUID("00000000-0000-4000-8000-000000000001")
    api_token: SecretStr | None = None

    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434"
    llm_breaker_failure_threshold: int = 3
    llm_breaker_window_s: float = 60.0
    llm_breaker_cooldown_s: float = 120.0

    app_db_pool_min_size: int = 1
    app_db_pool_max_size: int = 10
    app_db_pool_max_inactive_connection_lifetime: float = 300.0
    app_db_pool_acquire_timeout: float = 10.0
    app_db_command_timeout: float = 30.0

    @field_validator(
        "conversation_inactivity_days",
        "conversation_max_turns",
        "conversation_max_open",
        "conversation_max_stored_chars",
        "conversation_max_calls_per_day",
        "conversation_max_calls_per_minute",
        "conversation_misuse_threshold",
        "conversation_misuse_span_days",
        "conversation_stale_reservation_seconds",
    )
    @classmethod
    def positive_limit(cls, value: int) -> int:
        if value < 1:
            raise ValueError("must be >= 1")
        return value

    @field_validator(
        "api_token",
        "openai_api_key",
        "anthropic_api_key",
        mode="before",
    )
    @classmethod
    def blank_is_unset(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
