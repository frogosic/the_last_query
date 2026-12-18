"""Model registry and fallback client."""

from the_last_query.llm.errors import LLMError, LLMTimeoutError, LLMUnavailableError
from the_last_query.llm.registry import get_llm, get_llm_config, invoke_llm, llm_text

__all__ = [
    "LLMError",
    "LLMTimeoutError",
    "LLMUnavailableError",
    "get_llm",
    "get_llm_config",
    "invoke_llm",
    "llm_text",
]
