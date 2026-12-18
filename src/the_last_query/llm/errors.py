"""Provider-agnostic LLM exceptions shared by llm.py and llm_fallback.py."""


class LLMError(Exception):
    """Provider-agnostic LLM request failure."""


class LLMTimeoutError(LLMError):
    """Provider-agnostic LLM timeout."""


class LLMUnavailableError(LLMError):
    """Every model in the chain failed or the total deadline was hit."""
