from typing import Any

from langchain_core.messages import AIMessage, BaseMessage

# A tool loop may fall back to another vendor that rejects reasoning blocks.
_REASONING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking", "reasoning_content"})


def sanitize_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Strip thinking and reasoning blocks from assistant history."""
    sanitized: list[BaseMessage] = []
    for message in messages:
        if isinstance(message, AIMessage):
            sanitized.append(_sanitize_ai_message(message))
            continue
        sanitized.append(message)
    return sanitized


def _sanitize_ai_message(message: AIMessage) -> AIMessage:
    content = message.content

    if isinstance(content, str) or not isinstance(content, list):
        return message

    cleaned_blocks: list[Any] = []
    for block in content:
        if not isinstance(block, dict):
            cleaned_blocks.append(block)
            continue

        if block.get("type") in _REASONING_BLOCK_TYPES:
            continue

        cleaned_blocks.append(block)

    if cleaned_blocks == content:
        return message

    return message.model_copy(update={"content": cleaned_blocks or ""})
