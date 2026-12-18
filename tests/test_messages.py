from langchain_core.messages import AIMessage, HumanMessage

from the_last_query.agent.messages import sanitize_messages


def test_sanitize_messages_strips_thinking_blocks() -> None:
    messages = [
        HumanMessage(content="How many orders?"),
        AIMessage(
            content=[
                {"type": "thinking", "signature": "sig-only"},
                {"type": "text", "text": "I'll check the schema first."},
            ],
            tool_calls=[{"id": "call-1", "name": "get_schema", "args": {"tables": ["orders"]}}],
        ),
    ]

    sanitized = sanitize_messages(messages)
    assistant = sanitized[1]

    assert isinstance(assistant, AIMessage)
    assert assistant.content == [{"type": "text", "text": "I'll check the schema first."}]
    assert assistant.tool_calls


def test_sanitize_messages_strips_reasoning_content() -> None:
    message = AIMessage(
        content=[
            {"type": "reasoning_content", "reasoning_content": {"text": "hidden"}},
            {"type": "text", "text": "answer"},
        ]
    )

    out = sanitize_messages([message])

    assert isinstance(out[0], AIMessage)
    assert out[0].content == [{"type": "text", "text": "answer"}]


def test_sanitize_messages_keeps_user_messages() -> None:
    human = HumanMessage(content="hello")
    assert sanitize_messages([human]) == [human]


def test_sanitize_messages_clears_content_when_only_thinking_blocks_remain() -> None:
    message = AIMessage(
        content=[{"type": "thinking", "signature": "sig-only"}],
        tool_calls=[{"id": "call-2", "name": "run_query", "args": {"sql": "SELECT 1"}}],
    )

    sanitized = sanitize_messages([message])[0]

    assert isinstance(sanitized, AIMessage)
    assert sanitized.content == ""
    assert sanitized.tool_calls
