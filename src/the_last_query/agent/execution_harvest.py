from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from the_last_query.agent.prompts import SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE


@dataclass(frozen=True)
class RunQueryExecution:
    sql: str
    result: dict[str, Any]


@dataclass(frozen=True)
class ExecutionHarvest:
    run_queries: list[RunQueryExecution] = field(default_factory=list)
    cap_exceeded: bool = False


def _content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            text = block.get("text", "") if isinstance(block, dict) else getattr(block, "text", "")
            if text:
                parts.append(str(text))
        return "".join(parts)

    return ""


def _parse_tool_result(content: object) -> dict[str, Any]:
    if isinstance(content, dict):
        return content

    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}

    return {}


def _pending_tool_calls(message: AIMessage) -> dict[str, dict[str, Any]]:
    pending: dict[str, dict[str, Any]] = {}

    for tool_call in message.tool_calls or []:
        tool_call_id = tool_call.get("id")
        if not tool_call_id:
            continue

        pending[tool_call_id] = {
            "name": tool_call.get("name"),
            "args": tool_call.get("args") or {},
        }

    return pending


def current_turn_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Keep only the messages from the latest user question."""
    start = 0
    for index, message in enumerate(messages):
        if isinstance(message, HumanMessage):
            start = index
    return messages[start:]


def harvest_executions(messages: list[BaseMessage]) -> ExecutionHarvest:
    """
    Extracts run_query tool invocations and results from the current turn.

    Pairs AIMessage tool_calls with the following ToolMessage responses by id.
    """
    run_queries: list[RunQueryExecution] = []
    cap_exceeded = False
    pending: dict[str, dict[str, Any]] = {}

    for message in current_turn_messages(messages):
        if isinstance(message, AIMessage):
            pending.update(_pending_tool_calls(message))

            text = _content_to_text(message.content).strip()
            if text == SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE:
                cap_exceeded = True

            continue

        if not isinstance(message, ToolMessage):
            continue

        tool_call_id = message.tool_call_id
        call = pending.pop(tool_call_id, None)
        if call is None or call.get("name") != "run_query":
            continue

        args = call.get("args") or {}
        sql = args.get("sql")
        if not isinstance(sql, str) or not sql.strip():
            continue

        run_queries.append(
            RunQueryExecution(
                sql=sql.strip(),
                result=_parse_tool_result(message.content),
            )
        )

    return ExecutionHarvest(run_queries=run_queries, cap_exceeded=cap_exceeded)
