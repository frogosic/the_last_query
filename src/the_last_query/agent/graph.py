import asyncio
import logging
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import MessagesState
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from the_last_query.agent.messages import sanitize_messages
from the_last_query.agent.prompts import SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE, SYSTEM_PROMPT
from the_last_query.agent.tools import build_tools
from the_last_query.config import Settings
from the_last_query.db.pool import get_db_pool
from the_last_query.deadline import raise_if_expired, remaining_or_none
from the_last_query.llm.errors import LLMTimeoutError
from the_last_query.llm.registry import ainvoke_llm, get_llm

if TYPE_CHECKING:
    from langchain_core.tools.base import BaseTool

logger = logging.getLogger(__name__)

TOOL_CALL_CAP = 8


class AgentState(MessagesState):
    tool_call_count: int


@lru_cache(maxsize=1)
def _get_compiled_graph(
    row_cap: int,
    timeout_seconds: int,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Build the tool loop once for a row cap and timeout."""
    tools: list[BaseTool] = build_tools(
        pool=get_db_pool(),
        row_cap=row_cap,
        timeout_seconds=timeout_seconds,
    )

    llm_with_tools = get_llm().bind_tools(tools)
    tool_node = ToolNode(tools)

    async def call_model(state: AgentState) -> dict:
        raise_if_expired()
        messages = sanitize_messages(state["messages"])  # type: ignore[arg-type]
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + messages
        remaining = remaining_or_none()
        try:
            if remaining is None:
                result = await ainvoke_llm(llm_with_tools, messages)
            else:
                result = await asyncio.wait_for(ainvoke_llm(llm_with_tools, messages), timeout=remaining)
        except TimeoutError as exc:
            raise LLMTimeoutError("LLM request timed out") from exc
        raise_if_expired()
        return {"messages": [result]}

    def increment_tool_count(state: AgentState) -> dict:
        return {"tool_call_count": state.get("tool_call_count", 0) + 1}

    def handle_cap_exceeded(state: AgentState) -> dict:
        return {"messages": [AIMessage(content=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE)]}

    def should_continue(state: AgentState) -> Literal["call_tools", "cap_exceeded"] | str:
        last_message = state["messages"][-1]

        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            tool_call_count = state.get("tool_call_count", 0)
            if tool_call_count >= TOOL_CALL_CAP:
                logger.warning("tool call cap reached (%d), halting", tool_call_count)
                return "cap_exceeded"
            return "call_tools"

        return END

    graph = StateGraph(AgentState)
    graph.add_node("call_model", call_model)
    graph.add_node("call_tools", tool_node)
    graph.add_node("increment_tool_count", increment_tool_count)
    graph.add_node("cap_exceeded", handle_cap_exceeded)

    graph.set_entry_point("call_model")
    graph.add_conditional_edges(
        "call_model",
        should_continue,
        {
            "call_tools": "call_tools",
            "cap_exceeded": "cap_exceeded",
            END: END,
        },
    )
    graph.add_edge("call_tools", "increment_tool_count")
    graph.add_edge("increment_tool_count", "call_model")
    graph.add_edge("cap_exceeded", END)

    return graph.compile()


def build_agent(settings: Settings) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Return the compiled investigation graph."""
    return _get_compiled_graph(
        row_cap=settings.query_row_cap,
        timeout_seconds=settings.query_timeout_seconds,
    )
