import logging
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig

from the_last_query.agent.analysis_builder import build_sql_analysis, resolve_public_answer
from the_last_query.agent.analysis_schemas import SqlAnalysisPayload
from the_last_query.agent.execution_harvest import harvest_executions
from the_last_query.agent.graph import AgentState, build_agent
from the_last_query.agent.output_guard import SAFE_FALLBACK_ANSWER, validate_analysis_payload, validate_final_answer
from the_last_query.config import Settings
from the_last_query.db.pool import init_db_pool
from the_last_query.log_text import sanitize_for_log

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SQLAgentResult:
    answer: str
    analysis: SqlAnalysisPayload
    output_replaced: bool = False


class SQLAgentServiceError(RuntimeError):
    pass


class SQLAgentNoResponseError(SQLAgentServiceError):
    pass


class SQLAgentInvalidResponseError(SQLAgentServiceError):
    pass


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


async def run_agent_query(
    question: str,
    session_id: str,
    settings: Settings,
    *,
    include_data: bool = False,
    history: list[BaseMessage] | None = None,
) -> SQLAgentResult:
    """Run one question through the tool loop and return the public answer."""
    await init_db_pool()
    agent = build_agent(settings)
    prior = list(history or [])
    prompt_messages = [*prior, HumanMessage(content=question)]
    initial_state: AgentState = {"messages": prompt_messages, "tool_call_count": 0}  # type: ignore[typeddict-item]
    config: RunnableConfig = {"recursion_limit": 50}
    result = await agent.ainvoke(initial_state, config=config)

    result_messages = result.get("messages") if isinstance(result, dict) else None
    if not isinstance(result_messages, list) or not result_messages:
        logger.error("agent returned no messages for session_id=%s", sanitize_for_log(session_id))
        raise SQLAgentNoResponseError("No response from agent")

    last_message = result_messages[-1]
    if not isinstance(last_message, AIMessage):
        logger.error("last agent message is not AIMessage for session_id=%s", sanitize_for_log(session_id))
        raise SQLAgentInvalidResponseError("Invalid response from agent")

    answer = _content_to_text(last_message.content)
    guarded = validate_final_answer(answer)
    if not guarded.allowed:
        logger.warning(
            "final answer blocked by output guard: session_id=%s reason=%s",
            sanitize_for_log(session_id),
            guarded.reason,
        )

    analysis = build_sql_analysis(
        question=question,
        harvest=harvest_executions(result_messages),
        guarded_answer=guarded.answer,
        guard_result=guarded,
    )
    analysis_guard = validate_analysis_payload(analysis)
    if not analysis_guard.allowed:
        logger.warning(
            "structured analysis blocked by output guard: session_id=%s reason=%s",
            sanitize_for_log(session_id),
            analysis_guard.reason,
        )
    analysis = analysis_guard.analysis
    if analysis_guard.allowed:
        answer = resolve_public_answer(
            guarded_answer=guarded.answer,
            guard_result=guarded,
            result_sets=analysis.result_sets,
            original_answer=answer,
            include_data=include_data,
        )
    else:
        answer = SAFE_FALLBACK_ANSWER

    return SQLAgentResult(
        answer=answer,
        analysis=analysis,
        output_replaced=not guarded.allowed or not analysis_guard.allowed,
    )
