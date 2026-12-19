import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from the_last_query.agent.execution_harvest import harvest_executions
from the_last_query.agent.prompts import SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE


def test_harvest_executions_pairs_run_query_tool_calls() -> None:
    messages = [
        HumanMessage(content="How many pending orders?"),
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call-1",
                    "name": "run_query",
                    "args": {"sql": "SELECT count(*) AS total FROM orders"},
                }
            ],
        ),
        ToolMessage(
            tool_call_id="call-1",
            content=json.dumps(
                {
                    "rows": [{"total": 12}],
                    "row_count": 1,
                    "columns": ["total"],
                    "truncated": False,
                    "error": None,
                }
            ),
        ),
        AIMessage(content="There are 12 pending orders."),
    ]

    harvest = harvest_executions(messages)

    assert len(harvest.run_queries) == 1
    assert "SELECT count(*)" in harvest.run_queries[0].sql
    assert harvest.run_queries[0].result["rows"] == [{"total": 12}]
    assert harvest.cap_exceeded is False


def test_harvest_executions_ignores_non_run_query_tools() -> None:
    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "call-2",
                    "name": "get_schema",
                    "args": {"tables": ["orders"]},
                }
            ],
        ),
        ToolMessage(tool_call_id="call-2", content="-- orders"),
    ]

    harvest = harvest_executions(messages)

    assert harvest.run_queries == []
    assert harvest.cap_exceeded is False


def test_harvest_executions_detects_cap_exceeded_message() -> None:
    harvest = harvest_executions([AIMessage(content=SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE)])

    assert harvest.cap_exceeded is True
    assert harvest.run_queries == []


def test_harvest_executions_ignores_earlier_turns() -> None:
    messages = [
        HumanMessage(content="How many pending orders?"),
        AIMessage(
            content="",
            tool_calls=[{"id": "call-1", "name": "run_query", "args": {"sql": "SELECT count(*) AS total FROM orders"}}],
        ),
        ToolMessage(
            tool_call_id="call-1",
            content=json.dumps({"rows": [{"total": 12}], "row_count": 1, "columns": ["total"], "error": None}),
        ),
        AIMessage(content="There are 12 pending orders."),
        HumanMessage(content="What is the status of order id 1?"),
        AIMessage(content="I did not run a query."),
    ]

    harvest = harvest_executions(messages)

    assert harvest.run_queries == []
