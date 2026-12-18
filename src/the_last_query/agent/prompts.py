"""User-facing message constants for the SQL agent."""

SQL_AGENT_TOOL_CAP_EXCEEDED_MESSAGE = (
    "I was exploring multiple tables but couldn't find a clean path "
    "without running too many queries. Please narrow the request to one "
    "specific target using an ID, status, or bounded time window."
)
