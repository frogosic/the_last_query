# Changelog

## 0.1.0

Initial public release of the read-only SQL investigation agent.

- Fail-closed input guard, SQL validator, table allowlist, and output guard.
- Query tools with a row cap and statement timeout.
- Conversation store, rate limits, and a local caller lock.
- HTTP routes for query, markdown, and conversations.
- Startup checks for the allowlist and the investigation database.
- Table search matches allowed table names and visible column names.
