# Changelog

## 0.1.1

- Reject whole-row references that can leak hidden fields.
- Reject `set_config` and JSON aggregate functions that serialize a row.
- Run query tools in a read-only transaction.
- Check every question with the input guard, including quoted-name and id lookups.
- Harvest query results from the current turn only.
- Allow ordinary answers that contain words such as update, call, or do.
- Allow `UNION` and qualified columns from CTEs and subqueries.
- Allow SQL keywords inside string literals.
- Run the input guard off the event loop.
- Shorten the agent system prompt and remove duplicated rules.

## 0.1.0

Initial public release of the read-only SQL investigation agent.

- Fail-closed input guard, SQL validator, table allowlist, and output guard.
- Query tools with a row cap and statement timeout.
- Conversation store, rate limits, and a local caller lock.
- HTTP routes for query, markdown, and conversations.
- Startup checks for the allowlist and the investigation database.
- Table search matches allowed table names and visible column names.
