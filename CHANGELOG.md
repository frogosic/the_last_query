# Changelog

## Unreleased

### 0.2.0

- Hide model-written row tables unless `include_data=true`. Default JSON, Markdown, and the stored answer use a narrative or bounded summary.
- Render fallback Markdown with the same exact values as the structured JSON rows.
- Enforce one whole-question deadline across validation, history, model rounds, and tools, while reserving time to record the outcome.
- Count the finalized misuse signal before locking the caller, including the reserved `prepare` and `record` path.
- Bind Compose API and app-database ports to loopback, and pass through the question budget settings.
- Map provider timeouts to `504`, other provider failures to `502`, history-store failures to `503`, and unexpected errors to a generic `500` in both input validation and agent execution.
- Rebuild follow-up context from approved live turns instead of process memory. Deletion, idle expiry, and session-label reuse start fresh.
- Enforce a whole-question deadline across validation, fallback, model rounds, and tool work.
- Require the app database and model registry at startup. Compose waits for the app database to become healthy.
- Remove unused `DB_SCHEMA_ALLOWLIST` and the unused input-guard and fallback helpers.

### 0.1.2

- Keep structured result values exact. Zero-padded text and decimal strings are no longer coerced in `include_data` rows. `schema_version` stays `2.0`.
- Skip duplicate-row observations when a cell cannot be hashed, including array values.
- Finish a reserved turn against the reserved conversation id. Deleting that conversation no longer recreates it.
- Map input-validation timeouts and provider failures to the same `504` and `502` responses as agent execution. Unexpected failures return a generic `500`.
- Add `analysis_status` and keep row tables out of the public answer unless `include_data=true`.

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
