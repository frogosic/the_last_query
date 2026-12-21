# Changelog

## Unreleased

- Add PyPI package metadata and a trusted-publishing workflow.
- Allow the publish workflow to be started manually when a release is already published.
- Pin the PyPI publish action to a commit SHA that has a published container image.

## 0.2.0

- Keep structured result values exact. Zero-padded text and decimal strings are no longer coerced in `include_data` rows. `schema_version` stays `2.0`.
- Skip duplicate-row observations when a cell cannot be hashed, including array values.
- Hide model-written row tables unless `include_data=true`. Default JSON, Markdown, and the stored answer use a narrative or bounded summary.
- Render fallback Markdown with the same exact values as the structured JSON rows.
- Add `analysis_status` so a successful HTTP response can still report `complete`, `partial`, `blocked`, or `error`.
- Finish a reserved turn against the reserved conversation id. Deleting that conversation no longer recreates it.
- Count the finalized misuse signal before locking the caller, including the reserved `prepare` and `record` path.
- Rebuild follow-up context from approved live turns instead of process memory. Deletion, idle expiry, and session-label reuse start fresh.
- Enforce one whole-question deadline across validation, history, model rounds, and tools, while reserving time to record the outcome. A history read that exceeds the remaining work budget is cancelled and returns `504`.
- Require the app database and model registry at startup. Compose waits for the app database to become healthy.
- Bind Compose API and app-database ports to loopback, and pass through the question budget settings.
- Map provider timeouts to `504`, other provider failures to `502`, history-store failures to `503`, and unexpected errors to a generic `500` in both input validation and agent execution.
- Remove unused `DB_SCHEMA_ALLOWLIST` and the unused input-guard and fallback helpers.
- Revise the input-guard prompt so a bounded ID or quoted-name lookup is allowed, including a long numeric identifier.
- Allow a bounded ID or quoted-name lookup only when the guard model rejects it as vague. Unclassified or unparseable verdicts stay rejected.
- Let the input guard use approved prior questions so a follow-up can refer to the same record.
- Raise the local conversation and rate-limit defaults, and allow overriding them from the environment.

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
