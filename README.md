# the_last_query

A read-only SQL investigation agent. A model decides which questions to ask. Deterministic checks decide what SQL may run and what text may leave the process.

## What it does

You ask a bounded question. The agent may look up allowed tables, read their columns and foreign keys, explain a query, and run a single `SELECT`. The public answer is markdown. Result rows are returned only when you ask for them.

The model is not the security boundary. SQL is checked before it runs. Hidden fields and raw SQL are removed from the answer.

## Architecture

1. The input guard rejects unbounded dumps, raw SQL, writes, personal data, and secrets. A lookup of one record by ID or quoted name is allowed, even if the guard model calls that lookup vague. A follow-up may refer to the record identified in an earlier approved question on the same session.
2. The model may call table search, schema lookup, foreign keys, `EXPLAIN`, and `run_query`.
3. Table search matches allowed table names and visible column names. Hidden columns are ignored.
4. The SQL validator allows one read-only `SELECT` in `public` against the allowlist.
5. Query tools apply the row cap and statement timeout.
6. The output guard removes raw SQL, hidden fields, and policy-bypass suggestions from the public answer.
7. Conversations, audit rows, and the caller lock live in a separate app database.

## Requirements

- Python 3.14
- [uv](https://docs.astral.sh/uv/)
- Two Postgres databases, or two roles on one server

`DATABASE_URL` is the database under investigation. Give that login read-only rights. The agent still refuses writes, but the database role should refuse them too.

`APP_DATABASE_URL` stores conversations, audit rows, and the caller lock. It is separate from the database being investigated.

## Configuration

| Variable | Purpose |
| --- | --- |
| `DATABASE_URL` | Read-only login for the database under investigation. |
| `APP_DATABASE_URL` | Login for conversations, audit rows, and the caller lock. |
| `TABLE_ACCESS_PATH` | YAML allowlist. Unlisted tables are denied. |
| `MODELS_PATH` | Model registry and fallback chain. |
| `QUERY_ROW_CAP` | Maximum rows returned by one query. Default `500`. |
| `QUERY_TIMEOUT_SECONDS` | Statement timeout. Default `120`. |
| `QUESTION_TIMEOUT_SECONDS` | Whole-question budget. Default `240`. |
| `QUESTION_RECORD_RESERVE_SECONDS` | Time kept back to record the outcome. Default `5`. |
| `CONVERSATION_MAX_CALLS_PER_MINUTE` | Call cap per minute. Default `60`. |
| `CONVERSATION_MAX_CALLS_PER_DAY` | Call cap per day. Default `1000`. |
| `CONVERSATION_MAX_OPEN` | Open conversations. Default `100`. |
| `CONVERSATION_MAX_TURNS` | Turns in one conversation. Default `200`. |
| `API_TOKEN` | Optional bearer token for every route. |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | Required only when that provider is called. |
| `OLLAMA_BASE_URL` | Local Ollama endpoint. Default `http://localhost:11434`. |

Copy `examples/.env.example` and edit it before starting the app.

## Setup

Install the package from PyPI, or work from a git checkout:

```bash
pip install the-last-query
```

```bash
uv add the-last-query
```

From a checkout:

```bash
uv sync --all-groups
cp examples/.env.example .env
psql "$APP_DATABASE_URL" -f migrations/001_init.sql
```

The migration and example files live in the repository. A PyPI install provides the Python package; keep using the checkout for `migrations/` and `examples/`.

Replace the placeholder model ids in `examples/models.yml`. The `balanced` alias needs a primary model and two fallbacks. Each fallback must use a different vendor from the primary and from each other. Supported providers are `anthropic`, `openai`, and `ollama`. Set the API key for each hosted provider you list. `SQL_AGENT__MODEL` may name another registered alias. A raw model id is rejected.

`examples/table_access.yaml` is a sample allowlist. Unlisted tables are denied. A hidden field needs a non-empty `field` and `reason`. Point `TABLE_ACCESS_PATH` at the file for your schema.

`CALLER_ID` is the single operator. Startup inserts that caller when the row is missing.

Startup also loads `TABLE_ACCESS_PATH` and `MODELS_PATH`, opens `DATABASE_URL` and `APP_DATABASE_URL`, and checks that the app database has been migrated. The process exits if any of those checks fail. It does not call a model provider at startup.

Start the app:

```bash
uv run uvicorn the_last_query.main:app --reload
```

## Docker

Compose starts the app database, applies `migrations/001_init.sql` on the first start, and runs the server. The database under investigation stays outside Compose.

If that database is on this machine, point `DATABASE_URL` at `host.docker.internal` instead of `localhost`. Set the API key for each hosted provider listed in `examples/models.yml`. The default Compose file uses `examples/table_access.yaml`. To run with another allowlist, copy those overrides into `docker-compose.yml` before you start the app.

```bash
export DATABASE_URL=postgresql://readonly:readonly@host.docker.internal:5432/app
export ANTHROPIC_API_KEY=...
docker compose up --build
```

The API is then at `http://127.0.0.1:8000`. Compose binds that port and the app-database inspection port `5433` to loopback only. `QUESTION_TIMEOUT_SECONDS` and `QUESTION_RECORD_RESERVE_SECONDS` default to `240` and `5`. A later `docker compose up` does not re-run the migration, because the database volume already exists.

## Authentication

A local process does not need an HTTP credential. Set `DATABASE_URL` for the database under investigation and `APP_DATABASE_URL` for stored conversations, then call the routes with no `Authorization` header.

`API_TOKEN` is optional. Leave it unset only while the process is not reachable by anyone else. When it is set, every route requires `Authorization: Bearer <token>`. A missing or wrong token is HTTP 401.

The database login is the user in those URLs. Use a read-only role for `DATABASE_URL`.

## Safe deployment

Local use keeps `API_TOKEN` unset and binds the process to this machine. Shared use is a different boundary.

- Give `DATABASE_URL` a role that can `SELECT` only the allowed tables. Confirm that role cannot write and cannot read unlisted tables.
- Keep `APP_DATABASE_URL` on a separate database or role from the investigation data. Do not publish the app database on a shared network.
- Set `API_TOKEN` before the process is reachable by anyone else. Every route then requires `Authorization: Bearer <token>`.
- Approve every provider in `MODELS_PATH`, including fallbacks. The question goes to the input-guard model. Allowed questions, tool results, and the draft answer go to the agent model. The public answer and the question are stored in the app database.
- Keep the allowlist outside the image and review hidden fields before exposing a new table.
- Do not put provider keys, database passwords, or a real allowlist in the repository.
- Deleting a conversation removes the live row. Audit rows stay, and rate limits still count them. Live conversations idle for 14 days are deleted for an active caller. This release does not change those retention periods.

Application checks are not a substitute for database permissions.

## Limitations

- The agent answers one bounded question at a time. It does not run writes, dumps, or raw SQL.
- Follow-up context comes from approved live turns on the internal conversation id. At most 8 turns and 8000 characters are sent to the agent. The input guard sees the earlier approved questions from that same session. Tool messages stay on the current turn. Audit rows are not model context. Deletion, idle expiry, and session-label reuse start fresh.
- One question has a whole-question deadline. A model call that finishes after that budget is discarded. Some providers may keep working after the wait is cancelled.
- Only tables listed with `allowed: true` are readable.
- Hidden fields are omitted even when a query asks for them, including whole-row references.
- Result rows are omitted unless the request sets `include_data=true`. Without that flag, the answer is a summary or a bounded fallback, not a generated row table. The markdown route stays narrative-only.
- A successful HTTP response keeps `status: success`. `analysis_status` is `complete`, `partial`, `blocked`, or `error`.
- Structured rows keep the database value and type. Text such as `00042` stays text. Decimal values stay exact strings. Display formatting is not applied to `data`.
- The public answer can still be wrong. Check important results against the returned rows.
- Live model quality depends on the configured providers. The repository tests do not call paid models.

## Routes

| Method | Path | Result |
| --- | --- | --- |
| `POST` | `/api/v1/query` | JSON answer. `include_data=true` adds result rows with the original values. `schema_version` stays `2.0`. |
| `POST` | `/api/v1/query/markdown` | Markdown answer only. |
| `GET` | `/api/v1/conversations` | This caller's conversations. |
| `GET` | `/api/v1/conversations/{id}` | One conversation and its turns. |
| `PATCH` | `/api/v1/conversations/{id}` | Replace the title. |
| `DELETE` | `/api/v1/conversations/{id}` | Remove the live conversation. Audit rows stay. |

Status codes: `400` rejected input, `401` missing or wrong token, `403` locked caller, `404` unknown conversation, `429` rate or size cap, `500` unexpected failure, `502` model failure, `503` store failure, `504` model timeout. Input validation and agent execution use the same mapping. A history-store failure returns `503`.

A question is stored in the app database with its public answer. Logs keep the outcome, the signal, and lengths. They do not keep the question text.

## Limits

Defaults live in `src/the_last_query/conversations/limits.py`. Override them with the conversation environment variables above.

- 60 calls a minute and 1000 a day, counted from the audit table
- 200 turns in one conversation and 100 open conversations
- Live conversations idle for 14 days are deleted for an active caller
- A reserved turn still unfinished after 10 minutes is closed as `agent_error` on the next call. The audit row stays. A completed turn is not overwritten.
- The fifth misuse signal in seven days sets the caller to `locked`

Guidance, such as a vague question, does not count as misuse. Deleting a conversation does not reset the caps.

Unlock is a SQL update. Set `status_changed_at` as well, or the previous misuse signals still fall inside the window:

```sql
UPDATE callers
SET status = 'active', status_changed_at = CURRENT_TIMESTAMP
WHERE id = '00000000-0000-4000-8000-000000000001';
```

## Tests

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uv run pytest
```

PostgreSQL integration tests run when `INTEGRATION_ADMIN_URL` points at a disposable investigation database. App-store tests use `APP_INTEGRATION_ADMIN_URL` when it is set, otherwise the same admin URL, and create a separate disposable database.
