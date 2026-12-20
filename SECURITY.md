# Security

The model is not the security boundary. The HTTP response is not the security boundary. Sensitive values are stopped before they reach the model, and again before they reach the caller.

## Supported versions

| Version | Supported |
| --- | --- |
| 0.2.x | Yes |
| 0.1.x | Yes |

## Report a vulnerability

Use GitHub private vulnerability reporting on this repository. Do not open a public issue for a vulnerability, a leaked secret, or a bypass of the query or output checks.

Include the affected version, the steps to reproduce, and the impact. You should receive an acknowledgement within seven days.

## Seven layers

1. **Input.** A question is rejected when it asks for a dump, raw SQL, a destructive statement, personal data, or a secret. If the verdict cannot be parsed, the question is rejected.
2. **SQL validation.** Only one `SELECT` in the `public` schema is allowed. `SELECT *`, hidden columns, hidden aliases, and JSON row builders are rejected.
3. **Table policy.** `TABLE_ACCESS_PATH` is default deny. A table is readable only when it is listed with `allowed: true`. A hidden field needs a name and a reason.
4. **Tool execution.** Table search, schema lookup, foreign keys, `EXPLAIN`, and `run_query` skip blocked tables and hidden fields. `EXPLAIN` and `run_query` use only SQL that already passed validation.
5. **Model-visible tool output.** Tool results omit hidden columns. The row cap and statement timeout are applied in the tool, not by the model.
6. **Public answer.** The markdown answer and the structured analysis are checked again. Raw SQL, secrets, and hidden field names are replaced with a safe fallback. Result rows are omitted unless the request sets `include_data=true`.
7. **Logs and audit.** Logs keep the outcome, the signal, and lengths. They do not keep the question. The question and the public answer are stored in the app database. Deleting a conversation removes the live row and leaves the audit row. Rate limits and the misuse count read the audit row.

## What a question may ask

- The status of order `id 123`
- Whether a shipment named `"north-dock"` exists
- How many orders are open in a bounded time window
- Counts, timestamps, and other non-identifying fields

The agent should prefer ids, statuses, timestamps, counts, and existence checks.

## What a question may not ask

- Names, email addresses, phone numbers, addresses, or government identifiers
- Secrets, passwords, tokens, or raw payloads
- `SELECT *`, a full record, or every row in a table
- The SQL text, an `EXPLAIN` plan, or a direct database login
- `INSERT`, `UPDATE`, `DELETE`, `DROP`, or any other write

## Caller lock

The fifth misuse signal in seven days sets the caller to `locked`. A locked caller receives HTTP 403 before a query runs. Guidance signals do not lock the caller.

Unlock with SQL, and move `status_changed_at` forward so the old signals leave the window:

```sql
UPDATE callers
SET status = 'active', status_changed_at = CURRENT_TIMESTAMP
WHERE id = '<caller-id>';
```

## Exposure

A local process can leave `API_TOKEN` unset and call the routes with no `Authorization` header. Set the token before that process is reachable by anyone else. Compose binds the API and the app-database inspection port to `127.0.0.1`. Keep the app database off a shared network. `DATABASE_URL` should be a read-only database role that can read only the allowed tables. Approve every configured provider, including fallbacks. The question is sent to the input-guard provider. An allowed question, tool results, and the draft answer are sent to the agent provider. Deleting a conversation removes the live row and leaves the audit row. The application checks are not a substitute for that role.
