# Contributing

## Setup

```bash
uv sync --all-groups
```

Use the example allowlist and placeholder model ids. Do not commit `.env`, a real `DATABASE_URL`, provider keys, or a private table policy.

## Checks

Run these before you open a pull request:

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
uv run pytest
```

PostgreSQL integration tests need a disposable database in `INTEGRATION_ADMIN_URL`. They create a read-only role and synthetic `orders` and `shipments` tables. App-store tests create a separate disposable database from `APP_INTEGRATION_ADMIN_URL` or the same admin URL.

## Pull requests

- Keep each change small and reviewable.
- Add or update tests for guardrail, validator, and query-tool behavior.
- Do not add live model calls to the required test suite.
- Describe behavioral or security changes in `CHANGELOG.md`.

`main` accepts squash merges only.
