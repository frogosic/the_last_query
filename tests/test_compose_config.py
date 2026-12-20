import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _rendered_compose() -> dict[str, object]:
    env = os.environ.copy()
    env.update(
        {
            "DATABASE_URL": "postgresql://readonly:readonly@host.docker.internal:5432/investigation",
            "ANTHROPIC_API_KEY": "",
            "OPENAI_API_KEY": "",
            "API_TOKEN": "",
        }
    )
    completed = subprocess.run(
        ["docker", "compose", "config", "--format", "json"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    rendered = json.loads(completed.stdout)
    assert isinstance(rendered, dict)
    return rendered


def test_compose_binds_local_ports_and_passes_question_budgets() -> None:
    rendered = _rendered_compose()
    services = rendered["services"]
    assert isinstance(services, dict)

    app = services["app"]
    app_db = services["app-db"]
    assert isinstance(app, dict)
    assert isinstance(app_db, dict)

    app_ports = app["ports"]
    db_ports = app_db["ports"]
    assert isinstance(app_ports, list)
    assert isinstance(db_ports, list)
    assert app_ports[0]["host_ip"] == "127.0.0.1"
    assert str(app_ports[0]["published"]) == "8000"
    assert db_ports[0]["host_ip"] == "127.0.0.1"
    assert str(db_ports[0]["published"]) == "5433"

    environment = app["environment"]
    assert isinstance(environment, dict)
    assert environment["QUESTION_TIMEOUT_SECONDS"] == "240"
    assert environment["QUESTION_RECORD_RESERVE_SECONDS"] == "5"
    assert environment["CONVERSATION_MAX_CALLS_PER_MINUTE"] == "60"
    assert environment["CONVERSATION_MAX_CALLS_PER_DAY"] == "1000"
    assert environment["CONVERSATION_MAX_OPEN"] == "100"
    assert environment["CONVERSATION_MAX_TURNS"] == "200"
