from http.client import HTTPConnection
import json
from pathlib import Path
from threading import Thread

import pytest

from veda.api import create_server
from veda.config import VedaConfig


@pytest.fixture
def api_server(tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda-api-test"\ndescription="API test"\n',
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("TOKEN=must-not-leak", encoding="utf-8")
    config = VedaConfig(workspace=tmp_path, approve_write=True)
    server = create_server(config, port=0)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield host, port, tmp_path
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def post_json(
    host: str,
    port: int,
    body: dict[str, object],
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, object]]:
    connection = HTTPConnection(host, port, timeout=5)
    connection.request(
        "POST",
        "/api/tasks",
        body=json.dumps(body),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    response = connection.getresponse()
    status = response.status
    payload = json.loads(response.read())
    connection.close()
    return status, payload


def test_health_reports_runtime_and_write_policy(api_server) -> None:
    host, port, _ = api_server
    connection = HTTPConnection(host, port, timeout=5)

    connection.request("GET", "/api/health")
    response = connection.getresponse()
    payload = json.loads(response.read())
    connection.close()

    assert response.status == 200
    assert payload == {
        "status": "ok",
        "runtime": "v1",
        "write_approval_enabled": True,
    }


def test_api_runs_real_v1_task_and_returns_verified_result(api_server) -> None:
    host, port, workspace = api_server

    status, payload = post_json(
        host,
        port,
        {"objective": "Inspect workspace and create a project-summary report"},
    )

    assert status == 200
    result = payload["result"]
    assert result["status"] == "completed"
    assert result["verifier"]["success"] is True
    assert [step["status"] for step in result["plan"]["steps"]] == [
        "succeeded",
        "succeeded",
        "succeeded",
    ]
    assert [item["tool"] for item in result["observations"]] == [
        "list_files",
        "read_text",
        "create_report",
    ]
    assert (workspace / "PROJECT_SUMMARY.md").is_file()
    assert "must-not-leak" not in json.dumps(payload)


def test_api_preserves_write_approval_requirement(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda-api-test"\n',
        encoding="utf-8",
    )
    server = create_server(
        VedaConfig(workspace=tmp_path, approve_write=False),
        port=0,
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        status, payload = post_json(
            host,
            port,
            {"objective": "Inspect workspace and create a project-summary report"},
        )
    finally:
        server.shutdown()
        thread.join()
        server.server_close()

    result = payload["result"]
    assert status == 200
    assert result["status"] == "denied"
    assert result["observations"][-1]["error"] == (
        "permission denied: require_approval"
    )
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()


def test_api_rejects_client_permission_overrides(api_server) -> None:
    host, port, workspace = api_server

    status, payload = post_json(
        host,
        port,
        {
            "objective": "Inspect workspace and create a project-summary report",
            "approve_write": False,
            "workspace": str(workspace.parent),
        },
    )

    assert status == 400
    assert payload["error"] == "request must contain only a string objective"


def test_api_rejects_non_local_browser_origins(api_server) -> None:
    host, port, workspace = api_server

    status, payload = post_json(
        host,
        port,
        {"objective": "Inspect workspace and create a project-summary report"},
        headers={"Origin": "https://untrusted.example"},
    )

    assert status == 403
    assert payload["error"] == "local requests only"
    assert not (workspace / "PROJECT_SUMMARY.md").exists()
