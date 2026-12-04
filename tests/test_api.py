from http.client import HTTPConnection
import json
from pathlib import Path
from threading import Thread

import pytest

from veda.api import create_server
from veda.config import VedaConfig
from veda.llm import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMMessage,
    LLMRateLimitError,
    LLMResponse,
)
from veda.planner import LLMPlanner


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


def test_api_groq_requires_api_key_at_server_creation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("veda.config.PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    config = VedaConfig(workspace=tmp_path, approve_write=True, provider="groq")
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        create_server(config, port=0)


def test_api_runs_with_llm_planner_and_enforces_security_without_key_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda-groq-api"\ndescription="Groq API test"\n',
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("TOKEN=must-not-leak", encoding="utf-8")
    secret = "gsk_api_secret_must_never_appear"
    monkeypatch.setenv("GROQ_API_KEY", secret)

    class _FakeProvider:
        provider_name = "groq"
        model_id = "llama-3.3-70b-versatile"

        def __init__(self) -> None:
            self.mode = "valid"

        def generate(
            self,
            messages: list[LLMMessage],
            *,
            response_format=None,
            temperature: float = 0.0,
        ) -> LLMResponse:
            if self.mode == "rate_limit":
                raise LLMRateLimitError(f"rate limited ({secret})")
            if self.mode == "auth_error":
                raise LLMAuthenticationError("invalid key")
            if self.mode == "bad_plan":
                return LLMResponse(
                    content=json.dumps(
                        {
                            "decision": "action",
                            "step_name": "Shell",
                            "tool": "run_shell",
                            "arguments": {},
                        }
                    ),
                    model=self.model_id,
                    provider=self.provider_name,
                )
            state = json.loads(messages[1].content)
            obs_count = len(state["observations"])
            decisions = [
                {
                    "decision": "action",
                    "step_name": "List workspace",
                    "tool": "list_files",
                    "arguments": {},
                },
                {
                    "decision": "action",
                    "step_name": "Read metadata",
                    "tool": "read_text",
                    "arguments": {"path": "pyproject.toml"},
                },
                {
                    "decision": "action",
                    "step_name": "Create report",
                    "tool": "create_report",
                    "arguments": {},
                },
                {
                    "decision": "complete",
                    "reason": "Report created and verified.",
                },
            ]
            return LLMResponse(
                content=json.dumps(decisions[obs_count]),
                model=self.model_id,
                provider=self.provider_name,
            )

    provider = _FakeProvider()
    config = VedaConfig(workspace=tmp_path, approve_write=True, provider="groq")
    server = create_server(config, port=0, planner=LLMPlanner(provider))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        status, payload = post_json(
            host,
            port,
            {"objective": "Inspect workspace and create a project summary"},
        )
        assert status == 200
        assert payload["result"]["status"] == "completed"
        assert (tmp_path / "PROJECT_SUMMARY.md").is_file()
        assert secret not in json.dumps(payload)
        assert "must-not-leak" not in json.dumps(payload)

        provider.mode = "bad_plan"
        status_bad, payload_bad = post_json(
            host, port, {"objective": "Run a shell command"}
        )
        assert status_bad == 200
        assert payload_bad["result"]["status"] == "failed"
        assert "invalid model action" in payload_bad["result"]["error"]

        provider.mode = "rate_limit"
        status_rl, payload_rl = post_json(
            host, port, {"objective": "Summarize"}
        )
        assert status_rl == 200
        assert payload_rl["result"]["status"] == "failed"
        assert "LLMRateLimitError" in payload_rl["result"]["error"]
        assert secret not in json.dumps(payload_rl)

        provider.mode = "auth_error"
        status_auth, payload_auth = post_json(
            host, port, {"objective": "Summarize"}
        )
        assert status_auth == 200
        assert payload_auth["result"]["status"] == "failed"
        assert "LLMAuthenticationError" in payload_auth["result"]["error"]
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
