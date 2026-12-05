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
    LLMResponseError,
    LLMRateLimitError,
    LLMResponse,
    LLMTimeoutError,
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


class _FakeConversationProvider:
    provider_name = "fake"
    model_id = "fake-model"

    def __init__(self) -> None:
        self.calls: list[list[LLMMessage]] = []
        self.failure: Exception | None = None

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        response_format=None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        if self.failure is not None:
            raise self.failure
        return LLMResponse(
            content=f"Reply {len(self.calls)}",
            model=self.model_id,
            provider=self.provider_name,
        )


@pytest.fixture
def conversation_api_server(tmp_path: Path):
    provider = _FakeConversationProvider()
    config = VedaConfig(workspace=tmp_path, approve_write=True)
    server = create_server(
        config, port=0, conversation_provider=provider
    )
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield host, port, provider, tmp_path
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def post_json(
    host: str,
    port: int,
    body: dict[str, object],
    headers: dict[str, str] | None = None,
    path: str = "/api/tasks",
) -> tuple[int, dict[str, object]]:
    connection = HTTPConnection(host, port, timeout=5)
    connection.request(
        "POST",
        path,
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
    assert payload["task_id"] == result["task_id"]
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


def test_conversation_endpoint_keeps_turns_and_sessions_isolated(
    conversation_api_server,
) -> None:
    host, port, provider, _ = conversation_api_server

    first_status, first = post_json(
        host, port, {"session_id": "alpha", "message": "Hello"},
        path="/api/conversations",
    )
    second_status, second = post_json(
        host, port, {"session_id": "alpha", "message": "Follow up"},
        path="/api/conversations",
    )
    isolated_status, isolated = post_json(
        host, port, {"session_id": "beta", "message": "Start separately"},
        path="/api/conversations",
    )

    assert (first_status, second_status, isolated_status) == (200, 200, 200)
    assert first["response"] == "Reply 1"
    assert second["response"] == "Reply 2"
    assert isolated["response"] == "Reply 3"
    assert [message.content for message in provider.calls[1]] == [
        provider.calls[0][0].content,
        "Hello",
        "Reply 1",
        "Follow up",
    ]
    assert [message.content for message in provider.calls[2]] == [
        provider.calls[0][0].content,
        "Start separately",
    ]
    assert first["session_id"] == second["session_id"] == "alpha"
    assert isolated["session_id"] == "beta"


def test_conversation_endpoint_validates_empty_and_oversized_messages(
    conversation_api_server,
) -> None:
    host, port, _, _ = conversation_api_server

    empty_status, empty = post_json(
        host, port, {"session_id": "session", "message": "  "},
        path="/api/conversations",
    )
    oversized_status, oversized = post_json(
        host,
        port,
        {"session_id": "session", "message": "x" * 4001},
        path="/api/conversations",
    )

    assert empty_status == 400
    assert empty["error"] == "message must not be empty"
    assert oversized_status == 413
    assert oversized["error"] == "message exceeds the size limit"


def test_conversation_endpoint_reports_unconfigured_provider(api_server) -> None:
    host, port, _ = api_server

    status, payload = post_json(
        host,
        port,
        {"session_id": "session", "message": "Hello"},
        path="/api/conversations",
    )

    assert status == 503
    assert payload["error"] == "conversation requires an enabled LLM provider"


@pytest.mark.parametrize(
    ("failure", "expected_status", "expected_error"),
    [
        (
            LLMTimeoutError("secret timeout detail"),
            504,
            "conversation provider request timed out",
        ),
        (
            LLMResponseError("secret provider detail"),
            502,
            "conversation provider returned an error",
        ),
    ],
)
def test_conversation_endpoint_reports_provider_errors_safely(
    conversation_api_server,
    failure: Exception,
    expected_status: int,
    expected_error: str,
) -> None:
    host, port, provider, _ = conversation_api_server
    provider.failure = failure

    status, payload = post_json(
        host,
        port,
        {"session_id": "session", "message": "Hello"},
        path="/api/conversations",
    )

    assert status == expected_status
    assert payload["error"] == expected_error
    assert "secret" not in json.dumps(payload)


def test_conversation_endpoint_does_not_run_tasks(
    conversation_api_server, monkeypatch: pytest.MonkeyPatch
) -> None:
    host, port, _, workspace = conversation_api_server
    task_calls: list[str] = []

    def unexpected_task_run(self, description: str):
        task_calls.append(description)
        raise AssertionError("conversation must not invoke the task runtime")

    monkeypatch.setattr("veda.api.AgentRuntime.run", unexpected_task_run)
    status, payload = post_json(
        host,
        port,
        {
            "session_id": "session",
            "message": "Run tools to inspect my workspace",
        },
        path="/api/conversations",
    )

    assert status == 200
    assert payload["response"] == "Reply 1"
    assert task_calls == []
    assert list(workspace.iterdir()) == []
