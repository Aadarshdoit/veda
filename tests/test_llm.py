import io
import json
from pathlib import Path
from typing import Any
import urllib.error

import pytest

from veda.cli import cli_main
from veda.config import VedaConfig
from veda.llm import (
    DEFAULT_GROQ_BASE_URL,
    DEFAULT_GROQ_MODEL,
    DEFAULT_LLM_TIMEOUT,
    GroqLLMProvider,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMMessage,
    LLMNetworkError,
    LLMProviderError,
    LLMRateLimitError,
    LLMResponseError,
    LLMTimeoutError,
    create_llm_provider,
)
from veda.models import TaskStatus
from veda.planner import LLMPlanner, PlanValidationError, create_planner
from veda.runtime import AgentRuntime


class _FakeHTTPResponse:
    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            return self._payload
        return self._payload[:size]

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _groq_chat_payload(content: str, model: str = DEFAULT_GROQ_MODEL) -> bytes:
    return json.dumps(
        {
            "id": "chatcmpl-test",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content,
                    },
                }
            ],
        }
    ).encode("utf-8")


def test_groq_provider_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        GroqLLMProvider()

    monkeypatch.setenv("GROQ_API_KEY", "   ")
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        create_llm_provider("groq")


def test_groq_provider_rejects_invalid_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_secret_123")
    with pytest.raises(LLMConfigurationError, match="model"):
        GroqLLMProvider(model="   ")
    with pytest.raises(LLMConfigurationError, match="timeout"):
        GroqLLMProvider(timeout=0)
    with pytest.raises(LLMConfigurationError, match="timeout"):
        GroqLLMProvider(timeout=True)  # type: ignore[arg-type]
    with pytest.raises(LLMConfigurationError, match="unsupported LLM provider"):
        create_llm_provider("unknown")


def test_groq_provider_successful_request_and_key_not_in_repr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "gsk_test_secret_value_should_not_appear"
    monkeypatch.setenv("GROQ_API_KEY", secret)
    captured: dict[str, Any] = {}

    def fake_opener(request, timeout: float):
        captured["url"] = request.full_url
        captured["timeout"] = timeout
        captured["headers"] = {
            k.lower(): v for k, v in request.header_items()
        }
        captured["body"] = json.loads(request.data.decode("utf-8"))
        return _FakeHTTPResponse(
            _groq_chat_payload(
                '{"supported": true, "steps": []}',
                model="llama-3.1-8b-instant",
            )
        )

    provider = GroqLLMProvider(
        model="llama-3.1-8b-instant",
        timeout=12.5,
        opener=fake_opener,
    )
    assert secret not in repr(provider)

    response = provider.generate(
        [
            LLMMessage(role="system", content="Return JSON."),
            LLMMessage(role="user", content="Plan task"),
        ],
        response_format={"type": "json_object"},
        temperature=0.0,
    )

    assert captured["url"] == DEFAULT_GROQ_BASE_URL
    assert captured["timeout"] == 12.5
    assert captured["headers"]["authorization"] == f"Bearer {secret}"
    assert captured["headers"]["content-type"] == "application/json"
    assert captured["body"]["model"] == "llama-3.1-8b-instant"
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert response.provider == "groq"
    assert response.model == "llama-3.1-8b-instant"
    assert response.content == '{"supported": true, "steps": []}'


@pytest.mark.parametrize(
    ("status_code", "expected_exc"),
    [
        (401, LLMAuthenticationError),
        (403, LLMAuthenticationError),
        (429, LLMRateLimitError),
        (500, LLMProviderError),
        (503, LLMProviderError),
    ],
)
def test_groq_provider_maps_http_errors_without_leaking_key(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    expected_exc: type[Exception],
) -> None:
    secret = "gsk_super_secret_key"
    monkeypatch.setenv("GROQ_API_KEY", secret)

    def failing_opener(request, timeout: float):
        raise urllib.error.HTTPError(
            url=DEFAULT_GROQ_BASE_URL,
            code=status_code,
            msg="error",
            hdrs=None,  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error": {"message": "provider rejected request"}}'),
        )

    provider = GroqLLMProvider(opener=failing_opener)
    with pytest.raises(expected_exc) as exc_info:
        provider.generate([LLMMessage(role="user", content="Plan")])

    assert secret not in str(exc_info.value)


def test_groq_provider_maps_network_and_timeout_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")

    def timeout_opener(request, timeout: float):
        raise TimeoutError("timed out")

    provider = GroqLLMProvider(opener=timeout_opener)
    with pytest.raises(LLMTimeoutError, match="TimeoutError"):
        provider.generate([LLMMessage(role="user", content="Plan")])

    def wrapped_timeout_opener(request, timeout: float):
        raise urllib.error.URLError(TimeoutError("timed out"))

    wrapped_provider = GroqLLMProvider(opener=wrapped_timeout_opener)
    with pytest.raises(LLMTimeoutError, match="TimeoutError"):
        wrapped_provider.generate([LLMMessage(role="user", content="Plan")])

    def url_error_opener(request, timeout: float):
        raise urllib.error.URLError("dns lookup failed")

    provider2 = GroqLLMProvider(opener=url_error_opener)
    with pytest.raises(LLMNetworkError, match="URLError"):
        provider2.generate([LLMMessage(role="user", content="Plan")])


@pytest.mark.parametrize(
    "raw_body",
    [
        b"not json",
        b"[]",
        b"{}",
        b'{"choices": []}',
        b'{"choices": [{"message": {}}]}',
        b'{"choices": [{"message": {"content": "   "}}]}',
    ],
)
def test_groq_provider_rejects_malformed_http_payloads(
    monkeypatch: pytest.MonkeyPatch, raw_body: bytes
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")

    def bad_opener(request, timeout: float):
        return _FakeHTTPResponse(raw_body)

    provider = GroqLLMProvider(opener=bad_opener)
    with pytest.raises(LLMResponseError):
        provider.generate([LLMMessage(role="user", content="Plan")])


def test_llm_planner_with_mocked_groq_and_security_enforcement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_secret")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="vedallm"\ndescription="Groq test"\n'
        'requires-python=">=3.11,<4"\n',
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("SECRET=must-never-leak", encoding="utf-8")

    decisions = [
        {
            "decision": "action",
            "step_name": "List workspace files",
            "tool": "list_files",
            "arguments": {"max_entries": 50, "max_depth": 2},
        },
        {
            "decision": "action",
            "step_name": "Read project metadata",
            "tool": "read_text",
            "arguments": {"path": "pyproject.toml"},
        },
        {
            "decision": "action",
            "step_name": "Create project summary report",
            "tool": "create_report",
            "arguments": {},
        },
        {
            "decision": "complete",
            "reason": "Workspace listed, metadata read, and PROJECT_SUMMARY.md verified.",
        },
    ]

    def ok_opener(request, timeout: float):
        body = json.loads(request.data.decode("utf-8"))
        state = json.loads(body["messages"][1]["content"])
        obs_count = len(state["observations"])
        return _FakeHTTPResponse(
            _groq_chat_payload(json.dumps(decisions[obs_count]))
        )

    planner = LLMPlanner(GroqLLMProvider(opener=ok_opener))

    # Write approval missing -> policy engine must deny create_report
    denied_runtime = AgentRuntime(
        workspace=tmp_path, approve_write=False, planner=planner
    )
    denied_result = denied_runtime.run(
        "Inspect workspace and create a project summary"
    )
    assert denied_result.status == TaskStatus.DENIED
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()

    # Write approval granted -> succeeds and verifies report without leaking .env
    approved_runtime = AgentRuntime(
        workspace=tmp_path, approve_write=True, planner=planner
    )
    ok_result = approved_runtime.run(
        "Inspect workspace and create a project summary"
    )
    assert ok_result.status == TaskStatus.COMPLETED
    assert ok_result.verifier is not None
    assert ok_result.verifier.success is True
    report_text = (tmp_path / "PROJECT_SUMMARY.md").read_text(encoding="utf-8")
    assert "Project name: vedallm" in report_text
    assert "must-never-leak" not in report_text


def test_security_policy_denies_protected_and_outside_paths_proposed_by_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_secret")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".env").write_text("SECRET=top-secret", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("outside-secret", encoding="utf-8")

    for target_path in (".env", "../outside.txt"):
        action_json = json.dumps(
            {
                "decision": "action",
                "step_name": "Read sensitive file",
                "tool": "read_text",
                "arguments": {"path": target_path},
            }
        )
        planner = LLMPlanner(
            GroqLLMProvider(
                opener=lambda req, timeout, aj=action_json: _FakeHTTPResponse(
                    _groq_chat_payload(aj)
                )
            )
        )
        runtime = AgentRuntime(
            workspace=workspace, approve_write=True, planner=planner
        )
        result = runtime.run("Read file and summarize")
        assert result.status == TaskStatus.DENIED
        assert all(
            "top-secret" not in json.dumps(obs.evidence)
            and "outside-secret" not in json.dumps(obs.evidence)
            for obs in result.observations
        )
        assert not (workspace / "PROJECT_SUMMARY.md").exists()


def test_cli_with_groq_does_not_fallback_to_mock_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda"\n', encoding="utf-8"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("veda.config.PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    # Missing API key fails fast with exit code 2 (no silent mock fallback)
    code_missing = cli_main(
        [
            "Inspect workspace and create a project-summary report",
            "--workspace",
            str(tmp_path),
            "--approve-write",
            "--provider",
            "groq",
        ]
    )
    assert code_missing == 2
    assert "GROQ_API_KEY" in capsys.readouterr().out
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()

    # Upstream LLM failure fails with exit code 1 (no silent mock fallback)
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")

    def failing_urlopen(request, timeout: float):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", failing_urlopen)
    code_failed = cli_main(
        [
            "Inspect workspace and create a project-summary report",
            "--workspace",
            str(tmp_path),
            "--approve-write",
            "--provider",
            "groq",
        ]
    )
    assert code_failed == 1
    assert "Task error:" in capsys.readouterr().out
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()


def test_cli_with_mocked_groq_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda-cli-groq"\n', encoding="utf-8"
    )
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")

    decisions = [
        {"decision": "action", "step_name": "List", "tool": "list_files", "arguments": {}},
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

    def ok_urlopen(request, timeout: float):
        body = json.loads(request.data.decode("utf-8"))
        assert body["model"] == "llama-3.1-8b-instant"
        assert timeout == 15.0
        state = json.loads(body["messages"][1]["content"])
        obs_count = len(state["observations"])
        return _FakeHTTPResponse(
            _groq_chat_payload(json.dumps(decisions[obs_count]))
        )

    monkeypatch.setattr("urllib.request.urlopen", ok_urlopen)
    code = cli_main(
        [
            "Create project summary",
            "--workspace",
            str(tmp_path),
            "--approve-write",
            "--provider",
            "groq",
            "--model",
            "llama-3.1-8b-instant",
            "--timeout",
            "15",
        ]
    )
    assert code == 0
    assert (tmp_path / "PROJECT_SUMMARY.md").is_file()


def test_create_planner_respects_provider_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("veda.config.PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    mock_cfg = VedaConfig(workspace=tmp_path)
    assert mock_cfg.provider == "mock"
    assert mock_cfg.model == DEFAULT_GROQ_MODEL
    assert mock_cfg.timeout == DEFAULT_LLM_TIMEOUT
    assert create_planner(mock_cfg).__class__.__name__ == "MockProjectSummaryPlanner"

    groq_cfg = VedaConfig(workspace=tmp_path, provider="groq")
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        create_planner(groq_cfg)

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    planner = create_planner(groq_cfg)
    assert isinstance(planner, LLMPlanner)
    assert planner.provider.model_id == DEFAULT_GROQ_MODEL
