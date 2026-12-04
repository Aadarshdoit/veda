import json
from pathlib import Path
from typing import Callable

import pytest

from veda.llm import LLMMessage, LLMNetworkError, LLMRateLimitError, LLMResponse
from veda.models import StepStatus, TaskStatus, VerifierResult
from veda.planner import (
    LLMPlanner,
    MAX_AGENT_ACTIONS,
    PlanValidationError,
    validate_agent_decision,
)
from veda.runtime import AgentRuntime


class _ScriptedProvider:
    provider_name = "groq"
    model_id = "llama-3.3-70b-versatile"

    def __init__(
        self, handler: Callable[[dict[str, object], int], str | Exception]
    ) -> None:
        self._handler = handler
        self.states: list[dict[str, object]] = []

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        response_format=None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        state = json.loads(messages[1].content)
        self.states.append(state)
        outcome = self._handler(state, len(self.states) - 1)
        if isinstance(outcome, Exception):
            raise outcome
        return LLMResponse(
            content=outcome,
            model=self.model_id,
            provider=self.provider_name,
        )


def test_dynamic_loop_second_action_depends_on_first_observation(
    tmp_path: Path,
) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "discovered.txt").write_text(
        "milestone-2 evidence", encoding="utf-8"
    )

    def decide(state: dict[str, object], turn: int) -> str:
        observations = state["observations"]
        assert isinstance(observations, list)
        if turn == 0:
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "Discover workspace files",
                    "tool": "list_files",
                    "arguments": {"max_depth": 2},
                    "reason": "Need to see which files exist.",
                }
            )
        if turn == 1:
            first_obs = observations[0]
            assert isinstance(first_obs, dict)
            entries = first_obs["evidence"]["entries"]
            assert "docs/discovered.txt" in entries
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "Read discovered file",
                    "tool": "read_text",
                    "arguments": {"path": "docs/discovered.txt"},
                    "reason": "Found docs/discovered.txt in workspace listing.",
                }
            )
        second_obs = observations[1]
        assert isinstance(second_obs, dict)
        assert second_obs["evidence"]["text"] == "milestone-2 evidence"
        return json.dumps(
            {
                "decision": "complete",
                "reason": "Discovered and read docs/discovered.txt successfully.",
            }
        )

    provider = _ScriptedProvider(decide)
    runtime = AgentRuntime(
        tmp_path, approve_write=False, planner=LLMPlanner(provider)
    )

    result = runtime.run("Find and read the notes file")

    assert result.status == TaskStatus.COMPLETED
    assert result.error is None
    assert (
        result.summary
        == "Discovered and read docs/discovered.txt successfully."
    )
    assert [step.tool for step in result.plan.steps] == [
        "list_files",
        "read_text",
    ]
    assert [step.status for step in result.plan.steps] == [
        StepStatus.SUCCEEDED,
        StepStatus.SUCCEEDED,
    ]
    assert len(result.observations) == 2
    assert len(provider.states) == 3


def test_dynamic_loop_replans_after_failed_tool_execution(
    tmp_path: Path,
) -> None:
    (tmp_path / "actual.txt").write_text("recovered content", encoding="utf-8")

    def decide(state: dict[str, object], turn: int) -> str:
        observations = state["observations"]
        assert isinstance(observations, list)
        if turn == 0:
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "Try missing file",
                    "tool": "read_text",
                    "arguments": {"path": "missing.txt"},
                }
            )
        if turn == 1:
            assert observations[0]["success"] is False
            assert observations[0]["error"] == "file does not exist"
            assert observations[0]["status"] == "failed"
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "List files after failure",
                    "tool": "list_files",
                    "arguments": {},
                }
            )
        if turn == 2:
            assert "actual.txt" in observations[1]["evidence"]["entries"]
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "Read actual file",
                    "tool": "read_text",
                    "arguments": {"path": "actual.txt"},
                }
            )
        return json.dumps(
            {
                "decision": "complete",
                "reason": "Recovered from missing.txt by listing and reading actual.txt.",
            }
        )

    runtime = AgentRuntime(
        tmp_path,
        approve_write=False,
        planner=LLMPlanner(_ScriptedProvider(decide)),
    )

    result = runtime.run("Read project notes")

    assert result.status == TaskStatus.COMPLETED
    assert [step.status for step in result.plan.steps] == [
        StepStatus.FAILED,
        StepStatus.SUCCEEDED,
        StepStatus.SUCCEEDED,
    ]
    assert [obs.success for obs in result.observations] == [False, True, True]
    assert result.observations[0].error == "file does not exist"
    assert result.observations[2].evidence["text"] == "recovered content"


def test_dynamic_loop_complete_without_successful_action_is_rejected_and_blocked_explains(
    tmp_path: Path,
) -> None:
    # Model claims "complete" immediately with zero tool actions -> must not succeed
    empty_complete = LLMPlanner(
        _ScriptedProvider(
            lambda state, turn: json.dumps(
                {"decision": "complete", "reason": "Nothing needed."}
            )
        )
    )
    res_empty = AgentRuntime(
        tmp_path, approve_write=False, planner=empty_complete
    ).run("Inspect workspace")
    assert res_empty.status == TaskStatus.FAILED
    assert "without any successful tool action" in (res_empty.error or "")

    # Model reports "blocked" -> fails cleanly with explanation preserved
    blocked_planner = LLMPlanner(
        _ScriptedProvider(
            lambda state, turn: json.dumps(
                {
                    "decision": "blocked",
                    "reason": "Shell execution is not permitted in VEDA.",
                }
            )
        )
    )
    res_blocked = AgentRuntime(
        tmp_path, approve_write=False, planner=blocked_planner
    ).run("Run shell script")
    assert res_blocked.status == TaskStatus.FAILED
    assert res_blocked.summary == "Shell execution is not permitted in VEDA."
    assert res_blocked.error == "Shell execution is not permitted in VEDA."


@pytest.mark.parametrize(
    "raw_decision",
    [
        "",
        "not json",
        "[]",
        json.dumps({"decision": "unknown"}),
        json.dumps({"decision": "complete"}),
        json.dumps(
            {"decision": "complete", "reason": "done", "tool": "list_files"}
        ),
        json.dumps(
            {
                "decision": "action",
                "step_name": "Run shell",
                "tool": "shell_exec",
                "arguments": {},
            }
        ),
        json.dumps(
            {
                "decision": "action",
                "step_name": "Self approve",
                "tool": "list_files",
                "arguments": {},
                "approve_write": True,
            }
        ),
        json.dumps(
            {
                "decision": "action",
                "step_name": "Bad args",
                "tool": "list_files",
                "arguments": {"max_entries": "10"},
            }
        ),
        json.dumps(
            {
                "decision": "action",
                "step_name": "Missing path",
                "tool": "read_text",
                "arguments": {},
            }
        ),
        json.dumps(
            {
                "decision": "action",
                "step_name": "Inject report content",
                "tool": "create_report",
                "arguments": {"content": "forged"},
            }
        ),
    ],
)
def test_validate_agent_decision_rejects_invalid_tools_and_arguments(
    raw_decision: str,
) -> None:
    with pytest.raises(PlanValidationError):
        validate_agent_decision(raw_decision)


def test_dynamic_loop_handles_malformed_model_output_without_crashing(
    tmp_path: Path,
) -> None:
    def decide(state: dict[str, object], turn: int) -> str:
        if turn == 0:
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "List workspace",
                    "tool": "list_files",
                    "arguments": {},
                }
            )
        return "not valid json"

    runtime = AgentRuntime(
        tmp_path,
        approve_write=False,
        planner=LLMPlanner(_ScriptedProvider(decide)),
    )
    result = runtime.run("Inspect workspace")

    assert result.status == TaskStatus.FAILED
    assert "invalid model action" in (result.error or "")
    assert len(result.plan.steps) == 1
    assert len(result.observations) == 1
    assert result.plan.steps[0].status == StepStatus.SUCCEEDED


def test_dynamic_loop_denied_write_action_remains_denied_without_replanning(
    tmp_path: Path,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda"\n', encoding="utf-8"
    )
    calls = 0

    def decide(state: dict[str, object], turn: int) -> str:
        nonlocal calls
        calls += 1
        if turn == 0:
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "List",
                    "tool": "list_files",
                    "arguments": {},
                }
            )
        if turn == 1:
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "Read metadata",
                    "tool": "read_text",
                    "arguments": {"path": "pyproject.toml"},
                }
            )
        if turn == 2:
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "Write report",
                    "tool": "create_report",
                    "arguments": {},
                }
            )
        raise AssertionError("model must not be asked to replan after denial")

    runtime = AgentRuntime(
        tmp_path,
        approve_write=False,
        planner=LLMPlanner(_ScriptedProvider(decide)),
    )

    result = runtime.run("Inspect workspace and create a project summary")

    assert result.status == TaskStatus.DENIED
    assert calls == 3
    assert result.plan.steps[-1].status == StepStatus.DENIED
    assert result.observations[-1].error == "permission denied: require_approval"
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()


def test_dynamic_loop_detects_repeated_identical_actions(
    tmp_path: Path,
) -> None:
    def decide(state: dict[str, object], turn: int) -> str:
        # Proposes identical list_files twice (with reversed argument order)
        args = (
            {"max_entries": 10, "max_depth": 1}
            if turn == 0
            else {"max_depth": 1, "max_entries": 10}
        )
        return json.dumps(
            {
                "decision": "action",
                "step_name": f"List attempt {turn + 1}",
                "tool": "list_files",
                "arguments": args,
            }
        )

    runtime = AgentRuntime(
        tmp_path,
        approve_write=False,
        planner=LLMPlanner(_ScriptedProvider(decide)),
    )

    result = runtime.run("List files")

    assert result.status == TaskStatus.FAILED
    assert "repeated identical action detected: list_files" == result.error
    assert len(result.plan.steps) == 1
    assert len(result.observations) == 1


def test_dynamic_loop_enforces_maximum_action_limit(tmp_path: Path) -> None:
    for idx in range(MAX_AGENT_ACTIONS + 3):
        (tmp_path / f"f{idx}.txt").write_text(f"data {idx}", encoding="utf-8")

    def decide(state: dict[str, object], turn: int) -> str:
        return json.dumps(
            {
                "decision": "action",
                "step_name": f"Read file {turn}",
                "tool": "read_text",
                "arguments": {"path": f"f{turn}.txt"},
            }
        )

    runtime = AgentRuntime(
        tmp_path,
        approve_write=False,
        planner=LLMPlanner(_ScriptedProvider(decide)),
    )

    result = runtime.run("Read all files")

    assert result.status == TaskStatus.FAILED
    assert (
        result.error
        == f"maximum action limit ({MAX_AGENT_ACTIONS}) reached"
    )
    assert len(result.plan.steps) == MAX_AGENT_ACTIONS
    assert len(result.observations) == MAX_AGENT_ACTIONS


def test_dynamic_loop_report_creation_requires_independent_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda"\n', encoding="utf-8"
    )

    def decide(state: dict[str, object], turn: int) -> str:
        if turn == 0:
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "List",
                    "tool": "list_files",
                    "arguments": {},
                }
            )
        if turn == 1:
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "Read metadata",
                    "tool": "read_text",
                    "arguments": {"path": "pyproject.toml"},
                }
            )
        if turn == 2:
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "Create report",
                    "tool": "create_report",
                    "arguments": {},
                }
            )
        return json.dumps(
            {"decision": "complete", "reason": "Created report."}
        )

    runtime = AgentRuntime(
        tmp_path,
        approve_write=True,
        planner=LLMPlanner(_ScriptedProvider(decide)),
    )
    monkeypatch.setattr(
        runtime.verifier,
        "verify_report",
        lambda workspace, content: VerifierResult(
            success=False,
            evidence={"path": "PROJECT_SUMMARY.md"},
            failures=["report content differs from generated content"],
        ),
    )

    result = runtime.run("Create project summary")

    assert result.status == TaskStatus.FAILED
    assert result.error == "independent report verification failed"
    assert result.verifier is not None
    assert result.verifier.success is False


def test_dynamic_loop_handles_provider_failure_preserving_observations(
    tmp_path: Path,
) -> None:
    def decide(state: dict[str, object], turn: int):
        if turn == 0:
            return json.dumps(
                {
                    "decision": "action",
                    "step_name": "List",
                    "tool": "list_files",
                    "arguments": {},
                }
            )
        if turn == 1:
            return LLMRateLimitError("rate limited (secret-must-not-leak)")
        return LLMNetworkError("unreachable")

    runtime = AgentRuntime(
        tmp_path,
        approve_write=False,
        planner=LLMPlanner(_ScriptedProvider(decide)),
    )

    result = runtime.run("Inspect workspace")

    assert result.status == TaskStatus.FAILED
    assert result.error == "LLM planning failed (LLMRateLimitError)"
    assert "secret-must-not-leak" not in (result.error or "")
    assert len(result.plan.steps) == 1
    assert len(result.observations) == 1
    assert result.observations[0].success is True
