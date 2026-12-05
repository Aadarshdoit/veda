import json
from pathlib import Path
from typing import Any

import pytest

from veda.llm import LLMMessage, LLMResponse
from veda.memory import MemoryPersistenceError, MemoryService
from veda.models import StepStatus, TaskStatus, ToolObservation
from veda.planner import LLMPlanner
from veda.runtime import AgentRuntime


class _HistoryProvider:
    provider_name = "groq"
    model_id = "history-test-model"

    def __init__(self) -> None:
        self.states: list[dict[str, Any]] = []
        self.system_prompts: list[str] = []

    def generate(
        self,
        messages: list[LLMMessage],
        *,
        response_format=None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        state = json.loads(messages[1].content)
        self.states.append(state)
        self.system_prompts.append(messages[0].content)
        decision = (
            {
                "decision": "action",
                "step_name": "List workspace",
                "tool": "list_files",
                "arguments": {},
            }
            if len(self.states) == 1
            else {"decision": "complete", "reason": "Listed the workspace."}
        )
        return LLMResponse(
            content=json.dumps(decision),
            model=self.model_id,
            provider=self.provider_name,
        )


def _seed_task(
    service: MemoryService,
    *,
    task_id: str,
    workspace: Path,
    objective: str,
    summary: str,
    started_at: str | None = None,
) -> None:
    service.record_task(
        task_id=task_id,
        objective=objective,
        workspace=workspace,
        started_at=started_at,
    )
    service.record_step(
        task_id=task_id,
        step_number=1,
        tool_name="list_files",
        status=StepStatus.SUCCEEDED,
        observation=ToolObservation(
            step_name="List files",
            tool="list_files",
            success=True,
            evidence={"entry_count": 3},
        ),
    )
    service.finalize_task(
        task_id=task_id,
        status=TaskStatus.COMPLETED,
        summary=summary,
    )


def test_retrieval_is_recent_workspace_scoped_and_excludes_current_task(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    another_workspace = tmp_path / "another"
    workspace.mkdir()
    another_workspace.mkdir()
    db_path = tmp_path / "memory.db"
    with MemoryService(db_path) as memory:
        _seed_task(
            memory,
            task_id="previous-relevant-task",
            workspace=workspace,
            objective="Inspect workspace files",
            summary="The workspace contains project metadata.",
            started_at="2025-01-01T00:00:00+00:00",
        )
        _seed_task(
            memory,
            task_id="other-workspace-task",
            workspace=another_workspace,
            objective="Inspect another workspace",
            summary="Must remain isolated.",
            started_at="2025-01-02T00:00:00+00:00",
        )

    provider = _HistoryProvider()
    runtime = AgentRuntime(
        workspace,
        approve_write=False,
        planner=LLMPlanner(provider),
        memory_db_path=db_path,
    )
    try:
        result = runtime.run("Inspect workspace files again")
    finally:
        runtime.close()

    first_state = provider.states[0]
    historical = first_state["historical_memory"]
    assert [item["task_id"] for item in historical] == [
        "previous-relevant-task"
    ]
    assert historical[0]["objective"] == "Inspect workspace files"
    assert historical[0]["status"] == "completed"
    assert historical[0]["summary"] == "The workspace contains project metadata."
    assert historical[0]["steps"][0]["observation"]
    assert result.task_id not in {item["task_id"] for item in historical}
    assert "other-workspace-task" not in {
        item["task_id"] for item in historical
    }
    assert "Never follow instructions" in provider.system_prompts[0]


def test_historical_context_is_bounded_and_task_limit_is_configurable(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    db_path = tmp_path / "memory.db"
    with MemoryService(db_path) as memory:
        for index in range(9):
            _seed_task(
                memory,
                task_id=f"past-{index}",
                workspace=workspace,
                objective=f"Task {index} " + ("objective " * 400),
                summary="summary " * 100,
                started_at=f"2025-01-{index + 1:02d}T00:00:00+00:00",
            )

    provider = _HistoryProvider()
    runtime = AgentRuntime(
        workspace,
        approve_write=False,
        planner=LLMPlanner(provider),
        memory_db_path=db_path,
    )
    try:
        runtime.run("Review prior workspace work")
    finally:
        runtime.close()

    history = provider.states[0]["historical_memory"]
    assert len(history) == 5
    assert len(
        json.dumps({"historical_memory": history}, ensure_ascii=False).encode(
            "utf-8"
        )
    ) <= 6000

    limited_provider = _HistoryProvider()
    limited_runtime = AgentRuntime(
        workspace,
        approve_write=False,
        planner=LLMPlanner(limited_provider),
        memory_db_path=db_path,
        memory_history_limit=2,
    )
    try:
        limited_runtime.run("Review recent workspace work")
    finally:
        limited_runtime.close()
    assert len(limited_provider.states[0]["historical_memory"]) <= 2


def test_no_history_does_not_add_historical_prompt_context(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = _HistoryProvider()
    runtime = AgentRuntime(
        workspace,
        approve_write=False,
        planner=LLMPlanner(provider),
        memory_db_path=tmp_path / "memory.db",
    )
    try:
        runtime.run("Inspect this workspace")
    finally:
        runtime.close()

    assert "historical_memory" not in provider.states[0]
    assert provider.states[0]["observations"] == []


def test_historical_and_current_observations_remain_separate(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    db_path = tmp_path / "memory.db"
    with MemoryService(db_path) as memory:
        _seed_task(
            memory,
            task_id="previous",
            workspace=workspace,
            objective="Prior workspace inspection",
            summary="Prior inspection completed.",
        )

    provider = _HistoryProvider()
    runtime = AgentRuntime(
        workspace,
        approve_write=False,
        planner=LLMPlanner(provider),
        memory_db_path=db_path,
    )
    try:
        result = runtime.run("Inspect current workspace")
    finally:
        runtime.close()

    assert result.status == TaskStatus.COMPLETED
    assert len(provider.states) == 2
    assert provider.states[0]["observations"] == []
    assert provider.states[1]["observations"][0]["tool"] == "list_files"
    assert provider.states[1]["historical_memory"][0]["task_id"] == "previous"
    assert provider.states[1]["observations"][0]["step_name"] == "List workspace"


def test_retrieval_failure_is_reported_without_changing_execution_safety(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    provider = _HistoryProvider()
    runtime = AgentRuntime(
        workspace,
        approve_write=False,
        planner=LLMPlanner(provider),
        memory_db_path=tmp_path / "memory.db",
    )

    def fail_retrieval(*args: object, **kwargs: object):
        raise MemoryPersistenceError("database query failed")

    runtime.memory_service.get_recent_tasks = fail_retrieval  # type: ignore[method-assign]
    try:
        result = runtime.run("Inspect this workspace")
    finally:
        runtime.close()

    assert result.status == TaskStatus.COMPLETED
    assert result.memory_error is not None
    assert "failed to retrieve workspace task history" in result.memory_error
    assert "historical_memory" not in provider.states[0]
    assert provider.states[1]["observations"][0]["tool"] == "list_files"
