import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sqlite3

import pytest

from veda.memory import (
    MEMORY_SCHEMA_VERSION,
    DuplicateTaskError,
    MemoryPersistenceError,
    MemoryService,
    default_memory_db_path,
)
from veda.models import Plan, PlanStep, StepStatus, Task, TaskStatus, ToolObservation
from veda.runtime import AgentRuntime


class _StaticPlanner:
    def __init__(self, plan: Plan) -> None:
        self.plan = plan

    def create_plan(self, task: Task) -> Plan:
        return self.plan


class _FreshListPlanner:
    def create_plan(self, task: Task) -> Plan:
        return Plan(steps=[PlanStep(name="List", tool="list_files")])


def _record_running_task(
    service: MemoryService, task_id: str, workspace: Path
) -> None:
    service.record_task(
        task_id=task_id,
        objective="Inspect workspace",
        workspace=workspace,
    )


def test_database_initialization_uses_versioned_three_table_schema(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "memory" / "veda_memory.db"
    service = MemoryService(db_path)
    try:
        with sqlite3.connect(db_path) as connection:
            table_names = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND name NOT LIKE 'sqlite_%'"
                )
            }
            assert table_names == {"tasks", "task_steps", "observations"}
            assert connection.execute("PRAGMA user_version").fetchone()[0] == (
                MEMORY_SCHEMA_VERSION
            )
            assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 0
            task_columns = {
                row[1]
                for row in connection.execute("PRAGMA table_info(tasks)")
            }
            assert task_columns == {
                "task_id",
                "objective",
                "workspace",
                "status",
                "summary",
                "started_at",
                "completed_at",
            }
        assert service._require_connection().execute(
            "PRAGMA foreign_keys"
        ).fetchone()[0] == 1
    finally:
        service.close()


@pytest.mark.parametrize(
    "status",
    [TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.DENIED],
)
def test_persists_terminal_task_status_and_step_observations(
    tmp_path: Path, status: TaskStatus
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    db_path = tmp_path / "memory.db"
    service = MemoryService(db_path)
    _record_running_task(service, status.value, workspace)
    result = ToolObservation(
        step_name="Read notes",
        tool="read_text",
        success=status == TaskStatus.COMPLETED,
        evidence={
            "path": "notes.txt",
            "size": 20,
            "text": "raw document body must never be persisted",
        },
        error="permission denied" if status == TaskStatus.DENIED else None,
    )
    service.record_step(
        task_id=status.value,
        step_number=1,
        tool_name="read_text",
        status=(
            StepStatus.SUCCEEDED
            if status == TaskStatus.COMPLETED
            else StepStatus.DENIED
            if status == TaskStatus.DENIED
            else StepStatus.FAILED
        ),
        observation=result,
    )
    service.finalize_task(
        task_id=status.value,
        status=status,
        summary=f"Task {status.value}",
    )

    record = service.get_task(status.value, workspace)
    service.close()

    assert record is not None
    assert record.status == status
    assert record.completed_at is not None
    assert len(record.steps) == 1
    assert record.steps[0].task_id == record.task_id
    assert record.steps[0].step_number == 1
    assert record.steps[0].status == (
        StepStatus.SUCCEEDED
        if status == TaskStatus.COMPLETED
        else StepStatus.DENIED
        if status == TaskStatus.DENIED
        else StepStatus.FAILED
    )
    assert record.steps[0].observation is not None
    assert "content_omitted" in record.steps[0].observation
    assert len(record.observations) == 2
    assert all(item.task_id == record.task_id for item in record.observations)
    assert all(item.observation_type in {"step_outcome", "task_outcome"} for item in record.observations)
    assert "raw document body" not in json.dumps(record.model_dump())


def test_workspace_isolation_and_recent_history_retrieval(tmp_path: Path) -> None:
    first_workspace = tmp_path / "first"
    second_workspace = tmp_path / "second"
    first_workspace.mkdir()
    second_workspace.mkdir()
    service = MemoryService(tmp_path / "memory.db")
    for task_id, workspace, started_at in (
        ("older", first_workspace, "2024-01-01T00:00:00+00:00"),
        ("newer", first_workspace, "2024-01-02T00:00:00+00:00"),
        ("other", second_workspace, "2024-01-03T00:00:00+00:00"),
    ):
        service.record_task(
            task_id=task_id,
            objective=task_id,
            workspace=workspace,
            started_at=started_at,
        )
        service.finalize_task(task_id=task_id, status=TaskStatus.COMPLETED)

    history = service.get_recent_tasks(first_workspace)
    assert [item.task_id for item in history] == ["newer", "older"]
    assert service.get_recent_tasks(second_workspace)[0].task_id == "other"
    assert service.get_task("other", first_workspace) is None
    assert service.get_task("newer", second_workspace) is None
    service.close()


def test_task_history_survives_reopening_database(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    db_path = tmp_path / "memory.db"
    first = MemoryService(db_path)
    _record_running_task(first, "persistent-task", workspace)
    first.finalize_task(
        task_id="persistent-task",
        status=TaskStatus.COMPLETED,
        summary="Completed",
    )
    first.close()

    reopened = MemoryService(db_path)
    try:
        record = reopened.get_task("persistent-task", workspace)
        assert record is not None
        assert record.status == TaskStatus.COMPLETED
        assert record.summary == "Completed"
    finally:
        reopened.close()


def test_duplicate_tasks_and_steps_do_not_duplicate_history(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    service = MemoryService(tmp_path / "memory.db")
    _record_running_task(service, "duplicate", workspace)
    with pytest.raises(DuplicateTaskError):
        _record_running_task(service, "duplicate", workspace)

    service.record_step(
        task_id="duplicate",
        step_number=1,
        tool_name="list_files",
        status=StepStatus.RUNNING,
    )
    service.record_step(
        task_id="duplicate",
        step_number=1,
        tool_name="list_files",
        status=StepStatus.SUCCEEDED,
        observation=ToolObservation(
            step_name="List", tool="list_files", success=True,
            evidence={"entry_count": 1},
        ),
    )
    service.finalize_task(task_id="duplicate", status=TaskStatus.COMPLETED)
    with pytest.raises(DuplicateTaskError):
        service.finalize_task(task_id="duplicate", status=TaskStatus.COMPLETED)

    record = service.get_task("duplicate", workspace)
    assert record is not None
    assert len(record.steps) == 1
    assert len(record.observations) == 2
    service.close()


def test_step_and_observation_writes_are_transactional(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    db_path = tmp_path / "memory.db"
    service = MemoryService(db_path)
    _record_running_task(service, "transaction", workspace)
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TRIGGER reject_observation
            BEFORE INSERT ON observations
            BEGIN
                SELECT RAISE(ABORT, 'test failure');
            END
            """
        )

    with pytest.raises(MemoryPersistenceError):
        service.record_step(
            task_id="transaction",
            step_number=1,
            tool_name="list_files",
            status=StepStatus.SUCCEEDED,
            observation=ToolObservation(
                step_name="List", tool="list_files", success=True,
                evidence={"entry_count": 1},
            ),
        )
    record = service.get_task("transaction", workspace)
    assert record is not None
    assert record.steps == []
    assert record.observations == []

    with sqlite3.connect(db_path) as connection:
        connection.execute("DROP TRIGGER reject_observation")
    service.record_step(
        task_id="transaction",
        step_number=1,
        tool_name="list_files",
        status=StepStatus.SUCCEEDED,
    )
    assert len(service.get_task("transaction", workspace).steps) == 1
    service.close()


def test_database_initialization_errors_are_reported(tmp_path: Path) -> None:
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("file", encoding="utf-8")
    with pytest.raises(MemoryPersistenceError, match="failed to initialize"):
        MemoryService(blocker / "memory.db")


def test_sensitive_values_and_file_contents_are_not_persisted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    monkeypatch.setenv("VEDA_TEST_TOKEN", "environment-secret-value")
    db_path = tmp_path / "memory.db"
    service = MemoryService(db_path)
    service.record_task(
        task_id="sanitized",
        objective=(
            "Inspect API_KEY=inline-secret and "
            "environment-secret-value Bearer abcdef123456"
        ),
        workspace=workspace,
    )
    service.record_step(
        task_id="sanitized",
        step_number=1,
        tool_name="read_text",
        status=StepStatus.SUCCEEDED,
        observation=ToolObservation(
            step_name="Read",
            tool="read_text",
            success=True,
            evidence={
                "path": "notes.txt",
                "text": "document-body-secret",
                "size": 20,
            },
        ),
    )
    service.finalize_task(
        task_id="sanitized",
        status=TaskStatus.COMPLETED,
        summary="GROQ_API_KEY=gsk_inline_secret_value",
    )

    record = service.get_task("sanitized", workspace)
    serialized = json.dumps(record.model_dump())
    for secret in (
        "inline-secret",
        "environment-secret-value",
        "abcdef123456",
        "document-body-secret",
        "gsk_inline_secret_value",
    ):
        assert secret not in serialized
    assert "content_omitted" in serialized
    service.close()


def test_runtime_persists_success_failure_and_denial(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.txt").write_text("private document body", encoding="utf-8")
    (workspace / ".env").write_text("TOKEN=must-not-be-saved", encoding="utf-8")
    db_path = tmp_path / "memory.db"
    scenarios = [
        (
            "Read notes",
            Plan(
                steps=[
                    PlanStep(
                        name="Read notes",
                        tool="read_text",
                        arguments={"path": "notes.txt"},
                    )
                ]
            ),
            TaskStatus.COMPLETED,
        ),
        (
            "Read missing file",
            Plan(
                steps=[
                    PlanStep(
                        name="Read missing",
                        tool="read_text",
                        arguments={"path": "missing.txt"},
                    )
                ]
            ),
            TaskStatus.FAILED,
        ),
        (
            "Read protected file",
            Plan(
                steps=[
                    PlanStep(
                        name="Read protected",
                        tool="read_text",
                        arguments={"path": ".env"},
                    )
                ]
            ),
            TaskStatus.DENIED,
        ),
    ]
    task_ids: list[str] = []
    for objective, plan, expected_status in scenarios:
        runtime = AgentRuntime(
            workspace,
            approve_write=False,
            planner=_StaticPlanner(plan),
            memory_db_path=db_path,
        )
        result = runtime.run(objective)
        assert result.status == expected_status
        assert result.memory_error is None
        assert result.task_id is not None
        task_ids.append(result.task_id)
        runtime.close()

    service = MemoryService(db_path)
    try:
        records = [service.get_task(task_id, workspace) for task_id in task_ids]
        assert [record.status for record in records if record is not None] == [
            status for _, _, status in scenarios
        ]
        assert all(record is not None and record.completed_at for record in records)
        assert "private document body" not in json.dumps(
            [record.model_dump() for record in records if record is not None]
        )
        assert "must-not-be-saved" not in db_path.read_bytes().decode(
            "latin1", errors="ignore"
        )
    finally:
        service.close()


def test_runtime_keeps_concurrent_task_history_separate(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    db_path = tmp_path / "memory.db"
    runtime = AgentRuntime(
        workspace,
        approve_write=False,
        planner=_FreshListPlanner(),
        memory_db_path=db_path,
    )
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(runtime.run, ["First", "Second"]))
    finally:
        runtime.close()

    service = MemoryService(db_path)
    try:
        history = service.get_recent_tasks(workspace, limit=2)
        assert len(history) == 2
        assert {record.objective for record in history} == {"First", "Second"}
        assert {result.task_id for result in results} == {
            record.task_id for record in history
        }
        assert all(record.status == TaskStatus.COMPLETED for record in history)
    finally:
        service.close()


def test_runtime_records_partial_progress_after_unexpected_stop(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    db_path = tmp_path / "memory.db"
    plan = Plan(steps=[PlanStep(name="List", tool="list_files")])
    runtime = AgentRuntime(
        workspace,
        approve_write=False,
        planner=_StaticPlanner(plan),
        memory_db_path=db_path,
    )

    def stop_unexpectedly(tool: str, arguments: dict[str, object]):
        raise RuntimeError("unexpected tool interruption")

    runtime.registry.execute = stop_unexpectedly  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="unexpected tool interruption"):
        runtime.run("List workspace")
    runtime.close()

    service = MemoryService(db_path)
    try:
        history = service.get_recent_tasks(workspace)
        assert len(history) == 1
        assert history[0].status == TaskStatus.FAILED
        assert history[0].steps[0].status == StepStatus.RUNNING
        assert history[0].completed_at is not None
    finally:
        service.close()


def test_persistence_failure_does_not_mask_execution_exception(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    db_path = tmp_path / "memory.db"
    runtime = AgentRuntime(
        workspace,
        approve_write=False,
        planner=_StaticPlanner(
            Plan(steps=[PlanStep(name="List", tool="list_files")])
        ),
        memory_db_path=db_path,
    )
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            CREATE TRIGGER reject_task_finalization
            BEFORE UPDATE ON tasks
            BEGIN
                SELECT RAISE(ABORT, 'test failure');
            END
            """
        )

    def stop_unexpectedly(tool: str, arguments: dict[str, object]):
        raise RuntimeError("execution error must remain visible")

    runtime.registry.execute = stop_unexpectedly  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="execution error must remain visible") as exc:
        runtime.run("List workspace")
    assert any(
        "execution history persistence failed" in note
        for note in getattr(exc.value, "__notes__", [])
    )
    runtime.close()


def test_runtime_reports_memory_initialization_failure(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    blocker = tmp_path / "not_a_directory"
    blocker.write_text("file", encoding="utf-8")
    runtime = AgentRuntime(
        workspace,
        approve_write=False,
        planner=_StaticPlanner(Plan(steps=[PlanStep(name="List", tool="list_files")])),
        memory_db_path=blocker / "memory.db",
    )

    result = runtime.run("List workspace")

    assert result.status == TaskStatus.COMPLETED
    assert result.memory_error is not None
    assert "could not initialize execution memory" in result.memory_error
    runtime.close()


def test_default_database_location_uses_local_app_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert default_memory_db_path() == (
        tmp_path / "VEDA" / "memory" / "veda_memory.db"
    )
