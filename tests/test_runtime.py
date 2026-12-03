from pathlib import Path

from veda.models import Plan, PlanStep, StepStatus, Task, TaskStatus, VerifierResult
from veda.planner import MockProjectSummaryPlanner
from veda.runtime import AgentRuntime


TASK = "Inspect authorized workspace and create a project-summary report"


class StaticPlanner:
    def __init__(self, plan: Plan) -> None:
        self.plan = plan

    def create_plan(self, task: Task) -> Plan:
        assert task.status == TaskStatus.PENDING
        return self.plan


def test_runtime_denies_report_without_approval(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda"\nrequires-python=">=3.11,<4"\n',
        encoding="utf-8",
    )
    runtime = AgentRuntime(
        tmp_path, approve_write=False, planner=MockProjectSummaryPlanner()
    )
    result = runtime.run(TASK)
    assert result.status == TaskStatus.DENIED
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()
    assert result.verifier is None


def test_runtime_successfully_creates_and_verifies_report(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda"\ndescription="Test project"\n'
        'requires-python=">=3.11,<4"\n',
        encoding="utf-8",
    )
    runtime = AgentRuntime(
        tmp_path, approve_write=True, planner=MockProjectSummaryPlanner()
    )
    result = runtime.run(TASK)
    assert result.status == TaskStatus.COMPLETED
    assert result.verifier is not None
    assert result.verifier.success
    report = tmp_path / "PROJECT_SUMMARY.md"
    assert report.exists()
    assert "Project name: veda" in report.read_text(encoding="utf-8")


def test_runtime_denies_overwrite(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda"\n',
        encoding="utf-8",
    )
    report = tmp_path / "PROJECT_SUMMARY.md"
    report.write_text("existing", encoding="utf-8")
    runtime = AgentRuntime(
        tmp_path, approve_write=True, planner=MockProjectSummaryPlanner()
    )
    result = runtime.run(TASK)
    assert result.status == TaskStatus.DENIED
    assert report.read_text(encoding="utf-8") == "existing"


def test_runtime_does_not_complete_empty_plan(
    tmp_path: Path,
) -> None:
    empty_runtime = AgentRuntime(
        tmp_path, False, StaticPlanner(Plan(steps=[]))
    )
    empty_result = empty_runtime.run(TASK)
    assert empty_result.status == TaskStatus.FAILED
    assert empty_result.error == "planner returned an empty plan"


def test_runtime_completes_list_files_only_task_without_report(
    tmp_path: Path,
) -> None:
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    plan = Plan(steps=[PlanStep(name="List workspace", tool="list_files")])
    runtime = AgentRuntime(tmp_path, approve_write=False, planner=StaticPlanner(plan))

    result = runtime.run("List the files in the workspace")

    assert result.status == TaskStatus.COMPLETED
    assert result.error is None
    assert result.verifier is None
    assert plan.steps[0].status == StepStatus.SUCCEEDED
    assert result.observations[0].success is True
    assert "notes.txt" in result.observations[0].evidence["entries"]
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()


def test_runtime_completes_read_text_only_task_without_report(
    tmp_path: Path,
) -> None:
    (tmp_path / "readme.txt").write_text("veda readme", encoding="utf-8")
    plan = Plan(
        steps=[
            PlanStep(
                name="Read readme",
                tool="read_text",
                arguments={"path": "readme.txt"},
            )
        ]
    )
    runtime = AgentRuntime(tmp_path, approve_write=False, planner=StaticPlanner(plan))

    result = runtime.run("Read readme.txt")

    assert result.status == TaskStatus.COMPLETED
    assert result.error is None
    assert result.verifier is None
    assert plan.steps[0].status == StepStatus.SUCCEEDED
    assert result.observations[0].evidence["text"] == "veda readme"
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()


def test_runtime_report_task_requires_valid_observations_and_verification(
    tmp_path: Path,
) -> None:
    plan_without_observations = Plan(
        steps=[PlanStep(name="Create report", tool="create_report")]
    )
    runtime = AgentRuntime(
        tmp_path, approve_write=True, planner=StaticPlanner(plan_without_observations)
    )

    result = runtime.run(TASK)

    assert result.status == TaskStatus.FAILED
    assert result.error == "report could not be built from valid observations"
    assert result.verifier is None
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()


def test_runtime_marks_task_failed_when_report_verification_fails(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda"\n',
        encoding="utf-8",
    )
    runtime = AgentRuntime(
        tmp_path, approve_write=True, planner=MockProjectSummaryPlanner()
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

    result = runtime.run(TASK)

    assert result.status == TaskStatus.FAILED
    assert result.error == "independent report verification failed"
    assert result.verifier is not None
    assert result.verifier.success is False


def test_runtime_failed_or_denied_tool_does_not_complete(
    tmp_path: Path,
) -> None:
    missing_file_plan = Plan(
        steps=[
            PlanStep(
                name="Read missing",
                tool="read_text",
                arguments={"path": "missing.txt"},
            )
        ]
    )
    failed_result = AgentRuntime(
        tmp_path, approve_write=False, planner=StaticPlanner(missing_file_plan)
    ).run("Read missing.txt")
    assert failed_result.status == TaskStatus.FAILED
    assert missing_file_plan.steps[0].status == StepStatus.FAILED

    (tmp_path / ".env").write_text("SECRET=nope", encoding="utf-8")
    denied_plan = Plan(
        steps=[
            PlanStep(
                name="Read protected env",
                tool="read_text",
                arguments={"path": ".env"},
            )
        ]
    )
    denied_result = AgentRuntime(
        tmp_path, approve_write=False, planner=StaticPlanner(denied_plan)
    ).run("Read .env")
    assert denied_result.status == TaskStatus.DENIED
    assert denied_plan.steps[0].status == StepStatus.DENIED


def test_runtime_denies_unknown_tools_and_marks_remaining_steps_skipped(
    tmp_path: Path,
) -> None:
    plan = Plan(
        steps=[
            PlanStep(name="Unknown action", tool="unsupported"),
            PlanStep(name="Later read", tool="read_text", arguments={"path": "x"}),
        ]
    )
    runtime = AgentRuntime(tmp_path, False, StaticPlanner(plan))

    result = runtime.run(TASK)

    assert result.status == TaskStatus.DENIED
    assert plan.steps[0].status == StepStatus.DENIED
    assert plan.steps[1].status == StepStatus.SKIPPED


def test_runtime_routes_unauthorized_read_through_registry(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("not authorized", encoding="utf-8")
    plan = Plan(
        steps=[
            PlanStep(name="List", tool="list_files"),
            PlanStep(
                name="Read outside",
                tool="read_text",
                arguments={"path": "../outside.txt"},
            ),
            PlanStep(name="Create report", tool="create_report"),
        ]
    )
    runtime = AgentRuntime(workspace, True, StaticPlanner(plan))

    result = runtime.run(TASK)

    assert result.status == TaskStatus.DENIED
    assert plan.steps[1].status == StepStatus.DENIED
    assert plan.steps[2].status == StepStatus.SKIPPED
    assert all(
        observation.evidence.get("text") != "not authorized"
        for observation in result.observations
    )
    assert not (workspace / "PROJECT_SUMMARY.md").exists()


def test_runtime_failure_marks_following_steps_skipped(
    tmp_path: Path,
) -> None:
    plan = Plan(
        steps=[
            PlanStep(name="List", tool="list_files"),
            PlanStep(
                name="Read missing metadata",
                tool="read_text",
                arguments={"path": "pyproject.toml"},
            ),
            PlanStep(name="Create report", tool="create_report"),
        ]
    )
    runtime = AgentRuntime(tmp_path, True, StaticPlanner(plan))

    result = runtime.run(TASK)

    assert result.status == TaskStatus.FAILED
    assert plan.steps[0].status == StepStatus.SUCCEEDED
    assert plan.steps[1].status == StepStatus.FAILED
    assert plan.steps[2].status == StepStatus.SKIPPED
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()
