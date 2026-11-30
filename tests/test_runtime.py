from pathlib import Path

from veda.models import Plan, PlanStep, StepStatus, Task, TaskStatus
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


def test_runtime_does_not_complete_empty_or_unverified_plan(
    tmp_path: Path,
) -> None:
    empty_runtime = AgentRuntime(
        tmp_path, False, StaticPlanner(Plan(steps=[]))
    )
    empty_result = empty_runtime.run(TASK)
    assert empty_result.status == TaskStatus.FAILED
    assert empty_result.error == "planner returned an empty plan"

    incomplete_plan = Plan(
        steps=[
            PlanStep(name="List", tool="list_files"),
        ]
    )
    incomplete_runtime = AgentRuntime(
        tmp_path, False, StaticPlanner(incomplete_plan)
    )
    incomplete_result = incomplete_runtime.run(TASK)
    assert incomplete_result.status == TaskStatus.FAILED
    assert incomplete_result.error == "plan completed without a verified project report"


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
