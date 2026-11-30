from veda.models import Task
from veda.planner import MockProjectSummaryPlanner


def test_planner_creates_project_summary_plan() -> None:
    task = Task(description="Inspect workspace and create a project-summary report")
    plan = MockProjectSummaryPlanner().create_plan(task)
    assert [step.tool for step in plan.steps] == [
        "list_files",
        "read_text",
        "create_report",
    ]


def test_planner_rejects_unrecognized_task() -> None:
    task = Task(description="Browse the internet")
    plan = MockProjectSummaryPlanner().create_plan(task)
    assert plan.steps[0].tool == "unsupported"
