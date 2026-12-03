from typing import Protocol

from .models import Plan, PlanStep, Task


class Planner(Protocol):
    def create_plan(self, task: Task) -> Plan: ...


class MockProjectSummaryPlanner:
    def create_plan(self, task: Task) -> Plan:
        text = task.description.strip().lower()
        normalized = text.replace("-", " ").replace("_", " ")

        if "project summary" not in normalized:
            return Plan(
                steps=[
                    PlanStep(
                        name="Reject unsupported demonstration",
                        tool="unsupported",
                        arguments={"task": task.description},
                    )
                ]
            )

        return Plan(
            steps=[
                PlanStep(
                    name="List authorized workspace",
                    tool="list_files",
                    arguments={"max_entries": 100, "max_depth": 2},
                ),
                PlanStep(
                    name="Read project metadata",
                    tool="read_text",
                    arguments={"path": "pyproject.toml", "max_bytes": 65536},
                ),
                PlanStep(
                    name="Create designated project report",
                    tool="create_report",
                    arguments={},
                ),
            ]
        )
