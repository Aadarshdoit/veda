import pytest
from pydantic import ValidationError

from veda.models import Plan, PlanStep, Task


def test_task_rejects_empty_description() -> None:
    with pytest.raises(ValidationError):
        Task(description="   ")


def test_plan_models_preserve_typed_values() -> None:
    task = Task(description="Inspect the workspace")
    plan = Plan(
        steps=[
            PlanStep(
                name="List",
                tool="list_files",
                arguments={"max_depth": 2},
            )
        ]
    )
    assert task.status.value == "pending"
    assert plan.steps[0].arguments["max_depth"] == 2
