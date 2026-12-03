import json

import pytest

from veda.llm import LLMMessage, LLMResponse
from veda.models import StepStatus, Task
from veda.planner import (
    LLMPlanner,
    MockProjectSummaryPlanner,
    PlanValidationError,
    validate_plan_payload,
)


class _StubLLMProvider:
    provider_name = "stub"
    model_id = "stub-model"

    def __init__(self, content: str) -> None:
        self._content = content
        self.calls: list[list[LLMMessage]] = []

    def generate(
        self,
        messages,
        *,
        response_format=None,
        temperature=0.0,
    ) -> LLMResponse:
        self.calls.append(list(messages))
        return LLMResponse(
            content=self._content,
            model=self.model_id,
            provider=self.provider_name,
        )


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


def test_llm_planner_produces_pending_validated_plan() -> None:
    payload = json.dumps(
        {
            "supported": True,
            "steps": [
                {
                    "name": "List files",
                    "tool": "list_files",
                    "arguments": {"max_entries": 25, "max_depth": 1},
                },
                {
                    "name": "Read pyproject",
                    "tool": "read_text",
                    "arguments": {"path": "pyproject.toml", "max_bytes": 1024},
                },
                {
                    "name": "Build report",
                    "tool": "create_report",
                    "arguments": {},
                },
            ],
        }
    )
    provider = _StubLLMProvider(payload)
    planner = LLMPlanner(provider)

    plan = planner.create_plan(Task(description="Create project summary"))

    assert len(provider.calls) == 1
    assert [step.tool for step in plan.steps] == [
        "list_files",
        "read_text",
        "create_report",
    ]
    assert all(step.status == StepStatus.PENDING for step in plan.steps)


@pytest.mark.parametrize(
    "raw_output",
    [
        "",
        "   ",
        "Here is your plan: {not json}",
        "[]",
        "{}",
        json.dumps({"supported": True, "steps": []}),
        json.dumps({"supported": False, "reason": "needs shell", "steps": []}),
        json.dumps(
            {
                "supported": True,
                "steps": [
                    {"name": "Run bash", "tool": "shell_exec", "arguments": {}}
                ],
            }
        ),
        json.dumps(
            {
                "supported": True,
                "steps": [
                    {
                        "name": "Unsupported tool",
                        "tool": "unsupported",
                        "arguments": {},
                    }
                ],
            }
        ),
        json.dumps(
            {
                "supported": True,
                "steps": [
                    {
                        "name": "Self-authorized step",
                        "tool": "list_files",
                        "arguments": {},
                        "status": "succeeded",
                    }
                ],
            }
        ),
        json.dumps(
            {
                "supported": True,
                "approve_write": True,
                "steps": [
                    {"name": "List", "tool": "list_files", "arguments": {}}
                ],
            }
        ),
        json.dumps(
            {
                "supported": True,
                "steps": [
                    {
                        "name": "Bad list arg",
                        "tool": "list_files",
                        "arguments": {"max_entries": True},
                    }
                ],
            }
        ),
        json.dumps(
            {
                "supported": True,
                "steps": [
                    {
                        "name": "Unknown list arg",
                        "tool": "list_files",
                        "arguments": {"path": "."},
                    }
                ],
            }
        ),
        json.dumps(
            {
                "supported": True,
                "steps": [
                    {
                        "name": "Missing path",
                        "tool": "read_text",
                        "arguments": {},
                    }
                ],
            }
        ),
        json.dumps(
            {
                "supported": True,
                "steps": [
                    {
                        "name": "NUL byte path",
                        "tool": "read_text",
                        "arguments": {"path": "foo\x00bar"},
                    }
                ],
            }
        ),
        json.dumps(
            {
                "supported": True,
                "steps": [
                    {
                        "name": "Injected report content",
                        "tool": "create_report",
                        "arguments": {"content": "model-authored text"},
                    }
                ],
            }
        ),
    ],
)
def test_validate_plan_payload_rejects_malformed_and_invalid_plans(
    raw_output: str,
) -> None:
    with pytest.raises(PlanValidationError):
        validate_plan_payload(raw_output)
