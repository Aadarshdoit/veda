from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class TaskStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    DENIED = "denied"


class StepStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DENIED = "denied"
    SKIPPED = "skipped"


class Task(BaseModel):
    description: str = Field(min_length=1)
    status: TaskStatus = TaskStatus.PENDING

    @field_validator("description")
    @classmethod
    def description_must_not_be_blank(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("task description must not be blank")
        return trimmed


class PlanStep(BaseModel):
    name: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: StepStatus = StepStatus.PENDING


class Plan(BaseModel):
    steps: list[PlanStep] = Field(default_factory=list)


class ToolObservation(BaseModel):
    step_name: str
    tool: str
    success: bool
    evidence: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class VerifierResult(BaseModel):
    success: bool
    evidence: dict[str, Any] = Field(default_factory=dict)
    failures: list[str] = Field(default_factory=list)


class AgentDecision(BaseModel):
    decision: Literal["action", "complete", "blocked"]
    step_name: str | None = None
    tool: str | None = None
    arguments: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None


class TaskResult(BaseModel):
    task: Task
    plan: Plan
    observations: list[ToolObservation] = Field(default_factory=list)
    verifier: VerifierResult | None = None
    status: TaskStatus
    error: str | None = None
    summary: str | None = None
    task_id: str | None = None
    memory_error: str | None = None
