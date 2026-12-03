from pathlib import Path

from .models import (
    StepStatus,
    Task,
    TaskResult,
    TaskStatus,
    ToolObservation,
)
from .planner import Planner
from .report import ReportBuilder
from .security import PolicyDecision
from .tools import ToolRegistry
from .verifier import Verifier


class AgentRuntime:
    def __init__(
        self,
        workspace: Path,
        approve_write: bool,
        planner: Planner,
    ) -> None:
        self.workspace = workspace.resolve()
        self.approve_write = approve_write
        self.planner = planner
        self.registry = ToolRegistry(self.workspace, approve_write)
        self.report_builder = ReportBuilder()
        self.verifier = Verifier()

    def run(self, description: str) -> TaskResult:
        task = Task(description=description)
        plan = self.planner.create_plan(task)
        task.status = TaskStatus.RUNNING
        observations: list[ToolObservation] = []
        overall_status = TaskStatus.COMPLETED
        report_content: str | None = None
        error: str | None = None

        if not plan.steps:
            overall_status = TaskStatus.FAILED
            error = "planner returned an empty plan"

        steps_to_run = plan.steps if error is None else []
        for step in steps_to_run:
            step.status = StepStatus.RUNNING
            arguments = dict(step.arguments)

            if step.tool == "create_report":
                report_content = self.report_builder.build(observations)
                if report_content is None:
                    step.status = StepStatus.FAILED
                    observations.append(
                        ToolObservation(
                            step_name=step.name,
                            tool=step.tool,
                            success=False,
                            error="required workspace observations were unavailable",
                        )
                    )
                    overall_status = TaskStatus.FAILED
                    error = "report could not be built from valid observations"
                    break
                arguments["content"] = report_content

            decision, result = self.registry.execute(step.tool, arguments)
            observation = ToolObservation(
                step_name=step.name,
                tool=step.tool,
                success=result.success,
                evidence=result.evidence,
                error=result.error,
            )
            observations.append(observation)

            if not result.success:
                if decision == PolicyDecision.REQUIRE_APPROVAL:
                    step.status = StepStatus.DENIED
                    overall_status = TaskStatus.DENIED
                elif decision == PolicyDecision.DENY:
                    step.status = StepStatus.DENIED
                    overall_status = TaskStatus.DENIED
                else:
                    step.status = StepStatus.FAILED
                    overall_status = TaskStatus.FAILED
                error = result.error
                break

            step.status = StepStatus.SUCCEEDED

        verifier_result = None
        if report_content is not None:
            report_observation = next(
                (
                    observation
                    for observation in observations
                    if observation.tool == "create_report" and observation.success
                ),
                None,
            )
            if report_observation is not None:
                verifier_result = self.verifier.verify_report(
                    self.workspace, report_content
                )
                if not verifier_result.success:
                    overall_status = TaskStatus.FAILED
                    error = "independent report verification failed"

        requires_report = any(
            step.tool == "create_report" for step in plan.steps
        )
        if overall_status == TaskStatus.COMPLETED and requires_report:
            if report_content is None or verifier_result is None:
                overall_status = TaskStatus.FAILED
                error = "plan completed without a verified project report"
            elif not verifier_result.success:
                overall_status = TaskStatus.FAILED
                error = "independent report verification failed"

        if overall_status != TaskStatus.COMPLETED:
            for step in plan.steps:
                if step.status == StepStatus.PENDING:
                    step.status = StepStatus.SKIPPED

        task.status = overall_status
        return TaskResult(
            task=task,
            plan=plan,
            observations=observations,
            verifier=verifier_result,
            status=overall_status,
            error=error,
        )
