import json
from pathlib import Path
from typing import cast

from .llm import LLMError
from .models import (
    Plan,
    PlanStep,
    StepStatus,
    Task,
    TaskResult,
    TaskStatus,
    ToolObservation,
    VerifierResult,
)
from .planner import (
    DynamicPlanner,
    MAX_AGENT_ACTIONS,
    PlanValidationError,
    Planner,
    validate_tool_action,
)
from .report import ReportBuilder
from .security import PolicyDecision, policy_for_tool
from .tools import ToolRegistry
from .verifier import Verifier


class AgentRuntime:
    def __init__(
        self,
        workspace: Path,
        approve_write: bool,
        planner: Planner,
        max_actions: int = MAX_AGENT_ACTIONS,
    ) -> None:
        if type(max_actions) is not int or max_actions < 1:
            raise ValueError("max_actions must be a positive integer")
        self.workspace = workspace.resolve()
        self.approve_write = approve_write
        self.planner = planner
        self.max_actions = max_actions
        self.registry = ToolRegistry(self.workspace, approve_write)
        self.report_builder = ReportBuilder()
        self.verifier = Verifier()

    def run(self, description: str) -> TaskResult:
        task = Task(description=description)
        if hasattr(self.planner, "decide_next_action"):
            return self._run_dynamic(
                task, cast(DynamicPlanner, self.planner)
            )
        return self._run_static(task)

    def _run_static(self, task: Task) -> TaskResult:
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

    def _run_dynamic(
        self, task: Task, planner: DynamicPlanner
    ) -> TaskResult:
        task.status = TaskStatus.RUNNING
        plan = Plan(steps=[])
        observations: list[ToolObservation] = []
        seen_read_actions: set[tuple[str, str]] = set()
        seen_report_attempts: set[tuple[str, int]] = set()
        successful_read_count = 0
        overall_status = TaskStatus.COMPLETED
        report_content: str | None = None
        verifier_result: VerifierResult | None = None
        error: str | None = None
        summary: str | None = None
        finished_by_model = False

        while True:
            try:
                decision = planner.decide_next_action(
                    task, plan.steps, observations
                )
            except PlanValidationError as exc:
                overall_status = TaskStatus.FAILED
                error = f"invalid model action: {exc}"
                break
            except LLMError as exc:
                overall_status = TaskStatus.FAILED
                error = f"LLM planning failed ({type(exc).__name__})"
                break

            if decision.decision == "complete":
                finished_by_model = True
                summary = decision.reason
                break

            if decision.decision == "blocked":
                finished_by_model = True
                overall_status = TaskStatus.FAILED
                summary = decision.reason
                error = decision.reason
                break

            if len(plan.steps) >= self.max_actions:
                overall_status = TaskStatus.FAILED
                error = f"maximum action limit ({self.max_actions}) reached"
                break

            step_name = (decision.step_name or "").strip()
            if not step_name:
                overall_status = TaskStatus.FAILED
                error = "invalid model action: step_name must not be blank"
                break

            try:
                tool_name = (decision.tool or "").strip()
                validated_args = validate_tool_action(
                    tool_name, decision.arguments
                )
            except PlanValidationError as exc:
                overall_status = TaskStatus.FAILED
                error = f"invalid model action: {exc}"
                break

            if tool_name not in self.registry.tools:
                overall_status = TaskStatus.FAILED
                error = f"unregistered tool: {tool_name}"
                break

            canonical_args = json.dumps(validated_args, sort_keys=True)
            if tool_name == "create_report":
                report_key = (canonical_args, successful_read_count)
                if report_key in seen_report_attempts:
                    overall_status = TaskStatus.FAILED
                    error = f"repeated identical action detected: {tool_name}"
                    break
                seen_report_attempts.add(report_key)
            else:
                action_key = (tool_name, canonical_args)
                if action_key in seen_read_actions:
                    overall_status = TaskStatus.FAILED
                    error = f"repeated identical action detected: {tool_name}"
                    break
                seen_read_actions.add(action_key)

            step = PlanStep(
                name=step_name,
                tool=tool_name,
                arguments=dict(validated_args),
                status=StepStatus.RUNNING,
            )
            plan.steps.append(step)

            arguments = dict(step.arguments)
            candidate_report: str | None = None
            if step.tool == "create_report":
                pre_decision = policy_for_tool(
                    step.tool, self.workspace, arguments, self.approve_write
                )
                if pre_decision != PolicyDecision.ALLOW:
                    step.status = StepStatus.DENIED
                    overall_status = TaskStatus.DENIED
                    error = f"permission denied: {pre_decision.value}"
                    observations.append(
                        ToolObservation(
                            step_name=step.name,
                            tool=step.tool,
                            success=False,
                            error=error,
                        )
                    )
                    break
                candidate_report = self.report_builder.build(observations)
                if candidate_report is None:
                    step.status = StepStatus.FAILED
                    observations.append(
                        ToolObservation(
                            step_name=step.name,
                            tool=step.tool,
                            success=False,
                            error="required workspace observations were unavailable",
                        )
                    )
                    continue
                arguments["content"] = candidate_report

            policy_decision, result = self.registry.execute(
                step.tool, arguments
            )
            observations.append(
                ToolObservation(
                    step_name=step.name,
                    tool=step.tool,
                    success=result.success,
                    evidence=result.evidence,
                    error=result.error,
                )
            )

            if not result.success:
                if policy_decision in (
                    PolicyDecision.REQUIRE_APPROVAL,
                    PolicyDecision.DENY,
                ):
                    step.status = StepStatus.DENIED
                    overall_status = TaskStatus.DENIED
                    error = result.error
                    break
                step.status = StepStatus.FAILED
                continue

            step.status = StepStatus.SUCCEEDED
            if step.tool in ("list_files", "read_text"):
                successful_read_count += 1
            elif step.tool == "create_report" and candidate_report is not None:
                report_content = candidate_report
                verifier_result = self.verifier.verify_report(
                    self.workspace, report_content
                )
                if not verifier_result.success:
                    overall_status = TaskStatus.FAILED
                    error = "independent report verification failed"
                    break

        if overall_status == TaskStatus.COMPLETED:
            if not finished_by_model:
                overall_status = TaskStatus.FAILED
                error = f"maximum action limit ({self.max_actions}) reached"
            elif not any(observation.success for observation in observations):
                overall_status = TaskStatus.FAILED
                error = "task cannot complete without any successful tool action"
            else:
                requires_report = any(
                    step.tool == "create_report" for step in plan.steps
                )
                if requires_report:
                    if report_content is None or verifier_result is None:
                        overall_status = TaskStatus.FAILED
                        error = "plan completed without a verified project report"
                    elif not verifier_result.success:
                        overall_status = TaskStatus.FAILED
                        error = "independent report verification failed"

        task.status = overall_status
        return TaskResult(
            task=task,
            plan=plan,
            observations=observations,
            verifier=verifier_result,
            status=overall_status,
            error=error,
            summary=summary,
        )
