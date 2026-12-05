import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
import threading
from typing import cast
from uuid import uuid4

from .llm import LLMError
from .memory import (
    MemoryPersistenceError,
    MemoryService,
    MemoryTaskRecord,
    default_memory_db_path,
    validate_memory_db_path,
)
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
    LLMPlanner,
    MAX_AGENT_ACTIONS,
    PlanValidationError,
    Planner,
    validate_tool_action,
)
from .report import ReportBuilder
from .security import PolicyDecision, policy_for_tool
from .tools import ToolRegistry
from .verifier import Verifier

_LOGGER = logging.getLogger(__name__)
_MAX_HISTORICAL_CONTEXT_BYTES = 6000
_MAX_HISTORY_OBJECTIVE_CHARS = 300
_MAX_HISTORY_SUMMARY_CHARS = 200
_MAX_HISTORY_OBSERVATION_CHARS = 180
_MAX_HISTORY_STEPS_PER_TASK = 3


def _build_historical_context(
    records: list[MemoryTaskRecord],
    *,
    current_task_id: str,
) -> list[dict[str, object]]:
    context: list[dict[str, object]] = []

    def fits(items: list[dict[str, object]]) -> bool:
        encoded = json.dumps(
            {"historical_memory": items}, ensure_ascii=False
        ).encode("utf-8")
        return len(encoded) <= _MAX_HISTORICAL_CONTEXT_BYTES

    for record in records:
        if record.task_id == current_task_id:
            continue
        entry: dict[str, object] = {
            "task_id": record.task_id,
            "objective": record.objective[:_MAX_HISTORY_OBJECTIVE_CHARS],
            "status": record.status.value,
            "summary": (
                record.summary[:_MAX_HISTORY_SUMMARY_CHARS]
                if record.summary is not None
                else None
            ),
            "steps": [],
        }
        if not fits([*context, entry]):
            break
        context.append(entry)

        bounded_steps: list[dict[str, object]] = []
        for step in record.steps[-_MAX_HISTORY_STEPS_PER_TASK:]:
            bounded_step: dict[str, object] = {
                "step_number": step.step_number,
                "tool_name": step.tool_name,
                "status": step.status.value,
                "observation": (
                    step.observation[:_MAX_HISTORY_OBSERVATION_CHARS]
                    if step.observation is not None
                    else None
                ),
            }
            candidate_entry = {**entry, "steps": [*bounded_steps, bounded_step]}
            if not fits([*context[:-1], candidate_entry]):
                break
            bounded_steps.append(bounded_step)
        entry["steps"] = bounded_steps
    return context


@dataclass
class _MemoryRunState:
    task_id: str
    memory_error: str | None
    task_recorded: bool = False
    plan: Plan = field(default_factory=lambda: Plan(steps=[]))
    observations: list[ToolObservation] = field(default_factory=list)
    historical_context: list[dict[str, object]] = field(default_factory=list)


class AgentRuntime:
    def __init__(
        self,
        workspace: Path,
        approve_write: bool,
        planner: Planner,
        max_actions: int = MAX_AGENT_ACTIONS,
        memory_db_path: Path | None = None,
        memory_history_limit: int = 5,
    ) -> None:
        if type(max_actions) is not int or max_actions < 1:
            raise ValueError("max_actions must be a positive integer")
        if (
            type(memory_history_limit) is not int
            or memory_history_limit < 1
            or memory_history_limit > 20
        ):
            raise ValueError("memory_history_limit must be between 1 and 20")
        self.workspace = workspace.resolve()
        self.approve_write = approve_write
        self.planner = planner
        self.max_actions = max_actions
        self.memory_history_limit = memory_history_limit
        self.registry = ToolRegistry(self.workspace, approve_write)
        self.report_builder = ReportBuilder()
        self.verifier = Verifier()
        self.memory_service: MemoryService | None = None
        self._memory_initialization_error: str | None = None
        self._memory_context = threading.local()
        try:
            path = validate_memory_db_path(
                memory_db_path or default_memory_db_path(), self.workspace
            )
            self.memory_service = MemoryService(path)
        except (MemoryPersistenceError, OSError, ValueError) as exc:
            self._set_memory_error(
                f"could not initialize execution memory ({type(exc).__name__})"
            )

    def run(self, description: str) -> TaskResult:
        task = Task(description=description)
        task_id = str(uuid4())
        state = _MemoryRunState(
            task_id=task_id,
            memory_error=self._memory_initialization_error,
        )
        self._memory_context.state = state

        if self.memory_service is not None:
            try:
                self.memory_service.record_task(
                    task_id=task_id,
                    objective=task.description,
                    workspace=self.workspace,
                )
                state.task_recorded = True
                self.memory_service.record_observation(
                    task_id=task_id,
                    observation_type="task_started",
                    content="Task execution started.",
                )
            except MemoryPersistenceError as exc:
                self._set_memory_error(str(exc))
            try:
                history = self.memory_service.get_recent_tasks(
                    self.workspace,
                    limit=self.memory_history_limit,
                    exclude_task_id=task_id,
                )
                state.historical_context = _build_historical_context(
                    history, current_task_id=task_id
                )
            except MemoryPersistenceError as exc:
                self._set_memory_error(
                    f"failed to retrieve workspace task history: {exc}"
                )

        try:
            if hasattr(self.planner, "decide_next_action"):
                result = self._run_dynamic(
                    task, cast(DynamicPlanner, self.planner)
                )
            else:
                result = self._run_static(task)
        except BaseException as exc:
            self._finalize_memory(
                task_id,
                status=TaskStatus.FAILED,
                summary="Task execution stopped unexpectedly.",
                error=f"execution raised {type(exc).__name__}",
            )
            if state.memory_error is not None:
                exc.add_note(
                    "VEDA execution history persistence failed: "
                    f"{state.memory_error}"
                )
            raise
        else:
            result.task_id = task_id
            self._finalize_memory(
                task_id,
                status=result.status,
                summary=result.summary,
                error=result.error,
            )
            result.memory_error = state.memory_error
            return result
        finally:
            del self._memory_context.state

    def _set_memory_error(self, message: str) -> None:
        state = self._current_memory_state()
        if state is None:
            self._memory_initialization_error = message
        elif message not in (state.memory_error or ""):
            state.memory_error = (
                message
                if state.memory_error is None
                else f"{state.memory_error}; {message}"
            )
        _LOGGER.error("VEDA execution history persistence failed: %s", message)

    def _current_memory_state(self) -> _MemoryRunState | None:
        return getattr(self._memory_context, "state", None)

    def _record_step(
        self,
        step_number: int,
        step: PlanStep,
        observation: ToolObservation | None,
    ) -> None:
        state = self._current_memory_state()
        if (
            self.memory_service is None
            or state is None
            or not state.task_recorded
        ):
            return
        try:
            self.memory_service.record_step(
                task_id=state.task_id,
                step_number=step_number,
                tool_name=step.tool,
                status=step.status,
                observation=observation,
            )
        except MemoryPersistenceError as exc:
            self._set_memory_error(str(exc))

    def _finalize_memory(
        self,
        task_id: str,
        *,
        status: TaskStatus,
        summary: str | None,
        error: str | None,
    ) -> None:
        state = self._current_memory_state()
        if (
            self.memory_service is None
            or state is None
            or not state.task_recorded
        ):
            return
        for index, step in enumerate(state.plan.steps, start=1):
            observation = (
                state.observations[index - 1]
                if index <= len(state.observations)
                else None
            )
            self._record_step(index, step, observation)
        try:
            self.memory_service.finalize_task(
                task_id=task_id,
                status=status,
                summary=summary,
                error=error,
            )
        except MemoryPersistenceError as exc:
            self._set_memory_error(str(exc))

    def close(self) -> None:
        if self.memory_service is None:
            return
        try:
            self.memory_service.close()
        except MemoryPersistenceError as exc:
            self._set_memory_error(str(exc))

    def _run_static(self, task: Task) -> TaskResult:
        if isinstance(self.planner, LLMPlanner):
            state = self._current_memory_state()
            plan = self.planner.create_plan(
                task,
                historical_context=(
                    state.historical_context if state is not None else None
                ),
            )
        else:
            plan = self.planner.create_plan(task)
        state = self._current_memory_state()
        if state is not None:
            state.plan = plan
        task.status = TaskStatus.RUNNING
        observations: list[ToolObservation] = []
        if state is not None:
            state.observations = observations
        overall_status = TaskStatus.COMPLETED
        report_content: str | None = None
        error: str | None = None

        if not plan.steps:
            overall_status = TaskStatus.FAILED
            error = "planner returned an empty plan"

        steps_to_run = plan.steps if error is None else []
        for step_index, step in enumerate(steps_to_run, start=1):
            step.status = StepStatus.RUNNING
            self._record_step(step_index, step, None)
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
                    self._record_step(step_index, step, observations[-1])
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
                self._record_step(step_index, step, observation)
                error = result.error
                break

            step.status = StepStatus.SUCCEEDED
            self._record_step(step_index, step, observation)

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
        state = self._current_memory_state()
        if state is not None:
            state.plan = plan
        observations: list[ToolObservation] = []
        if state is not None:
            state.observations = observations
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
                if isinstance(planner, LLMPlanner):
                    state = self._current_memory_state()
                    decision = planner.decide_next_action(
                        task,
                        plan.steps,
                        observations,
                        historical_context=(
                            state.historical_context
                            if state is not None
                            else None
                        ),
                    )
                else:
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
            self._record_step(len(plan.steps), step, None)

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
                    self._record_step(len(plan.steps), step, observations[-1])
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
                    self._record_step(len(plan.steps), step, observations[-1])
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
                    self._record_step(len(plan.steps), step, observations[-1])
                    break
                step.status = StepStatus.FAILED
                self._record_step(len(plan.steps), step, observations[-1])
                continue

            step.status = StepStatus.SUCCEEDED
            self._record_step(len(plan.steps), step, observations[-1])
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
