import argparse
from typing import Sequence

from pydantic import ValidationError

from .config import VedaConfig
from .planner import MockProjectSummaryPlanner
from .runtime import AgentRuntime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Veda Core v0.1")
    parser.add_argument("task", help="task for the deterministic Veda planner")
    parser.add_argument("--workspace", required=True, help="authorized workspace")
    parser.add_argument(
        "--approve-write",
        action="store_true",
        help="approve creation of PROJECT_SUMMARY.md only",
    )
    return parser


def cli_main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = VedaConfig(
            workspace=args.workspace,
            approve_write=args.approve_write,
        )
    except (ValidationError, ValueError) as exc:
        print(f"Configuration error: {exc}")
        return 2

    runtime = AgentRuntime(
        workspace=config.workspace,
        approve_write=config.approve_write,
        planner=MockProjectSummaryPlanner(),
    )
    result = runtime.run(args.task)

    print(f"Task status: {result.status.value}")
    if result.error:
        print(f"Task error: {result.error}")
    print("Steps:")
    for step in result.plan.steps:
        print(f"- {step.name}: {step.status.value}")
    print("Observations:")
    if not result.observations:
        print("- None")
    for observation in result.observations:
        if observation.success:
            evidence = observation.evidence
            if observation.tool == "list_files":
                print(
                    f"- {observation.step_name}: success "
                    f"(entries={evidence.get('entry_count', 0)}, "
                    f"protected omitted={evidence.get('protected_entries_omitted', 0)})"
                )
            elif observation.tool == "read_text":
                print(
                    f"- {observation.step_name}: success "
                    f"(path={evidence.get('path')}, size={evidence.get('size')}, "
                    f"sha256={evidence.get('sha256')})"
                )
            elif observation.tool == "create_report":
                print(
                    f"- {observation.step_name}: success "
                    f"(path={evidence.get('path')}, size={evidence.get('size')}, "
                    f"sha256={evidence.get('sha256')})"
                )
            else:
                print(f"- {observation.step_name}: success")
        else:
            print(f"- {observation.step_name}: failure ({observation.error})")

    if result.verifier is not None:
        if result.verifier.success:
            evidence = result.verifier.evidence
            print(
                "Verification: success "
                f"(size={evidence.get('size')}, sha256={evidence.get('sha256')})"
            )
        else:
            print("Verification: failed")
            for failure in result.verifier.failures:
                print(f"- {failure}")
    else:
        print("Verification: not performed")

    return 0 if result.status.value == "completed" else 1
