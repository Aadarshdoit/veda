import argparse
from typing import Sequence

from pydantic import ValidationError

from .config import VedaConfig
from .llm import LLMConfigurationError, LLMError, SUPPORTED_PROVIDERS
from .planner import PlanValidationError, create_planner
from .runtime import AgentRuntime


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Veda Core v0.1")
    parser.add_argument("task", help="task for the Veda planner")
    parser.add_argument("--workspace", required=True, help="authorized workspace")
    parser.add_argument(
        "--approve-write",
        action="store_true",
        help="approve creation of PROJECT_SUMMARY.md only",
    )
    parser.add_argument(
        "--provider",
        choices=list(SUPPORTED_PROVIDERS),
        default=None,
        help="planner provider ('mock' or 'groq'; defaults to VEDA_PROVIDER or 'mock')",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="model ID for the selected LLM provider (defaults to VEDA_MODEL)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="LLM request timeout in seconds (defaults to VEDA_TIMEOUT)",
    )
    return parser


def cli_main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config_kwargs: dict[str, object] = {
        "workspace": args.workspace,
        "approve_write": args.approve_write,
    }
    if args.provider is not None:
        config_kwargs["provider"] = args.provider
    if args.model is not None:
        config_kwargs["model"] = args.model
    if args.timeout is not None:
        config_kwargs["timeout"] = args.timeout

    try:
        config = VedaConfig(**config_kwargs)
        planner = create_planner(config)
    except (ValidationError, ValueError, LLMConfigurationError) as exc:
        print(f"Configuration error: {exc}")
        return 2

    runtime = AgentRuntime(
        workspace=config.workspace,
        approve_write=config.approve_write,
        planner=planner,
        memory_db_path=config.resolved_memory_db_path(),
    )
    try:
        result = runtime.run(args.task)
    except (LLMError, PlanValidationError, ValidationError) as exc:
        print(f"Task error: {exc}")
        return 1
    finally:
        runtime.close()

    print(f"Task status: {result.status.value}")
    if result.task_id is not None:
        print(f"Task ID: {result.task_id}")
    if result.memory_error:
        print(f"Execution history error: {result.memory_error}")
    if result.summary:
        print(f"Summary: {result.summary}")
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
