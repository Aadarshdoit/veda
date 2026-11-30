from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Protocol

from .security import (
    PolicyDecision,
    is_protected_path,
    policy_for_tool,
    validate_working_file,
)

_MAX_LIST_ENTRIES = 500
_MAX_SCAN_ENTRIES = 2000
_MAX_READ_BYTES = 65536


@dataclass(frozen=True)
class ToolResult:
    success: bool
    evidence: dict[str, object]
    error: str | None = None


class Tool(Protocol):
    def execute(
        self, workspace: Path, arguments: dict[str, object]
    ) -> ToolResult: ...


class ListFilesTool:
    def execute(
        self, workspace: Path, arguments: dict[str, object]
    ) -> ToolResult:
        raw_max_entries = arguments.get("max_entries", 100)
        raw_max_depth = arguments.get("max_depth", 2)
        if type(raw_max_entries) is not int or type(raw_max_depth) is not int:
            return ToolResult(False, {}, "listing limits must be integers")
        max_entries = min(max(1, raw_max_entries), _MAX_LIST_ENTRIES)
        max_depth = min(max(0, raw_max_depth), 5)

        entries: list[str] = []
        protected_entries = 0
        scanned_entries = 0
        truncated = False

        def visit(directory: Path, depth: int) -> None:
            nonlocal protected_entries, scanned_entries, truncated
            if len(entries) >= max_entries:
                return
            try:
                children = os.scandir(directory)
            except OSError as exc:
                raise RuntimeError(f"could not list workspace: {exc}") from exc

            try:
                with children:
                    for child in children:
                        if len(entries) >= max_entries:
                            truncated = True
                            return
                        if scanned_entries >= _MAX_SCAN_ENTRIES:
                            truncated = True
                            return
                        scanned_entries += 1
                        child_path = directory / child.name
                        try:
                            if is_protected_path(workspace, child_path):
                                protected_entries += 1
                                continue
                        except (OSError, RuntimeError, PermissionError):
                            protected_entries += 1
                            continue

                        if child.is_symlink():
                            try:
                                resolved = child_path.resolve(strict=True)
                                root = workspace.resolve()
                                if resolved != root and root not in resolved.parents:
                                    protected_entries += 1
                                    continue
                            except (OSError, RuntimeError):
                                protected_entries += 1
                                continue

                        relative = child_path.relative_to(workspace).as_posix()
                        entries.append(relative)
                        if (
                            child.is_dir(follow_symlinks=False)
                            and depth < max_depth
                        ):
                            visit(child_path, depth + 1)
            except OSError as exc:
                raise RuntimeError(f"could not list workspace: {exc}") from exc

        try:
            visit(workspace, 0)
        except RuntimeError as exc:
            return ToolResult(False, {}, str(exc))
        return ToolResult(
            success=True,
            evidence={
                "workspace": str(workspace.resolve()),
                "entries": entries,
                "entry_count": len(entries),
                "protected_entries_omitted": protected_entries,
                "max_entries": max_entries,
                "max_depth": max_depth,
                "scanned_entries": scanned_entries,
                "truncated": truncated,
            },
        )


class ReadTextTool:
    def execute(
        self, workspace: Path, arguments: dict[str, object]
    ) -> ToolResult:
        requested = arguments.get("path")
        if not isinstance(requested, str):
            return ToolResult(False, {}, "path must be a string")
        raw_max_bytes = arguments.get("max_bytes", _MAX_READ_BYTES)
        if type(raw_max_bytes) is not int or raw_max_bytes < 1:
            return ToolResult(False, {}, "max_bytes must be a positive integer")

        max_bytes = min(raw_max_bytes, _MAX_READ_BYTES)
        try:
            path = validate_working_file(workspace, requested)
            if not path.exists():
                return ToolResult(False, {}, "file does not exist")
            with path.open("rb") as file:
                content = file.read(max_bytes + 1)
            if len(content) > max_bytes:
                return ToolResult(False, {}, "file exceeds the read size limit")
            text = content.decode("utf-8")
        except (OSError, UnicodeDecodeError, PermissionError) as exc:
            return ToolResult(False, {}, str(exc))

        return ToolResult(
            success=True,
            evidence={
                "path": path.relative_to(workspace).as_posix(),
                "size": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
                "text": text,
            },
        )


class CreateReportTool:
    def execute(
        self, workspace: Path, arguments: dict[str, object]
    ) -> ToolResult:
        content = arguments.get("content")
        if not isinstance(content, str):
            return ToolResult(False, {}, "report content must be a string")
        if len(content.encode("utf-8")) > 65536:
            return ToolResult(False, {}, "report exceeds the size limit")

        try:
            root = workspace.resolve()
        except (OSError, RuntimeError) as exc:
            return ToolResult(False, {}, str(exc))

        report_path = root / "PROJECT_SUMMARY.md"
        if report_path.exists() or report_path.is_symlink():
            return ToolResult(False, {}, "PROJECT_SUMMARY.md already exists")

        try:
            with report_path.open("x", encoding="utf-8", newline="\n") as report:
                report.write(content)
        except FileExistsError:
            return ToolResult(False, {}, "PROJECT_SUMMARY.md already exists")
        except OSError as exc:
            return ToolResult(False, {}, f"could not create report: {exc}")

        try:
            report_size = report_path.stat().st_size
        except OSError as exc:
            return ToolResult(
                False,
                {},
                f"report was created but could not be inspected: {exc}",
            )
        return ToolResult(
            success=True,
            evidence={
                "path": "PROJECT_SUMMARY.md",
                "size": report_size,
                "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            },
        )


class ToolRegistry:
    def __init__(self, workspace: Path, approve_write: bool) -> None:
        self.workspace = workspace.resolve()
        self.approve_write = approve_write
        self.tools: dict[str, Tool] = {
            "list_files": ListFilesTool(),
            "read_text": ReadTextTool(),
            "create_report": CreateReportTool(),
        }

    def execute(
        self, tool_name: str, arguments: dict[str, object]
    ) -> tuple[PolicyDecision, ToolResult]:
        decision = policy_for_tool(
            tool_name,
            self.workspace,
            arguments,
            self.approve_write,
        )
        if decision != PolicyDecision.ALLOW:
            return decision, ToolResult(
                success=False,
                evidence={},
                error=f"permission denied: {decision.value}",
            )

        allowed_arguments = {
            "list_files": {"max_entries", "max_depth"},
            "read_text": {"path", "max_bytes"},
            "create_report": {"content"},
        }.get(tool_name)
        if allowed_arguments is None or not set(arguments).issubset(
            allowed_arguments
        ):
            return PolicyDecision.DENY, ToolResult(
                success=False,
                evidence={},
                error="tool arguments are not permitted",
            )

        tool = self.tools.get(tool_name)
        if tool is None:
            return PolicyDecision.DENY, ToolResult(
                success=False,
                evidence={},
                error="unknown tool",
            )

        try:
            return decision, tool.execute(self.workspace, arguments)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            return decision, ToolResult(False, {}, str(exc))
