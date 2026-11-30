from enum import StrEnum
from pathlib import Path


class PolicyDecision(StrEnum):
    ALLOW = "allow"
    REQUIRE_APPROVAL = "require_approval"
    DENY = "deny"


_PROTECTED_NAMES = {
    ".env",
    ".envrc",
    ".netrc",
    ".npmrc",
    ".pypirc",
    ".config",
    ".git",
    ".gnupg",
    ".ssh",
    ".aws",
    ".azure",
    ".docker",
    ".kube",
    "keyrings",
    "credentials",
    "credential",
    "secrets",
    "secret",
    "tokens",
    "token",
}

_PROTECTED_PARTS = (
    "credential",
    "password",
    "secret",
    "token",
    "private_key",
    "private-key",
    "privatekey",
    "service_account",
    "service-account",
)
_PROTECTED_SUFFIXES = {
    ".pem",
    ".key",
    ".pfx",
    ".p12",
    ".keystore",
    ".jks",
    ".ppk",
    ".asc",
    ".gpg",
}
_PROTECTED_FILENAMES = {"id_rsa", "id_dsa", "id_ed25519", "id_ecdsa"}


def is_protected_name(name: str) -> bool:
    normalized = name.lower()
    if normalized.startswith(".env."):
        return True
    if normalized in _PROTECTED_NAMES or normalized in _PROTECTED_FILENAMES:
        return True
    if Path(normalized).suffix in _PROTECTED_SUFFIXES:
        return True
    return any(part in normalized for part in _PROTECTED_PARTS)


def is_protected_path(workspace: Path, requested: str | Path) -> bool:
    root = workspace.resolve()
    candidate = Path(requested)
    if not candidate.is_absolute():
        candidate = root / candidate

    try:
        lexical_parts = candidate.relative_to(root).parts
    except ValueError:
        lexical_parts = ()
    if any(is_protected_name(part) for part in lexical_parts):
        return True

    resolved = resolve_workspace_path(root, candidate)
    try:
        resolved_parts = resolved.relative_to(root).parts
    except ValueError:
        return True
    return any(is_protected_name(part) for part in resolved_parts)


def is_protected_workspace(workspace: Path) -> bool:
    resolved = workspace.resolve()
    if is_protected_name(resolved.name):
        return True
    return any(
        part.lower() in _PROTECTED_NAMES or part.lower().startswith(".env.")
        for part in resolved.parts[:-1]
    )


def resolve_workspace_path(workspace: Path, requested: str | Path) -> Path:
    root = workspace.resolve()
    candidate = Path(requested)
    if not candidate.is_absolute():
        candidate = root / candidate

    resolved = candidate.resolve(strict=False)
    if resolved != root and root not in resolved.parents:
        raise PermissionError("path is outside the approved workspace")
    return resolved


def validate_working_file(workspace: Path, requested: str | Path) -> Path:
    path = resolve_workspace_path(workspace, requested)
    if path.exists() and not path.is_file():
        raise PermissionError("path is not a regular file")
    if is_protected_path(workspace, requested):
        raise PermissionError("protected files cannot be read")
    return path


def policy_for_tool(
    tool_name: str,
    workspace: Path,
    arguments: dict[str, object],
    approve_write: bool,
) -> PolicyDecision:
    if tool_name not in {"list_files", "read_text", "create_report"}:
        return PolicyDecision.DENY

    if tool_name == "list_files":
        try:
            root = workspace.resolve()
        except (OSError, RuntimeError):
            return PolicyDecision.DENY
        return (
            PolicyDecision.ALLOW
            if root.is_dir() and not is_protected_workspace(root)
            else PolicyDecision.DENY
        )

    if tool_name == "read_text":
        requested = arguments.get("path")
        if not isinstance(requested, str) or not requested:
            return PolicyDecision.DENY
        try:
            if is_protected_workspace(workspace):
                return PolicyDecision.DENY
            validate_working_file(workspace, requested)
        except (OSError, RuntimeError, PermissionError):
            return PolicyDecision.DENY
        return PolicyDecision.ALLOW

    if tool_name == "create_report":
        if not approve_write:
            return PolicyDecision.REQUIRE_APPROVAL
        root = workspace.resolve()
        if not root.is_dir() or is_protected_workspace(root):
            return PolicyDecision.DENY
        report_path = root / "PROJECT_SUMMARY.md"
        if report_path.exists() or report_path.is_symlink():
            return PolicyDecision.DENY
        return PolicyDecision.ALLOW

    return PolicyDecision.ALLOW
