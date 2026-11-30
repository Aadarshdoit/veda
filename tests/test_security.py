from pathlib import Path

import pytest

from veda.security import (
    PolicyDecision,
    is_protected_name,
    policy_for_tool,
    resolve_workspace_path,
)


def test_traversal_is_denied(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    try:
        resolve_workspace_path(workspace, "../outside.txt")
    except PermissionError:
        pass
    else:
        raise AssertionError("path traversal was allowed")


def test_absolute_outside_path_is_denied(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"

    try:
        resolve_workspace_path(workspace, outside)
    except PermissionError:
        pass
    else:
        raise AssertionError("outside absolute path was allowed")


def test_sibling_prefix_confusion_is_denied(tmp_path: Path) -> None:
    workspace = tmp_path / "project"
    sibling = tmp_path / "project-private"
    workspace.mkdir()
    sibling.mkdir()

    try:
        resolve_workspace_path(workspace, sibling / "file.txt")
    except PermissionError:
        pass
    else:
        raise AssertionError("sibling-directory prefix was allowed")


def test_symlink_escape_is_denied(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    link = workspace / "escape"

    try:
        link.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        return

    try:
        resolve_workspace_path(workspace, link)
    except PermissionError:
        pass
    else:
        raise AssertionError("symlink escape was allowed")


def test_read_policy_rejects_protected_file(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".env").write_text("TOKEN=secret", encoding="utf-8")

    decision = policy_for_tool(
        "read_text",
        workspace,
        {"path": ".env"},
        approve_write=False,
    )
    assert decision == PolicyDecision.DENY


@pytest.mark.parametrize(
    "relative_path",
    [".env.production", ".ssh/config", "private/credentials.json"],
)
def test_read_policy_rejects_protected_path_components(
    tmp_path: Path, relative_path: str
) -> None:
    workspace = tmp_path / "workspace"
    target = workspace / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("sensitive", encoding="utf-8")

    decision = policy_for_tool(
        "read_text",
        workspace,
        {"path": relative_path},
        approve_write=False,
    )
    assert decision == PolicyDecision.DENY


def test_report_write_requires_approval_and_never_overwrites(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    assert (
        policy_for_tool("create_report", workspace, {}, False)
        == PolicyDecision.REQUIRE_APPROVAL
    )
    assert (
        policy_for_tool("create_report", workspace, {}, True)
        == PolicyDecision.ALLOW
    )

    (workspace / "PROJECT_SUMMARY.md").write_text("existing", encoding="utf-8")
    assert (
        policy_for_tool("create_report", workspace, {}, True)
        == PolicyDecision.DENY
    )


def test_protected_name_filter_covers_common_secret_names() -> None:
    assert is_protected_name(".env")
    assert is_protected_name(".env.production")
    assert is_protected_name("id_rsa")
    assert is_protected_name("api-token.txt")
    assert is_protected_name("server.key")
    assert is_protected_name("service-account.json")
    assert is_protected_name("passwords.json")
