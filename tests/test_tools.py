from pathlib import Path

import pytest

import veda.tools as tools_module
from veda.security import PolicyDecision
from veda.tools import ToolRegistry


def test_list_filters_protected_entries(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=x", encoding="utf-8")
    (tmp_path / "id_rsa").write_text("private", encoding="utf-8")
    (tmp_path / "safe.txt").write_text("safe", encoding="utf-8")
    (tmp_path / ".git").mkdir()

    registry = ToolRegistry(tmp_path, approve_write=False)
    decision, result = registry.execute(
        "list_files", {"max_entries": 100, "max_depth": 2}
    )

    assert decision == PolicyDecision.ALLOW
    assert result.success
    assert "safe.txt" in result.evidence["entries"]
    assert ".env" not in result.evidence["entries"]
    assert "id_rsa" not in result.evidence["entries"]
    assert result.evidence["protected_entries_omitted"] >= 3


def test_read_protected_file_is_denied(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=x", encoding="utf-8")
    registry = ToolRegistry(tmp_path, approve_write=False)
    decision, result = registry.execute("read_text", {"path": ".env"})
    assert decision == PolicyDecision.DENY
    assert not result.success


def test_listing_omits_protected_directory_contents(tmp_path: Path) -> None:
    private = tmp_path / ".ssh"
    private.mkdir()
    (private / "config").write_text("private", encoding="utf-8")
    (tmp_path / "visible.txt").write_text("visible", encoding="utf-8")

    registry = ToolRegistry(tmp_path, approve_write=False)
    _, result = registry.execute("list_files", {"max_entries": 100, "max_depth": 2})

    assert result.success
    assert ".ssh" not in result.evidence["entries"]
    assert ".ssh/config" not in result.evidence["entries"]
    assert result.evidence["entries"] == ["visible.txt"]


def test_read_allowed_file_returns_real_content(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    registry = ToolRegistry(tmp_path, approve_write=False)
    decision, result = registry.execute("read_text", {"path": "note.txt"})
    assert decision == PolicyDecision.ALLOW
    assert result.success
    assert result.evidence["text"] == "hello"


def test_read_is_bounded_even_if_file_exceeds_limit(tmp_path: Path) -> None:
    (tmp_path / "large.txt").write_bytes(b"x" * 100_000)
    registry = ToolRegistry(tmp_path, approve_write=False)

    decision, result = registry.execute(
        "read_text", {"path": "large.txt", "max_bytes": 64}
    )
    assert decision == PolicyDecision.ALLOW
    assert not result.success
    assert result.error == "file exceeds the read size limit"


def test_registry_denies_symlink_escape_at_execution_boundary(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("not authorized", encoding="utf-8")
    link = workspace / "alias.txt"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is not supported")

    registry = ToolRegistry(workspace, approve_write=False)
    decision, result = registry.execute("read_text", {"path": "alias.txt"})

    assert decision == PolicyDecision.DENY
    assert not result.success
    assert "text" not in result.evidence


def test_listing_caps_scanned_entries(tmp_path: Path, monkeypatch) -> None:
    for index in range(5):
        (tmp_path / f"file-{index}.txt").touch()
    monkeypatch.setattr(tools_module, "_MAX_SCAN_ENTRIES", 2)

    registry = ToolRegistry(tmp_path, approve_write=False)
    _, result = registry.execute("list_files", {"max_entries": 100})

    assert result.success
    assert result.evidence["scanned_entries"] == 2
    assert result.evidence["truncated"] is True
    assert len(result.evidence["entries"]) <= 2


def test_create_report_requires_approval(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, approve_write=False)
    decision, result = registry.execute(
        "create_report", {"content": "# Summary\n"}
    )
    assert decision == PolicyDecision.REQUIRE_APPROVAL
    assert not result.success
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()


def test_create_report_denies_dangling_symlink(tmp_path: Path) -> None:
    report = tmp_path / "PROJECT_SUMMARY.md"
    target = tmp_path / "other.md"
    try:
        report.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip("symlink creation is not supported")

    registry = ToolRegistry(tmp_path, approve_write=True)
    decision, result = registry.execute(
        "create_report", {"content": "# Summary\n"}
    )

    assert decision == PolicyDecision.DENY
    assert not result.success
    assert not target.exists()


def test_create_report_rejects_arbitrary_path_argument(
    tmp_path: Path,
) -> None:
    registry = ToolRegistry(tmp_path, approve_write=True)
    decision, result = registry.execute(
        "create_report",
        {"content": "# Summary\n", "path": "../outside.md"},
    )

    assert decision == PolicyDecision.DENY
    assert not result.success
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()
    assert not (tmp_path.parent / "outside.md").exists()


def test_create_report_never_overwrites(tmp_path: Path) -> None:
    report = tmp_path / "PROJECT_SUMMARY.md"
    report.write_text("existing", encoding="utf-8")
    registry = ToolRegistry(tmp_path, approve_write=True)
    decision, result = registry.execute(
        "create_report", {"content": "# Replacement\n"}
    )
    assert decision == PolicyDecision.DENY
    assert not result.success
    assert report.read_text(encoding="utf-8") == "existing"


def test_registry_denies_path_escape_at_execution_boundary(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("not authorized", encoding="utf-8")
    registry = ToolRegistry(workspace, approve_write=False)

    decision, result = registry.execute(
        "read_text", {"path": "../outside.txt"}
    )

    assert decision == PolicyDecision.DENY
    assert not result.success
    assert "text" not in result.evidence


def test_registry_denies_unknown_tool(tmp_path: Path) -> None:
    registry = ToolRegistry(tmp_path, approve_write=True)
    decision, result = registry.execute("delete_file", {"path": "file.txt"})
    assert decision == PolicyDecision.DENY
    assert not result.success
