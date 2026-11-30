from pathlib import Path

from veda.cli import cli_main


TASK = "Inspect the authorized workspace and create a project-summary report"


def test_full_denial_success_overwrite_workflow(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda"\ndescription="Core prototype"\n'
        'requires-python=">=3.11,<4"\n',
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("TOKEN=do-not-expose", encoding="utf-8")
    (tmp_path / "safe.txt").write_text("safe evidence", encoding="utf-8")

    denial = cli_main([TASK, "--workspace", str(tmp_path)])
    assert denial == 1
    report = tmp_path / "PROJECT_SUMMARY.md"
    assert not report.exists()

    success = cli_main(
        [TASK, "--workspace", str(tmp_path), "--approve-write"]
    )
    assert success == 0
    content = report.read_text(encoding="utf-8")
    assert "Project name: veda" in content
    assert "Protected entries omitted:" in content
    assert "TOKEN=do-not-expose" not in content

    overwrite = cli_main(
        [TASK, "--workspace", str(tmp_path), "--approve-write"]
    )
    assert overwrite == 1
    assert report.read_text(encoding="utf-8") == content
