from pathlib import Path

from veda.cli import cli_main


TASK = "Inspect the workspace and create a project-summary report"


def test_cli_denies_write_without_approval(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda"\n',
        encoding="utf-8",
    )
    exit_code = cli_main([TASK, "--workspace", str(tmp_path)])
    assert exit_code == 1
    assert not (tmp_path / "PROJECT_SUMMARY.md").exists()


def test_cli_success_with_explicit_approval(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="veda"\n',
        encoding="utf-8",
    )
    exit_code = cli_main(
        [TASK, "--workspace", str(tmp_path), "--approve-write"]
    )
    assert exit_code == 0
    assert (tmp_path / "PROJECT_SUMMARY.md").exists()


def test_cli_rejects_blank_workspace(capsys) -> None:
    exit_code = cli_main([TASK, "--workspace", ""])
    assert exit_code == 2
    assert "workspace must not be blank" in capsys.readouterr().out
