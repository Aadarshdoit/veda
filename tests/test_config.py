from pathlib import Path

import pytest
from pydantic import ValidationError

from veda.config import VedaConfig


def test_config_accepts_authorized_directory(tmp_path: Path) -> None:
    config = VedaConfig(workspace=tmp_path, approve_write=True)
    assert config.workspace == tmp_path.resolve()
    assert config.approve_write is True


def test_config_rejects_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        VedaConfig(workspace=tmp_path / "missing")


def test_config_rejects_file_workspace(tmp_path: Path) -> None:
    file_path = tmp_path / "workspace.txt"
    file_path.write_text("not a directory", encoding="utf-8")
    with pytest.raises(ValidationError):
        VedaConfig(workspace=file_path)


def test_config_rejects_empty_workspace() -> None:
    with pytest.raises(ValidationError):
        VedaConfig(workspace="")


def test_config_rejects_protected_directory_as_workspace(
    tmp_path: Path,
) -> None:
    private_workspace = tmp_path / ".ssh"
    private_workspace.mkdir()
    with pytest.raises(ValidationError):
        VedaConfig(workspace=private_workspace)


def test_config_does_not_reject_protected_word_in_ancestor(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "secret-user"
    workspace = parent / "project"
    workspace.mkdir(parents=True)
    assert VedaConfig(workspace=workspace).workspace == workspace.resolve()
