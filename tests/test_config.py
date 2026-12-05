import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from veda.config import VedaConfig, load_env_file
from veda.llm import LLMConfigurationError
from veda.planner import create_planner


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


def test_config_accepts_injected_memory_path_outside_workspace(
    tmp_path: Path,
) -> None:
    memory_path = tmp_path.parent / "veda-test-memory.db"
    config = VedaConfig(workspace=tmp_path, memory_db_path=memory_path)

    assert config.resolved_memory_db_path() == memory_path.resolve()


def test_config_rejects_memory_path_inside_workspace(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValidationError, match="inside the project workspace"):
        VedaConfig(
            workspace=tmp_path,
            memory_db_path=tmp_path / "veda_memory.db",
        )


def test_config_does_not_reject_protected_word_in_ancestor(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "secret-user"
    workspace = parent / "project"
    workspace.mkdir(parents=True)
    assert VedaConfig(workspace=workspace).workspace == workspace.resolve()


def test_config_llm_provider_model_and_timeout_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VEDA_PROVIDER", "GROQ")
    monkeypatch.setenv("VEDA_MODEL", "llama-3.1-8b-instant")
    monkeypatch.setenv("VEDA_TIMEOUT", "18.5")

    config = VedaConfig(workspace=tmp_path)
    assert config.provider == "groq"
    assert config.model == "llama-3.1-8b-instant"
    assert config.timeout == 18.5


def test_config_rejects_invalid_llm_settings(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        VedaConfig(workspace=tmp_path, provider="openai")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        VedaConfig(workspace=tmp_path, model="   ")
    with pytest.raises(ValidationError):
        VedaConfig(workspace=tmp_path, timeout=0)
    with pytest.raises(ValidationError):
        VedaConfig(workspace=tmp_path, timeout=True)  # type: ignore[arg-type]


def test_config_loads_root_dotenv_without_overwriting_existing_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project_root = tmp_path / "project"
    workspace = project_root / "ws"
    workspace.mkdir(parents=True)
    secret_from_dotenv = "gsk_from_dotenv_file"
    (project_root / ".env").write_text(
        "\n".join(
            [
                "# Groq credentials",
                f'GROQ_API_KEY="{secret_from_dotenv}"',
                "VEDA_PROVIDER=groq",
                "export VEDA_MODEL='llama-3.1-8b-instant'",
                "VEDA_TIMEOUT=22 # inline comment",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"GROQ_API_KEY", "VEDA_PROVIDER", "VEDA_MODEL", "VEDA_TIMEOUT"}
    }
    monkeypatch.setattr(os, "environ", clean_env)
    monkeypatch.chdir(project_root)
    monkeypatch.setattr("veda.config.PROJECT_ROOT", project_root)

    config = VedaConfig(workspace=workspace)
    assert config.provider == "groq"
    assert config.model == "llama-3.1-8b-instant"
    assert config.timeout == 22.0
    assert os.environ.get("GROQ_API_KEY") == secret_from_dotenv
    assert secret_from_dotenv not in repr(config)
    assert secret_from_dotenv not in str(config.model_dump())

    # Pre-existing environment variables must not be overwritten by .env
    monkeypatch.setenv("GROQ_API_KEY", "gsk_already_set")
    monkeypatch.setenv("VEDA_MODEL", "custom-model")
    loaded = load_env_file(project_root / ".env")
    assert loaded == project_root / ".env"
    assert os.environ["GROQ_API_KEY"] == "gsk_already_set"
    assert os.environ["VEDA_MODEL"] == "custom-model"


def test_config_missing_dotenv_and_key_preserves_mock_and_rejects_groq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    monkeypatch.chdir(empty_root)
    monkeypatch.setattr("veda.config.PROJECT_ROOT", empty_root)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    mock_config = VedaConfig(workspace=empty_root)
    assert mock_config.provider == "mock"
    assert create_planner(mock_config).__class__.__name__ == "MockProjectSummaryPlanner"

    groq_config = VedaConfig(workspace=empty_root, provider="groq")
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        create_planner(groq_config)
