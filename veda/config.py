from pathlib import Path

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .security import is_protected_workspace


class VedaConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VEDA_", extra="ignore")

    workspace: Path
    approve_write: bool = False

    @field_validator("workspace", mode="before")
    @classmethod
    def workspace_must_not_be_blank(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            raise ValueError("workspace must not be blank")
        return value

    @field_validator("workspace")
    @classmethod
    def workspace_must_exist(cls, value: Path) -> Path:
        try:
            if not value.exists():
                raise ValueError("workspace must exist")
            if not value.is_dir():
                raise ValueError("workspace must be a directory")
            resolved = value.resolve()
            if is_protected_workspace(resolved):
                raise ValueError("protected directories cannot be workspaces")
            return resolved
        except (OSError, RuntimeError) as exc:
            raise ValueError("workspace path could not be resolved") from exc
