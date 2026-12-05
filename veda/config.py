import math
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .llm import DEFAULT_GROQ_MODEL, DEFAULT_LLM_TIMEOUT, DEFAULT_PROVIDER
from .memory import default_memory_db_path, validate_memory_db_path
from .security import is_protected_workspace

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _parse_env_line(raw_line: str) -> tuple[str, str] | None:
    line = raw_line.strip()
    if not line or line.startswith("#"):
        return None
    if line.startswith("export ") or line.startswith("export\t"):
        line = line[6:].lstrip()
    if "=" not in line:
        return None

    key, raw_value = line.split("=", 1)
    key = key.strip()
    if (
        not key
        or key[0].isdigit()
        or not all(character.isalnum() or character == "_" for character in key)
    ):
        return None

    value = raw_value.strip()
    if not value:
        return key, ""

    if value[0] in {'"', "'"}:
        quote = value[0]
        closing = value.find(quote, 1)
        if closing != -1:
            trailing = value[closing + 1 :].strip()
            if not trailing or trailing.startswith("#"):
                return key, value[1:closing]

    for index, character in enumerate(value):
        if character == "#" and index > 0 and value[index - 1].isspace():
            value = value[:index].rstrip()
            break
    return key, value


def _resolve_env_file() -> Path | None:
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        return cwd_env
    root_env = PROJECT_ROOT / ".env"
    if root_env.is_file():
        return root_env
    return None


def load_env_file(env_path: Path | None = None) -> Path | None:
    target = env_path if env_path is not None else _resolve_env_file()
    if target is None or not target.is_file():
        return None

    try:
        content = target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ValueError("could not read .env configuration file") from exc

    for raw_line in content.splitlines():
        parsed = _parse_env_line(raw_line)
        if parsed is None:
            continue
        key, value = parsed
        if key not in os.environ:
            os.environ[key] = value
    return target


class VedaConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="VEDA_", extra="ignore")

    workspace: Path
    approve_write: bool = False
    provider: Literal["mock", "groq"] = DEFAULT_PROVIDER
    model: str = DEFAULT_GROQ_MODEL
    timeout: float = DEFAULT_LLM_TIMEOUT
    memory_db_path: Path | None = None

    def __init__(self, **values: Any) -> None:
        load_env_file()
        super().__init__(**values)

    @field_validator("provider", mode="before")
    @classmethod
    def normalize_provider(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("model", mode="before")
    @classmethod
    def model_must_not_be_blank(cls, value: object) -> object:
        if isinstance(value, str):
            trimmed = value.strip()
            if not trimmed:
                raise ValueError("model must not be blank")
            return trimmed
        return value

    @field_validator("timeout", mode="before")
    @classmethod
    def timeout_must_not_be_bool(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("timeout must be a positive number")
        return value

    @field_validator("timeout")
    @classmethod
    def timeout_must_be_positive_finite(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0 or value > 300:
            raise ValueError("timeout must be > 0 and <= 300 seconds")
        return float(value)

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

    @field_validator("memory_db_path", mode="before")
    @classmethod
    def memory_db_path_must_not_be_blank(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            raise ValueError("memory_db_path must not be blank")
        return value

    @model_validator(mode="after")
    def validate_memory_location(self) -> "VedaConfig":
        target = (
            self.memory_db_path
            if self.memory_db_path is not None
            else default_memory_db_path()
        )
        validated = validate_memory_db_path(target, self.workspace)
        if self.memory_db_path is not None:
            self.memory_db_path = validated
        return self

    def resolved_memory_db_path(self) -> Path:
        if self.memory_db_path is not None:
            return self.memory_db_path
        return validate_memory_db_path(
            default_memory_db_path(), self.workspace
        )
