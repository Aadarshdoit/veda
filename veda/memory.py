from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
from typing import Any

from pydantic import BaseModel

from .models import StepStatus, TaskStatus, ToolObservation
from .security import is_protected_name

MEMORY_SCHEMA_VERSION = 1

_MAX_OBJECTIVE_CHARS = 4000
_MAX_OBSERVATION_CHARS = 1000
_MAX_SUMMARY_CHARS = 1000
_MAX_ERROR_CHARS = 500
_PROTECTED_MEMORY_DIRECTORIES = {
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
_SENSITIVE_ASSIGNMENT_RE = re.compile(
    r"(?i)\b([A-Z_][A-Z0-9_]*(?:API[_-]?KEY|KEY|TOKEN|SECRET|PASSWORD|PASSWD|"
    r"CREDENTIALS?|PRIVATE[_-]?KEY))\b\s*([:=])\s*(['\"]?)([^\s'\"]+)\3"
)
_UPPERCASE_ASSIGNMENT_RE = re.compile(
    r"\b([A-Z_][A-Z0-9_]{2,})\s*=\s*(['\"]?)([^\s'\"]+)\2"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]+")
_GROQ_KEY_RE = re.compile(r"\bgsk_[A-Za-z0-9_\-]{6,}")
_OPENAI_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_\-]{12,}")


class MemoryPersistenceError(RuntimeError):
    """Raised when SQLite memory initialization, write, or query fails."""


class DuplicateTaskError(MemoryPersistenceError):
    """Raised when attempting to record or finalize the same task twice."""


class MemoryStepRecord(BaseModel):
    id: int
    task_id: str
    step_number: int
    tool_name: str
    status: StepStatus
    observation: str | None
    created_at: str


class MemoryObservationRecord(BaseModel):
    id: int
    task_id: str
    observation_type: str
    content: str
    created_at: str


class MemoryTaskRecord(BaseModel):
    task_id: str
    objective: str
    workspace: str
    status: TaskStatus
    summary: str | None
    started_at: str
    completed_at: str | None
    steps: list[MemoryStepRecord]
    observations: list[MemoryObservationRecord]


def default_memory_db_path() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app_data:
        base = Path(local_app_data)
    elif os.name == "nt":
        base = Path.home() / "AppData" / "Local"
    else:
        base = Path.home() / ".local" / "share"
    return base / "VEDA" / "memory" / "veda_memory.db"


def validate_memory_db_path(
    db_path: Path, workspace: Path | None = None
) -> Path:
    try:
        resolved = Path(db_path).expanduser().resolve(strict=False)
    except (OSError, RuntimeError) as exc:
        raise ValueError("memory database path could not be resolved") from exc
    if (
        is_protected_name(resolved.name)
        or any(
            part.lower() in _PROTECTED_MEMORY_DIRECTORIES
            or part.lower().startswith(".env.")
            for part in resolved.parts[:-1]
        )
    ):
        raise ValueError("protected directories cannot store memory database")
    if workspace is not None:
        try:
            resolved_workspace = workspace.resolve()
        except (OSError, RuntimeError) as exc:
            raise ValueError("workspace path could not be resolved") from exc
        if (
            resolved == resolved_workspace
            or resolved_workspace in resolved.parents
        ):
            raise ValueError(
                "memory database path must not be inside the project workspace"
            )
    if any((parent / ".git").exists() for parent in (resolved, *resolved.parents)):
        raise ValueError("memory database path must be outside the Git repository")
    return resolved


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bounded(value: str, maximum: int) -> str:
    if len(value) <= maximum:
        return value
    return value[: maximum - 3] + "..."


def sanitize_text(value: str | None, maximum: int) -> str | None:
    if value is None:
        return None

    sanitized = _BEARER_RE.sub("Bearer [REDACTED]", value)
    sanitized = _GROQ_KEY_RE.sub("[REDACTED]", sanitized)
    sanitized = _OPENAI_KEY_RE.sub("[REDACTED]", sanitized)
    sanitized = _SENSITIVE_ASSIGNMENT_RE.sub(
        r"\1\2[REDACTED]", sanitized
    )
    sanitized = _UPPERCASE_ASSIGNMENT_RE.sub(
        r"\1=[REDACTED]", sanitized
    )

    # Avoid persisting environment values copied into task text or errors.
    for key, secret in os.environ.items():
        if secret and len(secret) >= 8 and (
            key.upper().endswith(
                (
                    "KEY",
                    "TOKEN",
                    "SECRET",
                    "PASSWORD",
                    "PASSWD",
                    "CREDENTIAL",
                    "CREDENTIALS",
                )
            )
        ):
            sanitized = sanitized.replace(secret, "[REDACTED]")
    return _bounded(sanitized, maximum)


def _safe_path(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        if any(is_protected_name(part) for part in Path(value).parts):
            return "[REDACTED_PROTECTED_PATH]"
    except (OSError, RuntimeError, ValueError):
        return "[REDACTED_PATH]"
    return _bounded(value, 256)


def _observation_summary(
    observation: ToolObservation | None,
) -> str | None:
    if observation is None:
        return None

    evidence = observation.evidence
    safe: dict[str, Any] = {"success": observation.success}
    if observation.tool == "read_text":
        path = _safe_path(evidence.get("path"))
        if path is not None:
            safe["path"] = path
        size = evidence.get("size")
        if type(size) is int and size >= 0:
            safe["size"] = size
        safe["content_omitted"] = True
    elif observation.tool == "list_files":
        for key in ("entry_count", "protected_entries_omitted"):
            value = evidence.get(key)
            if type(value) is int and value >= 0:
                safe[key] = value
        truncated = evidence.get("truncated")
        if isinstance(truncated, bool):
            safe["truncated"] = truncated
    elif observation.tool == "create_report":
        path = _safe_path(evidence.get("path"))
        if path is not None:
            safe["path"] = path
        size = evidence.get("size")
        if type(size) is int and size >= 0:
            safe["size"] = size

    error = sanitize_text(observation.error, _MAX_ERROR_CHARS)
    if error is not None:
        safe["error"] = error
    return json.dumps(safe, ensure_ascii=False, sort_keys=True)


def _normalize_workspace(workspace: str | Path) -> str:
    return str(Path(workspace).resolve())


class MemoryService:
    """Small SQLite store for workspace-scoped execution history."""

    def __init__(self, db_path: Path | None = None) -> None:
        target = Path(db_path) if db_path is not None else default_memory_db_path()
        self.db_path = validate_memory_db_path(target)
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        self.initialize()

    def initialize(self) -> None:
        with self._lock:
            if self._connection is not None:
                return

            connection: sqlite3.Connection | None = None
            try:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
                connection = sqlite3.connect(
                    self.db_path, timeout=5.0, check_same_thread=False
                )
                connection.row_factory = sqlite3.Row
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute("PRAGMA busy_timeout = 5000")

                version_row = connection.execute("PRAGMA user_version").fetchone()
                version = int(version_row[0]) if version_row else 0
                if version not in (0, MEMORY_SCHEMA_VERSION):
                    raise MemoryPersistenceError(
                        f"unsupported memory schema version: {version}"
                    )

                with connection:
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS tasks (
                            task_id TEXT PRIMARY KEY,
                            objective TEXT NOT NULL,
                            workspace TEXT NOT NULL,
                            status TEXT NOT NULL CHECK (
                                status IN ('pending', 'running', 'completed', 'failed', 'denied')
                            ),
                            summary TEXT,
                            started_at TEXT NOT NULL,
                            completed_at TEXT
                        )
                        """
                    )
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS task_steps (
                            id INTEGER PRIMARY KEY,
                            task_id TEXT NOT NULL,
                            step_number INTEGER NOT NULL CHECK (step_number > 0),
                            tool_name TEXT NOT NULL,
                            status TEXT NOT NULL CHECK (
                                status IN ('pending', 'running', 'succeeded', 'failed', 'denied', 'skipped')
                            ),
                            observation TEXT,
                            created_at TEXT NOT NULL,
                            UNIQUE (task_id, step_number),
                            FOREIGN KEY (task_id) REFERENCES tasks(task_id) ON DELETE CASCADE
                        )
                        """
                    )
                    connection.execute(
                        """
                        CREATE TABLE IF NOT EXISTS observations (
                            id INTEGER PRIMARY KEY,
                            task_id TEXT NOT NULL,
                            observation_type TEXT NOT NULL,
                            content TEXT NOT NULL,
                            created_at TEXT NOT NULL,
                            UNIQUE (task_id, observation_type, content),
                            FOREIGN KEY (task_id) REFERENCES tasks(task_id) ON DELETE CASCADE
                        )
                        """
                    )
                    connection.execute(
                        "CREATE INDEX IF NOT EXISTS idx_tasks_workspace_started "
                        "ON tasks (workspace, started_at DESC)"
                    )
                    connection.execute(
                        "CREATE INDEX IF NOT EXISTS idx_task_steps_task "
                        "ON task_steps (task_id, step_number)"
                    )
                    connection.execute(
                        "CREATE INDEX IF NOT EXISTS idx_observations_task "
                        "ON observations (task_id, created_at)"
                    )
                    connection.execute(
                        f"PRAGMA user_version = {MEMORY_SCHEMA_VERSION}"
                    )
                self._connection = connection
            except MemoryPersistenceError:
                if connection is not None:
                    connection.close()
                raise
            except (OSError, sqlite3.Error, ValueError) as exc:
                if connection is not None:
                    connection.close()
                raise MemoryPersistenceError(
                    f"failed to initialize memory database: {type(exc).__name__}"
                ) from exc

    def _require_connection(self) -> sqlite3.Connection:
        if self._connection is None:
            raise MemoryPersistenceError("memory database connection is closed")
        return self._connection

    def record_task(
        self,
        *,
        task_id: str,
        objective: str,
        workspace: str | Path,
        status: TaskStatus = TaskStatus.RUNNING,
        started_at: str | None = None,
    ) -> None:
        if not task_id or not task_id.strip():
            raise ValueError("task_id must not be blank")
        safe_objective = sanitize_text(objective, _MAX_OBJECTIVE_CHARS) or ""
        safe_workspace = _normalize_workspace(workspace)
        timestamp = started_at or _utc_now_iso()

        with self._lock:
            connection = self._require_connection()
            try:
                with connection:
                    connection.execute(
                        """
                        INSERT INTO tasks (
                            task_id, objective, workspace, status, started_at
                        ) VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            task_id,
                            safe_objective,
                            safe_workspace,
                            status.value,
                            timestamp,
                        ),
                    )
            except sqlite3.IntegrityError as exc:
                raise DuplicateTaskError(
                    f"task '{task_id}' has already been recorded"
                ) from exc
            except sqlite3.Error as exc:
                raise MemoryPersistenceError(
                    f"failed to record task: {type(exc).__name__}"
                ) from exc

    def record_step(
        self,
        *,
        task_id: str,
        step_number: int,
        tool_name: str,
        status: StepStatus,
        observation: ToolObservation | None = None,
    ) -> None:
        if type(step_number) is not int or step_number < 1:
            raise ValueError("step_number must be a positive integer")
        safe_tool = (
            tool_name if tool_name in {"list_files", "read_text", "create_report"}
            else "[unsupported_tool]"
        )
        safe_observation = _observation_summary(observation)
        timestamp = _utc_now_iso()

        with self._lock:
            connection = self._require_connection()
            try:
                with connection:
                    connection.execute(
                        """
                        INSERT INTO task_steps (
                            task_id, step_number, tool_name, status, observation, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(task_id, step_number) DO UPDATE SET
                            tool_name = excluded.tool_name,
                            status = excluded.status,
                            observation = excluded.observation
                        """,
                        (
                            task_id,
                            step_number,
                            safe_tool,
                            status.value,
                            safe_observation,
                            timestamp,
                        ),
                    )
                    if safe_observation is not None:
                        self._insert_observation(
                            connection,
                            task_id,
                            "step_outcome",
                            json.dumps(
                                {
                                    "step_number": step_number,
                                    "tool_name": safe_tool,
                                    "outcome": safe_observation,
                                },
                                ensure_ascii=False,
                                sort_keys=True,
                            ),
                        )
            except sqlite3.Error as exc:
                raise MemoryPersistenceError(
                    f"failed to record task step: {type(exc).__name__}"
                ) from exc

    def _insert_observation(
        self,
        connection: sqlite3.Connection,
        task_id: str,
        observation_type: str,
        content: str,
    ) -> None:
        connection.execute(
            """
            INSERT OR IGNORE INTO observations (
                task_id, observation_type, content, created_at
            ) VALUES (?, ?, ?, ?)
            """,
            (
                task_id,
                _bounded(observation_type, 100),
                _bounded(content, _MAX_OBSERVATION_CHARS),
                _utc_now_iso(),
            ),
        )

    def record_observation(
        self,
        *,
        task_id: str,
        observation_type: str,
        content: str,
    ) -> None:
        safe_content = sanitize_text(content, _MAX_OBSERVATION_CHARS) or ""
        with self._lock:
            connection = self._require_connection()
            try:
                with connection:
                    self._insert_observation(
                        connection, task_id, observation_type, safe_content
                    )
            except sqlite3.Error as exc:
                raise MemoryPersistenceError(
                    f"failed to record observation: {type(exc).__name__}"
                ) from exc

    def finalize_task(
        self,
        *,
        task_id: str,
        status: TaskStatus,
        summary: str | None = None,
        error: str | None = None,
        completed_at: str | None = None,
    ) -> None:
        safe_summary = sanitize_text(summary, _MAX_SUMMARY_CHARS)
        safe_error = sanitize_text(error, _MAX_ERROR_CHARS)
        outcome = json.dumps(
            {
                "status": status.value,
                "summary": safe_summary,
                "error": safe_error,
            },
            ensure_ascii=False,
            sort_keys=True,
        )

        with self._lock:
            connection = self._require_connection()
            try:
                with connection:
                    row = connection.execute(
                        "SELECT completed_at FROM tasks WHERE task_id = ?",
                        (task_id,),
                    ).fetchone()
                    if row is None:
                        raise MemoryPersistenceError(
                            f"cannot finalize unknown task '{task_id}'"
                        )
                    if row["completed_at"] is not None:
                        raise DuplicateTaskError(
                            f"task '{task_id}' has already been finalized"
                        )
                    connection.execute(
                        """
                        UPDATE tasks
                        SET status = ?, summary = ?, completed_at = ?
                        WHERE task_id = ?
                        """,
                        (
                            status.value,
                            safe_summary,
                            completed_at or _utc_now_iso(),
                            task_id,
                        ),
                    )
                    self._insert_observation(
                        connection, task_id, "task_outcome", outcome
                    )
            except (MemoryPersistenceError, DuplicateTaskError):
                raise
            except sqlite3.Error as exc:
                raise MemoryPersistenceError(
                    f"failed to finalize task: {type(exc).__name__}"
                ) from exc

    def _hydrate_task(
        self, connection: sqlite3.Connection, row: sqlite3.Row
    ) -> MemoryTaskRecord:
        task_id = str(row["task_id"])
        steps = connection.execute(
            """
            SELECT id, task_id, step_number, tool_name, status, observation, created_at
            FROM task_steps
            WHERE task_id = ?
            ORDER BY step_number
            """,
            (task_id,),
        ).fetchall()
        observations = connection.execute(
            """
            SELECT id, task_id, observation_type, content, created_at
            FROM observations
            WHERE task_id = ?
            ORDER BY id
            """,
            (task_id,),
        ).fetchall()
        return MemoryTaskRecord(
            task_id=task_id,
            objective=str(row["objective"]),
            workspace=str(row["workspace"]),
            status=TaskStatus(str(row["status"])),
            summary=row["summary"],
            started_at=str(row["started_at"]),
            completed_at=row["completed_at"],
            steps=[
                MemoryStepRecord(
                    id=int(step["id"]),
                    task_id=str(step["task_id"]),
                    step_number=int(step["step_number"]),
                    tool_name=str(step["tool_name"]),
                    status=StepStatus(str(step["status"])),
                    observation=step["observation"],
                    created_at=str(step["created_at"]),
                )
                for step in steps
            ],
            observations=[
                MemoryObservationRecord(
                    id=int(observation["id"]),
                    task_id=str(observation["task_id"]),
                    observation_type=str(observation["observation_type"]),
                    content=str(observation["content"]),
                    created_at=str(observation["created_at"]),
                )
                for observation in observations
            ],
        )

    def get_task(
        self, task_id: str, workspace: str | Path
    ) -> MemoryTaskRecord | None:
        with self._lock:
            connection = self._require_connection()
            try:
                row = connection.execute(
                    """
                    SELECT task_id, objective, workspace, status, summary,
                           started_at, completed_at
                    FROM tasks
                    WHERE task_id = ? AND workspace = ?
                    """,
                    (task_id, _normalize_workspace(workspace)),
                ).fetchone()
                return None if row is None else self._hydrate_task(connection, row)
            except (sqlite3.Error, ValueError) as exc:
                raise MemoryPersistenceError(
                    f"failed to retrieve task: {type(exc).__name__}"
                ) from exc

    def get_recent_tasks(
        self,
        workspace: str | Path,
        limit: int = 20,
        exclude_task_id: str | None = None,
    ) -> list[MemoryTaskRecord]:
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        with self._lock:
            connection = self._require_connection()
            try:
                query = """
                    SELECT task_id, objective, workspace, status, summary,
                           started_at, completed_at
                    FROM tasks
                    WHERE workspace = ?
                """
                parameters: list[object] = [_normalize_workspace(workspace)]
                if exclude_task_id is not None:
                    query += " AND task_id != ?"
                    parameters.append(exclude_task_id)
                query += """
                    ORDER BY started_at DESC, task_id DESC
                    LIMIT ?
                """
                parameters.append(limit)
                rows = connection.execute(
                    query, parameters
                ).fetchall()
                return [self._hydrate_task(connection, row) for row in rows]
            except (sqlite3.Error, ValueError) as exc:
                raise MemoryPersistenceError(
                    f"failed to retrieve task history: {type(exc).__name__}"
                ) from exc

    def close(self) -> None:
        with self._lock:
            if self._connection is None:
                return
            try:
                self._connection.close()
            except sqlite3.Error as exc:
                raise MemoryPersistenceError(
                    f"failed to close memory database: {type(exc).__name__}"
                ) from exc
            finally:
                self._connection = None

    def __enter__(self) -> "MemoryService":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
