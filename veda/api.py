import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
from urllib.parse import urlsplit

from pydantic import ValidationError

from .config import VedaConfig
from .conversation import (
    MAX_CONVERSATION_MESSAGE_LENGTH,
    MAX_CONVERSATION_REQUEST_BYTES,
    MAX_CONVERSATION_SESSION_ID_LENGTH,
    ConversationService,
)
from .llm import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMError,
    LLMNetworkError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMProvider,
    SUPPORTED_PROVIDERS,
    create_llm_provider,
)
from .planner import LLMPlanner, PlanValidationError, Planner, create_planner
from .runtime import AgentRuntime

_LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}
_MAX_REQUEST_BYTES = 8192
_MAX_OBJECTIVE_LENGTH = 4000


def _is_local_host(value: str | None) -> bool:
    if not value:
        return False
    try:
        host = urlsplit(f"//{value}")
        return (
            host.hostname in _LOCAL_HOSTS
            and host.username is None
            and host.password is None
            and not host.path
        )
    except ValueError:
        return False


def _is_local_origin(value: str | None) -> bool:
    if value is None:
        return True
    try:
        origin = urlsplit(value)
    except ValueError:
        return False
    return (
        origin.scheme == "http"
        and origin.hostname in _LOCAL_HOSTS
        and origin.username is None
        and origin.password is None
        and not origin.path
        and not origin.query
        and not origin.fragment
    )


def create_server(
    config: VedaConfig,
    port: int = 8765,
    planner: Planner | None = None,
    conversation_provider: LLMProvider | None = None,
) -> ThreadingHTTPServer:
    resolved_planner = planner if planner is not None else create_planner(config)
    if conversation_provider is None:
        if isinstance(resolved_planner, LLMPlanner):
            conversation_provider = resolved_planner.provider
        elif config.provider == "groq":
            conversation_provider = create_llm_provider(
                config.provider,
                model=config.model,
                timeout=config.timeout,
            )
    conversation_service = (
        ConversationService(conversation_provider)
        if conversation_provider is not None
        else None
    )
    runtime = AgentRuntime(
        workspace=config.workspace,
        approve_write=config.approve_write,
        planner=resolved_planner,
        memory_db_path=config.resolved_memory_db_path(),
    )

    class VedaHTTPServer(ThreadingHTTPServer):
        def server_close(self) -> None:
            try:
                super().server_close()
            finally:
                runtime.close()

    class VedaApiHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _local_request_allowed(self) -> bool:
            return _is_local_host(self.headers.get("Host")) and _is_local_origin(
                self.headers.get("Origin")
            )

        def do_GET(self) -> None:
            if not self._local_request_allowed():
                self._send_json(403, {"error": "local requests only"})
                return
            if urlsplit(self.path).path != "/api/health":
                self._send_json(404, {"error": "not found"})
                return
            self._send_json(
                200,
                {
                    "status": "ok",
                    "runtime": "v1",
                    "write_approval_enabled": runtime.approve_write,
                },
            )

        def do_POST(self) -> None:
            if not self._local_request_allowed():
                self._send_json(403, {"error": "local requests only"})
                return
            request_path = urlsplit(self.path).path
            if request_path == "/api/conversations":
                self._handle_conversation()
                return
            if request_path != "/api/tasks":
                self._send_json(404, {"error": "not found"})
                return
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0]
            if content_type.strip().lower() != "application/json":
                self._send_json(415, {"error": "application/json is required"})
                return
            try:
                content_length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._send_json(400, {"error": "a valid Content-Length is required"})
                return
            if content_length < 1:
                self._send_json(400, {"error": "request body is required"})
                return
            if content_length > _MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "request body exceeds the size limit"})
                return
            try:
                payload = json.loads(self.rfile.read(content_length))
            except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
                self._send_json(400, {"error": "request body must be valid JSON"})
                return
            if (
                not isinstance(payload, dict)
                or set(payload) != {"objective"}
                or not isinstance(payload["objective"], str)
            ):
                self._send_json(
                    400,
                    {"error": "request must contain only a string objective"},
                )
                return
            objective = payload["objective"]
            if len(objective) > _MAX_OBJECTIVE_LENGTH:
                self._send_json(413, {"error": "objective exceeds the size limit"})
                return

            try:
                result = runtime.run(objective)
            except ValidationError:
                self._send_json(400, {"error": "objective must not be blank"})
                return
            except PlanValidationError as exc:
                self._send_json(
                    422,
                    {
                        "error": "plan validation failed",
                        "detail": str(exc),
                    },
                )
                return
            except LLMRateLimitError as exc:
                self._send_json(
                    429,
                    {
                        "error": "LLM provider rate limit exceeded",
                        "detail": type(exc).__name__,
                    },
                )
                return
            except LLMError as exc:
                self._send_json(
                    502,
                    {
                        "error": "LLM planning failed",
                        "detail": type(exc).__name__,
                    },
                )
                return
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                self._send_json(
                    500,
                    {
                        "error": "V1 runtime failed",
                        "detail": type(exc).__name__,
                    },
                )
                return

            self._send_json(
                200,
                {
                    "task_id": result.task_id,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "result": result.model_dump(mode="json"),
                },
            )

        def _handle_conversation(self) -> None:
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0]
            if content_type.strip().lower() != "application/json":
                self._send_json(415, {"error": "application/json is required"})
                return
            try:
                content_length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._send_json(
                    400, {"error": "a valid Content-Length is required"}
                )
                return
            if content_length < 1:
                self._send_json(400, {"error": "request body is required"})
                return
            if content_length > MAX_CONVERSATION_REQUEST_BYTES:
                self._send_json(
                    413, {"error": "request body exceeds the size limit"}
                )
                return
            try:
                payload = json.loads(self.rfile.read(content_length))
            except (json.JSONDecodeError, UnicodeDecodeError, RecursionError):
                self._send_json(
                    400, {"error": "request body must be valid JSON"}
                )
                return
            if (
                not isinstance(payload, dict)
                or set(payload) != {"session_id", "message"}
                or not isinstance(payload["session_id"], str)
                or not isinstance(payload["message"], str)
            ):
                self._send_json(
                    400,
                    {
                        "error": (
                            "request must contain only string session_id and message"
                        )
                    },
                )
                return

            session_id = payload["session_id"].strip()
            message = payload["message"].strip()
            if not session_id or len(session_id) > MAX_CONVERSATION_SESSION_ID_LENGTH:
                self._send_json(
                    400, {"error": "session_id is empty or too long"}
                )
                return
            if not message:
                self._send_json(400, {"error": "message must not be empty"})
                return
            if len(message) > MAX_CONVERSATION_MESSAGE_LENGTH:
                self._send_json(
                    413, {"error": "message exceeds the size limit"}
                )
                return
            if conversation_service is None:
                self._send_json(
                    503,
                    {"error": "conversation requires an enabled LLM provider"},
                )
                return

            try:
                answer = conversation_service.respond(session_id, message)
            except ValueError as exc:
                self._send_json(400, {"error": str(exc)})
                return
            except LLMRateLimitError:
                self._send_json(
                    429, {"error": "conversation provider rate limit exceeded"}
                )
                return
            except LLMTimeoutError:
                self._send_json(
                    504, {"error": "conversation provider request timed out"}
                )
                return
            except LLMConfigurationError:
                self._send_json(
                    503, {"error": "conversation provider is unavailable"}
                )
                return
            except LLMAuthenticationError:
                self._send_json(
                    502, {"error": "conversation provider authentication failed"}
                )
                return
            except LLMNetworkError:
                self._send_json(
                    502, {"error": "conversation provider could not be reached"}
                )
                return
            except LLMError:
                self._send_json(
                    502, {"error": "conversation provider returned an error"}
                )
                return

            self._send_json(
                200,
                {"session_id": session_id, "response": answer},
            )

    return VedaHTTPServer(("127.0.0.1", port), VedaApiHandler)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the local-only VEDA V1 HTTP API"
    )
    parser.add_argument("--workspace", required=True, help="authorized workspace")
    parser.add_argument(
        "--approve-write",
        action="store_true",
        help="approve V1 creation of PROJECT_SUMMARY.md only",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--provider",
        choices=list(SUPPORTED_PROVIDERS),
        default=None,
        help="planner provider ('mock' or 'groq'; defaults to VEDA_PROVIDER or 'mock')",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="model ID for the selected LLM provider (defaults to VEDA_MODEL)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="LLM request timeout in seconds (defaults to VEDA_TIMEOUT)",
    )
    return parser


def api_main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    config_kwargs: dict[str, object] = {
        "workspace": Path(args.workspace),
        "approve_write": args.approve_write,
    }
    if args.provider is not None:
        config_kwargs["provider"] = args.provider
    if args.model is not None:
        config_kwargs["model"] = args.model
    if args.timeout is not None:
        config_kwargs["timeout"] = args.timeout

    try:
        config = VedaConfig(**config_kwargs)
        server = create_server(config, args.port)
    except (OSError, ValidationError, ValueError, LLMConfigurationError) as exc:
        print(f"API configuration error: {exc}", file=sys.stderr)
        return 2

    print(
        f"VEDA V1 API listening on http://127.0.0.1:{server.server_port} "
        f"for workspace {config.workspace}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping VEDA V1 API.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(api_main())
