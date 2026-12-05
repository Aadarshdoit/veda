from dataclasses import dataclass
import json
import math
import os
from typing import Any, Callable, Literal, Protocol, Sequence
import urllib.error
import urllib.request

DEFAULT_PROVIDER = "mock"
SUPPORTED_PROVIDERS = ("mock", "groq")
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_LLM_TIMEOUT = 30.0

_MAX_ERROR_BODY_BYTES = 4096
_MAX_RESPONSE_BYTES = 262144


class LLMError(RuntimeError):
    """Base error for LLM provider failures."""


class LLMConfigurationError(LLMError):
    """Raised when provider configuration or credentials are missing/invalid."""


class LLMAuthenticationError(LLMError):
    """Raised when the provider rejects authentication credentials."""


class LLMRateLimitError(LLMError):
    """Raised when the provider rate limit is exceeded."""


class LLMNetworkError(LLMError):
    """Raised when a network or timeout failure occurs."""


class LLMTimeoutError(LLMNetworkError):
    """Raised when a provider request times out."""


class LLMProviderError(LLMError):
    """Raised when the provider returns an HTTP error status."""


class LLMResponseError(LLMError):
    """Raised when the provider returns malformed or unexpected output."""


@dataclass(frozen=True)
class LLMMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class LLMResponse:
    content: str
    model: str
    provider: str


class LLMProvider(Protocol):
    @property
    def provider_name(self) -> str: ...

    @property
    def model_id(self) -> str: ...

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse: ...


def _extract_error_detail(raw_body: bytes) -> str | None:
    if not raw_body:
        return None
    try:
        parsed = json.loads(raw_body.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    error = parsed.get("error")
    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str) and message.strip():
            return " ".join(message.strip().split())[:200]
    return None


class GroqLLMProvider:
    provider_name = "groq"

    def __init__(
        self,
        model: str = DEFAULT_GROQ_MODEL,
        api_key: str | None = None,
        timeout: float = DEFAULT_LLM_TIMEOUT,
        base_url: str = DEFAULT_GROQ_BASE_URL,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise LLMConfigurationError("model must not be blank")
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise LLMConfigurationError("timeout must be a positive number")
        if not isinstance(base_url, str) or not (
            base_url.startswith("https://") or base_url.startswith("http://")
        ):
            raise LLMConfigurationError("base_url must be an HTTP(S) URL")

        resolved_key = (
            api_key if api_key is not None else os.environ.get("GROQ_API_KEY")
        )
        if not isinstance(resolved_key, str) or not resolved_key.strip():
            raise LLMConfigurationError(
                "GROQ_API_KEY environment variable is required for Groq provider"
            )

        self._model_id = model.strip()
        self._api_key = resolved_key.strip()
        self.timeout = float(timeout)
        self.base_url = base_url
        self._opener = opener or urllib.request.urlopen

    def __repr__(self) -> str:
        return (
            f"GroqLLMProvider(model={self._model_id!r}, "
            f"timeout={self.timeout!r}, base_url={self.base_url!r})"
        )

    @property
    def model_id(self) -> str:
        return self._model_id

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        if not messages:
            raise LLMConfigurationError("at least one message is required")

        payload: dict[str, Any] = {
            "model": self._model_id,
            "messages": [
                {"role": message.role, "content": message.content}
                for message in messages
            ],
            "temperature": temperature,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        request = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "veda/0.1.0",
            },
            method="POST",
        )

        try:
            with self._opener(request, timeout=self.timeout) as response:
                raw_bytes = response.read(_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            error_body = b""
            try:
                error_body = exc.read(_MAX_ERROR_BODY_BYTES)
            except OSError:
                pass
            detail = _extract_error_detail(error_body)
            suffix = f": {detail}" if detail else ""
            if exc.code in (401, 403):
                raise LLMAuthenticationError(
                    f"Groq authentication failed (HTTP {exc.code}){suffix}"
                ) from exc
            if exc.code == 429:
                raise LLMRateLimitError(
                    f"Groq rate limit exceeded (HTTP 429){suffix}"
                ) from exc
            raise LLMProviderError(
                f"Groq API error (HTTP {exc.code}){suffix}"
            ) from exc
        except TimeoutError as exc:
            raise LLMTimeoutError(
                "Groq network request failed (TimeoutError)"
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise LLMTimeoutError(
                    "Groq network request failed (TimeoutError)"
                ) from exc
            raise LLMNetworkError(
                f"Groq network request failed ({type(exc).__name__})"
            ) from exc
        except OSError as exc:
            raise LLMNetworkError(
                f"Groq network request failed ({type(exc).__name__})"
            ) from exc

        if len(raw_bytes) > _MAX_RESPONSE_BYTES:
            raise LLMResponseError("Groq response exceeded size limit")

        try:
            decoded = raw_bytes.decode("utf-8")
            data = json.loads(decoded)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMResponseError("Groq returned invalid JSON") from exc

        if not isinstance(data, dict):
            raise LLMResponseError("Groq response payload must be a JSON object")

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMResponseError("Groq response is missing choices")

        first = choices[0]
        if not isinstance(first, dict):
            raise LLMResponseError("Groq response choice is malformed")

        message = first.get("message")
        if not isinstance(message, dict):
            raise LLMResponseError("Groq response message is missing")

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMResponseError("Groq response content is missing or empty")

        response_model = data.get("model")
        resolved_model = (
            response_model
            if isinstance(response_model, str) and response_model.strip()
            else self._model_id
        )
        return LLMResponse(
            content=content,
            model=resolved_model,
            provider=self.provider_name,
        )


def create_llm_provider(
    provider: str,
    *,
    model: str = DEFAULT_GROQ_MODEL,
    timeout: float = DEFAULT_LLM_TIMEOUT,
    api_key: str | None = None,
) -> LLMProvider:
    normalized = provider.strip().lower() if isinstance(provider, str) else ""
    if normalized == "groq":
        return GroqLLMProvider(model=model, api_key=api_key, timeout=timeout)
    raise LLMConfigurationError(f"unsupported LLM provider: {provider!r}")
