"""The only module that talks HTTP to Ollama.

Everything else in the project calls `chat()` and never knows about URLs, JSON or HTTP.
That boundary is what lets you test the agent loop later with a fake LLM.
"""

import os
from dataclasses import dataclass

import httpx


class LLMError(Exception):
    """Talking to the model failed: Ollama down, timeout, bad status, or a bad response.

    The message must say what failed in words a developer can act on (which URL, which status),
    but never include the prompt: it can hold personal data.

    retryable (Part 6): True when the same request may work if sent again (timeout, connection
    refused, 429, 5xx). False when it never will (404 model not found, 400 bad request, a
    broken response): retrying a permanent failure only wastes time.
    """

    def __init__(self, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.retryable = retryable


@dataclass(frozen=True)
class LLMSettings:
    base_url: str  # e.g. http://localhost:11434
    model: str  # e.g. qwen3.5:9b
    timeout_seconds: float

    @classmethod
    def from_env(cls, model_variable: str = "MODEL") -> "LLMSettings":
        """Read OLLAMA_URL, the model and LLM_TIMEOUT_SECONDS from the environment.

        model_variable: which variable names the model. Part 12's judge reads JUDGE_MODEL: the
        same server, a different model.
        """
        return cls(
            base_url=_require("OLLAMA_URL").rstrip("/"),
            model=_require(model_variable),
            timeout_seconds=_timeout(),
        )


class MissingSettingError(RuntimeError):
    """A required environment variable is missing or invalid."""


# Defaults for knobs, never for identities: there is no correct default for which server or
# which model to talk to (a wrong guess fails silently), but 120 s suits almost every setup.
DEFAULT_TIMEOUT_SECONDS = 120.0


def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise MissingSettingError(f"{name} environment variable is not set")
    return value


def _timeout() -> float:
    raw = os.environ.get("LLM_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_SECONDS
    try:
        seconds = float(raw)
    except ValueError:
        raise MissingSettingError(f"LLM_TIMEOUT_SECONDS must be a number, got {raw!r}") from None
    if seconds <= 0:
        raise MissingSettingError(f"LLM_TIMEOUT_SECONDS must be positive, got {raw!r}")
    return seconds


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    *,
    settings: LLMSettings,
    client: httpx.Client | None = None,
    think: bool = False,
    response_format: dict | None = None,
    **options,
) -> dict:
    """POST /api/chat, return the parsed response. Raise a clear error on HTTP failure.

    Args:
        messages: the whole conversation so far (Part 2: this list IS the memory).
        tools: tool schemas (Part 4). Leave it out of the request body when None.
        settings: where the model is, which model, how long to wait.
        client: an httpx.Client to send with. Tests pass one built on httpx.MockTransport,
            so no real Ollama is needed. When None, create one for this call.
        **options: Ollama `options` (num_ctx, temperature, seed, stop...).

    Returns:
        The whole response dict, not only the text: later parts need prompt_eval_count,
        eval_count and the durations.

    TODO, in order:
    1. Build the request body: model, messages, "stream": false, "think": false, and
       "tools" / "options" only when they were given.
    2. POST it to {base_url}/api/chat with the timeout from settings.
    3. Turn every failure into LLMError, with the original exception chained (`raise ... from`):
       - connection refused (Ollama not running),
       - timeout,
       - a non-2xx status (include the status code and Ollama's error text),
       - a body that isn't JSON, or has no "message".
    4. Return the parsed JSON.

    Question to answer in a comment: why is "stream": false the right choice for now, and
    what would you lose by never streaming in a real chat UI?
    """
    # think (Part 8): off by default; the eval compares both, to see if thinking earns its tokens.
    body: dict = {"model": settings.model, "messages": messages, "stream": False, "think": think}
    if tools:
        body["tools"] = tools
    if response_format is not None:
        # Part 12: a JSON schema. Ollama constrains the reply to match it (structured output),
        # so the judge's verdict almost always parses. Your code still checks it.
        body["format"] = response_format
    if options:
        body["options"] = options

    url = f"{settings.base_url}/api/chat"
    owns_client = client is None
    http = client or httpx.Client()
    try:
        response = http.post(url, json=body, timeout=settings.timeout_seconds)
    except httpx.TimeoutException as error:
        raise LLMError(
            f"no answer from {url} within {settings.timeout_seconds}s", retryable=True
        ) from error
    except httpx.TransportError as error:  # connection refused, DNS, reset...
        raise LLMError(
            f"cannot reach {url} (is Ollama running?): {error}", retryable=True
        ) from error
    finally:
        if owns_client:
            http.close()

    if response.is_error:
        status = response.status_code
        raise LLMError(
            f"{url} returned {status}: {_error_text(response)}",
            retryable=status == 429 or status >= 500,  # busy or broken now, maybe not later
        )
    try:
        data = response.json()
    except ValueError as error:
        raise LLMError(f"{url} returned a body that is not JSON") from error
    if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
        raise LLMError(f"{url} returned JSON without a 'message' object")
    return data


def _error_text(response: httpx.Response) -> str:
    """Ollama puts the reason in {"error": "..."}; fall back to the raw text, kept short."""
    try:
        return str(response.json().get("error", response.text))[:200]
    except ValueError:
        return response.text[:200]


def completion(
    settings: LLMSettings,
    *,
    response_format: dict | None = None,
    client: httpx.Client | None = None,
    **options,
):
    """prompt -> reply text, one user message, no tools (Part 12: the judge's model call).

    Returns a plain function, so code in shared/ can take it without importing this module.
    """

    def complete(prompt: str) -> str:
        reply = chat(
            [{"role": "user", "content": prompt}],
            settings=settings,
            client=client,
            response_format=response_format,
            **options,
        )
        return reply["message"].get("content") or ""

    return complete
