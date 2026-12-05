"""Tests for llm.py. None of them needs a running Ollama.

How to fake the server: httpx.MockTransport takes a function `handler(request) -> httpx.Response`.
Build `httpx.Client(transport=httpx.MockTransport(handler))` and pass it to chat(client=...).
Inside the handler you can inspect what chat() sent: request.url, json.loads(request.content).

Remove each skip as you implement the test.
"""

import json

import httpx
import pytest

from agent_from_scratch.manual.llm import (
    DEFAULT_TIMEOUT_SECONDS,
    LLMError,
    LLMSettings,
    MissingSettingError,
    chat,
)


@pytest.fixture
def env(monkeypatch):
    """A complete environment; each test removes or changes what it needs."""
    monkeypatch.setenv("OLLAMA_URL", "http://localhost:11434/")
    monkeypatch.setenv("MODEL", "qwen3.5:9b")
    monkeypatch.delenv("LLM_TIMEOUT_SECONDS", raising=False)
    return monkeypatch


# ---------------------------------------------------------------- settings
def test_settings_are_read_from_the_environment(env):
    env.setenv("LLM_TIMEOUT_SECONDS", "30")

    settings = LLMSettings.from_env()

    assert settings == LLMSettings("http://localhost:11434", "qwen3.5:9b", 30.0)


def test_timeout_has_a_default_because_it_is_a_knob(env):
    assert LLMSettings.from_env().timeout_seconds == DEFAULT_TIMEOUT_SECONDS


@pytest.mark.parametrize("missing", ["OLLAMA_URL", "MODEL"])
def test_a_missing_identity_setting_fails_loudly(env, missing):
    env.delenv(missing)

    with pytest.raises(MissingSettingError, match=missing):
        LLMSettings.from_env()


@pytest.mark.parametrize("bad", ["abc", "0", "-5"])
def test_a_bad_timeout_is_rejected(env, bad):
    env.setenv("LLM_TIMEOUT_SECONDS", bad)

    with pytest.raises(MissingSettingError, match="LLM_TIMEOUT_SECONDS"):
        LLMSettings.from_env()


# ---------------------------------------------------------------- the request chat() sends
SETTINGS = LLMSettings("http://ollama.test", "qwen3.5:9b", 5.0)
MESSAGES = [{"role": "user", "content": "hi"}]
OK = {
    "message": {"role": "assistant", "content": "Hello!"},
    "done": True,
    "prompt_eval_count": 18,
    "eval_count": 3,
}


class FakeOllama:
    """A fake server: records what chat() sent, answers with a fixed response or raises."""

    def __init__(self, status=200, body=OK, raises=None):
        self.status, self.body, self.raises = status, body, raises
        self.requests = []

    def handler(self, request):
        self.requests.append(request)
        if self.raises:
            raise self.raises
        if isinstance(self.body, str):
            return httpx.Response(self.status, text=self.body)
        return httpx.Response(self.status, json=self.body)

    def client(self):
        return httpx.Client(transport=httpx.MockTransport(self.handler))

    def sent(self):
        return json.loads(self.requests[-1].content)


def test_sends_model_messages_and_no_streaming_or_thinking():
    server = FakeOllama()

    chat(MESSAGES, settings=SETTINGS, client=server.client())

    assert str(server.requests[-1].url) == "http://ollama.test/api/chat"
    assert server.sent() == {
        "model": "qwen3.5:9b",
        "messages": MESSAGES,
        "stream": False,
        "think": False,
    }


def test_tools_and_options_are_sent_only_when_given():
    server = FakeOllama()
    tools = [{"type": "function", "function": {"name": "t", "parameters": {"type": "object"}}}]

    chat(MESSAGES, tools, settings=SETTINGS, client=server.client(), num_ctx=8192)

    assert server.sent()["tools"] == tools
    assert server.sent()["options"] == {"num_ctx": 8192}


# ---------------------------------------------------------------- the response
def test_returns_the_whole_response_including_token_counts():
    result = chat(MESSAGES, settings=SETTINGS, client=FakeOllama().client())

    assert result == OK  # not just the text: later parts need the counters


# ---------------------------------------------------------------- failures -> LLMError
def test_ollama_not_running_raises_llm_error():
    server = FakeOllama(raises=httpx.ConnectError("connection refused"))

    with pytest.raises(LLMError, match="is Ollama running"):
        chat(MESSAGES, settings=SETTINGS, client=server.client())


def test_a_timeout_raises_llm_error():
    server = FakeOllama(raises=httpx.ReadTimeout("slow"))

    with pytest.raises(LLMError, match="within 5.0s"):
        chat(MESSAGES, settings=SETTINGS, client=server.client())


def test_an_error_status_raises_llm_error_with_the_status():
    server = FakeOllama(status=404, body={"error": "model 'x' not found"})

    with pytest.raises(LLMError, match="404: model 'x' not found"):
        chat(MESSAGES, settings=SETTINGS, client=server.client())


@pytest.mark.parametrize("body", ["not json", {"done": True}, ["a", "list"]])
def test_a_response_without_message_raises_llm_error(body):
    server = FakeOllama(body=body)

    with pytest.raises(LLMError):
        chat(MESSAGES, settings=SETTINGS, client=server.client())


def test_the_prompt_never_appears_in_error_messages():
    # Prompts can hold personal data; errors end up in logs.
    server = FakeOllama(status=500, body={"error": "boom"})
    secret = [{"role": "user", "content": "my card is 4111"}]

    with pytest.raises(LLMError) as raised:
        chat(secret, settings=SETTINGS, client=server.client())

    assert "4111" not in str(raised.value)


# ---------------------------------------------------------------- Part 6: retryable or not
@pytest.mark.parametrize(
    ("status", "retryable"),
    [(500, True), (503, True), (429, True), (404, False), (400, False)],
)
def test_server_errors_are_retryable_client_errors_are_not(status, retryable):
    server = FakeOllama(status=status, body={"error": "x"})

    with pytest.raises(LLMError) as raised:
        chat(MESSAGES, settings=SETTINGS, client=server.client())

    assert raised.value.retryable is retryable


@pytest.mark.parametrize(
    "error", [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")], ids=["down", "timeout"]
)
def test_network_failures_are_retryable(error):
    with pytest.raises(LLMError) as raised:
        chat(MESSAGES, settings=SETTINGS, client=FakeOllama(raises=error).client())

    assert raised.value.retryable


def test_a_broken_response_is_not_retryable():
    with pytest.raises(LLMError) as raised:
        chat(MESSAGES, settings=SETTINGS, client=FakeOllama(body="not json").client())

    assert not raised.value.retryable


def test_thinking_is_off_by_default_and_can_be_turned_on():
    server = FakeOllama()

    chat(MESSAGES, settings=SETTINGS, client=server.client())
    assert server.sent()["think"] is False

    chat(MESSAGES, settings=SETTINGS, client=server.client(), think=True)
    assert server.sent()["think"] is True
