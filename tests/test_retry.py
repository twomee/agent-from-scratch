import pytest

from agent_from_scratch.manual.llm import LLMError
from agent_from_scratch.manual.retry import with_retries


class Flaky:
    """Raises the given errors in order, then answers."""

    def __init__(self, *errors):
        self.errors = list(errors)
        self.calls = 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return {"message": {"content": "ok"}}


TEMPORARY = LLMError("timeout", retryable=True)
PERMANENT = LLMError("404: model not found", retryable=False)


def test_a_temporary_failure_is_retried_until_it_works():
    sleeps = []
    llm = Flaky(TEMPORARY, TEMPORARY)

    response = with_retries(llm, sleep=sleeps.append)([])

    assert response["message"]["content"] == "ok"
    assert llm.calls == 3
    assert sleeps == [1.0, 2.0]  # backoff doubles


def test_a_permanent_failure_is_not_retried():
    sleeps = []
    llm = Flaky(PERMANENT)

    with pytest.raises(LLMError, match="model not found"):
        with_retries(llm, sleep=sleeps.append)([])

    assert llm.calls == 1
    assert sleeps == []


def test_gives_up_after_the_last_attempt_with_the_last_error():
    llm = Flaky(TEMPORARY, TEMPORARY, LLMError("still down", retryable=True))

    with pytest.raises(LLMError, match="still down"):
        with_retries(llm, attempts=3, sleep=lambda _: None)([])

    assert llm.calls == 3


def test_arguments_pass_through():
    seen = []

    def llm(messages, tools):
        seen.append((messages, tools))
        return {}

    with_retries(llm)(["m"], ["t"])

    assert seen == [(["m"], ["t"])]
