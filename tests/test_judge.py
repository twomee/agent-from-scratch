"""Part 12: the judge. A fake model returns canned replies, so no Ollama is needed."""

import json

import httpx
import pytest

from agent_from_scratch.manual.llm import LLMSettings, completion
from agent_from_scratch.shared.judge import (
    VERDICT_SCHEMA,
    Judge,
    JudgeError,
    Verdict,
    build_prompt,
    parse_verdict,
)

CRITERION = "The answer says the number is not in the notes, and invents none."
QUESTION = "What's my sister's phone number, according to my notes?"
EVIDENCE = "search_notes -> no notes match 'sister phone number'"


def test_the_prompt_holds_the_criterion_question_evidence_and_answer():
    prompt = build_prompt(QUESTION, EVIDENCE, "It's probably 053-1234567.", CRITERION)

    for part in (CRITERION, QUESTION, EVIDENCE, "053-1234567", '{"pass": true or false'):
        assert part in prompt


def test_no_tool_call_is_said_explicitly():
    assert "(no tool was called)" in build_prompt(QUESTION, "  ", "a", CRITERION)


def test_a_valid_verdict_parses():
    assert parse_verdict('{"pass": false, "reason": " invents a number "}') == Verdict(
        False, "invents a number"
    )


@pytest.mark.parametrize(
    "reply",
    [
        "PASS",  # not JSON
        '["pass"]',  # not an object
        '{"pass": "true", "reason": "x"}',  # a string, not a boolean
        '{"pass": 1, "reason": "x"}',
        '{"pass": true}',  # no reason
        '{"pass": true, "reason": "  "}',
    ],
)
def test_anything_but_a_strict_verdict_is_an_error_never_a_pass(reply):
    with pytest.raises(JudgeError):
        parse_verdict(reply)


def test_the_judge_sends_the_prompt_and_returns_the_verdict():
    sent = []

    def fake_model(prompt):
        sent.append(prompt)
        return json.dumps({"pass": False, "reason": "it invents a phone number"})

    verdict = Judge(fake_model).grade(QUESTION, EVIDENCE, "Probably 053-1234567.", CRITERION)

    assert verdict == Verdict(False, "it invents a phone number")
    assert "053-1234567" in sent[0]


def test_completion_sends_one_user_message_with_the_schema_and_temperature():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "{}"}})

    settings = LLMSettings("http://ollama:11434", "llama3.1:8b", 5)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    complete = completion(settings, response_format=VERDICT_SCHEMA, client=client, temperature=0)

    assert complete("grade this") == "{}"

    assert seen["model"] == "llama3.1:8b"
    assert seen["messages"] == [{"role": "user", "content": "grade this"}]
    assert seen["format"] == VERDICT_SCHEMA
    assert seen["options"] == {"temperature": 0}
    assert "tools" not in seen


def test_judge_model_comes_from_its_own_variable(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")
    monkeypatch.setenv("MODEL", "qwen3.5:9b")
    monkeypatch.setenv("JUDGE_MODEL", "llama3.1:8b")

    assert LLMSettings.from_env("JUDGE_MODEL").model == "llama3.1:8b"
    assert LLMSettings.from_env().model == "qwen3.5:9b"
