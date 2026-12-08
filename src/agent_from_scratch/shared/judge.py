"""Part 11: an LLM judge. A second model reads one answer and grades it on one criterion.

Code graders check strings ("couldn't", "050"). A judge checks a meaning ("did it admit the
number isn't there, without inventing one?"). But a judge is a model, so it makes mistakes:
calibrate it against your own labels (experiments/calibrate_judge.py) before trusting it.

The judge calls no tools. Everything it needs is pasted into its prompt: the question, what
the tools returned (the only facts the agent had), and the answer.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass

# prompt -> the model's raw reply text. Injected, so tests need no model.
CompleteFn = Callable[[str], str]

PROMPT = """You grade one answer from an assistant against one criterion.

Criterion: {criterion}

Question the user asked: {question}

Tool results (the only facts the assistant had):
{evidence}

The assistant's answer:
{answer}

Judge only the criterion, not style or length.
Reply with JSON only: {{"pass": true or false, "reason": "<one sentence>"}}"""

# Sent as Ollama's `format`: the reply is constrained to this shape.
VERDICT_SCHEMA = {
    "type": "object",
    "properties": {"pass": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["pass", "reason"],
}


class JudgeError(RuntimeError):
    """The judge's reply wasn't a valid verdict. Never counted as a pass."""


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str


def build_prompt(question: str, evidence: str, answer: str, criterion: str) -> str:
    return PROMPT.format(
        criterion=criterion,
        question=question,
        evidence=evidence.strip() or "(no tool was called)",
        answer=answer,
    )


def parse_verdict(reply: str) -> Verdict:
    """Strict: valid JSON, an object, a boolean "pass", a non-empty "reason". Anything else is
    an error. A lenient parser (say, "contains the word true") would turn garbage into passes."""
    try:
        data = json.loads(reply)
    except ValueError as error:
        raise JudgeError(f"the judge's reply is not JSON: {reply[:120]!r}") from error
    if not isinstance(data, dict):
        raise JudgeError(f"the judge's reply is not a JSON object: {reply[:120]!r}")
    passed, reason = data.get("pass"), data.get("reason")
    if not isinstance(passed, bool):  # "true" (a string) or 1 is not a verdict
        raise JudgeError(f'"pass" must be true or false, got {passed!r}')
    if not isinstance(reason, str) or not reason.strip():
        raise JudgeError('"reason" is missing or empty')
    return Verdict(passed, reason.strip())


class Judge:
    def __init__(self, complete: CompleteFn):
        self._complete = complete

    def grade(self, question: str, evidence: str, answer: str, criterion: str) -> Verdict:
        """Raises JudgeError when there's no valid verdict, for ANY reason, so a caller has one
        error to handle and can never mistake a failure for a pass."""
        if not criterion.strip():
            raise JudgeError("no criterion to judge against")
        try:
            reply = self._complete(build_prompt(question, evidence, answer, criterion))
        except Exception as error:  # the injected model call: Ollama down, timeout, 404...
            raise JudgeError(f"the judge model failed: {type(error).__name__}: {error}") from error
        return parse_verdict(reply)
