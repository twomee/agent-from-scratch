"""The agent loop with native tool calling (Part 4), made to survive real models (Parts 5-6).

The model decides the next step: answer, or ask for tools. Our code runs the tools, appends the
results, and asks again. That loop is the whole idea of an agent; every framework wraps it.

Every way a run can go wrong gets one explicit response (Part 6):

| Failure                          | Response                                            |
|----------------------------------|-----------------------------------------------------|
| unknown tool                     | tell the model the valid names; stop if it persists |
| invalid arguments                | tell the model what's wrong, before running the tool|
| tool raises                      | tell the model the error (Part 5)                   |
| the same call again and again    | stop: loop_detected                                 |
| too many turns                   | stop: max_turns                                     |
| the LLM call fails               | stop: llm_error (retries happen in retry.py)        |
| huge tool output                 | cut it, so it can't push the history out            |

Every stop says why (stop_reason). Never a made-up answer.
"""

import json
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from agent_from_scratch.manual.llm import LLMError
from agent_from_scratch.manual.validation import validate
from agent_from_scratch.shared.result import AgentResult, ToolCallRecord
from agent_from_scratch.shared.tools import DENIED, Tool
from agent_from_scratch.shared.trace import NullTracer, Tracer

# llm(messages, tool_schemas) -> Ollama's response dict (llm.chat with settings bound, or a fake).
LLMFn = Callable[[list[dict], list[dict]], dict]

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the tools for facts you can't know (the time, the "
    "user's notes). For ANY arithmetic, even simple, call the calculate tool: never compute "
    "in your head. Answer from the tool results, briefly."
)
# Part 8: "and for arithmetic" was not enough. The model skipped calculate on easy math
# (trip: 6h10m; percent) and was right by luck. Answers that must be exact (refunds) need the
# tool every time, so the eval requires it and the prompt says it explicitly.
MAX_TURNS = 10
MAX_ERROR_CHARS = 200  # enough to act on; a long error wastes context
MAX_RESULT_CHARS = 4000  # any tool's output, whatever the tool itself caps
MAX_UNKNOWN_TOOL_CALLS = 2  # told twice and still guessing names: telling it isn't helping
MAX_IDENTICAL_CALLS = 2  # the 3rd identical call stops the run: it will get the same result


def run_tool(tool: Tool, name: str, arguments: dict) -> tuple[str, bool]:
    """Run one tool. Returns (text for the model, failed).

    Any exception becomes a short, readable result instead of crashing the loop. It is NOT
    swallowed: the model sees it, and the record keeps failed=True for tracing and evals.
    Only the exception's type and message go out, never the traceback: a traceback leaks
    file paths and code, and costs tokens without helping the model.
    """
    try:
        result = tool.fn(**arguments)
    except Exception as error:  # every failure is reported, by design
        message = f"error: {name} failed with {type(error).__name__}: {error}"
        return message[:MAX_ERROR_CHARS], True
    if len(result) > MAX_RESULT_CHARS:
        result = result[:MAX_RESULT_CHARS] + "\n[output cut: too long]"
    return result, False


def run_agent(
    user_input: str,
    llm: LLMFn,
    tools: dict[str, Tool],
    *,
    system_prompt: str = SYSTEM_PROMPT,
    max_turns: int = MAX_TURNS,
    tracer: Tracer | None = None,
    history: list[dict] | None = None,
) -> AgentResult:
    """Run one task. `tracer` (Part 7) receives one event per step; None means no tracing.

    `history`: earlier messages of the same session, loaded from a Store, sent between the
    system prompt and the new message. The model is stateless: this list IS the session.
    Every message in it is paid for again on every turn, so the caller decides what to keep.

    Part 13: may stop with stop_reason "needs_approval" before a tool that requires it. Show
    result.pending to a human, then call resume() with their decision.
    """
    history = list(history or [])  # a copy: the run appends to it, the caller's list stays
    if any(message.get("role") == "system" for message in history):
        # The system prompt is ours, set by code. A stored one would let old data override it.
        raise ValueError("history must not contain a system message")
    tracer = tracer or NullTracer()
    started = time.perf_counter()
    tracer.event(
        "run_start",
        tools=sorted(tools),
        max_turns=max_turns,
        history_messages=len(history),
        content={"user": user_input},
    )
    messages = [
        {"role": "system", "content": system_prompt},
        *history,
        {"role": "user", "content": user_input},
    ]
    result = AgentResult(None, "max_turns", 0, messages=messages)
    _drive(result, llm, tools, max_turns, tracer, decision=None)
    return _finish(result, tracer, started)


def resume(
    result: AgentResult,
    approved: bool,
    llm: LLMFn,
    tools: dict[str, Tool],
    *,
    max_turns: int = MAX_TURNS,
    tracer: Tracer | None = None,
) -> AgentResult:
    """Part 13: continue a run that stopped with "needs_approval", with the HUMAN's decision.

    `approved` comes from your code (a y/N prompt, a button), never from the messages: nothing
    the model reads or writes can reach this argument.
    """
    if result.stop_reason != "needs_approval" or not result.pending_calls:
        raise ValueError(f"nothing to resume: the run stopped with {result.stop_reason!r}")
    if not isinstance(approved, bool):  # "n" is a truthy string: only a real bool decides
        raise TypeError(f"approved must be True or False, got {approved!r}")
    tracer = tracer or NullTracer()
    started = time.perf_counter()
    tracer.event(
        "approval", name=result.pending.name, args=result.pending.arguments, approved=approved
    )
    _drive(result, llm, tools, max_turns, tracer, decision=approved)
    return _finish(result, tracer, started)


@dataclass
class _Guards:
    """The loop's limits, rebuilt from the result on resume, so a pause can't reset them."""

    seen: Counter[str]
    unknown: int


def _drive(
    result: AgentResult,
    llm: LLMFn,
    tools: dict[str, Tool],
    max_turns: int,
    tracer: Tracer,
    decision: bool | None,
) -> None:
    """The loop. Starts after result.turns, and first finishes any calls that were paused."""
    messages = result.messages
    schemas = [tool.schema for tool in tools.values()]
    guards = _Guards(
        seen=Counter(_key(c.name, c.arguments) for c in result.tool_calls),
        unknown=sum(c.name not in tools for c in result.tool_calls),
    )
    if result.pending_calls:  # resuming: the first pending call gets the human's decision
        calls, result.pending_calls = result.pending_calls, []
        if stop := _run_calls(calls, result, tools, tracer, result.turns, guards, decision):
            _stop(result, stop)
            return

    for turn in range(result.turns + 1, max_turns + 1):
        result.turns = turn
        started = time.perf_counter()
        try:
            response = llm(messages, schemas)
        except LLMError as error:  # retries, if any, already happened inside `llm`
            tracer.event("llm_error", turn=turn, ms=_ms_since(started), error=str(error))
            _stop(result, "llm_error", error=str(error))
            return
        result.input_tokens += response.get("prompt_eval_count", 0)
        result.output_tokens += response.get("eval_count", 0)

        message = response["message"]
        tracer.event(
            "llm_call",
            turn=turn,
            ms=_ms_since(started),
            in_tokens=response.get("prompt_eval_count", 0),
            out_tokens=response.get("eval_count", 0),
            cached_tokens=response.get("prompt_eval_cached_count", 0),
            tool_calls=[c["function"]["name"] for c in message.get("tool_calls") or []],
            content={"text": message.get("content", "")},
        )
        # The model's own request goes into the history BEFORE the results: the model is
        # stateless, and a result with no call in front of it answers a question nobody asked.
        messages.append(message)

        calls = message.get("tool_calls") or []
        if not calls:  # the model chose to answer
            result.answer = message.get("content", "")
            _stop(result, "answered")
            return
        if stop := _run_calls(calls, result, tools, tracer, turn, guards, decision=None):
            _stop(result, stop)
            return

    # Your decision (B): a cap, then stop and say why. Never a made-up answer.
    _stop(result, "max_turns")


def _run_calls(
    calls: list[dict],
    result: AgentResult,
    tools: dict[str, Tool],
    tracer: Tracer,
    turn: int,
    guards: _Guards,
    decision: bool | None,
) -> str | None:
    """Run one response's calls (parallel tool calls), in order. Returns a stop reason, or None
    to keep looping. `decision` applies to calls[0] only: the call the human was shown."""
    for index, call in enumerate(calls):
        name = call["function"]["name"]
        arguments = call["function"].get("arguments") or {}
        tool = tools.get(name)
        problems = (
            validate(arguments, tool.schema["function"].get("parameters", {})) if tool else []
        )
        decided = decision if index == 0 else None

        # Part 13: stop BEFORE a risky call, unless this is the call the human just decided.
        # Invalid calls are not shown to anyone: the model gets the error, as for any tool.
        if tool is not None and tool.requires_approval and not problems and decided is None:
            result.pending_calls = calls[index:]
            tracer.event("approval_needed", turn=turn, name=name, args=arguments)
            return "needs_approval"

        # Same tool, same arguments, again: it will get the same result. Stop the loop.
        guards.seen[_key(name, arguments)] += 1
        if guards.seen[_key(name, arguments)] > MAX_IDENTICAL_CALLS:
            return "loop_detected"

        started = time.perf_counter()
        if tool is None:
            guards.unknown += 1
            if guards.unknown > MAX_UNKNOWN_TOOL_CALLS:
                return "unknown_tool"
            text = f"error: there is no tool named {name!r}. Available tools: "
            text += ", ".join(sorted(tools))
            failed = True
        elif problems:
            text = f"error: invalid arguments for {name}: " + "; ".join(problems)
            failed = True
        elif tool.requires_approval and decided is False:
            text, failed = DENIED, False  # the tool never runs; the model is told why
        else:
            text, failed = run_tool(tool, name, arguments)  # OUR code runs it

        result.tool_calls.append(ToolCallRecord(name, arguments, text, failed))
        result.messages.append({"role": "tool", "tool_name": name, "content": text})
        tracer.event(
            "tool_call",
            turn=turn,
            name=name,
            args=arguments,  # kept on purpose, see trace.py
            ok=not failed,
            ms=_ms_since(started),
            result_chars=len(text),
            # Errors are kept: short, about our code, and you need them most when debugging.
            # They may echo an argument, which is already recorded above.
            error=text if failed else None,
            content={"result": text},
        )
    return None


def _key(name: str, arguments: dict) -> str:
    return f"{name}:{json.dumps(arguments, sort_keys=True, default=str)}"


def _finish(result: AgentResult, tracer: Tracer, started: float) -> AgentResult:
    tracer.event(
        "run_end",
        stop_reason=result.stop_reason,
        turns=result.turns,
        tool_calls=len(result.tool_calls),
        failed_tool_calls=sum(c.failed for c in result.tool_calls),
        in_tokens=result.input_tokens,
        out_tokens=result.output_tokens,
        ms=_ms_since(started),
        error=result.error,
        content={"answer": result.answer},
        pending=str(result.pending) if result.pending else None,
    )
    return result


def _ms_since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _stop(result: AgentResult, reason: str, *, error: str | None = None) -> AgentResult:
    result.stop_reason = reason
    result.error = error
    return result
