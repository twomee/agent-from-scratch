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
from dataclasses import dataclass, field

from agent_from_scratch.llm import LLMError
from agent_from_scratch.tools import Tool
from agent_from_scratch.trace import NullTracer, Tracer
from agent_from_scratch.validation import validate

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


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    arguments: dict
    result: str
    failed: bool = False  # `result` is an error the model saw (unknown tool, bad args, raised)


@dataclass
class AgentResult:
    answer: str | None  # None whenever the loop stopped without an answer
    # "answered" | "max_turns" | "loop_detected" | "unknown_tool" | "llm_error"
    stop_reason: str
    turns: int  # how many times we called the model
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)  # the full history, for debugging
    input_tokens: int = 0  # sum of prompt_eval_count: what all the requests cost
    output_tokens: int = 0  # sum of eval_count
    error: str | None = None  # what failed, for llm_error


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
) -> AgentResult:
    """Run one task. `tracer` (Part 7) receives one event per step; None means no tracing."""
    tracer = tracer or NullTracer()
    started = time.perf_counter()
    tracer.event(
        "run_start", tools=sorted(tools), max_turns=max_turns, content={"user": user_input}
    )
    result = _loop(user_input, llm, tools, system_prompt, max_turns, tracer)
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
    )
    return result


def _loop(
    user_input: str,
    llm: LLMFn,
    tools: dict[str, Tool],
    system_prompt: str,
    max_turns: int,
    tracer: Tracer,
) -> AgentResult:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input},
    ]
    schemas = [tool.schema for tool in tools.values()]
    result = AgentResult(None, "max_turns", 0, messages=messages)
    seen_calls: Counter[str] = Counter()
    unknown_calls = 0

    for turn in range(1, max_turns + 1):
        result.turns = turn
        started = time.perf_counter()
        try:
            response = llm(messages, schemas)
        except LLMError as error:  # retries, if any, already happened inside `llm`
            tracer.event("llm_error", turn=turn, ms=_ms_since(started), error=str(error))
            return _stop(result, "llm_error", error=str(error))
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
            return _stop(result, "answered")

        # One response may hold several calls (parallel tool calls). Run every one of them.
        for call in calls:
            name = call["function"]["name"]
            arguments = call["function"].get("arguments") or {}

            # Same tool, same arguments, again: it will get the same result. Stop the loop.
            key = f"{name}:{json.dumps(arguments, sort_keys=True, default=str)}"
            seen_calls[key] += 1
            if seen_calls[key] > MAX_IDENTICAL_CALLS:
                return _stop(result, "loop_detected")

            started = time.perf_counter()
            tool = tools.get(name)
            if tool is None:
                unknown_calls += 1
                if unknown_calls > MAX_UNKNOWN_TOOL_CALLS:
                    return _stop(result, "unknown_tool")
                text = f"error: there is no tool named {name!r}. Available tools: "
                text += ", ".join(sorted(tools))
                failed = True
            elif problems := validate(arguments, tool.schema["function"].get("parameters", {})):
                text = f"error: invalid arguments for {name}: " + "; ".join(problems)
                failed = True
            else:
                text, failed = run_tool(tool, name, arguments)  # OUR code runs it

            result.tool_calls.append(ToolCallRecord(name, arguments, text, failed))
            messages.append({"role": "tool", "tool_name": name, "content": text})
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

    # Your decision (B): a cap, then stop and say why. Never a made-up answer.
    return _stop(result, "max_turns")


def _ms_since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _stop(result: AgentResult, reason: str, *, error: str | None = None) -> AgentResult:
    result.stop_reason = reason
    result.error = error
    return result
