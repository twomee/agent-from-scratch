"""Part 4: the agent loop with native tool calling.

The model decides the next step: answer, or ask for tools. Our code runs the tools, appends the
results, and asks again. That loop is the whole idea of an agent; every framework wraps it.

Part 5: a tool that raises no longer crashes the loop. The error goes back to the model as the
tool's result, so it can retry, try another tool, or explain the problem (errors are results).

Not handled yet (Part 6): invalid arguments are only caught when the function rejects them, an
unknown tool still stops the loop, and the same call repeated isn't detected.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from agent_from_scratch.tools import Tool

# llm(messages, tool_schemas) -> Ollama's response dict (llm.chat with settings bound, or a fake).
LLMFn = Callable[[list[dict], list[dict]], dict]

SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the tools for facts you can't know (the time, the "
    "user's notes) and for arithmetic. Answer from the tool results, briefly."
)
MAX_TURNS = 10
MAX_ERROR_CHARS = 200  # enough to act on; a long error wastes context


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    arguments: dict
    result: str
    failed: bool = False  # the tool raised, and `result` is the error the model saw


def run_tool(tool: Tool, name: str, arguments: dict) -> tuple[str, bool]:
    """Run one tool. Returns (text for the model, failed).

    Any exception becomes a short, readable result instead of crashing the loop. It is NOT
    swallowed: the model sees it, and the record keeps failed=True for tracing and evals.
    Only the exception's type and message go out, never the traceback: a traceback leaks
    file paths and code, and costs tokens without helping the model.
    """
    try:
        return tool.fn(**arguments), False
    except Exception as error:  # every failure is reported, by design
        message = f"error: {name} failed with {type(error).__name__}: {error}"
        return message[:MAX_ERROR_CHARS], True


@dataclass
class AgentResult:
    answer: str | None  # None whenever the loop stopped without an answer
    stop_reason: str  # "answered" | "unknown_tool" | "max_turns"
    turns: int  # how many times we called the model
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)  # the full history, for debugging


def run_agent(
    user_input: str,
    llm: LLMFn,
    tools: dict[str, Tool],
    *,
    system_prompt: str = SYSTEM_PROMPT,
    max_turns: int = MAX_TURNS,
) -> AgentResult:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_input},
    ]
    schemas = [tool.schema for tool in tools.values()]
    records: list[ToolCallRecord] = []

    for turn in range(1, max_turns + 1):
        message = llm(messages, schemas)["message"]
        # The model's own request goes into the history BEFORE the results: the model is
        # stateless, and a result with no call in front of it answers a question nobody asked.
        messages.append(message)

        calls = message.get("tool_calls") or []
        if not calls:  # the model chose to answer
            return AgentResult(message.get("content", ""), "answered", turn, records, messages)

        # One response may hold several calls (parallel tool calls). Run every one of them.
        for call in calls:
            name = call["function"]["name"]
            arguments = call["function"].get("arguments") or {}
            tool = tools.get(name)
            if tool is None:  # fail closed: never guess which tool the model meant
                return AgentResult(None, "unknown_tool", turn, records, messages)
            result, failed = run_tool(tool, name, arguments)  # OUR code runs it
            records.append(ToolCallRecord(name, arguments, result, failed))
            messages.append({"role": "tool", "tool_name": name, "content": result})

    # Your decision (B): a cap, then stop and say why. Never a made-up answer.
    return AgentResult(None, "max_turns", max_turns, records, messages)
