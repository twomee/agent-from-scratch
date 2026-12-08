"""Part 14: the same agent, written the idiomatic LangGraph way.

Your manual loop (manual/loop.py), as a graph:

    START -> model --(tools_condition: did it ask for tools?)--> tools -> model -> ...
                   \\--(no tool calls)--> END

| Your loop                          | LangGraph                                      |
|------------------------------------|------------------------------------------------|
| messages list                      | MessagesState (the graph's state)              |
| llm(messages, schemas)             | the "model" node: model.bind_tools(...).invoke |
| `if not calls: return`             | tools_condition, a conditional edge            |
| for call in calls: run_tool(...)   | ToolNode, prebuilt                             |
| Tool(fn, schema)                   | @tool: the schema comes from type hints + docs |
| max_turns                          | recursion_limit (graph steps, not turns)       |

The tools are the same Python functions as the manual agent (shared/tools.py), with the same
descriptions, so the eval compares the LOOPS, not the tools.

LangGraph defaults that differ from your loop, and what we did about them:
- A tool that raises: ToolNode's default RE-RAISES it and the run crashes. The first eval run
  showed it (compare: the model wrote an expression calculate rejected, and the run ended with
  no answer; your loop sent the error back and the model fixed it). So: handle_tool_errors=True,
  errors go back to the model, like your Part 5.
- No repeat detection: only the recursion limit stops a model asking the same thing again.
  Left as is.
"""

from pathlib import Path
from typing import Annotated

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

from agent_from_scratch.shared import tools as shared_tools
from agent_from_scratch.shared.result import AgentResult, ToolCallRecord
from agent_from_scratch.shared.trace import NullTracer, Tracer

# The same rules as the manual agent's system prompt: only the loop should differ.
SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the tools for facts you can't know (the time, the "
    "user's notes). For ANY arithmetic, even simple, call the calculate tool: never compute "
    "in your head. Answer from the tool results, briefly."
)
MAX_TURNS = 10
MAX_ERROR_CHARS = 200
# Passed explicitly: a multi-line docstring would reach the model with its indentation in it.
CALCULATE_DESCRIPTION = (
    "Evaluate an arithmetic expression with + - * / % ** and parentheses. "
    "Write percentages as multiplication: 17% of 200 is 0.17 * 200."
)
SEARCH_NOTES_DESCRIPTION = (
    "Search the user's personal notes. Returns the lines that contain any of the "
    "query's words, best match first, as 'file: line'."
)


def delete_note_tool(notes_dir: Path) -> BaseTool:
    """Part 13: the risky tool, the LangGraph way. interrupt() stops the whole graph here; the
    checkpointer saves it; resume_graph(..., approved) comes back with the human's answer, and
    the tool runs again from the top, this time getting that answer from interrupt().

    Kept out of make_tools on purpose, like the manual delete_note: the eval never sees it.
    """

    @tool(description=shared_tools.delete_note_tool(notes_dir).schema["function"]["description"])
    def delete_note(file: Annotated[str, "the note's file name, e.g. travel.md"]) -> str:
        approved = interrupt({"name": "delete_note", "arguments": {"file": file}})
        if approved is not True:  # only a real True: "n" or "yes" from a bad caller is a no
            return shared_tools.DENIED
        return shared_tools.delete_note(file, notes_dir)

    return delete_note


def make_tools(notes_dir: Path) -> list[BaseTool]:
    """The shared functions, wrapped the LangChain way: @tool builds each schema from the type
    hints (Annotated gives the argument's description) and the docstring."""

    @tool
    def get_current_time(
        timezone: Annotated[str, "IANA name, e.g. Asia/Tokyo"],
    ) -> str:
        """Get the current date and time in a timezone."""
        return shared_tools.get_current_time(timezone)

    @tool(description=CALCULATE_DESCRIPTION)
    def calculate(expression: Annotated[str, "e.g. (2 + 3) * 4"]) -> str:
        return shared_tools.calculate(expression)

    @tool(description=SEARCH_NOTES_DESCRIPTION)
    def search_notes(query: Annotated[str, "a word or phrase to look for"]) -> str:
        return shared_tools.search_notes(query, notes_dir)

    return [get_current_time, calculate, search_notes]


def thread_id(user_id: str, session_id: str) -> str:
    """Part 12: the checkpointer's key. A checkpointer knows nothing about users: whoever passes
    a thread_id gets that thread. Building it from the (verified) user means another user who
    knows your session id lands on a different, empty thread, never on yours."""
    if not user_id or "/" in user_id:
        raise ValueError(f"invalid user id {user_id!r}")
    return f"{user_id}/{session_id}"


def build_graph(
    model: BaseChatModel,
    tools: list[BaseTool],
    system_prompt: str = SYSTEM_PROMPT,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """checkpointer (Part 12): saves the state after every step, per thread. InMemorySaver
    dies with the process; SqliteSaver survives a restart (the same as SqliteStore)."""
    bound = model.bind_tools(tools)  # the tool schemas go with every request, like yours

    def call_model(state: MessagesState) -> dict:
        # The state keeps only the conversation; the system prompt is added on each call.
        reply = bound.invoke([SystemMessage(system_prompt), *state["messages"]])
        return {"messages": [reply]}  # MessagesState APPENDS this, like messages.append()

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    # handle_tool_errors=True: a tool that raises becomes an error message to the model (Part 5),
    # instead of the default, which re-raises and ends the run with no answer.
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "model")
    # Your `if not calls: return`: tools_condition answers "tools" or END.
    graph.add_conditional_edges("model", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer)


def run_graph(
    graph: CompiledStateGraph,
    user_input: str,
    *,
    max_turns: int = MAX_TURNS,
    tracer: Tracer | None = None,
    thread: str | None = None,
) -> AgentResult:
    """Run the graph once and return the same AgentResult as the manual loop.

    stream(..., stream_mode="values") yields the state after each step, so if the run fails
    midway we still have every message up to the failure (invoke() would give us nothing).
    Part 13: may stop with "needs_approval" (an interrupt); continue with resume_graph().
    """
    tracer = tracer or NullTracer()
    tracer.event("run_start", agent="langgraph", max_turns=max_turns, content={"user": user_input})
    return _run(graph, {"messages": [HumanMessage(user_input)]}, max_turns, tracer, thread)


def resume_graph(
    graph: CompiledStateGraph,
    approved: bool,
    *,
    thread: str,
    max_turns: int = MAX_TURNS,
    tracer: Tracer | None = None,
) -> AgentResult:
    """Part 13: continue a thread that stopped at an interrupt, with the HUMAN's decision.
    The result holds what the graph did after the decision."""
    if not isinstance(approved, bool):
        raise TypeError(f"approved must be True or False, got {approved!r}")
    if not graph.get_state({"configurable": {"thread_id": thread}}).interrupts:
        raise ValueError(f"nothing to resume: thread {thread!r} is not waiting for approval")
    tracer = tracer or NullTracer()
    tracer.event("approval", agent="langgraph", approved=approved)
    return _run(graph, Command(resume=approved), max_turns, tracer, thread)


def _run(graph, graph_input, max_turns: int, tracer: Tracer, thread: str | None) -> AgentResult:
    # One turn = a model step + a tools step. +1 for the final model step that answers.
    config: dict = {"recursion_limit": 2 * max_turns + 1}
    earlier = 0
    if thread is not None:  # Part 12: continue this thread; the checkpointer adds its history
        config["configurable"] = {"thread_id": thread}
        earlier = len(graph.get_state(config).values.get("messages", []))
        if isinstance(graph_input, Command):
            earlier -= 1  # a resume starts AT the call the human decided, so the result shows it
    messages: list = list(graph_input["messages"]) if isinstance(graph_input, dict) else []
    stop_reason, error = "answered", None
    whole_thread = False  # becomes True once `messages` is the graph's state (all the thread)
    try:
        for state in graph.stream(graph_input, config, stream_mode="values"):
            messages, whole_thread = state["messages"], True
    except GraphRecursionError:
        stop_reason = "max_turns"
    except Exception as exc:  # a tool that raised (ToolNode's default), or the model failed
        stop_reason, error = "error", f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]

    # The state holds the whole thread; this run's result is only what it added.
    if whole_thread:
        messages = messages[earlier:]
    result = _to_result(messages, stop_reason, error)
    if thread is not None and stop_reason == "answered":
        waiting = graph.get_state(config).interrupts
        if waiting:  # the graph stopped at interrupt(): nothing ran, a human must decide
            result.stop_reason, result.answer = "needs_approval", None
            result.pending_calls = [{"function": dict(waiting[0].value)}]
    _trace_messages(tracer, messages)
    tracer.event(
        "run_end",
        stop_reason=result.stop_reason,
        turns=result.turns,
        tool_calls=len(result.tool_calls),
        failed_tool_calls=sum(c.failed for c in result.tool_calls),
        in_tokens=result.input_tokens,
        out_tokens=result.output_tokens,
        error=result.error,
        content={"answer": result.answer},
        pending=str(result.pending) if result.pending else None,
    )
    return result


def make_agent(base_url: str, model: str, notes_dir: Path, *, think: bool = False, timeout=120.0):
    """An agent for the shared eval runner: (user_input, tracer) -> AgentResult."""
    chat_model = ChatOllama(
        model=model, base_url=base_url, reasoning=think, client_kwargs={"timeout": timeout}
    )
    graph = build_graph(chat_model, make_tools(notes_dir))
    return lambda user_input, tracer: run_graph(graph, user_input, tracer=tracer)


# ---------------------------------------------------------------- converting back
def _to_result(messages: list, stop_reason: str, error: str | None) -> AgentResult:
    replies = [m for m in messages if isinstance(m, AIMessage)]
    results = {m.tool_call_id: m for m in messages if isinstance(m, ToolMessage)}
    records = []
    for reply in replies:
        for call in reply.tool_calls:
            answer = results.get(call["id"])
            if answer is None:
                if stop_reason != "error":
                    continue  # the step limit was hit before this call ran: it never happened
                # The run crashed while running it. Record it as FAILED, not missing: a missing
                # call made the grader say "never called calculate", which wasn't true.
                records.append(
                    ToolCallRecord(call["name"], call["args"], f"error: {error}", failed=True)
                )
                continue
            records.append(
                ToolCallRecord(
                    name=call["name"],
                    arguments=call["args"],
                    result=str(answer.content),
                    failed=answer.status == "error",
                )
            )
    last = replies[-1] if replies else None
    answered = stop_reason == "answered" and last is not None and not last.tool_calls
    return AgentResult(
        answer=str(last.content) if answered else None,
        stop_reason=stop_reason,
        turns=len(replies),
        tool_calls=records,
        input_tokens=sum((m.usage_metadata or {}).get("input_tokens", 0) for m in replies),
        output_tokens=sum((m.usage_metadata or {}).get("output_tokens", 0) for m in replies),
        error=error,
    )


def _trace_messages(tracer: Tracer, messages: list) -> None:
    """The same event shapes as the manual loop, rebuilt from the final messages.

    (The idiomatic way is LangSmith or OpenTelemetry callbacks; this keeps one trace format, so
    show_trace.py and the graders read both agents the same way.)
    """
    turn = 0
    for m in messages:
        if isinstance(m, AIMessage):
            turn += 1
            usage = m.usage_metadata or {}
            tracer.event(
                "llm_call",
                turn=turn,
                in_tokens=usage.get("input_tokens", 0),
                out_tokens=usage.get("output_tokens", 0),
                tool_calls=[c["name"] for c in m.tool_calls],
                content={"text": str(m.content)},
            )
        elif isinstance(m, ToolMessage):
            failed = m.status == "error"
            tracer.event(
                "tool_call",
                turn=turn,
                name=m.name,
                ok=not failed,
                error=str(m.content)[:MAX_ERROR_CHARS] if failed else None,
                content={"result": str(m.content)},
            )
