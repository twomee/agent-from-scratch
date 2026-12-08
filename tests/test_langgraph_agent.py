"""The LangGraph agent, tested without a real model: a fake chat model that replays AIMessages."""

import ast
import sqlite3
from pathlib import Path

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from agent_from_scratch.langgraph_agent.agent import (
    _to_result,
    build_graph,
    delete_note_tool,
    make_tools,
    resume_graph,
    run_graph,
    thread_id,
)
from agent_from_scratch.shared.tools import DENIED
from agent_from_scratch.shared.trace import JsonlTracer, read_trace

SRC = Path(__file__).resolve().parent.parent / "src" / "agent_from_scratch"


class ScriptedChatModel(BaseChatModel):
    """Returns the given AIMessages in order. bind_tools records the tools and returns itself."""

    replies: list
    bound_tools: list = []

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = [t.name for t in tools]
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])

    @property
    def _llm_type(self) -> str:
        return "scripted"


def ask(name, call_id="c1", **args):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id}],
        usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
    )


def say(text):
    return AIMessage(
        content=text,
        usage_metadata={"input_tokens": 130, "output_tokens": 5, "total_tokens": 135},
    )


def run(tmp_path, *replies, max_turns=10, tracer=None):
    (tmp_path / "home.md").write_text("Dentist on the 14th at 09:00\n", encoding="utf-8")
    model = ScriptedChatModel(replies=list(replies))
    graph = build_graph(model, make_tools(tmp_path))
    return run_graph(graph, "When is my dentist appointment?", max_turns=max_turns, tracer=tracer)


# ---------------------------------------------------------------- the boundary
def test_the_manual_agent_never_imports_a_framework():
    """manual/ must stay 'from scratch'. Checked on the source, so a stray import can't hide."""
    for path in (SRC / "manual").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert not name.startswith(("langchain", "langgraph")), f"{path.name}: {name}"


def test_shared_code_never_imports_either_agent():
    """shared/ is the contract both agents meet; it must not depend on either of them."""
    for path in (SRC / "shared").glob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "agent_from_scratch.manual" not in text, path.name
        assert "agent_from_scratch.langgraph_agent" not in text, path.name


# ---------------------------------------------------------------- the graph
def test_answer_without_tools(tmp_path):
    result = run(tmp_path, say("Hello"))

    assert (result.answer, result.stop_reason, result.turns) == ("Hello", "answered", 1)


def test_one_tool_call_then_an_answer(tmp_path):
    result = run(tmp_path, ask("search_notes", query="dentist"), say("On the 14th at 09:00."))

    assert (result.answer, result.stop_reason, result.turns) == (
        "On the 14th at 09:00.",
        "answered",
        2,
    )
    assert [(c.name, c.arguments, c.failed) for c in result.tool_calls] == [
        ("search_notes", {"query": "dentist"}, False)
    ]
    assert result.tool_calls[0].result == "home.md: Dentist on the 14th at 09:00"
    assert (result.input_tokens, result.output_tokens) == (230, 15)


def test_every_tool_is_bound_to_the_model(tmp_path):
    model = ScriptedChatModel(replies=[say("hi")])
    build_graph(model, make_tools(tmp_path))

    assert model.bound_tools == ["get_current_time", "calculate", "search_notes"]


def test_unknown_tool_tells_the_model_the_valid_names(tmp_path):
    """LangGraph's default here matches your Part 6."""
    result = run(tmp_path, ask("get_wether", city="Haifa"), say("ok"))

    record = result.tool_calls[0]
    assert record.failed
    assert "not a valid tool" in record.result
    assert "search_notes" in record.result


def test_invalid_arguments_go_back_to_the_model(tmp_path):
    result = run(tmp_path, ask("search_notes", q="dentist"), say("ok"))

    assert result.stop_reason == "answered"
    assert result.tool_calls[0].failed


def test_a_tool_that_raises_goes_back_to_the_model(tmp_path):
    """LangGraph's default re-raises and ends the run with no answer (the eval caught it in
    compare). With handle_tool_errors=True the model gets the error and can fix its call."""
    result = run(
        tmp_path,
        ask("calculate", call_id="c1", expression="15% of 980"),
        ask("calculate", call_id="c2", expression="0.15 * 980"),
        say("147"),
    )

    assert (result.answer, result.stop_reason) == ("147", "answered")
    assert [(c.failed, c.result) for c in result.tool_calls][1] == (False, "147.0")
    assert result.tool_calls[0].failed
    # LangGraph's own wording, with the exception's repr: compare your loop's
    # "error: calculate failed with SyntaxError: invalid syntax"
    assert result.tool_calls[0].result.startswith("Error: SyntaxError(")
    assert result.tool_calls[0].result.endswith("Please fix your mistakes.")


def test_a_call_cut_off_by_a_crash_is_recorded_as_failed_not_missing():
    """The adapter bug the eval exposed: a crashed call used to vanish, and the grader then
    reported 'never called calculate'."""
    messages = [HumanMessage("x"), ask("calculate", expression="2 +")]

    result = _to_result(messages, "error", "SyntaxError: invalid syntax")

    assert [(c.name, c.failed) for c in result.tool_calls] == [("calculate", True)]
    assert result.tool_calls[0].result == "error: SyntaxError: invalid syntax"


def test_a_call_cut_off_by_the_step_limit_is_left_out():
    messages = [HumanMessage("x"), ask("calculate", expression="2 + 2")]

    assert _to_result(messages, "max_turns", None).tool_calls == []


def test_the_recursion_limit_is_max_turns(tmp_path):
    replies = [ask("search_notes", call_id=f"c{i}", query=f"dentist{i}") for i in range(5)]

    result = run(tmp_path, *replies, max_turns=2)

    assert (result.answer, result.stop_reason) == (None, "max_turns")
    assert result.turns == 3  # the 3rd model step ran; its tools step hit the limit


def test_a_trace_has_the_same_shape_as_the_manual_one(tmp_path):
    tracer = JsonlTracer(tmp_path / "traces", run_id="r")

    run(tmp_path, ask("search_notes", query="dentist"), say("On the 14th."), tracer=tracer)

    events = read_trace(tracer.path)
    assert [e["type"] for e in events] == [
        "run_start",
        "llm_call",
        "tool_call",
        "llm_call",
        "run_end",
    ]
    assert events[-1]["stop_reason"] == "answered"
    assert "14th" not in str(events)  # metadata only, like the manual agent


# ---------------------------------------------------------------- Part 12: checkpointer
def test_a_thread_remembers_earlier_runs_and_reports_only_this_run(tmp_path):
    model = ScriptedChatModel(replies=[say("Nice to meet you, Maya!"), say("You're Maya.")])
    graph = build_graph(model, make_tools(tmp_path), checkpointer=InMemorySaver())
    thread = thread_id("u-maya", "s-1")

    run_graph(graph, "My name is Maya.", thread=thread)
    second = run_graph(graph, "What's my name?", thread=thread)

    assert second.answer == "You're Maya."
    assert second.turns == 1  # this run only, not the whole thread
    sent = model_inputs(graph, thread)
    assert sent[:3] == ["My name is Maya.", "Nice to meet you, Maya!", "What's my name?"]


def test_the_thread_survives_a_restart_with_sqlite(tmp_path):
    path = tmp_path / "graph.db"
    first = build_graph(
        ScriptedChatModel(replies=[say("Hi Maya")]),
        make_tools(tmp_path),
        checkpointer=SqliteSaver(sqlite3.connect(path, check_same_thread=False)),
    )
    run_graph(first, "My name is Maya.", thread=thread_id("u-maya", "s-1"))

    again = build_graph(  # a new process: a new graph, the same file
        ScriptedChatModel(replies=[]),
        make_tools(tmp_path),
        checkpointer=SqliteSaver(sqlite3.connect(path, check_same_thread=False)),
    )

    assert model_inputs(again, thread_id("u-maya", "s-1")) == ["My name is Maya.", "Hi Maya"]


def test_another_user_with_my_session_id_gets_an_empty_thread(tmp_path):
    graph = build_graph(
        ScriptedChatModel(replies=[say("Hi Maya")]),
        make_tools(tmp_path),
        checkpointer=InMemorySaver(),
    )
    run_graph(graph, "My name is Maya.", thread=thread_id("u-maya", "s-1"))

    assert model_inputs(graph, thread_id("u-dana", "s-1")) == []


def test_a_user_id_cannot_forge_another_thread():
    with pytest.raises(ValueError):
        thread_id("u-dana/../u-maya", "s-1")


def model_inputs(graph, thread):
    state = graph.get_state({"configurable": {"thread_id": thread}})
    return [m.content for m in state.values.get("messages", [])]


# ---------------------------------------------------------------- Part 13: interrupt
def risky_graph(tmp_path, *replies):
    (tmp_path / "travel.md").write_text("- Flight.\n", encoding="utf-8")
    model = ScriptedChatModel(replies=list(replies))
    tools = [*make_tools(tmp_path), delete_note_tool(tmp_path)]
    return build_graph(model, tools, checkpointer=InMemorySaver())


def test_the_graph_stops_before_deleting(tmp_path):
    graph = risky_graph(tmp_path, ask("delete_note", file="travel.md"))

    result = run_graph(graph, "Delete my travel notes", thread="u-maya/s-1")

    assert result.stop_reason == "needs_approval"
    assert str(result.pending) == "delete_note(file='travel.md')"
    assert (tmp_path / "travel.md").exists()


def test_approved_deletes_and_the_model_answers(tmp_path):
    graph = risky_graph(tmp_path, ask("delete_note", file="travel.md"), say("Deleted."))
    run_graph(graph, "Delete my travel notes", thread="u-maya/s-1")

    result = resume_graph(graph, True, thread="u-maya/s-1")

    assert not (tmp_path / "travel.md").exists()
    assert result.answer == "Deleted."


def test_denied_keeps_the_note_and_tells_the_model(tmp_path):
    graph = risky_graph(tmp_path, ask("delete_note", file="travel.md"), say("Kept it."))
    run_graph(graph, "Delete my travel notes", thread="u-maya/s-1")

    result = resume_graph(graph, False, thread="u-maya/s-1")

    assert (tmp_path / "travel.md").exists()
    assert result.tool_calls[0].result == DENIED


def test_resume_graph_needs_a_real_bool_and_a_waiting_thread(tmp_path):
    graph = risky_graph(tmp_path, ask("delete_note", file="travel.md"))
    run_graph(graph, "Delete my travel notes", thread="u-maya/s-1")

    with pytest.raises(TypeError):
        resume_graph(graph, "y", thread="u-maya/s-1")
    with pytest.raises(ValueError, match="nothing to resume"):
        resume_graph(graph, True, thread="u-maya/s-2")
    assert (tmp_path / "travel.md").exists()
