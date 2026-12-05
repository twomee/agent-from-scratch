import json

import pytest

from agent_from_scratch.manual.llm import LLMError
from agent_from_scratch.manual.loop import run_agent
from agent_from_scratch.shared.tools import Tool
from agent_from_scratch.shared.trace import JsonlTracer, NullTracer, new_run_id, read_trace

SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_notes",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}
NOTES = Tool(lambda query: "home.md: Dentist on the 14th at 09:00", SCHEMA)
TOOLS = {"search_notes": NOTES}
PERSONAL_QUESTION = "When is my dentist appointment?"


def respond(*messages):
    """A fake llm returning these messages in order, with token counts."""
    responses = iter(messages)

    def llm(messages_, tools):
        return {"message": next(responses), "prompt_eval_count": 100, "eval_count": 10}

    return llm


ASK = {
    "role": "assistant",
    "content": "",
    "tool_calls": [{"function": {"name": "search_notes", "arguments": {"query": "dentist"}}}],
}
ANSWER = {"role": "assistant", "content": "On the 14th at 09:00."}


def traced_run(tmp_path, include_content=False, llm=None):
    tracer = JsonlTracer(tmp_path, run_id="r-1", include_content=include_content)
    run_agent(PERSONAL_QUESTION, llm or respond(ASK, ANSWER), TOOLS, tracer=tracer)
    return read_trace(tracer.path)


# ---------------------------------------------------------------- the tracer
def test_one_line_per_event_with_run_id_and_sequence(tmp_path):
    tracer = JsonlTracer(tmp_path, run_id="r-1", clock=lambda: 123.0)

    tracer.event("a", x=1)
    tracer.event("b")

    lines = (tmp_path / "r-1.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == [
        {"run_id": "r-1", "seq": 1, "ts": 123.0, "type": "a", "x": 1},
        {"run_id": "r-1", "seq": 2, "ts": 123.0, "type": "b"},
    ]


def test_content_is_dropped_by_default(tmp_path):
    tracer = JsonlTracer(tmp_path, run_id="r-1")

    tracer.event("llm_call", content={"text": "secret"})

    assert "content" not in read_trace(tracer.path)[0]


def test_content_is_kept_only_when_asked(tmp_path):
    tracer = JsonlTracer(tmp_path, run_id="r-1", include_content=True)

    tracer.event("llm_call", content={"text": "secret"})

    assert read_trace(tracer.path)[0]["content"] == {"text": "secret"}


def test_creates_the_directory(tmp_path):
    tracer = JsonlTracer(tmp_path / "traces" / "today")

    tracer.event("a")

    assert tracer.path.exists()


def test_run_ids_are_unique():
    assert len({new_run_id() for _ in range(100)}) == 100


def test_the_null_tracer_does_nothing():
    assert NullTracer().event("a", content={"x": 1}, y=2) is None


# ---------------------------------------------------------------- the loop's events
def test_a_run_tells_its_whole_story_in_order(tmp_path):
    events = traced_run(tmp_path)

    assert [e["type"] for e in events] == [
        "run_start",
        "llm_call",
        "tool_call",
        "llm_call",
        "run_end",
    ]
    assert [e["seq"] for e in events] == [1, 2, 3, 4, 5]


def test_llm_call_events_have_tokens_timing_and_requested_tools(tmp_path):
    first_call = traced_run(tmp_path)[1]

    assert first_call["turn"] == 1
    assert (first_call["in_tokens"], first_call["out_tokens"]) == (100, 10)
    assert first_call["tool_calls"] == ["search_notes"]
    assert isinstance(first_call["ms"], int)


def test_tool_call_events_keep_arguments_but_not_the_result(tmp_path):
    tool_call = traced_run(tmp_path)[2]

    assert tool_call["name"] == "search_notes"
    assert tool_call["args"] == {"query": "dentist"}  # the deliberate exception
    assert tool_call["ok"] is True
    assert tool_call["result_chars"] == len("home.md: Dentist on the 14th at 09:00")
    assert "content" not in tool_call


def test_run_end_summarizes_the_run(tmp_path):
    end = traced_run(tmp_path)[-1]

    assert end["stop_reason"] == "answered"
    assert (end["turns"], end["tool_calls"], end["failed_tool_calls"]) == (2, 1, 0)
    assert (end["in_tokens"], end["out_tokens"]) == (200, 20)


def test_no_personal_data_in_a_metadata_trace(tmp_path):
    raw = json.dumps(traced_run(tmp_path))

    assert PERSONAL_QUESTION not in raw
    assert "09:00" not in raw  # neither the tool result nor the answer


def test_a_content_trace_has_the_whole_conversation(tmp_path):
    events = traced_run(tmp_path, include_content=True)

    assert events[0]["content"] == {"user": PERSONAL_QUESTION}
    assert events[2]["content"]["result"].endswith("09:00")
    assert events[-1]["content"] == {"answer": "On the 14th at 09:00."}


def test_a_failed_tool_call_records_the_error(tmp_path):
    bad_ask = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "search_notes", "arguments": {"q": "x"}}}],
    }

    tool_call = traced_run(tmp_path, llm=respond(bad_ask, ANSWER))[2]

    assert tool_call["ok"] is False
    assert "missing required argument 'query'" in tool_call["error"]


def test_an_llm_error_is_traced_and_the_run_still_ends(tmp_path):
    def down(messages, tools):
        raise LLMError("cannot reach ollama", retryable=True)

    events = traced_run(tmp_path, llm=down)

    assert [e["type"] for e in events] == ["run_start", "llm_error", "run_end"]
    assert events[-1]["stop_reason"] == "llm_error"
    assert events[-1]["error"] == "cannot reach ollama"


@pytest.mark.parametrize("include_content", [False, True])
def test_tracing_does_not_change_the_result(tmp_path, include_content):
    plain = run_agent(PERSONAL_QUESTION, respond(ASK, ANSWER), TOOLS)
    tracer = JsonlTracer(tmp_path, include_content=include_content)
    traced = run_agent(PERSONAL_QUESTION, respond(ASK, ANSWER), TOOLS, tracer=tracer)

    assert (traced.answer, traced.stop_reason, traced.turns) == (
        plain.answer,
        plain.stop_reason,
        plain.turns,
    )
