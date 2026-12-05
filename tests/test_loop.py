from agent_from_scratch.loop import MAX_ERROR_CHARS, run_agent, run_tool
from agent_from_scratch.tools import Tool

WEATHER = {"Haifa": "19°C", "Eilat": "27°C"}
WEATHER_TOOL = Tool(
    lambda city: WEATHER[city],
    {"type": "function", "function": {"name": "get_weather", "parameters": {}}},
)
TOOLS = {"get_weather": WEATHER_TOOL}


def call(name, **arguments):
    return {"function": {"name": name, "arguments": arguments}}


def asks(*calls):
    return {"role": "assistant", "content": "", "tool_calls": list(calls)}


def says(text):
    return {"role": "assistant", "content": text}


class ScriptedLLM:
    """Returns a fixed list of messages, one per call, and records every request it got."""

    def __init__(self, *messages):
        self.messages = list(messages)
        self.requests = []

    def __call__(self, messages, tools):
        self.requests.append(([dict(m) for m in messages], tools))
        return {"message": self.messages.pop(0)}


def test_answer_with_no_tool_call():
    llm = ScriptedLLM(says("Hello"))

    result = run_agent("hi", llm, TOOLS)

    assert (result.answer, result.stop_reason, result.turns) == ("Hello", "answered", 1)
    assert result.tool_calls == []


def test_one_tool_call_then_an_answer():
    llm = ScriptedLLM(asks(call("get_weather", city="Haifa")), says("19°C in Haifa"))

    result = run_agent("Weather in Haifa?", llm, TOOLS)

    assert (result.answer, result.stop_reason, result.turns) == ("19°C in Haifa", "answered", 2)
    assert [(c.name, c.arguments, c.result) for c in result.tool_calls] == [
        ("get_weather", {"city": "Haifa"}, "19°C")
    ]


def test_the_call_is_sent_back_before_its_result():
    """Your answer B: the model must see its own request, then the result."""
    llm = ScriptedLLM(asks(call("get_weather", city="Haifa")), says("done"))

    run_agent("Weather in Haifa?", llm, TOOLS)

    second_request, _ = llm.requests[1]
    assert [m["role"] for m in second_request] == ["system", "user", "assistant", "tool"]
    assert second_request[2]["tool_calls"][0]["function"]["arguments"] == {"city": "Haifa"}
    assert second_request[3] == {"role": "tool", "tool_name": "get_weather", "content": "19°C"}


def test_parallel_calls_all_run_in_order():
    llm = ScriptedLLM(
        asks(call("get_weather", city="Haifa"), call("get_weather", city="Eilat")),
        says("Eilat is warmer"),
    )

    result = run_agent("Haifa or Eilat?", llm, TOOLS)

    assert [c.result for c in result.tool_calls] == ["19°C", "27°C"]
    second_request, _ = llm.requests[1]
    assert [m.get("content") for m in second_request[-2:]] == ["19°C", "27°C"]


def test_every_request_carries_the_tool_schemas():
    llm = ScriptedLLM(says("Hello"))

    run_agent("hi", llm, TOOLS)

    assert llm.requests[0][1] == [WEATHER_TOOL.schema]


def test_unknown_tool_stops_without_an_answer():
    llm = ScriptedLLM(asks(call("get_wether", city="Haifa")))

    result = run_agent("Weather?", llm, TOOLS)

    assert (result.answer, result.stop_reason, result.turns) == (None, "unknown_tool", 1)


def test_max_turns_stops_without_an_answer():
    llm = ScriptedLLM(*[asks(call("get_weather", city="Haifa"))] * 3)

    result = run_agent("Weather?", llm, TOOLS, max_turns=3)

    assert (result.answer, result.stop_reason, result.turns) == (None, "max_turns", 3)
    assert len(llm.requests) == 3  # it really stopped: no fourth call
    assert len(result.tool_calls) == 3


# ---------------------------------------------------------------- Part 5: errors are results
def broken(**_):
    raise FileNotFoundError("notes folder /secret/path/notes is missing")


BROKEN_TOOLS = {"get_weather": Tool(broken, WEATHER_TOOL.schema)}


def test_a_tool_error_goes_back_to_the_model_and_the_loop_continues():
    llm = ScriptedLLM(asks(call("get_weather", city="Haifa")), says("Sorry, no data"))

    result = run_agent("Weather?", llm, BROKEN_TOOLS)

    assert (result.answer, result.stop_reason) == ("Sorry, no data", "answered")
    tool_message = llm.requests[1][0][-1]
    assert tool_message["role"] == "tool"
    assert tool_message["content"].startswith("error: get_weather failed with FileNotFoundError")


def test_a_tool_error_is_recorded_not_swallowed():
    llm = ScriptedLLM(asks(call("get_weather", city="Haifa")), says("Sorry"))

    record = run_agent("Weather?", llm, BROKEN_TOOLS).tool_calls[0]

    assert record.failed is True
    assert "FileNotFoundError" in record.result


def test_a_tool_error_never_includes_a_traceback():
    result, failed = run_tool(BROKEN_TOOLS["get_weather"], "get_weather", {})

    assert failed
    assert "Traceback" not in result
    assert 'File "' not in result


def test_wrong_arguments_become_an_error_result():
    llm = ScriptedLLM(asks(call("get_weather", town="Haifa")), says("Sorry"))

    record = run_agent("Weather?", llm, TOOLS).tool_calls[0]

    assert record.failed
    assert "TypeError" in record.result


def test_a_long_error_is_cut():
    def loud(**_):
        raise ValueError("x" * 5000)

    result, _ = run_tool(Tool(loud, {}), "loud", {})

    assert len(result) == MAX_ERROR_CHARS


def test_a_successful_call_is_not_marked_failed():
    llm = ScriptedLLM(asks(call("get_weather", city="Haifa")), says("19°C"))

    assert run_agent("Weather?", llm, TOOLS).tool_calls[0].failed is False
