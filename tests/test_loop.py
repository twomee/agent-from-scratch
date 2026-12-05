from agent_from_scratch.loop import run_agent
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
