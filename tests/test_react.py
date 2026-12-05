import pytest

from agent_from_scratch.manual.react import parse_action, parse_final_answer, run_react

WEATHER = {"Haifa": "19°C", "Eilat": "27°C"}


def get_weather(city):
    return WEATHER.get(city, f"unknown city: {city}")


TOOLS = {"get_weather": get_weather}
DESCRIPTIONS = {"get_weather": "city: the current temperature in a city"}


class ScriptedModel:
    """Answers with a fixed list of texts, one per call, and records the requests."""

    def __init__(self, *texts):
        self.texts = list(texts)
        self.calls = []

    def __call__(self, messages, **options):
        self.calls.append(([dict(m) for m in messages], options))
        return {"message": {"role": "assistant", "content": self.texts.pop(0)}}


def run(model, tolerant=False, max_steps=5):
    return run_react(
        "Is it warmer in Haifa or Eilat?",
        model,
        TOOLS,
        descriptions=DESCRIPTIONS,
        tolerant=tolerant,
        max_steps=max_steps,
    )


# ---------------------------------------------------------------- the parsers
@pytest.mark.parametrize(
    ("text", "strict", "tolerant"),
    [
        ("Action: get_weather[Haifa]", ("get_weather", "Haifa"), ("get_weather", "Haifa")),
        ("Action: get_weather[city=Haifa]", None, ("get_weather", "Haifa")),
        ('Action: get_weather["Haifa"]', None, ("get_weather", "Haifa")),
        ("Action: get_weather(Haifa)", None, ("get_weather", "Haifa")),
        ("Action: look it up", None, None),
    ],
    ids=["as-asked", "key=value", "quoted", "parentheses", "no-call"],
)
def test_strict_vs_tolerant_parsing(text, strict, tolerant):
    assert parse_action(text, tolerant=False) == strict
    assert parse_action(text, tolerant=True) == tolerant


def test_the_last_action_wins():
    text = "Action: get_weather[Haifa]\nThought: wait\nAction: get_weather[Eilat]"

    assert parse_action(text, tolerant=False) == ("get_weather", "Eilat")


def test_final_answer():
    assert parse_final_answer("Thought: done\nFinal Answer: Eilat is warmer.") == "Eilat is warmer."
    assert parse_final_answer("Thought: still thinking") is None


# ---------------------------------------------------------------- the loop
def test_our_code_runs_the_tool_and_adds_the_observation():
    model = ScriptedModel(
        "Thought: need Haifa\nAction: get_weather[Haifa]",
        "Thought: need Eilat\nAction: get_weather[Eilat]",
        "Thought: I know\nFinal Answer: Eilat",
    )

    result = run(model)

    assert result.answer == "Eilat"
    assert result.stop_reason == "answered"
    assert result.steps == 3
    last_request = model.calls[-1][0]
    assert {"role": "user", "content": "Observation: 19°C"} in last_request
    assert {"role": "user", "content": "Observation: 27°C"} in last_request


def test_the_model_is_stopped_before_it_writes_the_observation():
    model = ScriptedModel("Final Answer: x")

    run(model)

    assert model.calls[0][1] == {"stop": ["Observation:"]}


def test_a_format_the_strict_parser_cannot_read_stops_the_run():
    result = run(ScriptedModel("Action: get_weather[city=Haifa]"))

    assert result.stop_reason == "unparsable"
    assert result.actions == ["Action: get_weather[city=Haifa]"]


def test_the_tolerant_parser_survives_the_same_text():
    model = ScriptedModel("Action: get_weather[city=Haifa]", "Final Answer: 19°C")

    assert run(model, tolerant=True).answer == "19°C"


def test_unknown_tool_stops_the_run():
    assert run(ScriptedModel("Action: get_wether[Haifa]")).stop_reason == "unknown_tool"


def test_max_steps_caps_a_model_that_never_answers():
    model = ScriptedModel(*["Action: get_weather[Haifa]"] * 3)

    result = run(model, max_steps=3)

    assert result.stop_reason == "max_steps"
    assert result.steps == 3
