import pytest

from agent_from_scratch.manual.validation import validate

PARAMETERS = {
    "type": "object",
    "properties": {
        "city": {"type": "string"},
        "days": {"type": "integer"},
        "metric": {"type": "boolean"},
        "ratio": {"type": "number"},
    },
    "required": ["city"],
}


def test_valid_arguments_have_no_problems():
    assert validate({"city": "Haifa", "days": 3, "metric": True, "ratio": 0.5}, PARAMETERS) == []


def test_an_int_is_a_valid_number():
    assert validate({"city": "Haifa", "ratio": 2}, PARAMETERS) == []


@pytest.mark.parametrize(
    ("arguments", "problem"),
    [
        ({}, "missing required argument 'city'"),
        ({"city": 42}, "'city' must be a string, got int"),
        ({"city": "Haifa", "days": "3"}, "'days' must be a integer, got str"),
        ({"city": "Haifa", "days": True}, "'days' must be a integer, got bool"),
        ({"city": "Haifa", "metric": 1}, "'metric' must be a boolean, got int"),
        ({"city": "Haifa", "town": "x"}, "unknown argument 'town'"),
        ("Haifa", "arguments must be an object, got str"),
    ],
    ids=[
        "missing",
        "wrong-type",
        "string-for-int",
        "bool-is-not-int",
        "int-is-not-bool",
        "unknown",
        "not-an-object",
    ],
)
def test_each_problem_is_named(arguments, problem):
    assert any(problem in p for p in validate(arguments, PARAMETERS))


def test_every_problem_is_reported_at_once():
    assert len(validate({"town": "Haifa"}, PARAMETERS)) == 2  # missing city, unknown town


def test_a_schema_without_properties_accepts_anything():
    assert validate({"anything": 1}, {}) == []
