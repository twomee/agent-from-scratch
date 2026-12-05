"""Part 6: check the model's arguments against the tool's JSON Schema BEFORE running the tool.

Some wrong arguments don't raise: get_weather(city=42) just returns "unknown city", and the
model never learns its mistake was the type. Checking first turns every such mistake into a
clear message the model can fix.

Only the parts of JSON Schema our tools use: required, properties, and a few basic types.
"""

# JSON Schema type -> the Python types that count as it. bool is a subclass of int in Python,
# so True would pass as an "integer" unless we exclude it explicitly.
_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
}


def validate(arguments: object, parameters: dict) -> list[str]:
    """Every problem with the arguments, as short sentences. An empty list means valid."""
    if not isinstance(arguments, dict):
        return [f"arguments must be an object, got {type(arguments).__name__}"]

    properties: dict = parameters.get("properties", {})
    problems = [
        f"missing required argument {name!r}"
        for name in parameters.get("required", [])
        if name not in arguments
    ]
    for name, value in arguments.items():
        if properties and name not in properties:
            problems.append(f"unknown argument {name!r}; expected one of {sorted(properties)}")
            continue
        expected = properties.get(name, {}).get("type")
        if expected in _TYPES and not _is_type(value, expected):
            problems.append(f"{name!r} must be a {expected}, got {type(value).__name__}")
    return problems


def _is_type(value: object, expected: str) -> bool:
    if isinstance(value, bool) and expected != "boolean":
        return False
    return isinstance(value, _TYPES[expected])
