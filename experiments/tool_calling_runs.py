"""Part 4 experiment: the same question as Part 3, now with native tool calling.

Run (with OLLAMA_URL and MODEL set):  uv run python experiments/tool_calling_runs.py [runs]
"""

import sys
from collections import Counter
from pathlib import Path

from agent_from_scratch.manual.llm import LLMSettings, chat
from agent_from_scratch.manual.loop import run_agent
from agent_from_scratch.shared.tools import Tool, build_registry

WEATHER = {"haifa": "19°C", "eilat": "27°C"}
WEATHER_TOOL = Tool(
    lambda city: WEATHER.get(city.strip().lower(), f"unknown city: {city!r}"),
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current temperature in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "City name"}},
                "required": ["city"],
            },
        },
    },
)
NOTES = Path(__file__).resolve().parent.parent / "notes"


def show(result) -> None:
    for c in result.tool_calls:
        print(f"  tool  {c.name}({c.arguments}) -> {c.result!r}")
    print(f"  stop  {result.stop_reason} after {result.turns} model calls")
    print(f"  answer {result.answer!r}")


def main() -> None:
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    settings = LLMSettings.from_env()

    def llm(messages, tools):
        return chat(messages, tools, settings=settings)

    outcomes, call_shapes = Counter(), Counter()
    for _ in range(runs):
        result = run_agent(
            "Is it warmer in Haifa or Eilat right now?", llm, {"get_weather": WEATHER_TOOL}
        )
        correct = result.answer is not None and "eilat" in result.answer.lower()
        outcomes["correct" if correct else result.stop_reason] += 1
        call_shapes.update(f"{c.name}({c.arguments})" for c in result.tool_calls)
    print(f"=== native tool calling, {runs} runs (Part 3: strict 4/10, tolerant 10/10)")
    print("outcomes:", dict(outcomes))
    for shape, count in call_shapes.most_common():
        print(f"  {count:3}x  {shape}")

    tools = build_registry(NOTES)
    for question in (
        "What time is it in Tokyo, and what's 17% of 2,340?",
        "When is the deploy, according to my notes?",
    ):
        print(f"\n=== {question}")
        show(run_agent(question, llm, tools))


if __name__ == "__main__":
    main()
