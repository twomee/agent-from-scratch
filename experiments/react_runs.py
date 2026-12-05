"""Part 3 experiment: how often does the old text protocol work? Strict parser vs tolerant.

Run (with OLLAMA_URL and MODEL set):  uv run python experiments/react_runs.py [runs]
"""

import sys
from collections import Counter

from agent_from_scratch.manual.llm import LLMSettings, chat
from agent_from_scratch.manual.react import run_react

QUESTION = "Is it warmer in Haifa or Eilat right now?"
WEATHER = {"haifa": "19°C", "eilat": "27°C"}


def get_weather(city: str) -> str:
    # A fake API. An unknown city is an answer the model can read, not a crash.
    return WEATHER.get(city.strip().lower(), f"unknown city: {city!r}")


def main() -> None:
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    settings = LLMSettings.from_env()

    def model(messages, **options):
        return chat(messages, settings=settings, **options)

    for tolerant in (False, True):
        outcomes, formats = Counter(), Counter()
        for _ in range(runs):
            result = run_react(
                QUESTION,
                model,
                {"get_weather": get_weather},
                descriptions={"get_weather": "city: the current temperature in a city"},
                tolerant=tolerant,
            )
            correct = result.answer is not None and "eilat" in result.answer.lower()
            outcomes[result.stop_reason if not correct else "correct"] += 1
            formats.update(result.actions)
        print(f"\n=== {'tolerant' if tolerant else 'strict'} parser, {runs} runs")
        print("outcomes:", dict(outcomes))
        print("action lines the model wrote:")
        for line, count in formats.most_common():
            print(f"  {count:3}x  {line}")


if __name__ == "__main__":
    main()
