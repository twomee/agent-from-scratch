"""Part 6 experiment: break the agent on purpose, four ways, and see how each run ends.

Run (with OLLAMA_URL and MODEL set):  uv run python experiments/failures.py
Predict each scenario's stop_reason BEFORE you run it.
"""

import dataclasses

from agent_from_scratch.manual.llm import LLMError, LLMSettings, chat
from agent_from_scratch.manual.loop import run_agent
from agent_from_scratch.manual.retry import with_retries
from agent_from_scratch.shared.tools import Tool

SCHEMA = {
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
}
WEATHER = Tool(lambda city: {"haifa": "19°C"}.get(city.lower(), f"unknown city {city!r}"), SCHEMA)
BUSY = Tool(lambda city: "service busy, try again", SCHEMA)


def show(title: str, result, attempts: list[str] | None = None) -> None:
    print(f"\n=== {title}")
    for attempt in attempts or []:
        print(f"  llm   {attempt}")
    for c in result.tool_calls:
        mark = "FAILED" if c.failed else "ok"
        print(f"  tool  {c.name}({c.arguments}) {mark} -> {c.result[:90]!r}")
    print(f"  stop  {result.stop_reason} after {result.turns} model calls")
    print(f"  tokens in={result.input_tokens} out={result.output_tokens}")
    if result.error:
        print(f"  error {result.error}")
    print(f"  answer {(result.answer or '')[:120]!r}")


def main() -> None:
    settings = LLMSettings.from_env()

    def llm(messages, tools):
        return chat(messages, tools, settings=settings)

    # 1. The user names a tool that doesn't exist. Does the model insist, or recover?
    question = "Use the lookup_weather tool to get the weather in Haifa."
    show(
        "1. the user names a tool that doesn't exist",
        run_agent(question, llm, {"get_weather": WEATHER}),
    )

    # 2. The server fails twice, then works. The loop never sees the failures.
    attempts, failures_left = [], [2]

    def flaky(messages, tools):
        if failures_left[0] > 0:
            failures_left[0] -= 1
            attempts.append("timeout (fake), will retry")
            raise LLMError("no answer within 120s (fake)", retryable=True)
        attempts.append("answered")
        return llm(messages, tools)

    result = run_agent(
        "Weather in Haifa?", with_retries(flaky, base_delay=0.5), {"get_weather": WEATHER}
    )
    show("2. a flaky server: fails twice, then works", result, attempts)

    # 3. A permanent failure: a model that doesn't exist. How many attempts?
    attempts = []
    wrong = dataclasses.replace(settings, model="no-such-model:1b")

    def wrong_model(messages, tools):
        attempts.append("sent")
        return chat(messages, tools, settings=wrong)

    result = run_agent("Weather in Haifa?", with_retries(wrong_model), {"get_weather": WEATHER})
    show("3. a model that doesn't exist", result, attempts)

    # 4. A tool that never helps. Does the model keep asking?
    show(
        "4. a tool that always says 'busy'",
        run_agent("Weather in Haifa?", llm, {"get_weather": BUSY}),
    )


if __name__ == "__main__":
    main()
