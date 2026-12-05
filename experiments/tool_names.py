"""Part 5 experiment: does the tool's name and description change what the model does?

Same function, same arguments. Only the name and description differ:
  good:  search_notes  "Search the user's personal notes..."
  vague: sn            "search"

Run (with OLLAMA_URL and MODEL set):  uv run python experiments/tool_names.py [runs per question]
"""

import sys
from collections import Counter
from pathlib import Path

from agent_from_scratch.manual.llm import LLMSettings, chat
from agent_from_scratch.manual.loop import run_agent
from agent_from_scratch.shared.tools import Tool, build_registry

NOTES = Path(__file__).resolve().parent.parent / "notes"

# question -> a word the correct answer must contain (it's only in the notes)
QUESTIONS = {
    "When is the deploy?": "thursday",
    "When is my dentist appointment?": "14",
    "What time is standup from next week?": "10:30",
    "Who should I ask about the Cognito app client?": "dana",
    "Who is my quarterly review with?": "noa",
    "When is the car service?": "sunday",
    "When is my mom's birthday?": "9",
    "Where am I flying in March?": "berlin",
    "What's the name of my hotel?": "adler",
    "What do I need to buy?": "milk",
}


def vague(registry: dict[str, Tool]) -> dict[str, Tool]:
    """Rename search_notes to sn with description 'search'. Nothing else changes."""
    tools = {k: v for k, v in registry.items() if k != "search_notes"}
    original = registry["search_notes"]
    schema = {
        "type": "function",
        "function": {
            **original.schema["function"],
            "name": "sn",
            "description": "search",
        },
    }
    tools["sn"] = Tool(original.fn, schema)
    return tools


def main() -> None:
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    settings = LLMSettings.from_env()

    def llm(messages, tools):
        return chat(messages, tools, settings=settings)

    good = build_registry(NOTES)
    for label, tools, notes_tool in (("good", good, "search_notes"), ("vague", vague(good), "sn")):
        chose, correct, other = 0, 0, Counter()
        total = len(QUESTIONS) * runs
        for question, expected in QUESTIONS.items():
            for _ in range(runs):
                result = run_agent(question, llm, tools)
                names = [c.name for c in result.tool_calls]
                chose += notes_tool in names
                correct += bool(result.answer) and expected in result.answer.lower()
                if notes_tool not in names:
                    other[result.answer[:70] if result.answer else result.stop_reason] += 1
        print(f"\n=== {label} name, {total} runs")
        print(f"  chose the notes tool: {chose}/{total}")
        print(f"  correct answer:       {correct}/{total}")
        for answer, count in other.most_common(5):
            print(f"  without the tool {count}x: {answer!r}")


if __name__ == "__main__":
    main()
