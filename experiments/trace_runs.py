"""Part 7 experiment: run 5 tasks with tracing on, then answer questions from the traces ALONE.

Run (with OLLAMA_URL and MODEL set):
    uv run python experiments/trace_runs.py            # metadata only (the default)
    uv run python experiments/trace_runs.py --content  # also prompts, results, answers

Traces go to traces/ (gitignored). Then read them with experiments/show_trace.py.
"""

import sys
from pathlib import Path

from agent_from_scratch.manual.llm import LLMSettings, chat
from agent_from_scratch.manual.loop import run_agent
from agent_from_scratch.shared.tools import build_registry
from agent_from_scratch.shared.trace import JsonlTracer

ROOT = Path(__file__).resolve().parent.parent
# A task id is not personal data, so it can go in a metadata trace. The question can't.
TASKS = {
    "capital": "What is the capital of France?",
    "percent": "What's 17% of 2,340?",
    "dentist": "When is my dentist appointment, according to my notes?",
    "tokyo": "What time is it in Tokyo, and what's 17% of 2,340?",
    "trip": "How many hours before my Berlin flight's gate closes is midnight, according to my "
    "notes? Calculate it.",
}


def main() -> None:
    include_content = "--content" in sys.argv
    settings = LLMSettings.from_env()

    def llm(messages, tools):
        return chat(messages, tools, settings=settings)

    tools = build_registry(ROOT / "notes")
    for task_id, question in TASKS.items():
        tracer = JsonlTracer(ROOT / "traces", include_content=include_content)
        tracer.event("task", task_id=task_id, model=settings.model)
        result = run_agent(question, llm, tools, tracer=tracer)
        print(f"{task_id:8} {result.stop_reason:13} -> {tracer.path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
