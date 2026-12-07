"""Part 11 experiment: ask the agent one question, once with each search, and watch RAG happen.

Run (with OLLAMA_URL, MODEL, EMBED_MODEL and VECTOR_THRESHOLD set):
    uv run --env-file .env python experiments/rag_ask.py "When is my doctor visit?"

For each search it prints the query the MODEL wrote, what the tool returned (the text that
goes into the context: the "augmented" in RAG), and the final answer. Same agent, same tool
name and description: only the search behind search_notes changes.
"""

import sys
from pathlib import Path

from agent_from_scratch.manual.llm import LLMSettings, chat
from agent_from_scratch.manual.loop import run_agent
from agent_from_scratch.shared.tools import build_registry
from agent_from_scratch.shared.vector_search import (
    EmbeddingError,
    VectorSettingError,
    as_search_notes,
    vector_index_from_env,
)

NOTES = Path(__file__).resolve().parent.parent / "notes"


def main() -> None:
    if len(sys.argv) != 2 or not sys.argv[1].strip():
        sys.exit('usage: rag_ask.py "your question about the notes"')
    question = sys.argv[1]
    settings = LLMSettings.from_env()
    try:
        index = vector_index_from_env(NOTES, settings.base_url, settings.timeout_seconds)
    except (VectorSettingError, EmbeddingError) as error:
        sys.exit(str(error))

    keyword_tools = build_registry(NOTES)
    vector_tools = {
        **keyword_tools,
        "search_notes": as_search_notes(index, keyword_tool=keyword_tools["search_notes"]),
    }

    def llm(messages, tools):
        return chat(messages, tools, settings=settings)

    print(f"question: {question!r}   (vector threshold {index.threshold})")
    for name, tools in [("keyword", keyword_tools), ("vector", vector_tools)]:
        result = run_agent(question, llm, tools)
        print(f"\n=== {name} search")
        for call in result.tool_calls:
            print(f"  model called {call.name}({call.arguments})")
            for line in call.result.splitlines():
                print(f"    -> {line}")
        print(f"  answer: {result.answer}   [{result.stop_reason}, {result.turns} model calls]")


if __name__ == "__main__":
    main()
