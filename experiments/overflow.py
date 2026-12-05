"""Part 2 experiment: what happens when the conversation outgrows the context window?

Run (with OLLAMA_URL and MODEL set):  uv run python experiments/overflow.py [num_ctx | managed]
Without num_ctx, Ollama's default is used (4096 on a GPU with under 24 GiB).
"managed" keeps 4096 but uses our budget (drop oldest turns) and a remembered fact.
"""

import sys

from agent_from_scratch.manual.conversation import Conversation
from agent_from_scratch.manual.llm import LLMSettings, chat

# ~2,000 tokens of filler that carries no useful information.
FILLER = " ".join(f"Item {i} is a gray stone." for i in range(1, 300))


def main() -> None:
    settings = LLMSettings.from_env()
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    managed = mode == "managed"
    options = {"num_ctx": int(mode)} if mode.isdigit() else {}
    conversation = Conversation(
        lambda msgs: chat(msgs, settings=settings, **options),
        budget_tokens=4096 - 1024 if managed else None,
    )
    if managed:
        conversation.remember("The user's name is Ido")

    steps = [
        "My name is Ido. Remember it. Reply only: OK.",
        f"Read this and reply only: OK.\n{FILLER}",
        f"Read this too and reply only: OK.\n{FILLER}",
        f"And this one, reply only: OK.\n{FILLER}",
        "What is my name? Answer in one word.",
    ]
    for text in steps:
        reply = conversation.send(text)
        u = conversation.usage[-1]
        sent = sum(len(m["content"]) for m in conversation.history[:-1])
        print(
            f"turn {u.turn}: in={u.input_tokens:5} (chars sent={sent:6}) "
            f"dropped={u.dropped_messages} -> {reply[:60]!r}"
        )


if __name__ == "__main__":
    main()
