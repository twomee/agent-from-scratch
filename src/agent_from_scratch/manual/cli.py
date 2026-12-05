"""A small REPL to talk to the model. Thin on purpose: input, print, nothing else.

Run:  OLLAMA_URL=http://localhost:11434 MODEL=qwen3.5:9b uv run agent-from-scratch
Commands:  /remember <fact>  keep a fact for good    /facts  list them
           /reset  forget the conversation (facts stay)   /quit  exit
"""

from agent_from_scratch.manual.conversation import Conversation
from agent_from_scratch.manual.llm import LLMError, LLMSettings, chat

SYSTEM_PROMPT = "You are a helpful assistant. Answer briefly."

# Ollama's default context on a GPU with under 24 GiB (ollama ps shows it). We send at most
# this much minus room for the reply, so Ollama never has to cut the prompt silently.
CONTEXT_TOKENS = 4096
REPLY_RESERVE_TOKENS = 1024


def main() -> None:
    settings = LLMSettings.from_env()  # fails loudly before the first prompt
    conversation = Conversation(
        lambda msgs: chat(msgs, settings=settings, num_ctx=CONTEXT_TOKENS),
        SYSTEM_PROMPT,
        budget_tokens=CONTEXT_TOKENS - REPLY_RESERVE_TOKENS,
    )
    print("Chat with the model. /remember <fact>, /facts, /reset, /quit.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text in ("/quit", "/exit"):
            break
        if text == "/reset":
            conversation.reset()
            print("(conversation forgotten, facts kept)")
            continue
        if text.startswith("/remember "):
            conversation.remember(text.removeprefix("/remember "))
            print("(remembered)")
            continue
        if text == "/facts":
            print("\n".join(f"- {f}" for f in conversation.facts) or "(no facts yet)")
            continue
        if not text:
            continue
        try:
            reply = conversation.send(text)
        except LLMError as error:
            print(f"(error: {error})")
            continue
        u = conversation.usage[-1]
        print(f"model> {reply}")
        print(
            f"  [turn {u.turn}: in={u.input_tokens} out={u.output_tokens} "
            f"cached={u.cached_tokens} | total in so far={conversation.total_input_tokens}]"
        )
        if u.dropped_messages:
            print(f"  [left out the {u.dropped_messages} oldest messages to fit the budget]")


if __name__ == "__main__":
    main()
