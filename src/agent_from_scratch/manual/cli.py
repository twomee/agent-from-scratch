"""A small REPL to talk to the model. Thin on purpose: input, print, nothing else.

Run:  OLLAMA_URL=http://localhost:11434 MODEL=qwen3.5:9b uv run agent-from-scratch
      ... uv run agent-from-scratch --user maya                 # Part 12: saved to disk
      ... uv run agent-from-scratch --user maya --session s-1a2b  # resume that session
Commands:  /remember <fact>  keep a fact for good    /facts  list them
           /reset  forget the conversation (facts stay)   /quit  exit
           /forget  delete everything about this user (with --user)
"""

import argparse
import sys
from pathlib import Path

from agent_from_scratch.manual.conversation import Conversation
from agent_from_scratch.manual.llm import LLMError, LLMSettings, chat
from agent_from_scratch.manual.store import SessionOwnershipError, SqliteStore

# Local only and gitignored: it holds what you typed. Part 12.
MEMORY_DB = Path(".memory") / "memory.db"

SYSTEM_PROMPT = "You are a helpful assistant. Answer briefly."

# Ollama's default context on a GPU with under 24 GiB (ollama ps shows it). We send at most
# this much minus room for the reply, so Ollama never has to cut the prompt silently.
CONTEXT_TOKENS = 4096
REPLY_RESERVE_TOKENS = 1024


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="agent-from-scratch")
    parser.add_argument(
        "--user",
        help="save memory to disk for this user. Local only: no login checks who you are; "
        "in production the user comes from the verified token, never from a flag.",
    )
    parser.add_argument("--session", help="resume this session (needs --user)")
    args = parser.parse_args(argv)
    if args.session and not args.user:
        parser.error("--session needs --user: a session always belongs to a user")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    settings = LLMSettings.from_env()  # fails loudly before the first prompt
    store = SqliteStore(MEMORY_DB) if args.user else None  # without --user: Part 2, in memory
    try:
        conversation = Conversation(
            lambda msgs: chat(msgs, settings=settings, num_ctx=CONTEXT_TOKENS),
            SYSTEM_PROMPT,
            budget_tokens=CONTEXT_TOKENS - REPLY_RESERVE_TOKENS,
            store=store,
            user_id=args.user or "local",
            session_id=args.session,
        )
    except SessionOwnershipError as error:
        sys.exit(f"cannot open that session: {error}")
    if args.user:
        print(
            f"user {args.user}, session {conversation.session_id} "
            f"({len(conversation.history)} messages, {len(conversation.facts)} facts loaded)"
        )
        print(f"resume later with: --user {args.user} --session {conversation.session_id}")
    print("Chat with the model. /remember <fact>, /facts, /reset, /forget, /quit.")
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
        if text == "/forget":
            conversation.forget()
            print(f"(everything about you was deleted; new session {conversation.session_id})")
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

    if store:
        store.close()


if __name__ == "__main__":
    main()
