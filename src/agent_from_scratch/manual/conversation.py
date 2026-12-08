"""Part 2: memory is a list you send every time.

The model remembers nothing between calls. A conversation "remembers" only because we keep
every message here and send the list again on each turn.

Two memories, like AgentCore Memory's short-term and long-term:
- history (short-term): the turns themselves. When they no longer fit the token budget, WE drop
  the oldest turns, on purpose. Otherwise Ollama silently cuts the start of the prompt
  (experiments/overflow.py: the user's name was lost, with no error).
- facts (long-term): things the user asked us to remember. Sent on every request, never dropped.

Part 12: both live in a Store. The default (InMemoryStore) dies with the process, like Part 2;
a SqliteStore survives a restart. Nothing else changes: the list we send is built the same way.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass

from agent_from_scratch.manual.store import InMemoryStore, Store

# chat(messages) -> Ollama's response dict. Injected, so tests can pass a fake model.
ChatFn = Callable[[list[dict]], dict]

# Measured on qwen3.5:9b (experiments/overflow.py): 7,741 characters were 2,928 tokens, about
# 2.6 characters per token. Estimate with 2.5 so we err towards sending too little, not too much.
CHARS_PER_TOKEN = 2.5
TOKENS_PER_MESSAGE = 4  # role markers and separators around each message


def estimate_tokens(messages: list[dict]) -> int:
    """A rough count, good enough for a budget. Exact counts only come back after the call."""
    chars = sum(len(m.get("content") or "") for m in messages)
    return int(chars / CHARS_PER_TOKEN) + TOKENS_PER_MESSAGE * len(messages)


@dataclass(frozen=True)
class TurnUsage:
    turn: int
    input_tokens: int  # prompt_eval_count: everything the model actually received this turn
    output_tokens: int  # eval_count: what the model generated
    cached_tokens: int  # prompt_eval_cached_count: input the server didn't have to recompute
    dropped_messages: int  # old messages left out of this request to fit the budget


class Conversation:
    def __init__(
        self,
        chat: ChatFn,
        system_prompt: str | None = None,
        budget_tokens: int | None = None,
        *,
        store: Store | None = None,
        user_id: str = "local",
        session_id: str | None = None,
    ):
        """budget_tokens: the most input we may send. None means no limit (send everything).
        Set it below the model's context window, to leave room for the reply.

        store, user_id, session_id (Part 12): where memory lives and whose it is. A known
        session_id resumes that session; None starts a new one. Raises SessionOwnershipError
        if the session belongs to another user.
        """
        self._chat = chat
        self._system_prompt = system_prompt
        self._budget = budget_tokens
        self._store = store or InMemoryStore()
        self.user_id = user_id
        self.session_id = session_id or f"s-{uuid.uuid4().hex[:8]}"
        # Load on start: the store, not this process, is where the memory is.
        self.history: list[dict] = self._store.open_session(user_id, self.session_id)
        self.facts: list[str] = self._store.facts(user_id)
        self.usage: list[TurnUsage] = []

    def remember(self, fact: str) -> None:
        """Long-term memory: kept outside the history, so dropping old turns never loses it."""
        fact = fact.strip()
        if fact and fact not in self.facts:
            self._store.remember(self.user_id, fact)
            self.facts.append(fact)

    def send(self, text: str) -> str:
        self._add({"role": "user", "content": text})
        request, dropped = self._request()
        response = self._chat(request)
        reply = response["message"]
        self._add(reply)  # the model's own answer is part of the memory
        self.usage.append(
            TurnUsage(
                turn=len(self.usage) + 1,
                input_tokens=response.get("prompt_eval_count", 0),
                output_tokens=response.get("eval_count", 0),
                cached_tokens=response.get("prompt_eval_cached_count", 0),
                dropped_messages=dropped,
            )
        )
        return reply.get("content", "")

    def reset(self) -> None:
        """Forget the conversation. Keeps the system prompt and the remembered facts."""
        self._store.clear_session(self.user_id, self.session_id)
        self.history = []
        self.usage = []

    def forget(self) -> None:
        """ "Forget everything about me": delete the user's facts, sessions and messages from the
        store (real deletes), then continue in a fresh, empty session."""
        self._store.forget(self.user_id)
        self.session_id = f"s-{uuid.uuid4().hex[:8]}"
        self.history = self._store.open_session(self.user_id, self.session_id)
        self.facts = []
        self.usage = []

    def _add(self, message: dict) -> None:
        """Append on every turn, not at quit: a crash or Ctrl+C loses at most this message."""
        self._store.append(self.user_id, self.session_id, message)
        self.history.append(message)

    @property
    def total_input_tokens(self) -> int:
        return sum(u.input_tokens for u in self.usage)

    def _request(self) -> tuple[list[dict], int]:
        """What we send: system prompt + facts (always), then as many recent turns as fit."""
        fixed = self._fixed_messages()
        if self._budget is None:
            return fixed + self.history, 0

        room = self._budget - estimate_tokens(fixed)
        kept: list[dict] = []
        # Walk back from the newest message. The latest user message is always sent, even
        # if it alone is over budget: sending nothing would be worse than sending too much.
        for message in reversed(self.history):
            cost = estimate_tokens([message])
            if kept and cost > room:
                break
            kept.insert(0, message)
            room -= cost
        # Never start the window with an assistant reply whose question was dropped.
        # (Part 4 adds the same rule for tool results: never send them without their call.)
        while len(kept) > 1 and kept[0]["role"] != "user":
            kept.pop(0)
        return fixed + kept, len(self.history) - len(kept)

    def _fixed_messages(self) -> list[dict]:
        fixed = []
        if self._system_prompt:
            fixed.append({"role": "system", "content": self._system_prompt})
        if self.facts:
            listed = "\n".join(f"- {fact}" for fact in self.facts)
            fixed.append(
                {"role": "system", "content": f"Facts the user asked you to remember:\n{listed}"}
            )
        return fixed
