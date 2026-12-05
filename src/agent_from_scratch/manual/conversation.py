"""Part 2: memory is a list you send every time.

The model remembers nothing between calls. A conversation "remembers" only because we keep
every message here and send the list again on each turn.

Two memories, like AgentCore Memory's short-term and long-term:
- history (short-term): the turns themselves. When they no longer fit the token budget, WE drop
  the oldest turns, on purpose. Otherwise Ollama silently cuts the start of the prompt
  (experiments/overflow.py: the user's name was lost, with no error).
- facts (long-term): things the user asked us to remember. Sent on every request, never dropped.
"""

from collections.abc import Callable
from dataclasses import dataclass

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
    ):
        """budget_tokens: the most input we may send. None means no limit (send everything).

        Set it below the model's context window, to leave room for the reply.
        """
        self._chat = chat
        self._system_prompt = system_prompt
        self._budget = budget_tokens
        self.history: list[dict] = []
        self.facts: list[str] = []
        self.usage: list[TurnUsage] = []

    def remember(self, fact: str) -> None:
        """Long-term memory: kept outside the history, so dropping old turns never loses it."""
        fact = fact.strip()
        if fact and fact not in self.facts:
            self.facts.append(fact)

    def send(self, text: str) -> str:
        self.history.append({"role": "user", "content": text})
        request, dropped = self._request()
        response = self._chat(request)
        reply = response["message"]
        self.history.append(reply)  # the model's own answer is part of the memory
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
        self.history = []
        self.usage = []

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
