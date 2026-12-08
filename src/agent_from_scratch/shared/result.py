"""The contract every agent returns, whatever runs its loop.

The eval depends on THIS, not on any one agent: the manual loop and the LangGraph graph both
return an AgentResult, so the same graders measure both (dependency inversion).
"""

import json
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    arguments: dict
    result: str
    failed: bool = False  # `result` is an error the model saw (unknown tool, bad args, raised)


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict

    def __str__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.arguments.items())
        return f"{self.name}({args})"


@dataclass
class AgentResult:
    answer: str | None  # None whenever the loop stopped without an answer
    # "answered" | "max_turns" | "loop_detected" | "unknown_tool" | "llm_error" | "needs_approval"
    stop_reason: str
    turns: int  # how many times we called the model
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)  # the full history, for debugging
    input_tokens: int = 0  # sum of prompt_eval_count: what all the requests cost
    output_tokens: int = 0  # sum of eval_count
    error: str | None = None  # what failed, for llm_error
    # Part 14: stop_reason "needs_approval". The calls of the model's last response that haven't
    # run yet, the first one waiting for a human. Plain dicts, as the model sent them, so the
    # whole paused run can be saved as JSON and resumed later.
    pending_calls: list[dict] = field(default_factory=list)

    @property
    def pending(self) -> ToolCall | None:
        """The call waiting for approval: exactly what the human must see."""
        if not self.pending_calls:
            return None
        function = self.pending_calls[0]["function"]
        return ToolCall(function["name"], function.get("arguments") or {})


def to_json(result: AgentResult) -> str:
    """Part 14: a paused run as plain JSON, to save while a human decides (Part 13's idea)."""
    return json.dumps(asdict(result), ensure_ascii=False)


def from_json(text: str) -> AgentResult:
    data = json.loads(text)
    data["tool_calls"] = [ToolCallRecord(**c) for c in data.get("tool_calls", [])]
    return AgentResult(**data)
