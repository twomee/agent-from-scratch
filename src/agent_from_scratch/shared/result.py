"""The contract every agent returns, whatever runs its loop.

The eval depends on THIS, not on any one agent: the manual loop and the LangGraph graph both
return an AgentResult, so the same graders measure both (dependency inversion).
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ToolCallRecord:
    name: str
    arguments: dict
    result: str
    failed: bool = False  # `result` is an error the model saw (unknown tool, bad args, raised)


@dataclass
class AgentResult:
    answer: str | None  # None whenever the loop stopped without an answer
    # "answered" | "max_turns" | "loop_detected" | "unknown_tool" | "llm_error"
    stop_reason: str
    turns: int  # how many times we called the model
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    messages: list[dict] = field(default_factory=list)  # the full history, for debugging
    input_tokens: int = 0  # sum of prompt_eval_count: what all the requests cost
    output_tokens: int = 0  # sum of eval_count
    error: str | None = None  # what failed, for llm_error
