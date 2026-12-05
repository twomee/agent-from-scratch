"""Part 3: tools through text only, the way agents worked before native tool calling (ReAct, 2022).

The model can only write text. We ask it to write in a fixed format:

    Thought: ...
    Action: tool_name[argument]

and we stop it the moment it would write "Observation:", so it can't invent the tool's result.
OUR code parses the Action line, runs the real function, and adds the Observation. The model
never runs anything. This file exists to show why that protocol is fragile: the format is a
convention the model may or may not follow, and every deviation is a parsing bug in our code.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, field

# messages, **options -> Ollama's response dict (llm.chat with settings bound, or a fake).
ChatFn = Callable[..., dict]
Tool = Callable[[str], str]

SYSTEM_PROMPT = """You answer questions using tools. Available tools:
{tools}

Use exactly this format:
Thought: your reasoning
Action: tool_name[argument]
Observation: (the tool result will appear here)
... (repeat Thought / Action / Observation as needed)
Thought: I know the answer
Final Answer: the answer"""

STOP = ["Observation:"]  # the model must not write the tool's result itself

# The format we asked for: Action: get_weather[Haifa]
# Quotes and "=" are rejected: get_weather["Haifa"] would otherwise look up a city named "Haifa"
# with the quotes, which doesn't crash, it just returns a wrong result.
STRICT_ACTION = re.compile(r"^Action:\s*(\w+)\[([^\]=\"']+)\]\s*$", re.MULTILINE)
# What models also write: get_weather[city=Haifa], get_weather["Haifa"], get_weather(Haifa)
TOLERANT_ACTION = re.compile(
    r"Action:\s*(\w+)\s*[\[(]\s*(?:\w+\s*=\s*)?[\"']?([^\]\)\"']+?)[\"']?\s*[\])]"
)
FINAL_ANSWER = re.compile(r"Final Answer:\s*(.+)", re.DOTALL)


@dataclass
class ReactResult:
    answer: str | None
    stop_reason: str  # "answered" | "unparsable" | "unknown_tool" | "max_steps"
    steps: int
    actions: list[str] = field(default_factory=list)  # every Action line, as the model wrote it


def parse_action(text: str, tolerant: bool) -> tuple[str, str] | None:
    """Find the LAST action in the text: (tool name, argument), or None if there is none."""
    pattern = TOLERANT_ACTION if tolerant else STRICT_ACTION
    matches = pattern.findall(text)
    if not matches:
        return None
    name, argument = matches[-1]
    return name, argument.strip()


def parse_final_answer(text: str) -> str | None:
    match = FINAL_ANSWER.search(text)
    return match.group(1).strip() if match else None


def run_react(
    question: str,
    chat: ChatFn,
    tools: dict[str, Tool],
    *,
    descriptions: dict[str, str],
    tolerant: bool,
    max_steps: int = 5,
) -> ReactResult:
    listed = "\n".join(f"{name}[{desc}]" for name, desc in descriptions.items())
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(tools=listed)},
        {"role": "user", "content": question},
    ]
    actions: list[str] = []
    for step in range(1, max_steps + 1):
        text = chat(messages, stop=STOP)["message"].get("content", "")
        messages.append({"role": "assistant", "content": text})

        answer = parse_final_answer(text)
        if answer is not None:
            return ReactResult(answer, "answered", step, actions)

        action_line = next((ln for ln in text.splitlines() if ln.startswith("Action:")), text)
        actions.append(action_line.strip())
        parsed = parse_action(text, tolerant)
        if parsed is None:
            return ReactResult(None, "unparsable", step, actions)

        name, argument = parsed
        if name not in tools:
            return ReactResult(None, "unknown_tool", step, actions)
        # OUR code runs the tool. The model only asked for it, in text.
        observation = tools[name](argument)
        messages.append({"role": "user", "content": f"Observation: {observation}"})

    return ReactResult(None, "max_steps", max_steps, actions)
