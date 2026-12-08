"""Part 4: tools are plain Python functions, each kept next to the schema the model sees.

The model never sees this code. It sees only the schema: a name, a description and the
arguments as JSON Schema. It asks for a call by name, and the loop looks the name up here.
"""

import ast
import operator
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


@dataclass(frozen=True)
class Tool:
    fn: Callable[..., str]  # always returns text: the result becomes a message's content
    schema: dict  # exactly what goes into the request's "tools" list
    # Part 14: the loop stops and asks a human before running it (anything that deletes,
    # sends or pays). The flag is in OUR code, so nothing the model reads can change it.
    requires_approval: bool = False


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


# ---------------------------------------------------------------- get_current_time
def get_current_time(timezone: str) -> str:
    """ZoneInfo rejects unknown names and path-like ones ("../etc"), so the model can't make
    this read an arbitrary file."""
    now = datetime.now(ZoneInfo(timezone))
    return now.strftime(f"%Y-%m-%d %H:%M ({timezone}, UTC%z)")


# ---------------------------------------------------------------- calculate
# Never eval(): the model's text would run as Python on this machine. We parse the expression
# into a tree and evaluate only the node types listed here. Anything else is refused.
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
MAX_EXPONENT = 100  # 9**9**9 would hang the process: a model can DoS us by accident


def _evaluate(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError(f"exponent {right} is too large (max {MAX_EXPONENT})")
        return _BINARY[type(node.op)](left, right)
    raise ValueError(f"not allowed in an expression: {type(node).__name__}")


def calculate(expression: str) -> str:
    tree = ast.parse(expression, mode="eval")  # SyntaxError on garbage
    result = _evaluate(tree.body)
    return str(round(result, 10)) if isinstance(result, float) else str(result)


# ---------------------------------------------------------------- search_notes
MAX_MATCHES = 20
MAX_RESULT_CHARS = 2000  # a tool result goes into the context; cap it (Part 2)


# Words that appear in almost every question and would match almost every line.
STOP_WORDS = {
    "the", "and", "for", "are", "was", "what", "when", "where", "who", "how", "with", "from",
    "about", "your", "you", "notes", "note", "according",
}  # fmt: skip


class InvalidQueryError(ValueError):
    """The query itself is unusable (empty, only common words). An EXPECTED error: its message
    is safe to show the model. Other errors, even other ValueErrors (a UnicodeDecodeError from
    a broken file is one), are bugs, and the MCP server must not send their details out."""


def _words(text: str) -> set[str]:
    words = {w.strip(".,:;!?'\"()").lower() for w in text.split()}
    return {w for w in words if len(w) >= 3 and w not in STOP_WORDS}


def search_notes(query: str, notes_dir: Path) -> str:
    """Lines that contain ANY of the query's words, best match first, case-insensitive.

    Part 8 fix: it used to look for the whole query as one string, so a reasonable query like
    "dentist appointment" found nothing ("- Dentist on the 14th"), and the model answered
    "not in your notes". The model wasn't wrong; the tool was too literal.

    The model chooses only the query, never a path, so it can't read files outside the folder.
    """
    if not query.strip():
        raise InvalidQueryError("query is empty")
    wanted = _words(query)
    if not wanted:
        raise InvalidQueryError(f"query {query!r} has no searchable words; use a specific word")
    scored = []  # (how many query words the line has, order found, text)
    for path in sorted(notes_dir.glob("*.md")):
        for line in path.read_text(encoding="utf-8").splitlines():
            score = len(wanted & _words(line))
            if score:
                scored.append((-score, len(scored), f"{path.name}: {line.strip()}"))
    if not scored:
        return f"no notes match {query!r}"
    best = [text for _, _, text in sorted(scored)[:MAX_MATCHES]]
    return "\n".join(best)[:MAX_RESULT_CHARS]


# ---------------------------------------------------------------- the registry
def build_registry(notes_dir: Path) -> dict[str, Tool]:
    """name -> Tool. The loop looks tools up by the name the model asked for."""
    return {
        "get_current_time": Tool(
            get_current_time,
            _schema(
                "get_current_time",
                "Get the current date and time in a timezone.",
                {"timezone": {"type": "string", "description": "IANA name, e.g. Asia/Tokyo"}},
                ["timezone"],
            ),
        ),
        "calculate": Tool(
            calculate,
            _schema(
                "calculate",
                "Evaluate an arithmetic expression with + - * / % ** and parentheses. "
                "Write percentages as multiplication: 17% of 200 is 0.17 * 200.",
                {"expression": {"type": "string", "description": "e.g. (2 + 3) * 4"}},
                ["expression"],
            ),
        ),
        "search_notes": Tool(
            lambda query: search_notes(query, notes_dir),
            _schema(
                "search_notes",
                "Search the user's personal notes. Returns the lines that contain any of the "
                "query's words, best match first, as 'file: line'.",
                {"query": {"type": "string", "description": "a word or phrase to look for"}},
                ["query"],
            ),
        ),
    }


# ---------------------------------------------------------------- delete_note (Part 14)
# What the model reads when a human says no: a tool result, like any error (Part 5).
DENIED = "denied: the user did not approve this action, so it did not run. Don't retry it."


class NoteNotFoundError(ValueError):
    """An expected error, safe to show the model: the file isn't a note in the folder."""


def delete_note(file: str, notes_dir: Path) -> str:
    """Delete one note. Only a bare `name.md` directly in notes_dir: "../x", "a/b.md" and
    absolute paths are refused, so the model can't reach any other file."""
    if Path(file).name != file or not file.endswith(".md"):
        raise NoteNotFoundError(f"{file!r} is not a note name like 'travel.md'")
    path = notes_dir / file
    if not path.is_file():
        raise NoteNotFoundError(f"there is no note {file!r}")
    path.unlink()
    return f"deleted {file}"


def delete_note_tool(notes_dir: Path) -> Tool:
    """Kept out of build_registry on purpose: the eval's tasks never see a delete tool."""
    return Tool(
        lambda file: delete_note(file, notes_dir),
        _schema(
            "delete_note",
            "Delete one of the user's note files, for good. Use only when the user asks to "
            "delete or clean up notes.",
            {"file": {"type": "string", "description": "the note's file name, e.g. travel.md"}},
            ["file"],
        ),
        requires_approval=True,
    )
