"""Builds docs/part-summaries.pdf: the memory map of the guide, Parts 0-15.

For each part: the core idea in one line, the key principles, and the part's diagram. The guide's
diagrams are drawn from their .excalidraw sources as vector shapes, so they stay sharp at any
zoom and keep the PDF small (the repo blocks files over 500 KB).

Run from the repo root:
    uv run python scripts/make_memory_map.py [output.pdf]

To change the content, edit PARTS and RULES below, re-run, and commit the PDF with the script.
Needs the DejaVu and Liberation fonts (Debian/Ubuntu: fonts-dejavu-core, fonts-liberation).
"""

import json
import math
import sys
from itertools import pairwise
from pathlib import Path

from reportlab import rl_config
from reportlab.graphics.shapes import Drawing, Group, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = ROOT / "docs" / "part-summaries.pdf"
DIAGRAM_DIR = ROOT / "docs" / "diagrams"

# Text fonts: DejaVu (has every arrow and symbol used). Diagram fonts: Liberation Sans, which has
# the same character widths as Excalidraw's Helvetica, so text fits its boxes as in the original.
FONTS = {
    "DejaVu": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "DejaVu-Bold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "LSans": "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "LSans-Bold": "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "LMono": "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
}


class MissingFontError(RuntimeError):
    """A font file this script needs isn't installed."""


def register_fonts() -> None:
    missing = [path for path in FONTS.values() if not Path(path).is_file()]
    if missing:
        raise MissingFontError(
            "missing fonts: "
            + ", ".join(missing)
            + " (Debian/Ubuntu: sudo apt install fonts-dejavu-core fonts-liberation)"
        )
    for name, path in FONTS.items():
        pdfmetrics.registerFont(TTFont(name, path))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold")


INK = colors.HexColor("#1f2933")
MUTED = colors.HexColor("#52606d")
ACCENT = colors.HexColor("#2f6fdf")
RULE = colors.HexColor("#d9e2ec")
WIDTH = 170 * mm

title = ParagraphStyle("title", fontName="DejaVu-Bold", fontSize=19, leading=24, textColor=INK)
subtitle = ParagraphStyle("sub", fontName="DejaVu", fontSize=9.5, leading=13, textColor=MUTED)
heading = ParagraphStyle("h", fontName="DejaVu-Bold", fontSize=11.5, leading=15, textColor=INK)
tag = ParagraphStyle("tag", parent=heading, textColor=ACCENT)
core = ParagraphStyle(
    "core", fontName="DejaVu", fontSize=10, leading=14, textColor=INK, spaceBefore=2, spaceAfter=3
)
key = ParagraphStyle("key", fontName="DejaVu", fontSize=9.6, leading=13, textColor=INK)
concept = ParagraphStyle("concept", parent=key, fontName="DejaVu-Bold", textColor=ACCENT)

# (label, title, core line, [(a 1-3 word name, what that name is), ...])
PARTS = [
    (
        "PART 0",
        "Project hygiene",
        "Every quality check runs automatically, so correct code doesn't depend on remembering.",
        [
            ("uv", "The package manager. Its lockfile gives every machine the same versions."),
            ("ruff", "The linter and formatter. Running it twice gives the same code."),
            ("pytest", "The test runner. It fails if less than 80% of the code is tested."),
            ("pre-commit", "Checks before every commit: ruff, and gitleaks for secrets."),
            (
                "CI",
                "The same checks on GitHub for every PR, plus pip-audit for known vulnerabilities.",
            ),
            (
                "Fail fast",
                "Settings are checked at startup. An identity (a model name, a token) "
                "never gets a default.",
            ),
        ],
    ),
    (
        "PART 1",
        "The LLM is a stateless HTTP endpoint",
        "One <b>POST /api/chat</b> request sends messages and gets back one message and its "
        "token counts. The model keeps nothing between requests.",
        [
            (
                "Role",
                "Who wrote a message: system (your rules), user, assistant (the model) or "
                "tool (a tool's result).",
            ),
            ("Tokens", "The units of text counted in and out. They decide the cost and the time."),
            ("Safe errors", "Every failure becomes one error type, and never includes the prompt."),
        ],
    ),
    (
        "PART 2",
        "Memory is the messages list",
        "The model remembers nothing. Your code <b>sends the whole history again</b> on every "
        "turn.",
        [
            (
                "Growing cost",
                "Every turn resends more history, so the total cost grows roughly quadratically.",
            ),
            ("num_ctx", "The context size. Past it, Ollama silently drops the oldest messages."),
            (
                "Token budget",
                "Your code's limit: drop the oldest whole turns, always keep the facts.",
            ),
        ],
    ),
    (
        "PART 3",
        "ReAct: tools through text",
        "The model writes the tool call as <b>plain text</b>. Your regex parses it, your code "
        "runs the tool and writes the result back.",
        [
            (
                "Stop sequence",
                "stop=“Observation:” ends the model's reply before it "
                "can invent the tool's result.",
            ),
            (
                "Format drift",
                "The format is only asked for in the prompt, so the model slowly changes it.",
            ),
            (
                "Parse bugs",
                "Every change in format breaks the regex (4-5 of 10 passed). Why "
                "native tool calling exists.",
            ),
        ],
    ),
    (
        "PART 4",
        "Tool calling and the agent loop",
        "The model returns <b>tool_calls</b>. Your code runs them and <b>loops</b> until the "
        "model answers.",
        [
            ("Tool", "A function plus a JSON Schema of its arguments, sent with every request."),
            (
                "Call before result",
                "Append the model's call, then its results. Several calls at once: run them all.",
            ),
            ("Turn limit", "After 10 turns, stop with a reason. Never make up an answer."),
        ],
    ),
    (
        "PART 5",
        "Tool design and tool-output security",
        "The <b>name and description</b> are all the model knows about a tool. What a tool "
        "returns is <b>untrusted</b>.",
        [
            (
                "Description",
                "All the model knows about a tool. Vague ones: 9 of 20 right. Clear "
                "ones: 20 of 20.",
            ),
            (
                "Errors as results",
                "A tool error goes back to the model as a short message, so it can try again.",
            ),
            ("Prompt injection", "A user's message that tries to override your rules."),
            (
                "Tool injection",
                "The same attack, hidden in what a tool returns: a note, a web page, an email.",
            ),
            (
                "Data tags",
                "Wrap tool output in &lt;tool_output&gt; and say “it's data, not "
                "instructions.” Lowers the odds only.",
            ),
            (
                "Least privilege",
                "Each tool gets the least access it needs. The user id comes "
                "from the token, never the model.",
            ),
            (
                "Lethal trifecta",
                "Private data, untrusted text and a way out, in one agent. "
                "Remove one of the three.",
            ),
        ],
    ),
    (
        "PART 6",
        "Robustness",
        "Every way a run can fail gets <b>one planned response</b> and a <b>stop_reason</b>.",
        [
            (
                "Bad tool call",
                "An unknown tool or invalid arguments go back to the model as an "
                "error, so it can fix the call.",
            ),
            (
                "Retry",
                "Repeat a temporary error (timeout, 5xx) with a growing wait. Stop on a "
                "permanent one (4xx).",
            ),
            ("Loop detection", "The same call three times in a row stops the run."),
            ("Answered", "Only means the run ended with text. An eval decides if it's correct."),
        ],
    ),
    (
        "PART 7",
        "Tracing",
        "A <b>trace</b> records one run's full path, so you can see the model's choices without "
        "running it again.",
        [
            ("JSONL", "One file per run, one JSON event per line, in order."),
            (
                "Events",
                "run_start, llm_call (tokens, time), tool_call (arguments, error), "
                "run_end (stop reason, totals).",
            ),
            ("Injected tracer", "Passed in from outside, so tests can use a fake one."),
            ("Metadata only", "The default: no user text in the trace, for privacy."),
            (
                "Path, not verdict",
                "A trace shows what happened, not if it was right. Store the grade next to it.",
            ),
        ],
    ),
    (
        "PART 8",
        "Evals",
        "An agent gives a different result each run, so run each task <b>k times</b> and grade "
        "each run with <b>code</b>.",
        [
            ("Outcome grader", "Checks the answer's facts."),
            ("Trajectory grader", "Checks that the right tools were called."),
            ("pass@k", "At least one of k runs passes: “can it do it?”"),
            (
                "pass^k",
                "All k runs pass: “does it every time?” At 80% per run, pass^5 "
                "is only 33%. What a customer feels.",
            ),
            (
                "Rerun all",
                "After every fix, run every task again. A code fix is certain; a "
                "prompt fix only shifts the odds.",
            ),
        ],
    ),
    (
        "PART 9",
        "MCP",
        "MCP (Model Context Protocol) moves the tools into a <b>separate server</b> that speaks "
        "a standard protocol. <b>The model never sees MCP.</b>",
        [
            ("Handshake", "The client sends initialize, then tools/list, then tools/call."),
            ("Two hops", "Your code talks to the model, and separately to the MCP server."),
            ("stdio", "A local server, run as a subprocess. No network, so no auth."),
            (
                "Remote",
                "A server with a URL, shared by many agents. It needs a token, and sends "
                "only safe errors.",
            ),
        ],
    ),
    (
        "PART 10",
        "RAG",
        "The agent finds notes by <b>meaning</b>, not by matching words. Then it answers from "
        "the lines it found.",
        [
            ("RAG", "Find the relevant text first, then the model answers from it."),
            ("Vector", "A text's meaning as a list of numbers. Similar meaning, similar numbers."),
            ("Embedding model", "The model that turns a text into a vector."),
            ("Index", "Done once: every note line becomes a stored vector."),
            (
                "Query",
                "Done per question: the question becomes a vector and is compared with "
                "all stored vectors.",
            ),
            ("Cosine", "The match score: 1 means the same meaning, near 0 means unrelated."),
            ("Top-k", "Keep only the k best lines (k = 3)."),
            (
                "Threshold",
                "The minimum score to keep a line. Measure it on the model's real questions.",
            ),
            (
                "Recall@k",
                "How often the right line is in the top k. It measures the search, not the answer.",
            ),
        ],
    ),
    (
        "PART 11",
        "LLM-as-judge",
        "A second model grades what code can't check, such as “did it admit the number "
        "isn't there?” Trust it only after you calibrate it.",
        [
            (
                "Criterion",
                "The one thing the judge checks. Its prompt has the question, the "
                "tool results and the answer.",
            ),
            (
                "Strict JSON",
                "The judge's reply format. A broken reply or a failed call is a "
                "fail, never a pass.",
            ),
            ("Calibration", "Grade 20 answers yourself, then compare with the judge."),
            ("False pass", "A bad answer the judge let through. The costly mistake."),
            (
                "Other model",
                "The judge comes from another model family: a model favors its own answers.",
            ),
            (
                "Code first",
                "A judge costs a model call per answer. Use it only where code can't check.",
            ),
        ],
    ),
    (
        "PART 12",
        "Persistent memory",
        "Memory that survives a restart. The agent <b>loads</b> the history when it starts, and "
        "<b>saves</b> every new message to a store outside the process.",
        [
            ("Short-term", "One session's messages, keyed by session id."),
            ("Long-term", "The user's facts, keyed by user id, shared by all their sessions."),
            ("Store", "One interface, two versions (in memory, SQLite), the same tests for both."),
            (
                "IDOR",
                "Reading another user's data by guessing its id. Every read checks the owner.",
            ),
            ("Forget", "Really deletes the user's facts, sessions and messages."),
            ("Production", "Sessions in Redis or DynamoDB. Facts in Postgres with vectors."),
        ],
    ),
    (
        "PART 13",
        "Human-in-the-loop",
        "Before a risky tool runs, the loop <b>stops and asks a human</b>. The model can't "
        "approve its own call.",
        [
            ("requires_approval", "Marks a risky tool. The loop never runs it straight away."),
            ("needs_approval", "The loop's stop reason, with the call that waits."),
            ("resume()", "Continues with the human's answer. Yes runs the tool."),
            ("DENIED", "The tool result on no, so the model can still reply."),
            ("Pause as JSON", "The paused run is saved, so a human can approve tomorrow."),
            (
                "Default no",
                "Enter means no, and the answer comes from where the model can't write.",
            ),
        ],
    ),
    (
        "PART 14",
        "LangGraph",
        "A framework is <b>your loop, packaged</b>. With the same tools, prompt and error "
        "policy, it gets the same score.",
        [
            ("Node", "One step: a function that gets the state and returns an update."),
            ("Edge", "What runs next. A normal edge always goes the same way."),
            ("Conditional edge", "Decides at run time: tools_condition goes to the tools or ends."),
            ("State", "MessagesState: your messages list. Each node's reply is appended."),
            (
                "ToolNode",
                "Runs the tool calls. Set handle_tool_errors=True, or an error ends the run.",
            ),
            ("Checkpointer", "Saves the state after every step. Your Part 12 store."),
            ("thread_id", "Names one conversation, like your session id. Must include the user."),
            (
                "interrupt()",
                "Pauses inside a tool. Command(resume=...) continues. Your Part 13 pause.",
            ),
            (
                "Hidden defaults",
                "The price of a framework: less code, but behavior you didn't choose.",
            ),
        ],
    ),
    (
        "PART 15",
        "The map",
        "Every managed product is <b>your loop, plus one thing</b>. Now you can judge what it "
        "saves you and what it costs.",
        [
            ("Memory", "Your messages and facts, managed."),
            ("Knowledge Bases", "Your vector search, managed."),
            ("Gateway", "Your tool registry, over MCP. An Interceptor checks each call."),
            ("Identity", "Your auth before the loop."),
            ("Runtime", "Your loop, inside a managed server."),
            ("Observability", "Your traces."),
            ("Evaluations", "Your evals and your judge."),
            ("Deploy", "The next step: AgentCore Runtime, Gateway and Identity."),
        ],
    ),
]

REPO_DIAGRAMS = {
    "PART 1": "part-1-stateless-endpoint.excalidraw",
    "PART 2": "part-2-memory-list.excalidraw",
    "PART 3": "part-3-react.excalidraw",
    "PART 4": "part-4-tool-calling-loop.excalidraw",
    "PART 5": "part-5-tool-interface.excalidraw",
    "PART 7": "part-7-tracing.excalidraw",
    "PART 8": "part-8-pass-at-k.excalidraw",
    "PART 9": "part-9-mcp-two-hops.excalidraw",
    "PART 10": "part-10-rag-index-query.excalidraw",
    "PART 11": "part-11-judge-calibration.excalidraw",
    "PART 12": "part-12-persistent-memory.excalidraw",
    "PART 13": "part-13-approval.excalidraw",
    "PART 14": "part-14-langgraph-graph.excalidraw",
}
DIAGRAM_WIDTH = 150 * mm

RULES = [
    ("Measure", "One run is one sample. Don't assume."),
    ("Code guarantees", "A guarantee belongs in code. A prompt only changes the odds."),
    ("Code decides", "The model proposes. Your code runs, checks and authorizes."),
]


# ---------------------------------------------------------------- excalidraw -> vector
def _color(value):
    return None if not value or value == "transparent" else colors.HexColor(value)


def excalidraw_drawing(path):
    """Draw an .excalidraw file as vector shapes: sharp at any zoom, a few KB in the PDF.

    Excalidraw's y axis points down and reportlab's points up, so every y is flipped.
    """
    elements = [
        e
        for e in json.loads(Path(path).read_text(encoding="utf-8"))["elements"]
        if not e.get("isDeleted")
    ]
    xs, ys = [], []
    for e in elements:
        if e["type"] == "arrow":
            xs += [e["x"] + px for px, _ in e["points"]]
            ys += [e["y"] + py for _, py in e["points"]]
        else:
            xs += [e["x"], e["x"] + e["width"]]
            ys += [e["y"], e["y"] + e["height"]]
    pad = 8
    min_x, min_y, max_x, max_y = min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad
    scale = DIAGRAM_WIDTH / (max_x - min_x)
    group = Group(transform=(scale, 0, 0, scale, 0, 0))

    def px(x):
        return x - min_x

    def py(y):
        return max_y - y

    for e in elements:
        stroke, width = _color(e.get("strokeColor")), e.get("strokeWidth", 1)
        dash = [8, 6] if e.get("strokeStyle") == "dashed" else None
        if e["type"] == "rectangle":
            radius = min(12, e["width"] / 4, e["height"] / 4) if e.get("roundness") else 0
            group.add(
                Rect(
                    px(e["x"]),
                    py(e["y"] + e["height"]),
                    e["width"],
                    e["height"],
                    rx=radius,
                    ry=radius,
                    fillColor=_color(e.get("backgroundColor")),
                    strokeColor=stroke,
                    strokeWidth=width,
                    strokeDashArray=dash,
                )
            )
        elif e["type"] == "arrow":
            points = [(px(e["x"] + x), py(e["y"] + y)) for x, y in e["points"]]
            for (x1, y1), (x2, y2) in pairwise(points):
                group.add(
                    Line(
                        x1, y1, x2, y2, strokeColor=stroke, strokeWidth=width, strokeDashArray=dash
                    )
                )
            if e.get("endArrowhead"):
                (x1, y1), (x2, y2) = points[-2], points[-1]
                angle = math.atan2(y2 - y1, x2 - x1)
                back, half = 14, 6
                bx, by = x2 - back * math.cos(angle), y2 - back * math.sin(angle)
                nx, ny = -math.sin(angle) * half, math.cos(angle) * half
                group.add(
                    Polygon(
                        [x2, y2, bx + nx, by + ny, bx - nx, by - ny],
                        fillColor=stroke,
                        strokeColor=stroke,
                        strokeWidth=0.5,
                    )
                )
        elif e["type"] == "text":
            size = e["fontSize"]
            line_height = size * e.get("lineHeight", 1.25)
            if e.get("fontFamily") == 3:
                font = "LMono"
            else:  # big standalone text (titles, captions) is bold, as in the PNG export
                font = "LSans-Bold" if not e.get("containerId") and size >= 16 else "LSans"
            align = e.get("textAlign", "left")
            anchor = {"left": "start", "center": "middle", "right": "end"}[align]
            x = {"left": e["x"], "center": e["x"] + e["width"] / 2, "right": e["x"] + e["width"]}[
                align
            ]
            for i, line in enumerate(e["text"].split("\n")):
                baseline = e["y"] + i * line_height + (line_height - size) / 2 + size * 0.82
                group.add(
                    String(
                        px(x),
                        py(baseline),
                        line,
                        textAnchor=anchor,
                        fontName=font,
                        fontSize=size,
                        fillColor=_color(e.get("strokeColor")),
                    )
                )
    drawing = Drawing(DIAGRAM_WIDTH, (max_y - min_y) * scale)
    drawing.add(group)
    return drawing


def diagram(lbl):
    if lbl in REPO_DIAGRAMS:
        return excalidraw_drawing(DIAGRAM_DIR / REPO_DIAGRAMS[lbl])
    return None


CONCEPT_WIDTH = 38 * mm


def keys(items):
    """Two columns: the concept on the left, its explanation on the right."""
    rows = [[Paragraph(name, concept), Paragraph(text, key)] for name, text in items]
    table = Table(rows, colWidths=[CONCEPT_WIDTH, WIDTH - CONCEPT_WIDTH])
    table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (0, -1), 6),
                ("RIGHTPADDING", (1, 0), (1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("LINEBELOW", (0, 0), (-1, -2), 0.4, RULE),
            ]
        )
    )
    return table


def rule():
    line = Table([[""]], colWidths=[WIDTH], rowHeights=[1])
    line.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.6, RULE)]))
    return line


def card(lbl, ttl, core_line, items):
    header = Paragraph(f'<font color="#2f6fdf">{lbl}</font> · {ttl}', heading)
    parts = [header, Paragraph(f"<b>Core:</b> {core_line}", core), keys(items)]
    picture = diagram(lbl)
    if picture is not None:
        parts += [Spacer(1, 6), picture]
    parts += [Spacer(1, 7), rule(), Spacer(1, 7)]
    return KeepTogether(parts)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("DejaVu", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 12 * mm, "agent-from-scratch: memory map")
    canvas.drawRightString(190 * mm, 12 * mm, str(doc.page))
    canvas.restoreState()


def build(out: Path) -> None:
    register_fonts()
    rl_config.invariant = 1  # no timestamps or random IDs: same input, byte-identical PDF
    doc = SimpleDocTemplate(
        str(out),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
        title="Agent From Scratch: Memory Map",
    )
    story = [
        Paragraph("Agent From Scratch: Memory Map", title),
        Spacer(1, 2),
        Paragraph("Each part: the core idea in one line, the keys, and its diagram.", subtitle),
        Spacer(1, 10),
        rule(),
        Spacer(1, 7),
    ]
    story += [card(*part) for part in PARTS]
    story.append(
        KeepTogether(
            [
                Paragraph(
                    '<font color="#2f6fdf">ALWAYS</font> · The rules behind everything', heading
                ),
                Spacer(1, 3),
                keys(RULES),
            ]
        )
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT
    build(out)
    print(f"wrote {out} ({out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
