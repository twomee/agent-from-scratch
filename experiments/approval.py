"""Part 14 experiment: the agent asks before deleting a note, now or later.

Run (with OLLAMA_URL and MODEL set):
    uv run --env-file .env python experiments/approval.py "Delete my travel notes"
    uv run --env-file .env python experiments/approval.py "Delete my travel notes" --later
    uv run --env-file .env python experiments/approval.py --resume <id>
    uv run --env-file .env python experiments/approval.py --reset-sandbox

It works on a COPY of notes/ in .memory/sandbox-notes/ (gitignored): a real delete never
touches the repo's notes. --later saves the paused run as JSON and exits, like an approval that
comes tomorrow; --resume loads it and asks.
"""

import argparse
import shutil
import sys
import uuid
from pathlib import Path

from agent_from_scratch.manual.llm import LLMSettings, chat
from agent_from_scratch.manual.loop import resume, run_agent
from agent_from_scratch.shared.result import AgentResult, from_json, to_json
from agent_from_scratch.shared.tools import build_registry, delete_note_tool

ROOT = Path(__file__).resolve().parent.parent
SANDBOX = ROOT / ".memory" / "sandbox-notes"
PENDING = ROOT / ".memory" / "pending"


def ask(result: AgentResult) -> bool:
    """The human's decision, from the keyboard: a channel the model can't write to.
    Enter (or anything but y) means NO: a default must never delete."""
    return input(f"\nRun {result.pending}? [y/N] ").strip().lower() == "y"


def show(result: AgentResult) -> None:
    for c in result.tool_calls:
        print(f"  tool  {c.name}({c.arguments}) -> {c.result[:80]!r}")
    print(f"  stop  {result.stop_reason}" + (f": {result.answer}" if result.answer else ""))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="approval.py")
    parser.add_argument("request", nargs="?", help="what to ask the agent")
    parser.add_argument("--later", action="store_true", help="save the pause and exit")
    parser.add_argument("--resume", metavar="ID", help="continue a saved pause")
    parser.add_argument("--reset-sandbox", action="store_true", help="copy notes/ again")
    args = parser.parse_args(argv)

    if args.reset_sandbox or not SANDBOX.exists():
        shutil.rmtree(SANDBOX, ignore_errors=True)
        shutil.copytree(ROOT / "notes", SANDBOX)
        print(f"sandbox: a fresh copy of notes/ in {SANDBOX.relative_to(ROOT)}")
        if args.reset_sandbox and not args.request:
            return
    settings = LLMSettings.from_env()

    def llm(messages, tools):
        return chat(messages, tools, settings=settings)

    tools = {**build_registry(SANDBOX), "delete_note": delete_note_tool(SANDBOX)}
    print(f"notes: {sorted(p.name for p in SANDBOX.glob('*.md'))}")

    if args.resume:
        saved = PENDING / f"{Path(args.resume).name}.json"  # a bare id: no path tricks
        if not saved.is_file():
            sys.exit(f"no saved pause {args.resume!r}")
        result = from_json(saved.read_text(encoding="utf-8"))
        saved.unlink()  # one decision per pause
    elif args.request:
        result = run_agent(args.request, llm, tools)
        show(result)
    else:
        parser.error("give a request, or --resume <id>")

    while result.stop_reason == "needs_approval":
        if args.later and not args.resume:
            PENDING.mkdir(parents=True, exist_ok=True)
            pause_id = f"p-{uuid.uuid4().hex[:8]}"
            (PENDING / f"{pause_id}.json").write_text(to_json(result), encoding="utf-8")
            print(f"\npaused: {result.pending}. Decide later with: --resume {pause_id}")
            return
        result = resume(result, ask(result), llm, tools)
        show(result)
    print(f"notes now: {sorted(p.name for p in SANDBOX.glob('*.md'))}")


if __name__ == "__main__":
    main()
