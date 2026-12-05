"""Part 7: read traces back.

uv run python experiments/show_trace.py                    # one line per run in traces/
uv run python experiments/show_trace.py traces/<id>.jsonl  # one run as a timeline
"""

import sys
from pathlib import Path

from agent_from_scratch.shared.trace import read_trace

TRACES = Path(__file__).resolve().parent.parent / "traces"


def summary() -> None:
    print(
        f"{'run':24} {'task':8} {'stop':13} {'turns':>5} {'tools':>5} {'in':>6} {'out':>5} "
        f"{'ms':>7}"
    )
    for path in sorted(TRACES.glob("*.jsonl")):
        events = read_trace(path)
        task = next((e["task_id"] for e in events if e["type"] == "task"), "?")
        end = next((e for e in events if e["type"] == "run_end"), None)
        if end is None:
            print(f"{path.stem:24} {task:8} (no run_end: the process died mid-run)")
            continue
        print(
            f"{path.stem:24} {task:8} {end['stop_reason']:13} {end['turns']:>5} "
            f"{end['tool_calls']:>5} {end['in_tokens']:>6} {end['out_tokens']:>5} {end['ms']:>7}"
        )


def timeline(path: Path) -> None:
    for e in read_trace(path):
        kind = e["type"]
        if kind == "llm_call":
            asked = ", ".join(e["tool_calls"]) or "(answered)"
            line = f"turn {e['turn']}  model -> {asked}   in={e['in_tokens']} out={e['out_tokens']}"
            line += f" cached={e['cached_tokens']}  {e['ms']}ms"
        elif kind == "tool_call":
            status = "ok" if e["ok"] else f"FAILED: {e['error']}"
            line = f"        tool  {e['name']}({e['args']}) {status}  {e['ms']}ms"
        elif kind == "run_end":
            line = f"end     {e['stop_reason']} after {e['turns']} turns, {e['ms']}ms total"
        else:
            fields = {k: v for k, v in e.items() if k not in ("run_id", "seq", "ts", "type")}
            line = f"{kind:7} {fields}"
        print(f"{e['seq']:3}  {line}")
        if "content" in e:
            print(f"       content: {e['content']}")


if __name__ == "__main__":
    timeline(Path(sys.argv[1])) if len(sys.argv) > 1 else summary()
