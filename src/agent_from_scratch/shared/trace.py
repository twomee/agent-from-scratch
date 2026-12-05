"""Part 7: a trace is the whole story of one run, one JSON line per event.

For an agent, the code path is decided by the model at run time, so the trace IS the debugger:
it shows what the model asked for, what each tool returned, and how the run ended.

The loop calls `tracer.event(...)` and never knows where events go (injected, like the LLM).

Privacy decision: METADATA BY DEFAULT. The loop passes the text of prompts, answers and tool
results as `content=`; the tracer drops it unless `include_content=True`, which is for local
debugging only. One place enforces the rule, so no caller can forget it.
Deliberate exception: tool ARGUMENTS are kept. They can be personal (search_notes("dentist")),
but they're short, and judging a trajectory needs them ("did it ask for the right city?").
"""

import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol


class Tracer(Protocol):
    def event(self, type: str, *, content: dict | None = None, **fields) -> None: ...


class NullTracer:
    """The default: tracing off. The loop calls it the same way, and nothing happens."""

    def event(self, type: str, *, content: dict | None = None, **fields) -> None:
        return None


def new_run_id() -> str:
    """Sortable by time, unique enough for one machine: 20261205-184012-3fa2b1."""
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


class JsonlTracer:
    """Writes one run to `<directory>/<run_id>.jsonl`, one line per event.

    Each event is appended and the file closed right away: slower than keeping it open, but if
    the process crashes mid-run, every event before the crash is already on disk. That's the
    run you most need to read.
    """

    def __init__(
        self,
        directory: Path,
        *,
        run_id: str | None = None,
        include_content: bool = False,
        clock=time.time,
    ):
        self.run_id = run_id or new_run_id()
        self.path = Path(directory) / f"{self.run_id}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._include_content = include_content
        self._clock = clock
        self._seq = 0

    def event(self, type: str, *, content: dict | None = None, **fields) -> None:
        self._seq += 1
        record = {"run_id": self.run_id, "seq": self._seq, "ts": self._clock(), "type": type}
        record.update(fields)
        if self._include_content and content:
            record["content"] = content
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read_trace(path: Path) -> list[dict]:
    """All events of one run, in order."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]
