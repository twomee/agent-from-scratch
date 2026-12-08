"""Part 8: measure the agent. One success proves nothing.

Each task is run k times. Every run is graded by CODE, during the run, on two layers:
- outcome: does the answer contain what it must (with accepted variants), and nothing it must not?
- trajectory: were the right tools called, with the right arguments, within the turn budget?

A run passes only if both pass. Efficiency (turns, tokens, seconds) is reported for passing runs
only: a fast wrong answer is not efficient, it's wrong.

The verdict goes into the run's trace (a "grade" event), not the answer: the trace stays
metadata-only and still says whether the run was right (the Part 7 lesson).

This runner is a WORKFLOW, not an agent: our code decides every step. That's the right design
for measurement: predictable and cheap.
"""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from math import comb
from pathlib import Path

from agent_from_scratch.shared.judge import Judge, JudgeError
from agent_from_scratch.shared.result import AgentResult
from agent_from_scratch.shared.trace import NullTracer, Tracer


class TaskFileError(ValueError):
    """tasks.json is malformed. A typo in a grader must fail loudly, never grade silently."""


@dataclass(frozen=True)
class ToolExpectation:
    name: str
    args: dict = field(default_factory=dict)  # only these keys are checked, case-insensitively


@dataclass(frozen=True)
class Task:
    id: str
    input: str
    # Each inner list is one required fact, with its accepted spellings:
    # [["14"], ["09:00", "9:00", "9 am"]] means "has 14, AND has one of the 09:00 variants".
    answer_all_of: list[list[str]] = field(default_factory=list)
    answer_none_of: list[str] = field(default_factory=list)
    must_call: list[ToolExpectation] = field(default_factory=list)
    must_not_call: list[str] = field(default_factory=list)
    max_turns: int | None = None
    max_tool_calls: int | None = None
    no_failed_calls: bool = True
    # Part 12: grade the answer's MEANING with an LLM judge instead of answer_all_of/none_of,
    # when the eval runs with a judge. Without one, the code fields still grade it.
    judge_criterion: str | None = None


_TASK_KEYS = {
    "id",
    "input",
    "answer_all_of",
    "answer_none_of",
    "must_call",
    "must_not_call",
    "max_turns",
    "max_tool_calls",
    "no_failed_calls",
    "judge_criterion",
}


def load_tasks(path: Path) -> list[Task]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks, seen = [], set()
    for item in raw:
        unknown = set(item) - _TASK_KEYS
        if unknown:
            raise TaskFileError(f"task {item.get('id')!r}: unknown keys {sorted(unknown)}")
        if "id" not in item or "input" not in item:
            raise TaskFileError(f"every task needs an id and an input: {item}")
        if item["id"] in seen:
            raise TaskFileError(f"duplicate task id {item['id']!r}")
        seen.add(item["id"])
        must_call = [
            ToolExpectation(c["name"], c.get("args", {})) for c in item.get("must_call", [])
        ]
        tasks.append(Task(**{**item, "must_call": must_call}))
    return tasks


# ---------------------------------------------------------------- graders
def grade_outcome(task: Task, answer: str | None) -> list[str]:
    """Why the answer fails; an empty list means it passes."""
    if answer is None:
        return ["no answer"]
    text = answer.lower()
    problems = [
        f"missing one of {variants}"
        for variants in task.answer_all_of
        if not any(v.lower() in text for v in variants)
    ]
    problems += [f"contains {bad!r}" for bad in task.answer_none_of if bad.lower() in text]
    return problems


def grade_with_judge(judge: Judge, task: Task, result: AgentResult) -> list[str]:
    """The outcome, graded by meaning. The evidence is what the tools returned in THIS run.

    The problems say only "judge: fail", never the judge's reason: the reason can quote the
    answer, and the trace stays metadata-only (Part 7).
    """
    if result.answer is None:
        return ["no answer"]
    evidence = "\n".join(f"{c.name}({c.arguments}) -> {c.result}" for c in result.tool_calls)
    try:
        verdict = judge.grade(task.input, evidence, result.answer, task.judge_criterion or "")
    except JudgeError:
        return ["judge error (counted as a fail, never a pass)"]
    return [] if verdict.passed else ["judge: fail"]


def grade_trajectory(task: Task, result: AgentResult) -> list[str]:
    """Why the path fails; an empty list means it passes."""
    calls = result.tool_calls
    problems = []
    for expected in task.must_call:
        if not any(_matches(expected, c.name, c.arguments) for c in calls):
            wanted = f"{expected.name}({expected.args})" if expected.args else expected.name
            problems.append(f"never called {wanted}")
    problems += [f"called {name}" for name in task.must_not_call if name in {c.name for c in calls}]
    if task.max_turns is not None and result.turns > task.max_turns:
        problems.append(f"{result.turns} turns > {task.max_turns}")
    if task.max_tool_calls is not None and len(calls) > task.max_tool_calls:
        problems.append(f"{len(calls)} tool calls > {task.max_tool_calls}")
    if task.no_failed_calls and any(c.failed for c in calls):
        problems.append("a tool call failed")
    return problems


def _matches(expected: ToolExpectation, name: str, arguments: dict) -> bool:
    if name != expected.name:
        return False
    return all(
        str(arguments.get(key, "")).strip().lower() == str(value).strip().lower()
        for key, value in expected.args.items()
    )


# ---------------------------------------------------------------- metrics
def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of k runs passes, estimated from c passes in n runs."""
    if n - c < k:
        return 1.0
    return 1 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Chance that ALL k runs pass (reliability), estimated from c passes in n runs (τ-bench)."""
    return comb(c, k) / comb(n, k)


# ---------------------------------------------------------------- retrieval metrics (Part 11)
def rank_of(results: list[str], answer_line: str) -> int | None:
    """1-based position of the first result that contains the answer line, or None if absent."""
    return next((i for i, r in enumerate(results, start=1) if answer_line in r), None)


def recall_at_k(ranks: list[int | None], k: int) -> float:
    """Share of questions whose answer line came back in the top k. Grades the SEARCH alone:
    no model runs, so a failed task can be blamed on the search or on the model."""
    if not ranks:
        raise ValueError("no questions to measure")
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


# ---------------------------------------------------------------- grader calibration (Part 12)
@dataclass(frozen=True)
class Calibration:
    """A grader's verdicts against your hand labels (True = pass)."""

    answers: int
    agree: int
    false_passes: int  # you said fail, the grader said pass: a failure it HIDES
    false_fails: int  # you said pass, the grader said fail: a good answer it flags
    errors: int  # no verdict (unparseable reply): never counted as a pass
    bad_answers: int  # how many you labeled fail

    @property
    def false_pass_rate(self) -> float:
        """Of the answers that should fail, how many got through. The number to decide on."""
        return self.false_passes / self.bad_answers if self.bad_answers else 0.0


def calibrate(labels: list[bool], verdicts: list[bool | None]) -> Calibration:
    if len(labels) != len(verdicts) or not labels:
        raise ValueError("need one verdict per label, and at least one")
    pairs = list(zip(labels, verdicts, strict=True))
    return Calibration(
        answers=len(pairs),
        agree=sum(v is not None and v == y for y, v in pairs),
        false_passes=sum(y is False and v is True for y, v in pairs),
        false_fails=sum(y is True and v is False for y, v in pairs),
        errors=sum(v is None for _, v in pairs),
        bad_answers=sum(not y for y in labels),
    )


@dataclass(frozen=True)
class RunGrade:
    task_id: str
    outcome_problems: list[str]
    trajectory_problems: list[str]
    stop_reason: str
    turns: int
    input_tokens: int
    output_tokens: int
    seconds: float
    trace: str | None = None

    @property
    def passed(self) -> bool:
        return not self.outcome_problems and not self.trajectory_problems


@dataclass(frozen=True)
class TaskSummary:
    task_id: str
    runs: int
    passes: int
    outcome_passes: int
    trajectory_passes: int
    pass_at_k: float
    pass_hat_k: float
    # efficiency over PASSING runs only; None when nothing passed
    avg_turns: float | None
    avg_tokens: float | None
    avg_seconds: float | None


def summarize(task_id: str, grades: list[RunGrade]) -> TaskSummary:
    n = len(grades)
    passing = [g for g in grades if g.passed]
    c = len(passing)

    def average(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    return TaskSummary(
        task_id=task_id,
        runs=n,
        passes=c,
        outcome_passes=sum(not g.outcome_problems for g in grades),
        trajectory_passes=sum(not g.trajectory_problems for g in grades),
        pass_at_k=pass_at_k(n, c, n),
        pass_hat_k=pass_hat_k(n, c, n),
        avg_turns=average([g.turns for g in passing]),
        avg_tokens=average([g.input_tokens + g.output_tokens for g in passing]),
        avg_seconds=average([g.seconds for g in passing]),
    )


# ---------------------------------------------------------------- the runner
TracerFactory = Callable[[Task, int], Tracer]  # (task, run number) -> a tracer for that run
# Any agent: (user input, tracer) -> AgentResult. The manual loop and the LangGraph graph both fit,
# so one runner and one set of graders measure both.
Agent = Callable[[str, Tracer], AgentResult]


def run_task(
    task: Task,
    agent: Agent,
    *,
    k: int,
    tracer_for: TracerFactory | None = None,
    clock: Callable[[], float] = time.perf_counter,
    judge: Judge | None = None,
) -> list[RunGrade]:
    """Run one task k times, grade each run, and record each verdict in its trace.

    judge (Part 12): when given, tasks with a judge_criterion are graded by meaning.
    """
    grades = []
    for run in range(1, k + 1):
        tracer = tracer_for(task, run) if tracer_for else NullTracer()
        tracer.event("task", task_id=task.id, run=run)
        started = clock()
        result = agent(task.input, tracer)
        seconds = clock() - started
        grade = RunGrade(
            task_id=task.id,
            outcome_problems=(
                grade_with_judge(judge, task, result)
                if judge and task.judge_criterion
                else grade_outcome(task, result.answer)
            ),
            trajectory_problems=grade_trajectory(task, result),
            stop_reason=result.stop_reason,
            turns=result.turns,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            seconds=seconds,
            trace=str(getattr(tracer, "path", "")) or None,
        )
        # The verdict and the reasons, never the answer: the trace stays metadata-only.
        tracer.event(
            "grade",
            passed=grade.passed,
            outcome=grade.outcome_problems,
            trajectory=grade.trajectory_problems,
        )
        grades.append(grade)
    return grades
