"""Part 8: run every task k times, grade each run, print the results table.

Run (with OLLAMA_URL and MODEL set):
    uv run python evals/run.py                     # the manual agent, k=5, thinking off
    uv run python evals/run.py 5 --think           # same tasks, thinking on
    uv run python evals/run.py 5 --agent=langgraph # the same tasks on the LangGraph agent

Traces (metadata + the grade) go to traces/evals/<timestamp>/. Read failed ones with
experiments/show_trace.py <path>.
"""

import sys
from datetime import datetime
from pathlib import Path

from agent_from_scratch.langgraph_agent.agent import make_agent as make_langgraph_agent
from agent_from_scratch.manual.llm import LLMSettings, chat
from agent_from_scratch.manual.loop import run_agent
from agent_from_scratch.shared.evals import load_tasks, run_task, summarize
from agent_from_scratch.shared.tools import build_registry
from agent_from_scratch.shared.trace import JsonlTracer

ROOT = Path(__file__).resolve().parent.parent


def fmt(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    k = int(args[0]) if args else 5
    think = "--think" in sys.argv
    settings = LLMSettings.from_env()

    def llm(messages, tools):
        return chat(messages, tools, settings=settings, think=think)

    tasks = load_tasks(ROOT / "evals" / "tasks.json")
    tools = build_registry(ROOT / "notes")

    def manual_agent(user_input, tracer):
        return run_agent(user_input, llm, tools, tracer=tracer)

    which = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--agent=")), "manual")
    if which == "langgraph":
        agent = make_langgraph_agent(
            settings.base_url,
            settings.model,
            ROOT / "notes",
            think=think,
            timeout=settings.timeout_seconds,
        )
    elif which == "manual":
        agent = manual_agent
    else:
        sys.exit(f"unknown --agent={which!r}: use manual or langgraph")

    trace_dir = ROOT / "traces" / "evals" / f"{datetime.now():%Y%m%d-%H%M%S}-{which}"

    def tracer_for(task, run):
        return JsonlTracer(trace_dir, run_id=f"{task.id}-{run}")

    print(f"agent={which} model={settings.model} think={think} k={k} tasks={len(tasks)}")
    print(f"traces: {trace_dir.relative_to(ROOT)}\n")
    header = f"{'task':18} {'pass':>5} {'outcome':>7} {'traj':>5} {'pass^k':>6} {'pass@k':>6}"
    print(header + f" {'turns':>5} {'tokens':>7} {'sec':>5}")

    summaries, failures = [], []
    for task in tasks:
        grades = run_task(task, agent, k=k, tracer_for=tracer_for)
        s = summarize(task.id, grades)
        summaries.append(s)
        failures += [g for g in grades if not g.passed]
        print(
            f"{s.task_id:18} {s.passes:>2}/{s.runs:<2} {s.outcome_passes:>4}/{s.runs:<2} "
            f"{s.trajectory_passes:>2}/{s.runs:<2} {s.pass_hat_k:>6.2f} {s.pass_at_k:>6.2f} "
            f"{fmt(s.avg_turns):>5} {fmt(s.avg_tokens, 0):>7} {fmt(s.avg_seconds):>5}"
        )

    runs = sum(s.runs for s in summaries)
    passes = sum(s.passes for s in summaries)
    reliable = sum(s.pass_hat_k == 1.0 for s in summaries)
    print(
        f"\noverall: {passes}/{runs} runs passed ({passes / runs:.0%}); "
        f"{reliable}/{len(summaries)} tasks passed every run (pass^{k})"
    )

    print(f"\nfailed runs ({len(failures)}):")
    for g in failures:
        reasons = "; ".join(g.outcome_problems + g.trajectory_problems)
        print(f"  {g.task_id:18} {g.stop_reason:13} {reasons}")
        print(f"  {'':18} {Path(g.trace).relative_to(ROOT)}")


if __name__ == "__main__":
    main()
