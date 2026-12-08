"""Part 8: run every task k times, grade each run, print the results table.

Run (with OLLAMA_URL and MODEL set):
    uv run python evals/run.py                     # the manual agent, k=5, thinking off
    uv run python evals/run.py 5 --think           # same tasks, thinking on
    uv run python evals/run.py 5 --agent=langgraph # the same tasks on the LangGraph agent
    uv run python evals/run.py 5 --mcp             # search_notes over MCP (start the server first)
    uv run python evals/run.py 5 --search=vector   # search_notes by meaning (Part 10; needs
                                                   # EMBED_MODEL and VECTOR_THRESHOLD)
    uv run python evals/run.py 5 --judge           # tasks with a judge_criterion graded by an
                                                   # LLM judge (Part 11; needs JUDGE_MODEL)

Traces (metadata + the grade) go to traces/evals/<timestamp>/. Read failed ones with
experiments/show_trace.py <path>.
"""

import os
import sys
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from agent_from_scratch.langgraph_agent.agent import make_agent as make_langgraph_agent
from agent_from_scratch.manual.llm import LLMSettings, MissingSettingError, chat, completion
from agent_from_scratch.manual.loop import run_agent
from agent_from_scratch.mcp_tools.client import McpToolbox
from agent_from_scratch.shared.evals import load_tasks, run_task, summarize
from agent_from_scratch.shared.judge import VERDICT_SCHEMA, Judge
from agent_from_scratch.shared.tools import build_registry
from agent_from_scratch.shared.trace import JsonlTracer
from agent_from_scratch.shared.vector_search import (
    EmbeddingError,
    VectorIndex,
    VectorSettingError,
    as_search_notes,
    vector_index_from_env,
)

ROOT = Path(__file__).resolve().parent.parent


def fmt(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def main() -> None:
    with ExitStack() as stack:  # closes the MCP connection, if any, however the run ends
        _main(stack)


def _main(stack: ExitStack) -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    k = int(args[0]) if args else 5
    think = "--think" in sys.argv
    settings = LLMSettings.from_env()

    def llm(messages, tools):
        return chat(messages, tools, settings=settings, think=think)

    tasks = load_tasks(ROOT / "evals" / "tasks.json")
    tools = build_registry(ROOT / "notes")
    use_mcp = "--mcp" in sys.argv
    if use_mcp:
        url, token = os.environ.get("MCP_URL", ""), os.environ.get("MCP_TOKEN", "")
        if not url or not token:
            sys.exit("--mcp needs MCP_URL and MCP_TOKEN (see .env.example)")
        # Same name, same description: only WHERE search_notes runs changes.
        tools.update(stack.enter_context(McpToolbox(url, token)).tools())

    search = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--search=")), "keyword")
    if search == "vector":
        if use_mcp:
            sys.exit("--search=vector runs search_notes locally: don't combine it with --mcp")
        tools["search_notes"] = as_search_notes(
            _vector_index(settings), keyword_tool=tools["search_notes"]
        )
    elif search != "keyword":
        sys.exit(f"unknown --search={search!r}: use keyword or vector")

    def manual_agent(user_input, tracer):
        return run_agent(user_input, llm, tools, tracer=tracer)

    which = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--agent=")), "manual")
    if which == "langgraph":
        if search == "vector":
            sys.exit("--search=vector works with the manual agent only")
        if use_mcp:
            sys.exit(
                "--mcp works with the manual agent (LangGraph would use langchain-mcp-adapters)"
            )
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

    judge, judge_model = None, None
    if "--judge" in sys.argv:
        try:
            judge_settings = LLMSettings.from_env("JUDGE_MODEL")
        except MissingSettingError as error:
            sys.exit(f"--judge: {error} (e.g. llama3.1:8b, see .env.example)")
        judge_model = judge_settings.model
        # temperature 0: the same answer should get the same verdict every time.
        judge = Judge(completion(judge_settings, response_format=VERDICT_SCHEMA, temperature=0))

    trace_dir = (
        ROOT
        / "traces"
        / "evals"
        / f"{datetime.now():%Y%m%d-%H%M%S}-{which}{'-mcp' if use_mcp else ''}-{search}"
        f"{'-judge' if judge else ''}"
    )

    def tracer_for(task, run):
        return JsonlTracer(trace_dir, run_id=f"{task.id}-{run}")

    print(
        f"agent={which} model={settings.model} think={think} k={k} tasks={len(tasks)} "
        f"search_notes={'MCP ' + os.environ['MCP_URL'] if use_mcp else 'local'} search={search} "
        f"judge={judge_model or 'off'}"
    )
    print(f"traces: {trace_dir.relative_to(ROOT)}\n")
    header = f"{'task':18} {'pass':>5} {'outcome':>7} {'traj':>5} {'pass^k':>6} {'pass@k':>6}"
    print(header + f" {'turns':>5} {'tokens':>7} {'sec':>5}")

    summaries, failures = [], []
    for task in tasks:
        grades = run_task(task, agent, k=k, tracer_for=tracer_for, judge=judge)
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


def _vector_index(settings: LLMSettings) -> VectorIndex:
    try:
        index = vector_index_from_env(ROOT / "notes", settings.base_url, settings.timeout_seconds)
    except (VectorSettingError, EmbeddingError) as error:
        sys.exit(f"--search=vector: {error}")
    print(f"vector search: model={os.environ['EMBED_MODEL']} threshold={index.threshold}")
    return index


if __name__ == "__main__":
    main()
