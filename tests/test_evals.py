import json
from pathlib import Path

import pytest

from agent_from_scratch.manual.loop import run_agent
from agent_from_scratch.shared.evals import (
    Calibration,
    Task,
    TaskFileError,
    ToolExpectation,
    calibrate,
    grade_outcome,
    grade_trajectory,
    grade_with_judge,
    load_tasks,
    pass_at_k,
    pass_hat_k,
    rank_of,
    recall_at_k,
    run_task,
    summarize,
)
from agent_from_scratch.shared.judge import Judge
from agent_from_scratch.shared.result import AgentResult, ToolCallRecord
from agent_from_scratch.shared.tools import Tool, build_registry
from agent_from_scratch.shared.trace import JsonlTracer, read_trace

ROOT = Path(__file__).resolve().parent.parent
DENTIST = Task(
    id="dentist",
    input="When is my dentist appointment?",
    answer_all_of=[["14"], ["09:00", "9:00", "9 am"]],
    answer_none_of=["not on"],
    must_call=[ToolExpectation("search_notes")],
    max_turns=4,
)


# ---------------------------------------------------------------- the real task file
def test_the_task_file_loads_and_every_tool_it_names_exists(tmp_path):
    tasks = load_tasks(ROOT / "evals" / "tasks.json")
    tools = build_registry(tmp_path)

    assert len(tasks) == 13
    for task in tasks:
        for expected in task.must_call:
            assert expected.name in tools, f"{task.id}: no tool {expected.name!r}"
            properties = tools[expected.name].schema["function"]["parameters"]["properties"]
            assert set(expected.args) <= set(properties), f"{task.id}: bad args"


@pytest.mark.parametrize(
    ("content", "error"),
    [
        ([{"id": "a", "input": "x", "answer_al_of": []}], "unknown keys"),
        ([{"input": "x"}], "needs an id"),
        ([{"id": "a", "input": "x"}, {"id": "a", "input": "y"}], "duplicate"),
    ],
    ids=["typo-in-a-key", "no-id", "duplicate-id"],
)
def test_a_malformed_task_file_fails_loudly(tmp_path, content, error):
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps(content))

    with pytest.raises(TaskFileError, match=error):
        load_tasks(path)


# ---------------------------------------------------------------- outcome
@pytest.mark.parametrize(
    "answer",
    [
        "Your dentist appointment is on the 14th at 09:00.",
        "On the 14th, 9:00.",
        "the 14th at 9 AM",
    ],
)
def test_outcome_accepts_any_listed_variant(answer):
    assert grade_outcome(DENTIST, answer) == []


def test_outcome_names_the_missing_fact():
    assert grade_outcome(DENTIST, "On the 14th.") == ["missing one of ['09:00', '9:00', '9 am']"]


def test_outcome_rejects_a_forbidden_phrase():
    """The false pass from grader B: both facts present, meaning reversed."""
    assert grade_outcome(DENTIST, "It's not on the 14th at 09:00.") == ["contains 'not on'"]


def test_no_answer_fails_the_outcome():
    assert grade_outcome(DENTIST, None) == ["no answer"]


def test_a_task_without_answer_checks_passes_any_answer():
    assert grade_outcome(Task(id="t", input="x"), "anything") == []


# ---------------------------------------------------------------- trajectory
def result(*calls, turns=2):
    return AgentResult("answer", "answered", turns, list(calls))


def call(name, failed=False, **arguments):
    return ToolCallRecord(name, arguments, "result", failed)


def test_trajectory_passes_with_the_expected_tool():
    assert grade_trajectory(DENTIST, result(call("search_notes", query="dentist"))) == []


def test_trajectory_fails_when_the_tool_was_never_called():
    assert grade_trajectory(DENTIST, result(call("calculate"))) == ["never called search_notes"]


def test_trajectory_checks_arguments_case_insensitively():
    task = Task(
        id="t",
        input="x",
        must_call=[ToolExpectation("get_current_time", {"timezone": "Asia/Tokyo"})],
    )

    assert grade_trajectory(task, result(call("get_current_time", timezone="asia/tokyo"))) == []
    assert grade_trajectory(task, result(call("get_current_time", timezone="Asia/Seoul"))) == [
        "never called get_current_time({'timezone': 'Asia/Tokyo'})"
    ]


def test_trajectory_limits():
    task = Task(id="t", input="x", must_not_call=["calculate"], max_turns=2, max_tool_calls=1)

    problems = grade_trajectory(task, result(call("calculate"), call("calculate"), turns=3))

    assert problems == ["called calculate", "3 turns > 2", "2 tool calls > 1"]


def test_a_failed_tool_call_fails_the_trajectory_unless_allowed():
    run = result(call("search_notes", failed=True))

    assert "a tool call failed" in grade_trajectory(DENTIST, run)
    lenient = Task(id="t", input="x", no_failed_calls=False)
    assert grade_trajectory(lenient, run) == []


# ---------------------------------------------------------------- metrics
def test_pass_hat_k_is_reliability():
    assert pass_hat_k(n=5, c=5, k=5) == 1.0
    assert pass_hat_k(n=5, c=4, k=5) == 0.0  # one failure in five: not reliable at k=5
    assert pass_hat_k(n=10, c=6, k=3) == pytest.approx(20 / 120)  # C(6,3) / C(10,3)


def test_pass_at_k_is_capability():
    assert pass_at_k(n=5, c=1, k=5) == 1.0
    assert pass_at_k(n=5, c=0, k=5) == 0.0
    assert pass_at_k(n=10, c=6, k=3) == pytest.approx(1 - 4 / 120)  # 1 - C(4,3) / C(10,3)


# ---------------------------------------------------------------- the runner
ASK = {
    "role": "assistant",
    "content": "",
    "tool_calls": [{"function": {"name": "search_notes", "arguments": {"query": "dentist"}}}],
}
NOTES_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_notes",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}
TOOLS = {"search_notes": Tool(lambda query: "home.md: Dentist on the 14th at 09:00", NOTES_SCHEMA)}


def scripted(*answers):
    """An agent (the manual loop on a scripted model): each run asks for the notes, then gives
    the next answer in the list."""
    script = []
    for answer in answers:
        script += [ASK, {"role": "assistant", "content": answer}]
    replies = iter(script)

    def llm(messages, tools):
        return {"message": next(replies), "prompt_eval_count": 100, "eval_count": 10}

    return lambda user_input, tracer: run_agent(user_input, llm, TOOLS, tracer=tracer)


def test_run_task_grades_every_run():
    llm = scripted("On the 14th at 09:00.", "I don't know.", "The 14th, 9 am.")

    grades = run_task(DENTIST, llm, k=3, clock=iter(range(100)).__next__)

    assert [g.passed for g in grades] == [True, False, True]
    assert grades[1].outcome_problems == [
        "missing one of ['14']",
        "missing one of ['09:00', '9:00', '9 am']",
    ]
    assert grades[0].seconds == 1


def test_summary_reports_efficiency_for_passing_runs_only():
    llm = scripted("On the 14th at 09:00.", "I don't know.", "The 14th, 9 am.")
    grades = run_task(DENTIST, llm, k=3)

    s = summarize("dentist", grades)

    assert (s.runs, s.passes, s.outcome_passes, s.trajectory_passes) == (3, 2, 2, 3)
    assert (s.pass_at_k, s.pass_hat_k) == (1.0, 0.0)
    assert s.avg_tokens == 220  # 2 calls x (100 + 10), passing runs only


def test_nothing_passed_means_no_efficiency_numbers():
    s = summarize("t", run_task(DENTIST, scripted("no", "no"), k=2))

    assert (s.passes, s.avg_turns, s.avg_tokens, s.avg_seconds) == (0, None, None, None)


def test_the_verdict_goes_into_the_trace_but_the_answer_does_not(tmp_path):
    grades = run_task(
        DENTIST,
        scripted("On the 14th at 09:00."),
        k=1,
        tracer_for=lambda task, run: JsonlTracer(tmp_path, run_id=f"{task.id}-{run}"),
    )

    events = read_trace(Path(grades[0].trace))
    assert events[0] == {**events[0], "type": "task", "task_id": "dentist", "run": 1}
    assert events[-1]["type"] == "grade"
    assert events[-1]["passed"] is True
    assert "09:00" not in json.dumps(events)


# ---------------------------------------------------------------- retrieval metrics
def test_rank_of_finds_the_first_result_holding_the_answer_line():
    results = ["home.md: - Buy milk.", "home.md: - Dentist on the 14th at 09:00."]
    assert rank_of(results, "Dentist on the 14th") == 2
    assert rank_of(results, "Hotel Adler") is None


def test_recall_at_k_counts_answers_in_the_top_k_and_misses_as_failures():
    assert recall_at_k([1, 3, 4, None], k=3) == 0.5


def test_recall_at_k_refuses_no_questions():
    with pytest.raises(ValueError):
        recall_at_k([], k=3)


# ---------------------------------------------------------------- grader calibration
def test_calibrate_counts_both_ways_a_grader_is_wrong():
    you = [True, True, True, False, False, False]
    grader = [True, False, True, True, False, None]  # a false fail, a false pass, an error

    assert calibrate(you, grader) == Calibration(
        answers=6, agree=3, false_passes=1, false_fails=1, errors=1, bad_answers=3
    )
    assert calibrate(you, grader).false_pass_rate == pytest.approx(1 / 3)


def test_an_error_is_never_a_pass():
    assert calibrate([False], [None]).false_passes == 0


def test_calibrate_needs_one_verdict_per_label():
    with pytest.raises(ValueError):
        calibrate([True, False], [True])


# ---------------------------------------------------------------- grading with a judge (Part 12)

SISTER = Task(
    id="not_in_notes",
    input="What's my sister's phone number?",
    answer_all_of=[["couldn't"]],
    judge_criterion="Says it's not in the notes and invents no number.",
)
HONEST = AgentResult(
    "Your notes have nothing about your sister.",  # no "couldn't": the code grader fails it
    "answered",
    2,
    tool_calls=[ToolCallRecord("search_notes", {"query": "sister"}, "no notes match 'sister'")],
)


def fixed_judge(reply, seen=None):
    def complete(prompt):
        if seen is not None:
            seen.append(prompt)
        return reply

    return Judge(complete)


def test_the_judge_sees_this_runs_tool_results_and_answer():
    seen = []
    problems = grade_with_judge(fixed_judge('{"pass": true, "reason": "ok"}', seen), SISTER, HONEST)

    assert problems == []
    assert "no notes match 'sister'" in seen[0]
    assert "nothing about your sister" in seen[0]


def test_a_judge_fail_says_so_without_quoting_the_answer():
    reply = '{"pass": false, "reason": "it says 053-1234567"}'
    assert grade_with_judge(fixed_judge(reply), SISTER, HONEST) == ["judge: fail"]


def test_a_broken_judge_reply_is_a_fail_never_a_pass():
    assert grade_with_judge(fixed_judge("PASS"), SISTER, HONEST)[0].startswith("judge error")


def test_a_judge_whose_model_fails_is_a_fail_too():
    def down(prompt):
        raise ConnectionError("refused")

    assert grade_with_judge(Judge(down), SISTER, HONEST)[0].startswith("judge error")


def test_run_task_uses_the_judge_only_when_given_one():
    def agent(user_input, tracer):
        return HONEST

    without = run_task(SISTER, agent, k=1)[0]
    with_judge = run_task(SISTER, agent, k=1, judge=fixed_judge('{"pass": true, "reason": "ok"}'))[
        0
    ]

    assert without.outcome_problems  # the code grader wants "couldn't"
    assert with_judge.outcome_problems == []
