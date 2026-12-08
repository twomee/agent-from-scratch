"""Part 11 experiment: grade 20 answers three ways (you, the code grader, the judge), compare.

Run (with OLLAMA_URL and JUDGE_MODEL set; `ollama pull llama3.1:8b` first):
    uv run --env-file .env python experiments/calibrate_judge.py

Your grades are in evals/judge_labels.json ("you": true = passes). Read them first: if you
disagree with one, change it. The judge is only measured against YOUR labels.
"""

import json
import sys
from pathlib import Path

from agent_from_scratch.manual.llm import LLMError, LLMSettings, MissingSettingError, completion
from agent_from_scratch.shared.evals import Calibration, calibrate, grade_outcome, load_tasks
from agent_from_scratch.shared.judge import VERDICT_SCHEMA, Judge, JudgeError

ROOT = Path(__file__).resolve().parent.parent


def summary(name: str, c: Calibration) -> str:
    return (
        f"{name:12} {c.agree:>2}/{c.answers} agree   "
        f"false passes {c.false_passes}/{c.bad_answers} ({c.false_pass_rate:.0%})   "
        f"false fails {c.false_fails}   errors {c.errors}"
    )


def main() -> None:
    labels = json.loads((ROOT / "evals" / "judge_labels.json").read_text(encoding="utf-8"))
    task = next(t for t in load_tasks(ROOT / "evals" / "tasks.json") if t.id == labels["task"])
    try:
        settings = LLMSettings.from_env("JUDGE_MODEL")
    except MissingSettingError as error:
        sys.exit(f"{error} (e.g. llama3.1:8b, see .env.example)")
    # temperature 0: the same answer should get the same verdict every time.
    judge = Judge(completion(settings, response_format=VERDICT_SCHEMA, temperature=0))

    you, code, judged = [], [], []
    print(f"judge: {settings.model}   criterion: {labels['criterion']}\n")
    print(f"{'id':4} {'you':4} {'code':4} {'judge':5}  answer / judge's reason")
    for item in labels["answers"]:
        code_pass = not grade_outcome(task, item["answer"])
        try:
            verdict = judge.grade(
                labels["question"], labels["evidence"], item["answer"], labels["criterion"]
            )
            judge_pass, reason = verdict.passed, verdict.reason
        except (JudgeError, LLMError) as error:
            judge_pass, reason = None, f"ERROR: {error}"
        you.append(item["you"])
        code.append(code_pass)
        judged.append(judge_pass)
        mark = "  <- disagree" if judge_pass is not item["you"] else ""
        print(
            f"{item['id']:4} {_pf(item['you']):4} {_pf(code_pass):4} {_pf(judge_pass):5}  "
            f"{item['answer'][:70]}{mark}\n{'':22}{reason[:90]}"
        )

    print("\nagainst your labels:")
    print(summary("code grader", calibrate(you, code)))
    print(summary("judge", calibrate(you, judged)))


def _pf(value: bool | None) -> str:
    return {True: "pass", False: "fail", None: "ERR"}[value]


if __name__ == "__main__":
    main()
