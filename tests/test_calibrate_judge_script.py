"""Runs experiments/calibrate_judge.py end to end with a fake judge model: no Ollama needed."""

import importlib.util
import json
from pathlib import Path

from agent_from_scratch.shared.evals import grade_outcome, load_tasks

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "experiments" / "calibrate_judge.py"


def load_script():
    spec = importlib.util.spec_from_file_location("calibrate_judge", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_labels_file_is_well_formed():
    labels = json.loads((ROOT / "evals" / "judge_labels.json").read_text(encoding="utf-8"))
    ids = [a["id"] for a in labels["answers"]]

    assert len(ids) == len(set(ids)) >= 20
    assert all(isinstance(a["you"], bool) for a in labels["answers"])
    assert any(a["you"] for a in labels["answers"]) and not all(a["you"] for a in labels["answers"])
    assert labels["task"] in {t.id for t in load_tasks(ROOT / "evals" / "tasks.json")}


def test_the_script_compares_code_and_judge_against_the_labels(monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")
    monkeypatch.setenv("JUDGE_MODEL", "judge-model")
    script = load_script()
    replies = iter(['{"pass": true, "reason": "ok"}', "not json"] * 20)
    monkeypatch.setattr(script, "completion", lambda *a, **k: lambda prompt: next(replies))

    script.main()

    out = capsys.readouterr().out
    assert "code grader" in out and "judge " in out
    assert "ERR" in out  # an unparseable reply shows as an error, not a pass
    assert "false passes" in out


def test_the_script_needs_a_judge_model(monkeypatch):
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    import pytest

    with pytest.raises(SystemExit, match="JUDGE_MODEL"):
        load_script().main()


def test_grade_outcome_is_what_the_code_grader_column_uses():
    task = next(t for t in load_tasks(ROOT / "evals" / "tasks.json") if t.id == "not_in_notes")
    assert grade_outcome(task, "I couldn't find it.") == []
