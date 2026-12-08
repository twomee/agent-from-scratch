"""Runs experiments/approval.py with a fake model and scripted keys: no Ollama, no real notes."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "experiments" / "approval.py"


@pytest.fixture
def script(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("approval", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "travel.md").write_text("- Flight.\n", encoding="utf-8")
    (notes / "work.md").write_text("- Standup.\n", encoding="utf-8")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "SANDBOX", tmp_path / ".memory" / "sandbox-notes")
    monkeypatch.setattr(module, "PENDING", tmp_path / ".memory" / "pending")
    monkeypatch.setenv("OLLAMA_URL", "http://ollama.test")
    monkeypatch.setenv("MODEL", "m")
    replies = iter(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "delete_note", "arguments": {"file": "travel.md"}}}
                ],
            },
            {"role": "assistant", "content": "Done."},
        ]
    )
    monkeypatch.setattr(module, "chat", lambda *a, **k: {"message": next(replies)})
    return module


def keys(monkeypatch, *answers):
    it = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt: next(it))


def test_enter_means_no_and_the_sandbox_keeps_the_note(script, monkeypatch, tmp_path, capsys):
    keys(monkeypatch, "")  # just Enter
    script.main(["Delete my travel notes"])

    assert (script.SANDBOX / "travel.md").exists()
    assert (tmp_path / "notes" / "travel.md").exists()  # the real notes are never touched


def test_y_deletes_only_in_the_sandbox(script, monkeypatch, tmp_path):
    keys(monkeypatch, "y")
    script.main(["Delete my travel notes"])

    assert not (script.SANDBOX / "travel.md").exists()
    assert (tmp_path / "notes" / "travel.md").exists()


def test_later_saves_the_pause_and_resume_decides_it(script, monkeypatch, capsys):
    script.main(["Delete my travel notes", "--later"])
    pause_id = capsys.readouterr().out.split("--resume ")[1].split()[0]
    assert (script.SANDBOX / "travel.md").exists()

    keys(monkeypatch, "y")
    script.main(["--resume", pause_id])

    assert not (script.SANDBOX / "travel.md").exists()
    assert not list(script.PENDING.glob("*.json"))  # one decision per pause


def test_resume_takes_only_a_bare_id(script):
    with pytest.raises(SystemExit, match="no saved pause"):
        script.main(["--resume", "../../etc/passwd"])
