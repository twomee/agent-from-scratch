"""Runs experiments/vector_scores.py end to end with a fake embedder: no Ollama needed.

The real numbers come from the user's run; this only proves the script runs on the real notes
and tasks, and prints the parts the lab reads."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "experiments" / "vector_scores.py"


def fake_embedder(base_url, model, timeout_seconds):
    def embed(texts):
        # Any deterministic, non-zero vector works: this test checks the plumbing, not quality.
        return [[len(t) % 7 + 1.0, t.count("e") + 1.0, t.count("o") + 1.0] for t in texts]

    return embed


def load_script():
    spec = importlib.util.spec_from_file_location("vector_scores", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_script_prints_scores_ranks_and_recall(monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")
    monkeypatch.setenv("MODEL", "chat-model")
    monkeypatch.setenv("EMBED_MODEL", "nomic-embed-text")
    script = load_script()
    monkeypatch.setattr(script, "ollama_embedder", fake_embedder)

    script.main()

    out = capsys.readouterr().out
    assert "<= answer" in out
    assert "recall@3  keyword:" in out
    assert "best score for not_in_notes" in out
    for task_id in script.ANSWER_LINE:
        assert task_id in out


def test_the_script_needs_an_embedding_model(monkeypatch):
    monkeypatch.delenv("EMBED_MODEL", raising=False)
    with pytest.raises(SystemExit, match="EMBED_MODEL"):
        load_script().main()
