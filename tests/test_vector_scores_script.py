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


def test_rag_ask_runs_both_searches_and_prints_what_the_tool_returned(monkeypatch, capsys):
    from agent_from_scratch.shared.result import AgentResult, ToolCallRecord

    spec = importlib.util.spec_from_file_location("rag_ask", SCRIPT.parent / "rag_ask.py")
    rag_ask = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rag_ask)
    monkeypatch.setenv("OLLAMA_URL", "http://ollama:11434")
    monkeypatch.setenv("MODEL", "chat-model")
    monkeypatch.setattr("sys.argv", ["rag_ask.py", "When is my doctor visit?"])

    class FakeIndex:
        threshold = 0.5

        def search(self, query):
            return "home.md: - Dentist on the 14th at 09:00."

    monkeypatch.setattr(rag_ask, "vector_index_from_env", lambda *a: FakeIndex())

    def fake_run_agent(question, llm, tools):
        result = tools["search_notes"].fn(query="doctor visit")
        call = ToolCallRecord("search_notes", {"query": "doctor visit"}, result)
        return AgentResult("On the 14th.", "answered", 2, tool_calls=[call])

    monkeypatch.setattr(rag_ask, "run_agent", fake_run_agent)

    rag_ask.main()

    out = capsys.readouterr().out
    keyword, vector = out.split("=== keyword search")[1].split("=== vector search")
    assert "no notes match" in keyword  # no shared word
    assert "Dentist on the 14th" in vector
