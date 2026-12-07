"""Tests for vector_search.py. No Ollama: a fake embedder gives each text a hand-made vector,
the same 3 named numbers as the toy table in GUIDE.md Part 11 (medical, scheduled, shopping)."""

import json
import os

import httpx
import pytest

from agent_from_scratch.shared.tools import InvalidQueryError, build_registry
from agent_from_scratch.shared.vector_search import (
    NOMIC_DOCUMENT_PREFIX,
    NOMIC_QUERY_PREFIX,
    EmbeddingError,
    VectorIndex,
    VectorSettingError,
    VectorSettings,
    as_search_notes,
    cosine,
    ollama_embedder,
)

VECTORS = {
    "doctor visit": [0.9, 0.6, 0.0],
    "- Dentist on the 14th at 09:00.": [0.8, 0.7, 0.0],
    "- Dana's dentist is Dr. Levi.": [0.9, 0.1, 0.0],
    "- Car service at the garage on Sunday.": [0.0, 0.8, 0.1],
    "- Buy milk and coffee.": [0.0, 0.1, 0.9],
    "# Home": [0.1, 0.1, 0.1],
    "groceries": [0.0, 0.0, 1.0],
}


class FakeEmbedder:
    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        self.calls.append(texts)
        return [VECTORS[t.removeprefix("doc: ").removeprefix("q: ")] for t in texts]


@pytest.fixture
def notes(tmp_path):
    (tmp_path / "home.md").write_text(
        "# Home\n\n- Dentist on the 14th at 09:00.\n- Buy milk and coffee.\n", encoding="utf-8"
    )
    (tmp_path / "people.md").write_text(
        "- Dana's dentist is Dr. Levi.\n- Car service at the garage on Sunday.\n",
        encoding="utf-8",
    )
    return tmp_path


def index(notes_dir, embed, threshold=0.0, top_k=3):
    return VectorIndex(notes_dir, embed, threshold=threshold, top_k=top_k)


# ---------------------------------------------------------------- cosine
def test_cosine_matches_the_worked_example_in_the_guide():
    assert cosine([0.9, 0.6, 0.0], [0.8, 0.7, 0.0]) == pytest.approx(0.99, abs=0.005)


def test_cosine_ignores_length():
    assert cosine([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)


def test_cosine_refuses_a_zero_vector_and_mismatched_lengths():
    with pytest.raises(ValueError, match="zero vector"):
        cosine([0, 0], [1, 1])
    with pytest.raises(ValueError, match="differ in length"):
        cosine([1, 2], [1, 2, 3])


# ---------------------------------------------------------------- ranking
def test_finds_the_dentist_with_no_shared_word_and_ranks_the_trap_second(notes):
    hits = index(notes, FakeEmbedder()).scores("doctor visit")

    assert [h.line for h in hits[:2]] == [
        "- Dentist on the 14th at 09:00.",
        "- Dana's dentist is Dr. Levi.",
    ]
    assert hits[0].file == "home.md"
    assert hits[0].score == pytest.approx(0.99, abs=0.005)


def test_search_returns_file_line_format_limited_to_top_k(notes):
    result = index(notes, FakeEmbedder(), top_k=2).search("doctor visit")

    assert (
        result
        == "home.md: - Dentist on the 14th at 09:00.\npeople.md: - Dana's dentist is Dr. Levi."
    )


def test_the_threshold_drops_unrelated_lines_but_not_the_similar_trap(notes):
    result = index(notes, FakeEmbedder(), threshold=0.7).search("doctor visit")

    assert "Dentist on the 14th" in result
    assert "Dana's dentist" in result  # 0.89: a threshold doesn't fix "similar but wrong"
    assert "Car service" not in result
    assert "milk" not in result


def test_without_any_line_above_the_threshold_it_says_no_match(notes):
    result = index(notes, FakeEmbedder(), threshold=0.999).search("doctor visit")

    assert result == "no notes match 'doctor visit'"


def test_an_empty_query_is_an_invalid_query(notes):
    with pytest.raises(InvalidQueryError):
        index(notes, FakeEmbedder()).search("   ")


def test_prefixes_are_added_to_documents_and_query(notes):
    embed = FakeEmbedder()
    VectorIndex(notes, embed, threshold=0.0, document_prefix="doc: ", query_prefix="q: ").search(
        "doctor visit"
    )

    sent = [text for call in embed.calls for text in call]
    assert "q: doctor visit" in sent
    assert "doc: - Buy milk and coffee." in sent
    assert all(t.startswith(("doc: ", "q: ")) for t in sent)


# ---------------------------------------------------------------- indexing
def test_notes_are_embedded_once_then_only_the_query(notes):
    embed = FakeEmbedder()
    idx = index(notes, embed)

    idx.search("doctor visit")
    first = len(embed.calls)
    idx.search("groceries")

    assert first == 3  # home.md, people.md, the query
    assert embed.calls[first:] == [["groceries"]]


def test_only_a_changed_file_is_re_embedded(notes):
    embed = FakeEmbedder()
    idx = index(notes, embed)
    idx.search("doctor visit")
    home = notes / "home.md"
    home.write_text("- Buy milk and coffee.\n", encoding="utf-8")
    stat = home.stat()
    os.utime(home, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    embed.calls.clear()

    hits = idx.scores("groceries")

    assert embed.calls == [["- Buy milk and coffee."], ["groceries"]]
    assert "- Dentist on the 14th at 09:00." not in [h.line for h in hits]


def test_a_deleted_file_disappears_and_a_new_file_is_indexed(notes):
    embed = FakeEmbedder()
    idx = index(notes, embed)
    idx.search("doctor visit")
    (notes / "people.md").unlink()
    (notes / "shopping.md").write_text("- Buy milk and coffee.\n", encoding="utf-8")

    files = {h.file for h in idx.scores("groceries")}

    assert files == {"home.md", "shopping.md"}


def test_top_k_must_be_positive(notes):
    with pytest.raises(ValueError, match="top_k"):
        index(notes, FakeEmbedder(), top_k=0)


# ---------------------------------------------------------------- ollama_embedder
def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_embedder_posts_model_and_texts_and_returns_the_vectors():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2], [0.3, 0.4]]})

    embed = ollama_embedder("http://ollama:11434/", "nomic-embed-text", 5, _client(handler))

    assert embed(["a", "b"]) == [[0.1, 0.2], [0.3, 0.4]]
    assert seen["url"] == "http://ollama:11434/api/embed"
    assert seen["body"] == {"model": "nomic-embed-text", "input": ["a", "b"]}


def test_embedder_error_status_is_an_embedding_error():
    def handler(request):
        return httpx.Response(404, json={"error": "model 'nomic-embed-text' not found"})

    embed = ollama_embedder("http://ollama:11434", "nomic-embed-text", 5, _client(handler))

    with pytest.raises(EmbeddingError, match="404"):
        embed(["a"])


def test_embedder_refuses_a_wrong_number_of_vectors():
    def handler(request):
        return httpx.Response(200, json={"embeddings": [[0.1]]})

    embed = ollama_embedder("http://ollama:11434", "nomic-embed-text", 5, _client(handler))

    with pytest.raises(EmbeddingError, match="1 vectors for 2 texts"):
        embed(["a", "b"])


def test_embedder_connection_failure_is_an_embedding_error():
    def handler(request):
        raise httpx.ConnectError("refused")

    embed = ollama_embedder("http://ollama:11434", "nomic-embed-text", 5, _client(handler))

    with pytest.raises(EmbeddingError, match="cannot get embeddings"):
        embed(["a"])


# ---------------------------------------------------------------- settings
@pytest.fixture
def env(monkeypatch):
    monkeypatch.setenv("EMBED_MODEL", "nomic-embed-text")
    monkeypatch.setenv("VECTOR_THRESHOLD", "0.6")
    return monkeypatch


def test_settings_read_model_and_threshold(env):
    assert VectorSettings.from_env() == VectorSettings("nomic-embed-text", 0.6)


@pytest.mark.parametrize("name", ["EMBED_MODEL", "VECTOR_THRESHOLD"])
def test_settings_fail_loudly_when_a_variable_is_missing(env, name):
    env.delenv(name)
    with pytest.raises(VectorSettingError, match=name):
        VectorSettings.from_env()


@pytest.mark.parametrize(("raw", "problem"), [("high", "a number"), ("1.5", "between -1 and 1")])
def test_settings_refuse_a_threshold_no_cosine_can_meet(env, raw, problem):
    env.setenv("VECTOR_THRESHOLD", raw)
    with pytest.raises(VectorSettingError, match=problem):
        VectorSettings.from_env()


def test_only_nomic_gets_the_task_prefixes():
    assert VectorSettings("nomic-embed-text:latest", 0.6).prefixes() == (
        NOMIC_DOCUMENT_PREFIX,
        NOMIC_QUERY_PREFIX,
    )
    assert VectorSettings("mxbai-embed-large", 0.6).prefixes() == ("", "")


# ---------------------------------------------------------------- the tool swap
def test_as_search_notes_keeps_the_schema_and_searches_by_meaning(notes):
    keyword_tool = build_registry(notes)["search_notes"]
    tool = as_search_notes(index(notes, FakeEmbedder(), top_k=1), keyword_tool)

    assert tool.schema == keyword_tool.schema  # the model can't tell which search it got
    assert keyword_tool.fn(query="doctor visit").startswith("no notes")  # no shared word
    assert tool.fn(query="doctor visit") == "home.md: - Dentist on the 14th at 09:00."


def test_index_from_env_fails_on_settings_before_any_embedding(monkeypatch, notes):
    from agent_from_scratch.shared.vector_search import vector_index_from_env

    monkeypatch.setenv("EMBED_MODEL", "nomic-embed-text")
    monkeypatch.delenv("VECTOR_THRESHOLD", raising=False)
    with pytest.raises(VectorSettingError, match="VECTOR_THRESHOLD"):
        vector_index_from_env(notes, "http://unreachable:1", 1)
