"""Part 10: search the notes by meaning, not by words.

Two phases (GUIDE.md Part 10):
- Index: embed every note line once, keep (file, line, vector) in memory.
- Query: embed the question, score it against every stored vector (cosine), keep the top-k
  lines above a threshold.

Decisions (DECISIONS.md): vectors live in a Python list, since 13 lines need no database; the
index is built at the first search, and later searches re-embed only the files whose
modification time changed, since notes change rarely.
"""

import math
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from agent_from_scratch.shared.tools import MAX_RESULT_CHARS, InvalidQueryError, Tool

# texts -> one vector per text, in the same order. Injected, so tests need no Ollama.
EmbedFn = Callable[[list[str]], list[list[float]]]

# nomic-embed-text was trained with a task prefix on every text, and its model card says to
# keep them: notes are "documents", the question is a "query". Other models use none.
NOMIC_DOCUMENT_PREFIX = "search_document: "
NOMIC_QUERY_PREFIX = "search_query: "

DEFAULT_TOP_K = 3


class VectorSettingError(RuntimeError):
    """EMBED_MODEL or VECTOR_THRESHOLD is missing or invalid."""


@dataclass(frozen=True)
class VectorSettings:
    embed_model: str  # e.g. nomic-embed-text
    threshold: float  # measured with experiments/vector_scores.py, never guessed

    @classmethod
    def from_env(cls) -> "VectorSettings":
        """Read EMBED_MODEL and VECTOR_THRESHOLD. Both required, like MODEL: a wrong default
        wouldn't crash, it would just return worse results, and nobody would notice."""
        model = os.environ.get("EMBED_MODEL", "").strip()
        if not model:
            raise VectorSettingError("EMBED_MODEL environment variable is not set")
        raw = os.environ.get("VECTOR_THRESHOLD", "").strip()
        if not raw:
            raise VectorSettingError(
                "VECTOR_THRESHOLD environment variable is not set: measure it with "
                "experiments/vector_scores.py"
            )
        try:
            threshold = float(raw)
        except ValueError:
            raise VectorSettingError(f"VECTOR_THRESHOLD must be a number, got {raw!r}") from None
        if not -1.0 <= threshold <= 1.0:
            # A cosine is always between -1 and 1: outside that, nothing (or everything) passes.
            raise VectorSettingError(f"VECTOR_THRESHOLD must be between -1 and 1, got {raw!r}")
        return cls(embed_model=model, threshold=threshold)

    def prefixes(self) -> tuple[str, str]:
        """(document_prefix, query_prefix) for this model. Only nomic-embed-text uses them."""
        if self.embed_model.split(":")[0] == "nomic-embed-text":
            return NOMIC_DOCUMENT_PREFIX, NOMIC_QUERY_PREFIX
        return "", ""


class EmbeddingError(RuntimeError):
    """Getting vectors from the embedding model failed. Never includes the texts: they are
    the user's notes."""


def ollama_embedder(
    base_url: str, model: str, timeout_seconds: float, client: httpx.Client | None = None
) -> EmbedFn:
    """An EmbedFn that calls Ollama's POST /api/embed. One request embeds a whole list."""
    url = f"{base_url.rstrip('/')}/api/embed"

    def embed(texts: list[str]) -> list[list[float]]:
        http = client or httpx.Client()
        try:
            response = http.post(
                url, json={"model": model, "input": texts}, timeout=timeout_seconds
            )
        except httpx.HTTPError as error:
            raise EmbeddingError(f"cannot get embeddings from {url}: {error}") from error
        finally:
            if client is None:
                http.close()
        if response.is_error:
            raise EmbeddingError(f"{url} returned {response.status_code}: {response.text[:200]}")
        try:
            vectors = response.json()["embeddings"]
        except (ValueError, KeyError, TypeError) as error:
            raise EmbeddingError(f"{url} returned no 'embeddings' list") from error
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            got = len(vectors) if isinstance(vectors, list) else type(vectors).__name__
            raise EmbeddingError(f"{url} returned {got} vectors for {len(texts)} texts")
        return vectors

    return embed


def cosine(a: list[float], b: list[float]) -> float:
    """How much two vectors point the same way: 1 same direction, ~0 unrelated.

    Ignores length, so a short line and a long one about the same thing still match.
    """
    if len(a) != len(b):
        raise ValueError(f"vectors differ in length: {len(a)} vs {len(b)}")
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        # A zero vector has no direction. A real model never returns one, so it's a bug.
        raise ValueError("cannot compare a zero vector")
    return sum(x * y for x, y in zip(a, b, strict=True)) / (norm_a * norm_b)


@dataclass(frozen=True)
class Hit:
    file: str
    line: str
    score: float


@dataclass
class _IndexedFile:
    mtime_ns: int
    lines: list[str]
    vectors: list[list[float]]


class VectorIndex:
    def __init__(
        self,
        notes_dir: Path,
        embed: EmbedFn,
        *,
        threshold: float,
        top_k: int = DEFAULT_TOP_K,
        document_prefix: str = "",
        query_prefix: str = "",
    ):
        """threshold: the lowest cosine a line needs to be returned. No default on purpose:
        it depends on the model and the notes, so it must be measured (experiments/
        vector_scores.py), never guessed."""
        if top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {top_k}")
        self._notes_dir = notes_dir
        self._embed = embed
        self._threshold = threshold
        self._top_k = top_k
        self._document_prefix = document_prefix
        self._query_prefix = query_prefix
        self._files: dict[str, _IndexedFile] = {}

    @property
    def threshold(self) -> float:
        return self._threshold

    def refresh(self) -> None:
        """Re-embed only new or changed files; forget deleted ones."""
        present = {path.name: path for path in sorted(self._notes_dir.glob("*.md"))}
        for name in self._files.keys() - present.keys():
            del self._files[name]
        for name, path in present.items():
            mtime_ns = path.stat().st_mtime_ns
            known = self._files.get(name)
            if known is not None and known.mtime_ns == mtime_ns:
                continue
            lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
            lines = [ln for ln in lines if ln]
            vectors = self._embed([self._document_prefix + ln for ln in lines]) if lines else []
            self._files[name] = _IndexedFile(mtime_ns, lines, vectors)

    def scores(self, query: str) -> list[Hit]:
        """Every note line with its cosine to the query, best first. No threshold, no top-k:
        this is what you read to choose the threshold."""
        if not query.strip():
            raise InvalidQueryError("query is empty")
        self.refresh()
        [query_vector] = self._embed([self._query_prefix + query])
        hits = [
            Hit(name, line, cosine(query_vector, vector))
            for name, indexed in self._files.items()
            for line, vector in zip(indexed.lines, indexed.vectors, strict=True)
        ]
        return sorted(hits, key=lambda hit: hit.score, reverse=True)

    def search(self, query: str) -> str:
        """The tool: the top-k lines above the threshold, as 'file: line' like search_notes."""
        kept = [hit for hit in self.scores(query) if hit.score >= self._threshold]
        if not kept:
            return f"no notes match {query!r}"
        return "\n".join(f"{hit.file}: {hit.line}" for hit in kept[: self._top_k])[
            :MAX_RESULT_CHARS
        ]


def as_search_notes(index: VectorIndex, keyword_tool: Tool) -> Tool:
    """The vector search behind the name search_notes, with the keyword tool's exact schema.

    The model sees the same name, description and parameters, so an eval that swaps one for
    the other changes one thing only: how the lines are found.
    """
    return Tool(lambda query: index.search(query), keyword_tool.schema)


def vector_index_from_env(notes_dir: Path, base_url: str, timeout_seconds: float) -> VectorIndex:
    """The index the eval and the experiments use: settings from the environment, notes
    embedded NOW, so a missing model or setting fails before the first question, not as a tool
    error inside every run. Raises VectorSettingError or EmbeddingError."""
    settings = VectorSettings.from_env()
    document_prefix, query_prefix = settings.prefixes()
    index = VectorIndex(
        notes_dir,
        ollama_embedder(base_url, settings.embed_model, timeout_seconds),
        threshold=settings.threshold,
        document_prefix=document_prefix,
        query_prefix=query_prefix,
    )
    index.refresh()
    return index
