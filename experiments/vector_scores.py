"""Part 11 experiment: see the real cosine scores, choose VECTOR_THRESHOLD, and compare recall@3.

Run (with OLLAMA_URL and EMBED_MODEL set; `ollama pull nomic-embed-text` first):
    uv run --env-file .env python experiments/vector_scores.py

For every notes task it prints the vector score of every note line (the answer line marked),
then a table: where each search ranked the answer line, and recall@3 for both.
No chat model runs: this measures the search alone.

The query is the one the MODEL sends, not the user's question: measure what production sends.
The first version scored the full question; "doctor visit" (what the model really sends) scored
lower, the answer line fell under the threshold, and doctor_visit failed 0/5 on the trap.
"""

import os
import sys
from pathlib import Path

from agent_from_scratch.manual.llm import LLMSettings
from agent_from_scratch.shared.evals import load_tasks, rank_of, recall_at_k
from agent_from_scratch.shared.tools import InvalidQueryError, search_notes
from agent_from_scratch.shared.vector_search import (
    VectorIndex,
    VectorSettings,
    ollama_embedder,
)

ROOT = Path(__file__).resolve().parent.parent
NOTES = ROOT / "notes"

# The line that answers each notes task (None: nothing in the notes answers it).
ANSWER_LINE = {
    "dentist": "Dentist on the 14th",
    "standup": "Standup moved",
    "hotel": "Hotel Adler",
    "trip": "gate closes",
    "doctor_visit": "Dentist on the 14th",
    "car_repair": "Car service",
    "dana_dentist": "Dana's dentist",
    "not_in_notes": None,
}


# The query the model sent most often for each task: read from the traces of a k=5 eval run
# (2026-12-07, qwen3.5:9b; traces keep tool arguments). Another model may write other queries:
# re-read them from its traces before trusting these scores.
MODEL_QUERY = {
    "dentist": "dentist appointment",
    "standup": "standup next week",
    "hotel": "hotel Berlin",
    "trip": "Berlin flight",
    "doctor_visit": "doctor visit",
    "car_repair": "vehicle repair",
    "dana_dentist": "Dana dentist",
    "not_in_notes": "sister phone number",
}


def keyword_results(question: str) -> list[str]:
    try:
        return search_notes(question, NOTES).splitlines()
    except InvalidQueryError:
        return []


def main() -> None:
    model = os.environ.get("EMBED_MODEL", "").strip()
    if not model:
        sys.exit("set EMBED_MODEL (e.g. nomic-embed-text), see .env.example")
    llm = LLMSettings.from_env()  # only for OLLAMA_URL and the timeout
    # threshold=-1: keep every line. Choosing the threshold is what this script is for.
    document_prefix, query_prefix = VectorSettings(model, -1.0).prefixes()
    index = VectorIndex(
        NOTES,
        ollama_embedder(llm.base_url, model, llm.timeout_seconds),
        threshold=-1.0,
        document_prefix=document_prefix,
        query_prefix=query_prefix,
    )

    tasks = [t for t in load_tasks(ROOT / "evals" / "tasks.json") if t.id in ANSWER_LINE]
    rows = []  # (task id, keyword rank, vector rank, answer score)
    print(f"embedding model: {model}   (<= marks the line that answers the question)")
    for task in tasks:
        answer = ANSWER_LINE[task.id]
        query = MODEL_QUERY[task.id]
        hits = index.scores(query)
        print(f"\n{task.id}: the model searches {query!r}   (user asked {task.input!r})")
        for hit in hits:
            mark = "  <= answer" if answer and answer in hit.line else ""
            print(f"  {hit.score:.3f}  {hit.file}: {hit.line}{mark}")
        if answer:
            vector_rank = rank_of([h.line for h in hits], answer)
            answer_score = next(h.score for h in hits if answer in h.line)
            keyword_rank = rank_of(keyword_results(query), answer)
            rows.append((task.id, keyword_rank, vector_rank, answer_score))

    print(f"\n{'task':14} {'keyword rank':>12} {'vector rank':>11} {'answer score':>12}")
    for task_id, keyword_rank, vector_rank, score in rows:
        print(f"{task_id:14} {keyword_rank or '-':>12} {vector_rank:>11} {score:>12.3f}")
    print(
        f"\nrecall@3  keyword: {recall_at_k([r[1] for r in rows], 3):.0%}   "
        f"vector: {recall_at_k([r[2] for r in rows], 3):.0%}   ({len(rows)} questions)"
    )
    print(
        f"lowest score of an answer line: {min(r[3] for r in rows):.3f}\n"
        f"best score for not_in_notes (nothing answers it): "
        f"{index.scores(MODEL_QUERY['not_in_notes'])[0].score:.3f}"
    )


if __name__ == "__main__":
    main()
