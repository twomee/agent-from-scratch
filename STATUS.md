# STATUS

_Updated 2026-12-07._

## Where it stands

- **The guide, Parts 0-8: done.** An agent built by hand on a local model (`qwen3.5:9b`),
  from raw HTTP to an eval suite, each part built, run, and measured.
- **Roadmap steps 1-7: done** (the agent, tracing, evals, failure analysis, LangGraph, MCP).
- **The docs are complete, and every lab was re-run end to end** (2026-12-05): all commands
  work, and the results match within the model's variance.
- **Part 11 (RAG): built, not yet measured** (2026-12-07, PR #24). Vector `search_notes` behind
  `--search=vector`, 3 new tasks (synonym, paraphrase, trap), a scores script for the threshold
  and recall@3, and an ask script that shows both searches on one question. The eval now has
  13 tasks, so the numbers below (10 tasks) are no longer a baseline.

| Step | What | Result |
|---|---|---|
| 1 | Raw agent, no framework | `manual/`: llm, loop, retries, validation |
| 2 | Tracing | JSONL per run, metadata only by default |
| 3 | 10 tasks, code graders | `evals/tasks.json`: outcome + trajectory checks |
| 4 | k runs per task | k=5, pass@k and pass^k; **one model only so far** |
| 5 | Failure analysis | 72-78% -> 90-92% (tool fix) -> 94-96% (prompt rule) |
| 6 | Same agent in LangGraph | 94-96%, same as the manual loop, with `handle_tool_errors=True` |
| 7 | MCP server for one tool | `search_notes` over HTTP with token, scope and audience checks |

## The docs

| File | What it's for |
|---|---|
| `GUIDE.md` | the why, part by part; each part links to its lab and its code |
| `RUNBOOK.md` | one lab per part: predict, run (full commands), look at, what we got |
| `CODE_TOUR.md` | the real lines behind each principle (tested: excerpts can't go stale) |
| `DECISIONS.md` | 23 decisions: since X, chose Y, cost Z |
| `docs/part-summaries.pdf` | one card per part, built by `scripts/make_memory_map.py` |

## Latest numbers (k=5, 10 tasks; ranges across runs)

| Agent | Passed | Tasks passing all 5 (pass^5) |
|---|---|---|
| Manual loop | 94-96% | 8-9 / 10 |
| Manual loop, thinking on | 96% | 8-9 / 10 (~2x slower; fixes trip, breaks not_in_notes) |
| LangGraph, default ToolNode | 90-92% | 7-8 / 10 (a crash only when a tool raises) |
| LangGraph, errors back to the model | 94-96% | 8-9 / 10 |
| Manual loop, `search_notes` over MCP | 90-96% | 8-9 / 10 (MCP tasks always 5/5) |

The task that stays unreliable: `trip` skips `calculate` in 1-4 of 5 runs, whatever the change.

## Next

1. **Part 11: run the lab** (`RUNBOOK.md`, Part 11): pull `nomic-embed-text`, run the scores,
   choose `VECTOR_THRESHOLD`, then run the eval with both searches. Record recall@3, the
   threshold and why, and the per-task table in the lab's "What we got" and here. Optional:
   hybrid search (RRF), and an honest tool description for vector search (decision 23).
2. **LLM-as-judge, calibrated.** A judge prompt as a grader for fuzzy criteria (helpful? honest
   about missing data?). Hand-label ~20 answers, then measure how often the judge agrees with
   you before trusting it. ~4-6 h.
3. **Persistent memory.** Save history and facts to disk (SQLite) and resume after a restart;
   compare with LangGraph's checkpointer. ~3-4 h.
4. **Human-in-the-loop.** Pause before a risky tool, ask the user, resume: in the manual loop,
   then as a LangGraph interrupt. ~3-4 h.
5. **Step 8: deploy on AWS** (continues in the agent-evals repo). The MCP server needs only its
   token verifier swapped for a Cognito JWT check (`src/agent_from_scratch/mcp_tools/server.py`,
   `StaticTokenVerifier`).

Order and estimates decided 2026-12-06: about 15-20 hours (4-5 afternoons) for 1-4.

Each of 1-4 is written as a guide part (`GUIDE.md` Parts 11-14), marked "Not built yet". **When
a part is built:** add its lab to `RUNBOOK.md`, its code to `CODE_TOUR.md`, and replace the
"Not built yet" note with the Run it / See it in code links. `tests/test_docs_links.py` enforces
this: once the note is gone, the part must link both.

**Later, smaller:**
- **A second model** on the same eval: `ollama pull llama3.1:8b`, then
  `MODEL=llama3.1:8b uv run --env-file .env python evals/run.py`. The harness is ready.
- **Guide Part 9** (the map: this code vs. Strands, LangGraph, AgentCore), then Part 10.
- **Structured output** (JSON guaranteed to match a schema), **multi-agent** (a supervisor and
  specialists), streaming, history summarization, cost per run in money.
- **Open question:** `not_in_notes` fails ~1 in 5. A content trace would show whether the model
  invented a number or only phrased "not found" in a way the grader rejects.
- **Make `trip` reliable:** a prompt only raised it to ~3/5. Try a code fix (for example, a
  tool that computes the time difference) and measure.
