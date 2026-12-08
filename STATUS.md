# STATUS

_Updated 2026-12-08._

## Where it stands

- **The guide, Parts 0-8: done.** An agent built by hand on a local model (`qwen3.5:9b`),
  from raw HTTP to an eval suite, each part built, run, and measured.
- **Roadmap steps 1-7: done** (the agent, tracing, evals, failure analysis, LangGraph, MCP).
- **The docs are complete, and every lab was re-run end to end** (2026-12-05): all commands
  work, and the results match within the model's variance.
- **Part 11 (RAG): built and measured** (2026-12-07, PR #24). Vector `search_notes` behind
  `--search=vector`, 3 new tasks (synonym, paraphrase, trap), a scores script and an ask script.
  On 13 tasks: **keyword 80%, vector 94%** (threshold 0.49, measured on the model's own
  queries); recall@3 71% vs. 100%. The rows below the line are the older 10-task numbers.
- **Part 12 (LLM-as-judge): built and measured** (2026-12-08). A `llama3.1:8b` judge, strict
  JSON verdicts, 20 labeled answers: the judge agreed 20/20 and hid 0/8 bad answers; the code
  grader agreed 13/20 and hid 3/8. In the real eval both gave `not_in_notes` 5/5, the judge ~6x
  slower, so the code grader stays the default and the judge is `--judge`.
- **Part 13 (persistent memory): built** (2026-12-08). A `Store` (in memory or SQLite), the REPL
  with `--user`/`--session` and `/forget`, and a LangGraph checkpointer with thread ids built
  from the user. A restart resumes the session; another user is refused.
- **Part 14 (human-in-the-loop): built** (2026-12-08). `delete_note` needs approval; the loop
  stops with `needs_approval`, `resume()` continues with the human's `True`/`False`, and the
  pause can be saved as JSON and decided later. LangGraph: `interrupt()` + `resume_graph()`.
- **The guide teaches LangGraph last** (2026-12-08): Part 15 maps every concept from Parts 2-14
  to LangGraph in one place; the earlier parts keep only a one-line pointer.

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
| `DECISIONS.md` | 36 decisions: since X, chose Y, cost Z |
| `docs/part-summaries.pdf` | one card per part, built by `scripts/make_memory_map.py` |

## Latest numbers (k=5, 10 tasks; ranges across runs)

| Agent | Passed | Tasks passing all 5 (pass^5) |
|---|---|---|
| Manual loop | 94-96% | 8-9 / 10 |
| Manual loop, thinking on | 96% | 8-9 / 10 (~2x slower; fixes trip, breaks not_in_notes) |
| LangGraph, default ToolNode | 90-92% | 7-8 / 10 (a crash only when a tool raises) |
| LangGraph, errors back to the model | 94-96% | 8-9 / 10 |
| Manual loop, `search_notes` over MCP | 90-96% | 8-9 / 10 (MCP tasks always 5/5) |
| **13 tasks (Part 11):** keyword search | 80% | 10 / 13 (doctor_visit, car_repair 0/5) |
| **13 tasks (Part 11):** vector search, threshold 0.49 | 94% | 12 / 13 (only trip) |

The task that stays unreliable: `trip` skips `calculate` in 1-4 of 5 runs, whatever the change.

## Next

1. **Part 14: merge its PR.** That finishes Parts 11-14.
2. **Step 8: deploy on AWS** (continues in the agent-evals repo). The MCP server needs only its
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
