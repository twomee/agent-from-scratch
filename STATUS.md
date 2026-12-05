# STATUS

_Updated 2026-12-05._

## Where it stands

- **The guide, Parts 0-8: done.** An agent built by hand on a local model (`qwen3.5:9b`),
  from raw HTTP to an eval suite, each part built, run, and measured.
- **Track C, steps 1-7: done.**

| Step | What | Result |
|---|---|---|
| 1 | Raw agent, no framework | `manual/`: llm, loop, retries, validation |
| 2 | Tracing | JSONL per run, metadata only by default |
| 3 | 10 tasks, code graders | `evals/tasks.json`: outcome + trajectory checks |
| 4 | k runs per task | k=5, pass@k and pass^k; **one model only so far** |
| 5 | Failure analysis | 78% -> 90% (tool fix) -> 96% (prompt fix) |
| 6 | Same agent in LangGraph | 96%, same as the manual loop, after `handle_tool_errors=True` |
| 7 | MCP server for one tool | `search_notes` over HTTP with token, scope and audience checks |

## Latest numbers (k=5, 10 tasks)

| Agent | Passed | Tasks passing all 5 (pass^5) |
|---|---|---|
| Manual loop | 96% | 9 / 10 |
| Manual loop, thinking on | 96% | 9 / 10 (~2x slower) |
| LangGraph, defaults | 92% | 7 / 10 (one crashed run) |
| LangGraph, errors back to the model | 96% | 8 / 10 |
| Manual loop, `search_notes` over MCP | 90% | 8 / 10 (all MCP tasks 5/5; failures in local-tool tasks) |

The task that stays unreliable: `trip` skips `calculate` in 1-4 of 5 runs, whatever the change.

## Next

1. **Step 8: deploy on AWS** (joins Track B). The MCP server needs only its token verifier
   swapped for a Cognito JWT check.
2. **A second model** on the same eval (`MODEL=<other> evals/run.py`): the harness is ready.
3. **Guide Part 9** (the map: this code vs. Strands, LangGraph, AgentCore) and Part 10.
4. Open question: `not_in_notes` fails ~1 in 5 on LangGraph. A content trace would show whether
   the model invented a number or only phrased "not found" in a way the grader rejects.

Decisions and their costs: `DECISIONS.md`.
