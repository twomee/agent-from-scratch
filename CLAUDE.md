# agent-from-scratch

An LLM agent built by hand on a local Ollama model, to learn what agent frameworks do. Clear code matters more than features. Current state and next step: `STATUS.md`.

## Commands

```bash
uv sync --locked                       # setup
uv run pytest tests/test_loop.py -q    # one file, while you work
uv run pytest --cov -q                 # all tests, about 10 seconds; fails under 80% coverage
uv run pre-commit run --all-files      # ruff, formatting, secret scan
```

Run the last two before you say that a change is done. Tests use a fake model and need no Ollama. Keep it that way: CI has none.

`evals/` and `experiments/` call the real model and need `.env`: `uv run --env-file .env python evals/run.py`. Never print `.env`, it holds `MCP_TOKEN`.

## Boundaries

- `manual/` is the hand-built agent: no agent framework there. LangGraph goes in `langgraph_agent/`, MCP in `mcp_tools/`.
- `shared/` never imports `manual/` or `langgraph_agent/`. Both agents return its `AgentResult`.
- The core dependencies stay light, because the `agent-evals` repo packages this library. LangGraph stays an optional extra.

## Rules that are easy to break

- **Moving code in `src/` breaks the docs.** `CODE_TOUR.md` quotes real lines by number. Fix the excerpt and the line range in the same change; `tests/test_docs_links.py` checks them.
- **A new guide part** needs a lab in `RUNBOOK.md` and a section in `CODE_TOUR.md`, both linked from `GUIDE.md`.
- **`docs/part-summaries.pdf` is generated.** Edit `scripts/make_memory_map.py`, run it, and commit both.
- **A tool that deletes, sends or pays** sets `requires_approval=True`. The decision comes from our code, never from text that the model reads.
- **Settings that say which server or model to use have no default.** A missing one must fail at startup.
- **One eval run proves nothing.** The model varies, so compare ranges over several runs.

Before you change a design choice, read its row in `DECISIONS.md`. Add a row for a new one: since X, I chose Y, the cost is Z.
