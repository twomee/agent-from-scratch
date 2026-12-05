# Runbook

How to set up, run every part, and investigate what happened. All commands run from the repo
root. The theory is in [GUIDE.md](GUIDE.md); the one-page summary is
[docs/part-summaries.pdf](docs/part-summaries.pdf).

## 1. Setup (once)

**The model:** `qwen3.5:9b` on a local [Ollama](https://ollama.com) (about 6.5 GB; fits a 12 GB
GPU).

```bash
ollama pull qwen3.5:9b                      # download the model
ollama list                                 # check: qwen3.5:9b is listed
uv sync                                     # install the project and dev tools
uv run pre-commit install                   # lint + secret scan before every commit
cp .env.example .env                        # then edit .env (see below)
```

**`.env`** (gitignored; never commit it):

| Variable | Value | Needed for |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | everything that calls the model |
| `MODEL` | `qwen3.5:9b` | everything that calls the model |
| `LLM_TIMEOUT_SECONDS` | `120` (optional) | slow machines |
| `MCP_URL` | `http://127.0.0.1:8765/mcp` | step 7 only |
| `MCP_TOKEN` | a generated secret (below) | step 7 only |

```bash
python3 -c 'import secrets; print(secrets.token_urlsafe(32))'   # a token for MCP_TOKEN
```

Every command that calls the model loads `.env` with `uv run --env-file .env ...`.

**Check that it all works:**

```bash
uv run pytest -q                            # all tests pass, no model needed
uv run ruff check . && uv run ruff format --check .
curl -s localhost:11434/api/tags | jq '.models[].name'   # Ollama is up and has the model
```

## 2. Run each part

> In every experiment: **predict first, then run.** The model is non-deterministic, so your
> numbers will differ a little from run to run.

### Part 0: Project hygiene

No experiment: the tooling is the part.

```bash
uv run pytest --cov                         # tests + coverage (CI fails under 80%)
uv run pre-commit run --all-files           # what runs before every commit
```

### Part 1: The model is a stateless HTTP endpoint

One raw request, the same one `llm.py` sends:

```bash
curl -s localhost:11434/api/chat -d '{
  "model": "qwen3.5:9b", "stream": false, "think": false,
  "messages": [{"role": "user", "content": "Say hi in 3 words."}]
}' | jq '{reply: .message.content, tokens_in: .prompt_eval_count, tokens_out: .eval_count}'
```

### Part 2: Memory is the messages list

```bash
uv run --env-file .env agent-from-scratch                     # chat REPL with a token budget
```

In the REPL: `/remember <fact>`, `/facts`, `/reset` (facts stay), `/quit`.

```bash
uv run --env-file .env python experiments/overflow.py         # default context: forgets your name
uv run --env-file .env python experiments/overflow.py 16384   # a bigger num_ctx: remembers
uv run --env-file .env python experiments/overflow.py managed # 4096 + our budget + a fact
```

### Part 3: ReAct (tools through text)

```bash
uv run --env-file .env python experiments/react_runs.py 10    # strict vs tolerant parser, 10 runs each
```

### Part 4: Native tool calling and the loop

```bash
uv run --env-file .env python experiments/tool_calling_runs.py 10
```

### Part 5: Tool design and injection

```bash
uv run --env-file .env python experiments/tool_names.py 2     # good vs vague tool name, 2 runs per question
uv run --env-file .env python experiments/injection.py 10     # a planted note, with and without mitigation
```

### Part 6: Robustness

```bash
uv run --env-file .env python experiments/failures.py         # 4 failure scenarios: predict each stop_reason
```

### Part 7: Tracing

```bash
uv run --env-file .env python experiments/trace_runs.py            # 5 tasks, metadata-only traces
uv run --env-file .env python experiments/trace_runs.py --content  # also prompts, results, answers (local only)
uv run python experiments/show_trace.py                            # one line per run
uv run python experiments/show_trace.py traces/<run_id>.jsonl      # one run as a timeline
```

### Part 8: Evals

```bash
uv run --env-file .env python evals/run.py                  # 10 tasks x 5 runs, the manual agent
uv run --env-file .env python evals/run.py 5 --think        # the same, with thinking on
uv run --env-file .env python evals/run.py 3                # a quicker run: k=3
```

The tasks and their graders are in [evals/tasks.json](evals/tasks.json).

### Step 6: The same agent in LangGraph

```bash
uv run --env-file .env python evals/run.py 5 --agent=langgraph
```

### Step 7: MCP (a tool over HTTP, with auth)

Two terminals. **Terminal 1**, the server (leave it running; Ctrl+C to stop):

```bash
uv run --env-file .env python -m agent_from_scratch.mcp_tools.server
```

**Terminal 2**, the eval with `search_notes` served over MCP:

```bash
uv run --env-file .env python evals/run.py 5 --mcp
```

### The memory map PDF and the diagrams

Every diagram has one source, `docs/diagrams/*.excalidraw` (open it at excalidraw.com, or edit
the JSON). After changing one, rebuild both outputs:

```bash
uv run python scripts/render_diagram.py docs/diagrams/<name>.excalidraw   # its PNG, for GUIDE.md
uv run python scripts/make_memory_map.py                                  # docs/part-summaries.pdf
```

## 3. Investigate

### An eval run

`evals/run.py` ends with every **failed run**: its reasons, and the path of its trace. Start there.

```bash
uv run python experiments/show_trace.py traces/evals/<dir>/<task>-<run>.jsonl   # its timeline
```

Each line of a trace is one JSON object, so `jq` answers most questions directly
(`D=traces/evals/<dir>`):

```bash
jq -c 'select(.type=="grade" and .passed==false) | {run_id, outcome, trajectory}' $D/*.jsonl  # every failure and why
jq -c 'select(.type=="tool_call") | {run_id, name, args, ok}' $D/*.jsonl                      # every tool call
jq -c 'select(.type=="tool_call" and .ok==false) | {run_id, name, error}' $D/*.jsonl          # failed tool calls
jq -c 'select(.type=="run_end") | {run_id, stop_reason, turns, in_tokens, ms}' $D/*.jsonl     # cost and time per run
jq -s 'map(select(.type=="run_end")) | sort_by(-.ms) | .[0] | {run_id, ms}' $D/*.jsonl        # the slowest run
```

What to look for, in order:
1. **The grade's reasons:** outcome (wrong answer) or trajectory (wrong path)?
2. **The tool calls:** the right tool? Sensible arguments? Did one fail?
3. **The result size:** a tool that returned nothing useful (`result_chars` near 0) explains a
   wrong answer that isn't the model's fault.
4. **If the trace can't tell** (it's metadata only, so there's no answer text), re-run that one
   question with content on: `experiments/trace_runs.py --content`.

Then categorize the failures, fix the biggest category, and **re-run the whole eval**: a fix can
break another task.

### Ollama

```bash
ollama ps                                   # the loaded model, GPU vs CPU, context size
ollama list                                 # the installed models
journalctl -u ollama -f                     # the server's log, live
```

A first request that takes 10-20 s is a **cold start**: the model is loading into the GPU. Ollama
unloads it after about 5 minutes idle.

### The MCP server

- Its terminal shows every request (`POST /mcp`), and the 401s.
- Check the auth by hand:

```bash
curl -s -o /dev/null -w '%{http_code}\n' -X POST http://127.0.0.1:8765/mcp \
  -H 'Accept: application/json, text/event-stream' -H 'Content-Type: application/json' -d '{}'
# 401: no token. That's correct
```

### Common errors

| Error | Cause | Fix |
|---|---|---|
| `MissingSettingError: OLLAMA_URL ...` | `.env` not loaded, or missing the key | add `--env-file .env`; check `.env` |
| `LLMError: cannot reach ... (is Ollama running?)` | Ollama is down | `systemctl start ollama` or `ollama serve` |
| `LLMError: ... 404: model ... not found` | the model isn't pulled | `ollama pull qwen3.5:9b` |
| `LLMError: no answer ... within 120s` | a slow or cold model | try again; raise `LLM_TIMEOUT_SECONDS` |
| `McpConnectionError: cannot connect to MCP ...` | the server is down, wrong URL, or the token was refused | start the server; check `MCP_URL`, `MCP_TOKEN` |
| `MCP_TOKEN must be at least 32 characters` | the token is too short | generate one (see Setup) |
| `MissingFontError` (memory map) | the fonts aren't installed | `sudo apt install fonts-dejavu-core fonts-liberation` |

### Tests

```bash
uv run pytest -q                            # everything
uv run pytest -q tests/test_loop.py         # one file
uv run pytest -q -k "loop_detected"         # tests whose name matches
uv run pytest --cov --cov-report=term-missing   # which lines no test covers
```
