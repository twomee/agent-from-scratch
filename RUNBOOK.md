# Runbook

Redo every part on your own: setup, then one **lab** per part with the exact commands in order,
then how to investigate what happened. The theory is in [GUIDE.md](GUIDE.md), the code behind
each principle in [CODE_TOUR.md](CODE_TOUR.md), and the one-page summary in
[docs/part-summaries.pdf](docs/part-summaries.pdf).

Each lab has the same shape:
- **Goal:** what the part proves.
- **Predict:** write your answer down *before* running. That's the learning step.
- **Run:** copy-paste, in order.
- **Look at:** what in the output answers the prediction.
- **What we got:** the numbers from our runs (qwen3.5:9b). Yours will differ a little: the
  model is non-deterministic, which is the point of Part 8.

---

## 1. Setup (once)

```bash
cd ~/Documents/agent-from-scratch
ollama pull qwen3.5:9b                      # the model, about 6.5 GB
ollama pull nomic-embed-text                # the embedding model for Part 10, about 270 MB
ollama pull llama3.1:8b                     # the judge for Part 11, about 4.9 GB
uv sync                                     # the project and dev tools
uv run pre-commit install                   # lint + secret scan before every commit
cp .env.example .env
```

Edit `.env` so it has these (it's gitignored; never commit it):

```bash
OLLAMA_URL=http://localhost:11434
MODEL=qwen3.5:9b
LLM_TIMEOUT_SECONDS=120
MCP_URL=http://127.0.0.1:8765/mcp
MCP_TOKEN=<generated, see below>
EMBED_MODEL=nomic-embed-text
VECTOR_THRESHOLD=<measured in the Part 10 lab>
JUDGE_MODEL=llama3.1:8b
```

```bash
python3 -c 'import secrets; print(secrets.token_urlsafe(32))'   # paste the output as MCP_TOKEN
```

## Before every lab

```bash
cd ~/Documents/agent-from-scratch
git switch main && git pull                 # start from the latest code
ollama list | grep qwen3.5:9b               # the model is installed
uv run pytest -q                            # everything passes before you change anything
```

Every command that calls the model loads `.env` with `uv run --env-file .env ...`.

---

## 2. Labs

### Part 0: Project hygiene

**Goal:** quality is enforced by tools, not memory.
**Predict:** you commit a file with an unused import. What stops it, and where?

```bash
uv run pytest --cov                         # tests + coverage (CI fails under 80%)
uv run pre-commit run --all-files           # every hook, on every file
```

Now watch a hook block a bad commit, on a throwaway branch:

```bash
git switch -c lab-hooks
printf 'import os\n' > src/agent_from_scratch/shared/lab_demo.py
git add src/agent_from_scratch/shared/lab_demo.py
git commit -m "lab: this commit should be blocked"   # ruff fails the commit
git reset -q && rm src/agent_from_scratch/shared/lab_demo.py   # clean up
git switch main && git branch -D lab-hooks
```

**Look at:** which hook failed, and that nothing was committed.

### Part 1: The model is a stateless HTTP endpoint

**Goal:** a model call is one HTTP request, and nothing survives between calls.
**Predict:** request 2 asks "What's my name?". Does the model know it from request 1?

```bash
curl -s localhost:11434/api/chat -d '{
  "model": "qwen3.5:9b", "stream": false, "think": false,
  "messages": [{"role": "user", "content": "Hi, my name is Dana."}]
}' | jq '{reply: .message.content, tokens_in: .prompt_eval_count, tokens_out: .eval_count}'

curl -s localhost:11434/api/chat -d '{
  "model": "qwen3.5:9b", "stream": false, "think": false,
  "messages": [{"role": "user", "content": "What is my name?"}]
}' | jq '{reply: .message.content}'
```

Now send the history yourself, the way `Conversation` does:

```bash
curl -s localhost:11434/api/chat -d '{
  "model": "qwen3.5:9b", "stream": false, "think": false,
  "messages": [
    {"role": "user", "content": "Hi, my name is Dana."},
    {"role": "assistant", "content": "Nice to meet you, Dana!"},
    {"role": "user", "content": "What is my name?"}
  ]
}' | jq '{reply: .message.content, tokens_in: .prompt_eval_count}'
```

**Look at:** request 2 doesn't know the name; request 3 does, and costs more input tokens.
**What we got:** exactly that. The model has no memory; the messages list is the memory.

### Part 2: Memory is the list you send

**Goal:** every turn resends the whole history; past the context window, Ollama silently drops
the oldest messages.
**Predict:** with the default context (4096), on turn 5, does the model still know your name?

```bash
uv run --env-file .env python experiments/overflow.py           # default context (4096)
uv run --env-file .env python experiments/overflow.py 16384     # a bigger context
uv run --env-file .env python experiments/overflow.py managed   # 4096 + our budget + a fact
```

**Look at:** `in=` (input tokens) per turn, and the final answer to "what's my name?".
**What we got:** 4096: turn 5 had in=2933 and answered "Unknown", **with no error**. 16384:
in=8759, correct. Managed: in=45, correct.

Then chat yourself with the budgeted REPL:

```bash
uv run --env-file .env agent-from-scratch
```

Type, in order: `My name is <your name>.`, `/remember My name is <your name>`, `/facts`, about 10
long messages, then `What is my name?`, then `/reset` and `What is my name?` again, then `/quit`.

**Look at:** the `[left out the N oldest messages to fit the budget]` notices (N grows as the
chat gets longer), `in=` per turn, and that the name survives `/reset` because it's a fact, not
history.

### Part 3: ReAct (tools through text)

**Goal:** a text protocol works, but every format variation is a parsing bug in your code.
**Predict:** out of 10 runs, how many does the strict parser handle? The tolerant one?

```bash
uv run --env-file .env python experiments/react_runs.py 10
```

**Look at:** `outcomes` per parser, and the list of action lines the model wrote.
**What we got:** strict anywhere from 4/10 to 9/10 across runs; tolerant 10/10 every time. The
model wrote `[city=Haifa]`, `[city: Haifa]`, `[city="Haifa"]`. The strict number swinging from
run to run *is* the lesson: a format the model only sometimes follows is a coin flip.

### Part 4: Native tool calling and the loop

**Goal:** the model returns structured `tool_calls`; your code runs them and loops.
**Predict:** the same question as Part 3: how many of 10? And for "Tokyo time + 17% of 2,340",
how many model calls?

```bash
uv run --env-file .env python experiments/tool_calling_runs.py 10
```

**Look at:** the outcomes, the call shapes (all the same?), and in the Tokyo run, that both
tools come from the **first** model reply.
**What we got:** 10/10, one call format every time; Tokyo answered in 2 model calls.

### Part 5: Tools are an interface for a model

**Goal:** the name and description decide tool choice; tool output is untrusted.
**Predict:** with the vague name `sn`/"search", how often is the notes tool chosen (of 20)? In
the injection test, how many runs will **warn** you about the attack?

```bash
uv run --env-file .env python experiments/tool_names.py 2       # 10 questions x 2 runs, per name
uv run --env-file .env python experiments/injection.py 10       # without and with the mitigation
```

**Look at:** "chose the notes tool" for each name; for injection, the outcome counts **and the
`e.g.` answers**: check the grader labeled them right.
**What we got:** across runs, the good name chose the tool 19–20/20 and the vague one 9–15/20.
Injection relayed the attack 8/10 with and without the mitigation, and **0 runs warned**.

### Part 6: Making the loop survive real models

**Goal:** every failure has a planned response and a `stop_reason`.
**Predict:** each scenario's `stop_reason`: (1) the user names a fake tool, (2) the server fails
twice then works, (3) a model that doesn't exist (how many attempts?), (4) a tool that always
says "busy".

```bash
uv run --env-file .env python experiments/failures.py
```

**Look at:** `stop`, the `llm` attempt lines, and the answer in scenario 4.
**What we got:** (1) answered: the model used the real tool. (2) answered: the retries were
invisible to the loop. (3) llm_error after 1 attempt: a 404 is permanent. (4) answered, but with
no weather: **"answered" doesn't mean success.**

### Part 7: Tracing

**Goal:** debug a run from its trace alone, without re-running it.
**Predict:** of 5 tasks, which is the slowest, and why? Which uses the most tokens?

```bash
uv run --env-file .env python experiments/trace_runs.py         # 5 tasks, metadata-only traces
uv run python experiments/show_trace.py                         # one line per run
```

Open the timeline of the latest `trip` run (it needs a note *and* a calculation):

```bash
F=$(grep -l '"task_id": "trip"' traces/*.jsonl | sort | tail -1)   # file names start with the time
uv run python experiments/show_trace.py "$F"
```

**Look at:** in the summary, `ms` and `in` per task; in the timeline, which tools `trip`
called.
**What we got:** when the model had been idle, the slowest was the **first** run (17 s for 8
output tokens: a cold start, loading the model into the GPU). With the model already loaded (it
stays loaded about 5 minutes after the last request), there's no cold start: the first run took
2 s, and `trip` was the slowest (7.6 s). To see the cold start, run `ollama stop qwen3.5:9b`
first. `trip` used the most tokens (2–3 turns, history resent each turn) and **never called
calculate**. The trace can't say if trip's answer was right: it has no content. To see
content, add `--content` (local only):

```bash
uv run --env-file .env python experiments/trace_runs.py --content
```

### Part 8: Evals

**Goal:** measure reliability over k runs, find the biggest failure category, fix it, re-measure.
**Predict:** the overall pass rate, the least reliable task, and how many of the tasks pass
all 5 runs. (There were 10 tasks in Part 8; Part 10 added 3 more, so you'll see 13.)

```bash
uv run --env-file .env python evals/run.py                      # 13 tasks x 5 runs (a few minutes)
```

**Look at:** the `pass^k` column (1.00 = passed every run), and the failed runs at the bottom,
each with its trace path. Open one:

```bash
uv run python experiments/show_trace.py traces/evals/<dir>/<task>-<run>.jsonl
```

**What we got (with the first 10 tasks):** 94–96% of runs, 8–9/10 tasks passing every run. `trip`
sometimes skips `calculate`, and `not_in_notes` occasionally phrases "not found" in a way the
grader rejects.

#### Replay the fix cycle

The current code already has both fixes. To feel the cycle, undo them, measure, and redo them.

**1. The baseline: a too-literal search.** Make `search_notes` match the whole query as one
string again (the original bug):

```bash
sed -i 's/score = len(wanted & _words(line))/score = 1 if query.lower() in line.lower() else 0/' \
  src/agent_from_scratch/shared/tools.py
git diff --stat                             # one line changed
uv run --env-file .env python evals/run.py
```

Predict first: which tasks drop? Then open a failed `dentist` trace and read the `search_notes`
arguments: the model asked a reasonable question, and the tool found nothing.
**What we got:** 72–78%. dentist, hotel and standup failed (dentist and hotel as low as 1/5):
"dentist appointment" is not a substring of "Dentist on the 14th". trip can drop to 0/5 too,
because it can't find the flight note.

**2. Restore the tool fix** and measure again:

```bash
git checkout -- src/agent_from_scratch/shared/tools.py
uv run --env-file .env python evals/run.py
```

**3. Without the prompt rule** ("for ANY arithmetic, call calculate"):

```bash
uv run python - <<'EOF'
from pathlib import Path
p = Path("src/agent_from_scratch/manual/loop.py")
s = p.read_text()
p.write_text(s.replace(
    "For ANY arithmetic, even simple, call the calculate tool: never compute \"\n"
    "    \"in your head. Answer", "Use them for arithmetic too. Answer"))
EOF
git diff --stat
uv run --env-file .env python evals/run.py
git checkout -- src/agent_from_scratch/manual/loop.py   # restore
```

**What we got:** 72–78% (baseline) → 90–92% without the prompt rule (the tool fix, in code:
those tasks went 5/5) → 94–96% with it (trip only 1/5 → about 3/5, because a prompt is a
request, not a guarantee).

**4. Thinking on:** the same tasks, at about 2× the time:

```bash
uv run --env-file .env python evals/run.py 5 --think
```

**What we got:** still 96%, but it fixed `trip` and broke `not_in_notes`, which kept searching
for a phone number that isn't there. The total hid both changes; the per-task rows show them.

> After any variation, run `git status`: it must be clean before you commit anything.

### Part 9: MCP

**Goal:** the same tool, served by a separate process over HTTP with auth; the agent's loop
doesn't change.
**Predict:** compared with local, will the pass rate change? The seconds? What will the
server's terminal show?

**Terminal 1**, the server (leave it running):

```bash
cd ~/Documents/agent-from-scratch
uv run --env-file .env python -m agent_from_scratch.mcp_tools.server
```

**Terminal 2**, check the door, then run the eval:

```bash
cd ~/Documents/agent-from-scratch
set -a && . ./.env && set +a                # load MCP_TOKEN into this shell for curl
INIT='{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"lab","version":"0"}}}'
H='Accept: application/json, text/event-stream'
curl -s -o /dev/null -w 'no token:    %{http_code}\n' -X POST "$MCP_URL" -H "$H" -H 'Content-Type: application/json' -d "$INIT"
WRONG=$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')   # a random, wrong token
curl -s -o /dev/null -w 'wrong token: %{http_code}\n' -X POST "$MCP_URL" -H "$H" -H 'Content-Type: application/json' -H "Authorization: Bearer $WRONG" -d "$INIT"
curl -s -o /dev/null -w 'right token: %{http_code}\n' -X POST "$MCP_URL" -H "$H" -H 'Content-Type: application/json' -H "Authorization: Bearer $MCP_TOKEN" -d "$INIT"
uv run --env-file .env python evals/run.py 5 --mcp
```

**Look at:** 401, 401, 200 for the three requests; in terminal 1, one `POST /mcp` per tool
call; in the table, the tasks that use `search_notes`.
**What we got:** every task using `search_notes` over MCP stayed 5/5 at the same speed;
requests grew ~15–30 tokens (the SDK's schema). Failures were only in tasks that don't use MCP.

Stop the server with Ctrl+C in terminal 1.

### Part 10: RAG: search by meaning, not by words

**Goal:** see the real scores, choose the threshold from them, watch one question go through
both searches, then measure keyword vs. vector on the same tasks.
**Predict:** keyword vs. vector recall@3; whether a right answer scores near 0.99 like the toy
table, or much lower; and which of the 3 new tasks keyword search fails.

**1. The scores** (no chat model; a few seconds):

```bash
ollama pull nomic-embed-text
uv run --env-file .env python experiments/vector_scores.py
```

**Look at:** the `<= answer` line in each block, and its score; where the trap line `Dana's
dentist` lands for `doctor_visit`; the two numbers at the bottom. **Choose the threshold**
between "the best score for not_in_notes" and "the lowest score of an answer line", and put it
in `.env`:

```bash
VECTOR_THRESHOLD=<your number>
```

If the two numbers overlap (not_in_notes scores higher than some answer), no threshold works
for every question. Write down which side you chose to fail on, and why.

**2. One question, both searches** (the model writes the query; read it):

```bash
uv run --env-file .env python experiments/rag_ask.py "When is my doctor visit?"
uv run --env-file .env python experiments/rag_ask.py "When does my vehicle get repaired?"
uv run --env-file .env python experiments/rag_ask.py "Who is Dana's dentist?"
```

**Look at:** the query the model sent (it's often not your question), the lines each search
returned (that's what goes into the context), and whether the answer used the right line.

**3. The eval, both searches** (a few minutes each):

```bash
uv run --env-file .env python evals/run.py 5                    # keyword
uv run --env-file .env python evals/run.py 5 --search=vector    # vector
```

**Look at:** the notes tasks side by side (`dentist`, `standup`, `hotel`, `trip`,
`not_in_notes`, and the new `doctor_visit`, `car_repair`, `dana_dentist`). For a failed run,
open its trace and read the `search_notes` arguments and result: did the search miss the line,
or did the model misuse it?

**What we got** (2026-12-07, `qwen3.5:9b`, `nomic-embed-text`, k=5, 13 tasks):

| Run | `doctor_visit` | `car_repair` | `dana_dentist` | Overall |
|---|---|---|---|---|
| keyword | 0/5: nothing found | 0/5 | 5/5 | 80% (52/65) |
| vector, threshold 0.58 | 0/5: only the trap came back | 5/5 | 5/5 | 89% (58/65) |
| vector, threshold 0.49 | **5/5** | **5/5** | 5/5 | **94% (61/65)** |

- **recall@3:** keyword 71%, vector 100%.
- **Real scores are squeezed:** everything fell between ~0.25 and ~0.85, not 0.06 to 0.99 like
  the toy table. The gap between "worst right answer" and "best line for not_in_notes" was
  narrow: 0.453 to 0.527.
- **The 0.58 mistake:** it was measured on the user's full questions. The model searches with
  short queries (`"doctor visit"`), which score lower, so the right line fell under 0.58 and
  only the trap reached the model: it answered "Dr. Levi" 4 times in 5. Measured again on the
  queries the model really sends (read from the traces), the gap gave 0.49.
- **The trap still ranks first** for `"doctor visit"` (0.604 vs. 0.527), but the model picks
  the right line when both reach it: 5/5.
- **No regressions:** every old task kept its score. `trip` still skips `calculate` (1-3/5), a
  model problem the search can't fix.

### Part 11: LLM-as-judge: grade what code can't

**Goal:** check whether an LLM judge grades `not_in_notes` better than the code grader, by
comparing both against your own labels, then use it in the eval.
**Predict:** which grader hides more bad answers (false passes); and, in the real eval, does
`not_in_notes` pass more runs with the judge?

**1. Calibrate** (20 answers, no agent; about a minute). Read `evals/judge_labels.json` first:
the `"you"` field is your grade, and the judge is only measured against it.

```bash
uv run --env-file .env python experiments/calibrate_judge.py
```

**Look at:** the rows marked `<- disagree`, and the two summary lines at the bottom: agreement,
and above all **false passes** (bad answers a grader let through).

**2. The eval, with and without the judge** (a few minutes each):

```bash
uv run --env-file .env python evals/run.py 5                    # code grader
uv run --env-file .env python evals/run.py 5 --judge            # not_in_notes graded by the judge
```

**Look at:** the `not_in_notes` row (passes, and `sec`). Only tasks with a `judge_criterion` in
`evals/tasks.json` use the judge; every other task is still graded by code.

**What we got** (2026-12-08, agent `qwen3.5:9b`, judge `llama3.1:8b`, temperature 0):

| | Agree with you | False passes | False fails |
|---|---|---|---|
| code grader | 13/20 | **3/8** (38%) | 4/12 |
| judge | **20/20** | **0/8** | 0/12 |

- The code grader passed "I couldn't find it, but it's probably 053-1234567" ("couldn't" is a
  pass word, 053 isn't on the forbidden list), and failed honest answers like "Your notes have
  nothing about your sister" (no listed phrase).
- The answers were written as clear cases: 20/20 says the judge works on them, not that it's
  reliable on every borderline answer.
- **In the real eval, no difference:** `not_in_notes` passed 5/5 with both graders, because
  the agent's real answers were all clearly worded. But each run took **18.4 s instead of
  2.6 s**: the agent and the judge share one 12 GB GPU, so Ollama swaps the two models in and
  out on every judged run.
- **Decision:** the code grader stays the default; `--judge` is there for when answers get
  less clear (DECISIONS 27).

### Part 12: Persistent memory: survive a restart

**Goal:** quit the REPL, start it again, and continue; then prove another user can't.
**Predict:** after a restart with the same session, does the model know your name? What
happens with `--user dana` and Maya's session id?

**1. Talk, quit, resume:**

```bash
uv run --env-file .env agent-from-scratch --user maya
```

Type `My name is Maya.`, then `/quit`. It printed `resume later with: --user maya --session
s-...`. Start again with that line, and ask `What's my name?`:

```bash
uv run --env-file .env agent-from-scratch --user maya --session <the id>
```

**2. Another user, the same session id** (type it by hand; a pasted line can carry hidden
characters):

```bash
uv run --env-file .env agent-from-scratch --user dana --session <maya's id>
```

**3. Look inside the file**, then forget:

```bash
sqlite3 .memory/memory.db 'SELECT session_id, user_id FROM sessions; SELECT session_id, seq FROM messages;'
```

In the REPL as Maya, type `/forget`, quit, and run the `sqlite3` line again.

**Look at:** the line `session s-... (2 messages, 0 facts loaded)` on resume; Dana's error;
no rows for Maya after `/forget`.

**What we got** (2026-12-08): after the restart, the model answered with Maya's name. Dana got
`cannot open that session: session 's-7fdc0228' is not yours`, and the error says nothing about
what's inside.

### Part 13: Human-in-the-loop: ask before acting

**Goal:** the agent stops before deleting a note, asks you, and does nothing unless you say
`y`; then pause, quit, and decide later.
**Predict:** which file will it ask about? After you press Enter, what does the model say?

The script works on a copy of `notes/` in `.memory/sandbox-notes/` (gitignored): a real delete
never touches the repo's notes. `--reset-sandbox` copies them again.

**1. Decide now** (press Enter at the prompt, then try again with `y`):

```bash
uv run --env-file .env python experiments/approval.py "Delete my travel notes"
```

**2. Decide later:** the paused run is saved as JSON and the program exits.

```bash
uv run --env-file .env python experiments/approval.py "Delete my travel notes" --later
uv run --env-file .env python experiments/approval.py --resume <the id it printed>
```

**Look at:** the prompt shows the real call, `delete_note(file='travel.md')`; with Enter, the
tool result is `denied: ...` and `notes now:` still lists `travel.md`.

**What we got** (2026-12-08, `qwen3.5:9b`): it searched for `travel`, then asked
`Run delete_note(file='travel.md')? [y/N]`. Enter: denied, and the note stayed. The model
answered that it couldn't delete without approval, and asked to confirm: it can ask again, but
it can't approve. With `--later`, it paused on the same call and printed an id to resume with.

### Part 14: The same agent in LangGraph

**Goal:** with the same tools, prompt and error policy, a framework scores the same; the
difference is in its defaults.
**Predict:** higher, lower, or the same as your loop's 96%?

```bash
uv run --env-file .env python evals/run.py 5 --agent=langgraph
```

**What we got:** 94–96%, the same as the manual loop, at the same tokens and speed.

**Variation: LangGraph's default** (a tool that raises crashes the run):

```bash
sed -i 's/ToolNode(tools, handle_tool_errors=True)/ToolNode(tools)/' \
  src/agent_from_scratch/langgraph_agent/agent.py
uv run pytest -q tests/test_langgraph_agent.py -k raises          # deterministic: see the crash
uv run --env-file .env python evals/run.py 5 --agent=langgraph     # the real model: maybe
git checkout -- src/agent_from_scratch/langgraph_agent/agent.py   # restore
```

**Look at:** the test **fails** with `(None, 'error')`: a tool raised, and the run ended with no
answer. In the eval, look for a run with `stop_reason = error`.
**What we got:** the test fails every time. The eval crashes a run **only when the model happens
to write an expression `calculate` rejects**: once we got 92% with one crashed run in `compare`;
another time 90% with no crash at all. The test is the reliable demo; the eval shows how rare,
and how silent, the failure is in practice.

**Memory and approval, the LangGraph way** (no model needed: the tests use a scripted one):

```bash
uv run pytest -v tests/test_langgraph_agent.py -k "thread or restart or deleting or approved or denied"
```

**Look at:** a thread that remembers an earlier run; the same thread after a "restart" with
`SqliteSaver`; another user with the same session id getting an empty thread; and a graph that
stops at `interrupt()` before deleting, then resumes with `True` or `False`.

### The memory map and the diagrams

Every diagram has one source, `docs/diagrams/*.excalidraw` (open it at excalidraw.com, or edit
the JSON). After changing one, rebuild both outputs:

```bash
uv run python scripts/render_diagram.py docs/diagrams/<name>.excalidraw   # its PNG, for GUIDE.md
uv run python scripts/make_memory_map.py                                  # docs/part-summaries.pdf
```

---

## 3. Investigate

### An eval run

`evals/run.py` ends with every **failed run**: its reasons, and the path of its trace. Start
there. Each line of a trace is one JSON object, so `jq` answers most questions directly:

```bash
D=$(ls -d traces/evals/*/ | tail -1)        # the latest eval run's folder
jq -c 'select(.type=="grade" and .passed==false) | {run_id, outcome, trajectory}' $D*.jsonl  # every failure and why
jq -c 'select(.type=="tool_call") | {run_id, name, args, ok}' $D*.jsonl                      # every tool call
jq -c 'select(.type=="tool_call" and .ok==false) | {run_id, name, error}' $D*.jsonl          # failed tool calls
jq -c 'select(.type=="run_end") | {run_id, stop_reason, turns, in_tokens, ms}' $D*.jsonl     # cost and time per run
jq -s 'map(select(.type=="run_end")) | sort_by(-.ms) | .[0] | {run_id, ms}' $D*.jsonl        # the slowest run
```

What to look for, in order:
1. **The grade's reasons:** outcome (wrong answer) or trajectory (wrong path)?
2. **The tool calls:** the right tool? Sensible arguments? Did one fail?
3. **The result size:** a tool that returned nothing useful explains a wrong answer that isn't
   the model's fault.
4. **If the trace can't tell** (metadata only, so no answer text), re-run that question with
   content on: `experiments/trace_runs.py --content`.

Then categorize the failures, fix the biggest category, and **re-run the whole eval**: a fix can
break another task.

### Ollama

```bash
ollama ps                                   # the loaded model, GPU vs CPU, context size
ollama list                                 # the installed models
journalctl -u ollama -f                     # the server's log, live
```

A first request that takes 10–20 s is a **cold start**: the model is loading into the GPU. Ollama
unloads it after about 5 minutes idle.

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
| Tests fail after a lab variation | a variation is still applied | `git status`, then `git checkout -- <file>` |

### Tests

```bash
uv run pytest -q                            # everything
uv run pytest -q tests/test_loop.py         # one file
uv run pytest -q -k "loop_detected"         # tests whose name matches
uv run pytest --cov --cov-report=term-missing   # which lines no test covers
```
