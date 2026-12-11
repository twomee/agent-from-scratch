# Code tour

The principle of each part, shown in the real code. Each section links to the exact lines, then
shows an excerpt (`...` marks skipped lines). A test (`tests/test_docs_links.py`) checks that
every excerpt still matches its file, so this tour can't silently go stale.

Read it with [GUIDE.md](GUIDE.md) (the why) and [RUNBOOK.md](RUNBOOK.md) (how to run it).

---

## Part 0: Project hygiene

**Principle:** fail fast on missing identities; default only the knobs.

[`src/agent_from_scratch/manual/llm.py#L36-L62`](src/agent_from_scratch/manual/llm.py#L36-L62)

```python
    def from_env(cls, model_variable: str = "MODEL") -> "LLMSettings":
...
        return cls(
            base_url=_require("OLLAMA_URL").rstrip("/"),
            model=_require(model_variable),
            timeout_seconds=_timeout(),
        )
...
# Defaults for knobs, never for identities: there is no correct default for which server or
# which model to talk to (a wrong guess fails silently), but 120 s suits almost every setup.
DEFAULT_TIMEOUT_SECONDS = 120.0
...
def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise MissingSettingError(f"{name} environment variable is not set")
    return value
```

**Why it matters:** a missing `MODEL` stops the program at startup with its name in the error.
A default model would run, against the wrong model, with no error at all.
**Break it:** give `MODEL` a default, then misspell it in `.env`. Nothing tells you.

---

## Part 1: The model is a stateless HTTP endpoint

**Principle:** one POST, the whole message list in, one message out; every failure becomes one
typed error.

[`src/agent_from_scratch/manual/llm.py#L117-L155`](src/agent_from_scratch/manual/llm.py#L117-L155)

```python
    body: dict = {"model": settings.model, "messages": messages, "stream": False, "think": think}
...
    url = f"{settings.base_url}/api/chat"
...
    try:
        response = http.post(url, json=body, timeout=settings.timeout_seconds)
    except httpx.TimeoutException as error:
        raise LLMError(
            f"no answer from {url} within {settings.timeout_seconds}s", retryable=True
        ) from error
    except httpx.TransportError as error:  # connection refused, DNS, reset...
        raise LLMError(
            f"cannot reach {url} (is Ollama running?): {error}", retryable=True
        ) from error
...
    if response.is_error:
...
        raise LLMError(
            f"{url} returned {status}: {_error_text(response)}",
...
    if not isinstance(data, dict) or not isinstance(data.get("message"), dict):
        raise LLMError(f"{url} returned JSON without a 'message' object")
```

**Why it matters:** `messages` is the *whole* conversation: nothing is remembered on the server.
And the callers handle exactly one error type, whose message never contains the prompt (it can
hold personal data).
**Break it:** send only the latest message. The model forgets everything before it.

---

## Part 2: Memory is the list you send

**Principle:** your code owns the budget: drop the oldest whole turns, keep facts, never start
with an orphaned reply.

[`src/agent_from_scratch/manual/conversation.py#L123-L143`](src/agent_from_scratch/manual/conversation.py#L123-L143)

```python
    def _request(self) -> tuple[list[dict], int]:
        """What we send: system prompt + facts (always), then as many recent turns as fit."""
        fixed = self._fixed_messages()
...
        room = self._budget - estimate_tokens(fixed)
        kept: list[dict] = []
...
        for message in reversed(self.history):
            cost = estimate_tokens([message])
            if kept and cost > room:
                break
            kept.insert(0, message)
            room -= cost
...
        while len(kept) > 1 and kept[0]["role"] != "user":
            kept.pop(0)
        return fixed + kept, len(self.history) - len(kept)
```

**Why it matters:** `fixed` (system prompt + facts) is reserved first, so facts are never
dropped. Walking back from the newest keeps the most recent turns. Left to Ollama, the oldest
tokens are cut silently: in our run, the user's name, with no error.
**Break it:** remove the `while` loop. The window can start with an answer whose question is gone.

---

## Part 3: ReAct (tools through text)

**Principle:** stop the model before it writes the tool's result; your code parses the text and
writes the observation.

[`src/agent_from_scratch/manual/react.py#L33`](src/agent_from_scratch/manual/react.py#L33) and
[`#L84-L103`](src/agent_from_scratch/manual/react.py#L84-L103)

```python
STOP = ["Observation:"]  # the model must not write the tool's result itself
```

```python
        text = chat(messages, stop=STOP)["message"].get("content", "")
...
        parsed = parse_action(text, tolerant)
        if parsed is None:
            return ReactResult(None, "unparsable", step, actions)
...
        # OUR code runs the tool. The model only asked for it, in text.
        observation = tools[name](argument)
        messages.append({"role": "user", "content": f"Observation: {observation}"})
```

**Why it matters:** the model only predicts text. Without `stop`, it writes its own
"Observation: 24°C" and a final answer: a made-up result that looks like success.
**Break it:** remove `stop=STOP`. Runs "succeed" without ever running the tool.

---

## Part 4: Native tool calling and the loop

**Principle:** the model asks; your code appends the request, runs every call, appends each
result, and calls the model again.

[`src/agent_from_scratch/manual/loop.py#L190-L199`](src/agent_from_scratch/manual/loop.py#L190-L199)

```python
        # The model's own request goes into the history BEFORE the results: the model is
        # stateless, and a result with no call in front of it answers a question nobody asked.
        messages.append(message)

        calls = message.get("tool_calls") or []
        if not calls:  # the model chose to answer
            result.answer = message.get("content", "")
...
        if stop := _run_calls(calls, result, tools, tracer, turn, guards, decision=None):
```

[`src/agent_from_scratch/manual/loop.py#L218-L256`](src/agent_from_scratch/manual/loop.py#L218-L256)

```python
    for index, call in enumerate(calls):
...
            text, failed = run_tool(tool, name, arguments)  # OUR code runs it
...
        result.messages.append({"role": "tool", "tool_name": name, "content": text})
```

**Why it matters:** this is the whole agent. The `if not calls` line is where the *model*
decides to stop (that's what makes it an agent, not a workflow), and the `for` loop handles
parallel calls.
**Break it:** append the results before `messages.append(message)`. The model sees answers to a
question it never asked.

---

## Part 5: Tools are an interface for a model

**Principle:** a tool error becomes a short result the model can act on; tool output is
untrusted text.

[`src/agent_from_scratch/manual/loop.py#L51-L66`](src/agent_from_scratch/manual/loop.py#L51-L66)

```python
def run_tool(tool: Tool, name: str, arguments: dict) -> tuple[str, bool]:
...
    try:
        result = tool.fn(**arguments)
    except Exception as error:  # every failure is reported, by design
        message = f"error: {name} failed with {type(error).__name__}: {error}"
        return message[:MAX_ERROR_CHARS], True
    if len(result) > MAX_RESULT_CHARS:
        result = result[:MAX_RESULT_CHARS] + "\n[output cut: too long]"
    return result, False
```

[`src/agent_from_scratch/manual/guardrails.py#L23-L30`](src/agent_from_scratch/manual/guardrails.py#L23-L30)

```python
def delimit(text: str) -> str:
...
    cleaned = text.replace(OPEN, "").replace(CLOSE, "")
    return f"{OPEN}\n{cleaned}\n{CLOSE}"
```

**Why it matters:** the error is *returned*, not raised, so the loop survives and the model can
retry. `failed=True` keeps it visible to traces and evals, so it isn't swallowed. `delimit`
strips the attacker's own tags **before** wrapping, but it only lowers the odds: real protection
is what the tools are able to do.
**Break it:** let the exception propagate. One bad expression ends the whole run (Part 14 measured
exactly this in LangGraph: 92%).

---

## Part 6: Making the loop survive real models

**Principle:** every failure has one planned response; temporary LLM errors are retried,
permanent ones stop at once.

[`src/agent_from_scratch/manual/loop.py#L235-L248`](src/agent_from_scratch/manual/loop.py#L235-L248)

```python
        guards.seen[_key(name, arguments)] += 1
        if guards.seen[_key(name, arguments)] > MAX_IDENTICAL_CALLS:
            return "loop_detected"
...
        if tool is None:
            guards.unknown += 1
            if guards.unknown > MAX_UNKNOWN_TOOL_CALLS:
                return "unknown_tool"
            text = f"error: there is no tool named {name!r}. Available tools: "
...
        elif problems:
            text = f"error: invalid arguments for {name}: " + "; ".join(problems)
```

[`src/agent_from_scratch/manual/llm.py#L144-L149`](src/agent_from_scratch/manual/llm.py#L144-L149)
and [`src/agent_from_scratch/manual/retry.py#L29-L36`](src/agent_from_scratch/manual/retry.py#L29-L36)

```python
        raise LLMError(
            f"{url} returned {status}: {_error_text(response)}",
            retryable=status == 429 or status >= 500,  # busy or broken now, maybe not later
        )
```

```python
    def call(*args, **kwargs):
        for attempt in range(1, attempts + 1):
            try:
                return llm(*args, **kwargs)
            except LLMError as error:
                if not error.retryable or attempt == attempts:
                    raise
                sleep(base_delay * 2 ** (attempt - 1))  # exponential backoff: 1s, 2s, 4s...
```

**Why it matters:** the error is classified **where it happens** (`chat()` knows the status),
and the retry is a **wrapper**, so the loop never sees a retry. A 404 fails after 1 attempt; a
timeout gets 3.
**Break it:** retry every error. A misspelled model name retries for seconds before failing.

---

## Part 7: Tracing

**Principle:** one JSON line per event, metadata only unless asked; the rule lives in one place.

[`src/agent_from_scratch/shared/trace.py#L62-L69`](src/agent_from_scratch/shared/trace.py#L62-L69)

```python
    def event(self, type: str, *, content: dict | None = None, **fields) -> None:
        self._seq += 1
        record = {"run_id": self.run_id, "seq": self._seq, "ts": self._clock(), "type": type}
        record.update(fields)
        if self._include_content and content:
            record["content"] = content
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
```

**Why it matters:** every caller passes prompts and results as `content=`, and only this method
decides whether they're written. Privacy can't be forgotten by one caller. Opening and closing
the file per event means a crash keeps everything up to the crash.
**Break it:** write `content` always. Every trace now holds the user's notes and questions.

---

## Part 8: Evals

**Principle:** grade with code, outcome and trajectory; reliability is pass^k.

[`src/agent_from_scratch/shared/evals.py#L91-L102`](src/agent_from_scratch/shared/evals.py#L91-L102)

```python
def grade_outcome(task: Task, answer: str | None) -> list[str]:
    """Why the answer fails; an empty list means it passes."""
    if answer is None:
        return ["no answer"]
    text = answer.lower()
    problems = [
        f"missing one of {variants}"
        for variants in task.answer_all_of
        if not any(v.lower() in text for v in variants)
    ]
    problems += [f"contains {bad!r}" for bad in task.answer_none_of if bad.lower() in text]
    return problems
```

[`src/agent_from_scratch/shared/evals.py#L149-L158`](src/agent_from_scratch/shared/evals.py#L149-L158)

```python
def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of k runs passes, estimated from c passes in n runs."""
...
    return 1 - comb(n - c, k) / comb(n, k)
...
def pass_hat_k(n: int, c: int, k: int) -> float:
    """Chance that ALL k runs pass (reliability), estimated from c passes in n runs (τ-bench)."""
    return comb(c, k) / comb(n, k)
```

**Why it matters:** the grader returns **reasons**, not just pass or fail, so a failure tells
you why. Each required fact accepts variants ("09:00", "9 am"); forbidden phrases catch "not on
the 14th". pass^k is the number a customer feels.
**Break it:** require one exact string. Correct answers phrased differently fail.

---

## Part 9: MCP

**Principle:** the tool registry behind a protocol: the server checks the token before anything
runs; only expected errors cross the network.

[`src/agent_from_scratch/mcp_tools/server.py#L52-L59`](src/agent_from_scratch/mcp_tools/server.py#L52-L59)

```python
    async def verify_token(self, token: str) -> AccessToken | None:
        if not secrets.compare_digest(token.encode(), self._expected):
            return None  # the SDK answers 401 before any MCP method runs
...
        return AccessToken(
            token=token, client_id="local-agent", scopes=[SCOPE], resource=self._resource
        )
```

[`src/agent_from_scratch/mcp_tools/client.py#L60-L82`](src/agent_from_scratch/mcp_tools/client.py#L60-L82)

```python
    def tools(self) -> dict[str, Tool]:
        """tools/list, as the registry your loop already takes."""
        listing = self._portal.call(self._client.list_tools)
...
            registry[tool.name] = Tool(partial(self._call, tool.name), schema)
...
    def _call(self, name: str, **arguments) -> str:
        """tools/call. Returns the text, or raises McpToolError when the server says it failed."""
        result = self._portal.call(partial(self._client.call_tool, name, arguments))
...
        if result.is_error:
            raise McpToolError(text)
```

**Why it matters:** `verify_token` runs before any MCP method, so no token means 401; in the
cloud, only this method changes (to a Cognito JWT check). On the client, `tools()` turns
`tools/list` into the same `Tool` registry the loop already takes, so the loop doesn't change.
**Break it:** catch `ValueError` on the server instead of `InvalidQueryError`. A
`UnicodeDecodeError` is a `ValueError`, and its details would cross the network.

---

## Part 10: RAG: search by meaning, not by words

**Principle:** index once, query every time. A vector search always ranks; only a measured
threshold lets it say "no match". RAG plugs into the agent as the same tool.

**Index:** each note line becomes a vector, once, and again only when its file changes.

[`src/agent_from_scratch/shared/vector_search.py#L165-L178`](src/agent_from_scratch/shared/vector_search.py#L165-L178)

```python
    def refresh(self) -> None:
...
        for name, path in present.items():
            mtime_ns = path.stat().st_mtime_ns
            known = self._files.get(name)
            if known is not None and known.mtime_ns == mtime_ns:
                continue
...
            vectors = self._embed([self._document_prefix + ln for ln in lines]) if lines else []
            self._files[name] = _IndexedFile(mtime_ns, lines, vectors)
```

**Query:** embed the question, score every line by cosine, keep the top k above the threshold.

[`src/agent_from_scratch/shared/vector_search.py#L180-L201`](src/agent_from_scratch/shared/vector_search.py#L180-L201)

```python
    def scores(self, query: str) -> list[Hit]:
...
        self.refresh()
        [query_vector] = self._embed([self._query_prefix + query])
        hits = [
            Hit(name, line, cosine(query_vector, vector))
...
        ]
        return sorted(hits, key=lambda hit: hit.score, reverse=True)
...
    def search(self, query: str) -> str:
...
        kept = [hit for hit in self.scores(query) if hit.score >= self._threshold]
        if not kept:
            return f"no notes match {query!r}"
```

**Plug it in:** the same name and schema as the keyword tool. The loop doesn't change.

[`src/agent_from_scratch/shared/vector_search.py#L204-L210`](src/agent_from_scratch/shared/vector_search.py#L204-L210)

```python
def as_search_notes(index: VectorIndex, keyword_tool: Tool) -> Tool:
...
    return Tool(lambda query: index.search(query), keyword_tool.schema)
```

**Measure the search alone:** is the answer line in the top k? No chat model runs.

[`src/agent_from_scratch/shared/evals.py#L167-L172`](src/agent_from_scratch/shared/evals.py#L167-L172)

```python
def recall_at_k(ranks: list[int | None], k: int) -> float:
...
    return sum(r is not None and r <= k for r in ranks) / len(ranks)
```

**Why it matters:** the notes are embedded once; each search pays for one question embedding.
Without the threshold, `scores` returns the closest lines even for a question nothing answers,
and the model treats them as the answer. Keeping the keyword tool's schema makes the eval a
fair test: one change, the search. recall@3 tells you whether a failed task was the search's
fault or the model's.
**Break it:** set `VECTOR_THRESHOLD=-1` and run the eval with `--search=vector`. Watch
`not_in_notes`: the search now always returns lines.

---

## Part 11: LLM-as-judge: grade what code can't

**Principle:** a second model grades meaning, from the run's text; anything but a valid verdict
is a failure, never a pass; and you calibrate it against your own labels before you trust it.

**The verdict is parsed strictly.**

[`src/agent_from_scratch/shared/judge.py#L60-L74`](src/agent_from_scratch/shared/judge.py#L60-L74)

```python
def parse_verdict(reply: str) -> Verdict:
...
        data = json.loads(reply)
...
    passed, reason = data.get("pass"), data.get("reason")
    if not isinstance(passed, bool):  # "true" (a string) or 1 is not a verdict
        raise JudgeError(f'"pass" must be true or false, got {passed!r}')
```

**In the eval: this run's tool results are the evidence, and an error is a fail.**

[`src/agent_from_scratch/shared/evals.py#L105-L118`](src/agent_from_scratch/shared/evals.py#L105-L118)

```python
def grade_with_judge(judge: Judge, task: Task, result: AgentResult) -> list[str]:
...
    evidence = "\n".join(f"{c.name}({c.arguments}) -> {c.result}" for c in result.tool_calls)
    try:
        verdict = judge.grade(task.input, evidence, result.answer, task.judge_criterion or "")
    except JudgeError:
        return ["judge error (counted as a fail, never a pass)"]
    return [] if verdict.passed else ["judge: fail"]
```

**Calibration: count both ways a grader is wrong.**

[`src/agent_from_scratch/shared/evals.py#L193-L203`](src/agent_from_scratch/shared/evals.py#L193-L203)

```python
def calibrate(labels: list[bool], verdicts: list[bool | None]) -> Calibration:
...
        false_passes=sum(y is False and v is True for y, v in pairs),
        false_fails=sum(y is True and v is False for y, v in pairs),
        errors=sum(v is None for _, v in pairs),
```

**Why it matters:** a lenient parser ("does the reply contain true?") or treating an error as a
pass would turn a broken judge into a perfect score. The judge reads the same tool results the
agent had, so it can tell an admitted "not found" from an invented number. And the false-pass
rate, not agreement, says how many failures a grader hides.
**Break it:** in `grade_with_judge`, return `[]` on `JudgeError`. Stop Ollama mid-run: every
`not_in_notes` run now "passes".

---

## Part 12: Persistent memory: survive a restart

**Principle:** memory lives in a store, not in the process: load on start, append every turn.
Every read checks whose it is, and "forget me" is a real delete.

**Load on start, append on every message.**

[`src/agent_from_scratch/manual/conversation.py#L70-L72`](src/agent_from_scratch/manual/conversation.py#L70-L72)

```python
        # Load on start: the store, not this process, is where the memory is.
        self.history: list[dict] = self._store.open_session(user_id, self.session_id)
        self.facts: list[str] = self._store.facts(user_id)
```

[`src/agent_from_scratch/manual/conversation.py#L114-L117`](src/agent_from_scratch/manual/conversation.py#L114-L117)

```python
    def _add(self, message: dict) -> None:
...
        self._store.append(self.user_id, self.session_id, message)
        self.history.append(message)
```

**One interface, two stores.** `Conversation` only knows the `Store` methods; which store
sits behind them is chosen by the caller. The same tests run on both.

[`src/agent_from_scratch/manual/store.py#L24-L26`](src/agent_from_scratch/manual/store.py#L24-L26)

```python
class Store(Protocol):
    def open_session(self, user_id: str, session_id: str) -> list[dict]:
        """The session's messages in order; creates it for this user if it's new."""
```

**In memory** (the default): plain dicts, gone when the program ends, like Part 2.

[`src/agent_from_scratch/manual/store.py#L42-L54`](src/agent_from_scratch/manual/store.py#L42-L54)

```python
class InMemoryStore:
...
        self._owner: dict[str, str] = {}
        self._messages: dict[str, list[dict]] = {}
        self._facts: dict[str, list[str]] = {}
...
        owner = self._owner.setdefault(session_id, user_id)
...
            raise SessionOwnershipError(f"session {session_id!r} is not yours")
        return list(self._messages.setdefault(session_id, []))
```

**In a database** (`--user`): three tables in one file, so it survives a restart.

[`src/agent_from_scratch/manual/store.py#L80-L107`](src/agent_from_scratch/manual/store.py#L80-L107)

```python
CREATE TABLE IF NOT EXISTS sessions (
...
CREATE TABLE IF NOT EXISTS messages (
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
...
CREATE TABLE IF NOT EXISTS facts (
...
class SqliteStore:
...
        self._db = sqlite3.connect(path)
        self._db.execute("PRAGMA foreign_keys = ON")  # off by default in SQLite: CASCADE needs it
        self._db.executescript(SCHEMA)
```

**Whose session is it? The join is the ownership check.**

[`src/agent_from_scratch/manual/store.py#L112-L130`](src/agent_from_scratch/manual/store.py#L112-L130)

```python
    def open_session(self, user_id: str, session_id: str) -> list[dict]:
...
            elif row[0] != user_id:
                raise SessionOwnershipError(f"session {session_id!r} is not yours")
...
            "WHERE m.session_id = ? AND s.user_id = ? ORDER BY m.seq",
```

**Forget for real.**

[`src/agent_from_scratch/manual/store.py#L158-L162`](src/agent_from_scratch/manual/store.py#L158-L162)

```python
    def forget(self, user_id: str) -> None:
...
            self._db.execute("DELETE FROM facts WHERE user_id = ?", (user_id,))
...
            self._db.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
```

**In LangGraph:** a checkpointer does this job; see [Part 14](#part-14-the-same-agent-in-langgraph).

**Why it matters:** the list the model gets is built exactly as in Part 2; only where it comes
from changed. Appending each message (not saving at quit) means a crash loses at most one.
Filtering by session id alone would let anyone who guesses an id read it (an IDOR).
**Break it:** drop `AND s.user_id = ?` and the owner check. `--user dana --session <maya's id>`
now shows Maya's conversation.

---

## Part 13: Human-in-the-loop: ask before acting

**Principle:** the loop stops before a risky tool and hands back the exact call; only the
human's decision, a real `True`/`False` from your code, continues it. The pause is plain data,
so it can wait for an answer tomorrow.

**Stop before the call, unless this is the call the human just decided.**

[`src/agent_from_scratch/manual/loop.py#L229-L251`](src/agent_from_scratch/manual/loop.py#L229-L251)

```python
        if tool is not None and tool.requires_approval and not problems and decided is None:
            result.pending_calls = calls[index:]
...
            return "needs_approval"
...
        elif tool.requires_approval and decided is False:
            text, failed = DENIED, False  # the tool never runs; the model is told why
```

**Resume: the decision comes from your code, never from the messages.**

[`src/agent_from_scratch/manual/loop.py#L111-L128`](src/agent_from_scratch/manual/loop.py#L111-L128)

```python
def resume(
...
    if not isinstance(approved, bool):  # "n" is a truthy string: only a real bool decides
        raise TypeError(f"approved must be True or False, got {approved!r}")
```

**In LangGraph:** `interrupt()` does this job; see [Part 14](#part-14-the-same-agent-in-langgraph).

**Why it matters:** the flag `requires_approval` and the check are code; a note saying "approve
all deletions" is only text the model reads, and the model can only ask for calls. The pending
call is shown as the real tool and arguments, not the model's description. A denial is a tool
result, so the model can explain instead of the run crashing.
**Break it:** let `resume` accept any truthy value. `resume(result, "n", ...)` now deletes.

---

## Part 14: The same agent in LangGraph

**Principle:** every concept you built by hand has a name in the framework. The loop becomes a
graph; the store becomes a checkpointer; the pause becomes `interrupt()`. What differs is the
defaults, and the checks the framework leaves to you.

**The loop (Part 4) as nodes and edges.**

[`src/agent_from_scratch/langgraph_agent/agent.py#L123-L139`](src/agent_from_scratch/langgraph_agent/agent.py#L123-L139)

```python
    bound = model.bind_tools(tools)  # the tool schemas go with every request, like yours

    def call_model(state: MessagesState) -> dict:
...
        reply = bound.invoke([SystemMessage(system_prompt), *state["messages"]])
        return {"messages": [reply]}  # MessagesState APPENDS this, like messages.append()

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
...
    graph.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    graph.add_edge(START, "model")
...
    graph.add_conditional_edges("model", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")
    return graph.compile(checkpointer=checkpointer)
```

`call_model` is the LLM call, `tools_condition` is `if not calls`, `ToolNode` is the `for` loop,
and the last edge is the loop back. `handle_tool_errors=True` is Part 5's rule, which is **not**
LangGraph's default.

**Memory (Part 12): a checkpointer instead of a store.** It's passed when the graph is compiled,
and saves the state after every step.

[`src/agent_from_scratch/langgraph_agent/agent.py#L115-L139`](src/agent_from_scratch/langgraph_agent/agent.py#L115-L139)

```python
def build_graph(
...
    checkpointer: BaseCheckpointSaver | None = None,
...
    return graph.compile(checkpointer=checkpointer)
```

Each run names its thread; the checkpointer loads that thread's history before the run.

[`src/agent_from_scratch/langgraph_agent/agent.py#L184-L186`](src/agent_from_scratch/langgraph_agent/agent.py#L184-L186)

```python
    if thread is not None:  # Part 12: continue this thread; the checkpointer adds its history
        config["configurable"] = {"thread_id": thread}
        earlier = len(graph.get_state(config).values.get("messages", []))
```

Which checkpointer is the caller's choice, like the store: `InMemorySaver()` dies with the
process, `SqliteSaver(sqlite3.connect("graph.db"))` survives a restart (see
`tests/test_langgraph_agent.py`).

**The checkpointer has no users, so the key must carry one** (your Part 12 IDOR rule).

[`src/agent_from_scratch/langgraph_agent/agent.py#L106-L112`](src/agent_from_scratch/langgraph_agent/agent.py#L106-L112)

```python
def thread_id(user_id: str, session_id: str) -> str:
...
    if not user_id or "/" in user_id:
        raise ValueError(f"invalid user id {user_id!r}")
    return f"{user_id}/{session_id}"
```

**Approval (Part 13): `interrupt()` inside the tool; the checkpointer holds the pause.**

[`src/agent_from_scratch/langgraph_agent/agent.py#L76-L78`](src/agent_from_scratch/langgraph_agent/agent.py#L76-L78)

```python
        approved = interrupt({"name": "delete_note", "arguments": {"file": file}})
        if approved is not True:  # only a real True: "n" or "yes" from a bad caller is a no
            return shared_tools.DENIED
```

**Why it matters:** the framework saves you the plumbing, not the decisions. Its defaults
differ from your rules (a tool error crashes the run), a checkpointer hands any thread to
whoever names it, and on resume the whole tools step runs again.
**Break it:** `ToolNode(tools)`. The eval dropped to 92%, with one crashed run.
