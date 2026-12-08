# agent-from-scratch

An LLM agent built by hand: no agent framework, just HTTP calls to a local model and a loop.
The goal is to understand what frameworks (Strands, LangGraph) and platforms (AgentCore)
do for you, by building each piece yourself first.

- **The guide:** [GUIDE.md](GUIDE.md). Follow it in order.
- **How to run it:** [RUNBOOK.md](RUNBOOK.md): setup, one lab per part, and how to investigate
  a run.
- **The code behind each principle:** [CODE_TOUR.md](CODE_TOUR.md): the real lines, per part.
  Each guide part links to its lab and its code.
- **The summary:** [docs/part-summaries.pdf](docs/part-summaries.pdf), one card per part.
- **Model:** `qwen3.5:9b` on a local [Ollama](https://ollama.com) (RTX 3060, 12 GB).
- **Rule:** the hand-built agent (`src/agent_from_scratch/manual/`) uses only an HTTP client, no
  agent library; a test enforces it. LangGraph lives apart, in `langgraph_agent/` (guide Part 15), and
  MCP in `mcp_tools/` (step 7).
