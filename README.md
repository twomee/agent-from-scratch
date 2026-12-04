# agent-from-scratch

An LLM agent built by hand: no agent framework, just HTTP calls to a local model and a loop.
The goal is to understand what frameworks (Strands, LangGraph) and platforms (AgentCore)
do for you, by building each piece yourself first.

- **The guide:** [GUIDE.md](GUIDE.md). Follow it in order.
- **Model:** `qwen3.5:9b` on a local [Ollama](https://ollama.com) (RTX 3060, 12 GB).
- **Rule:** an HTTP client and test tools are allowed. Agent libraries (LangChain, LangGraph,
  Strands, the `ollama` SDK) are not, until Part 10.
