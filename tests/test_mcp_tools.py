"""Step 7: the MCP server and client. Real HTTP for auth (a server on a free local port),
in-process for the rest."""

import socket
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from agent_from_scratch.manual.loop import run_agent
from agent_from_scratch.mcp_tools.client import McpConnectionError, McpToolbox, McpToolError
from agent_from_scratch.mcp_tools.server import StaticTokenVerifier, build_server

TOKEN = "t" * 40  # a test value, not a secret


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def notes(tmp_path):
    (tmp_path / "home.md").write_text("Dentist on the 14th at 09:00\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def server(notes):
    return build_server(notes, TOKEN, "http://127.0.0.1:8765")


# ---------------------------------------------------------------- tools/list + tools/call
def test_tools_list_becomes_the_registry_your_loop_takes(server):
    with McpToolbox(server) as box:
        tools = box.tools()

    assert list(tools) == ["search_notes"]
    schema = tools["search_notes"].schema
    assert schema["type"] == "function"
    assert schema["function"]["description"].startswith("Search the user's personal notes")
    assert schema["function"]["parameters"]["required"] == ["query"]


def test_tools_call_runs_the_tool_on_the_server(server):
    with McpToolbox(server) as box:
        assert box.tools()["search_notes"].fn(query="dentist appointment") == (
            "home.md: Dentist on the 14th at 09:00"
        )


def test_an_expected_error_keeps_its_message_for_the_model(server):
    with McpToolbox(server) as box, pytest.raises(McpToolError, match="no searchable words"):
        box.tools()["search_notes"].fn(query="my")


def test_an_unexpected_error_hides_its_details(notes):
    """A bug's message must not cross the network: it could leak paths or internals."""
    server = build_server(notes / "missing-folder", TOKEN, "http://127.0.0.1:8765")
    (notes / "missing-folder").mkdir()
    (notes / "missing-folder" / "bad.md").write_bytes(b"\xff\xfe not utf-8")

    with McpToolbox(server) as box, pytest.raises(McpToolError) as raised:
        box.tools()["search_notes"].fn(query="dentist")

    assert str(raised.value) == "Error executing tool search_notes"
    assert "missing-folder" not in str(raised.value)


def test_your_loop_runs_unchanged_with_a_tool_over_mcp(server):
    replies = iter(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "search_notes", "arguments": {"query": "dentist"}}}
                ],
            },
            {"role": "assistant", "content": "On the 14th at 09:00."},
        ]
    )

    with McpToolbox(server) as box:
        result = run_agent("When?", lambda m, t: {"message": next(replies)}, box.tools())

    assert result.answer == "On the 14th at 09:00."
    assert result.tool_calls[0].result == "home.md: Dentist on the 14th at 09:00"


# ---------------------------------------------------------------- auth, over real HTTP
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def http_url(notes):
    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    app = build_server(notes, TOKEN, base).streamable_http_app()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("the test MCP server did not start")
        time.sleep(0.02)
    yield f"{base}/mcp"
    server.should_exit = True
    thread.join(timeout=10)


INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "0"},
    },
}
ACCEPT = {"Accept": "application/json, text/event-stream"}


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong-token-" + "x" * 30}, {"Authorization": TOKEN}],
    ids=["no-token", "wrong-token", "not-a-bearer-header"],
)
def test_the_server_refuses_requests_without_the_token(http_url, headers):
    response = httpx.post(http_url, json=INITIALIZE, headers={**ACCEPT, **headers})

    assert response.status_code == 401


def test_the_right_token_gets_through(http_url):
    headers = {**ACCEPT, "Authorization": f"Bearer {TOKEN}"}

    assert httpx.post(http_url, json=INITIALIZE, headers=headers).status_code == 200


def test_the_client_sends_the_token_over_http(http_url):
    with McpToolbox(http_url, TOKEN) as box:
        assert "Dentist" in box.tools()["search_notes"].fn(query="dentist")


def test_the_client_fails_loudly_and_clearly_with_a_wrong_token(http_url):
    with pytest.raises(McpConnectionError, match="token refused") as raised:
        McpToolbox(http_url, "wrong" * 10).__enter__()

    assert "TaskGroup" not in str(raised.value)


def test_the_client_fails_clearly_when_the_server_is_down():
    with pytest.raises(McpConnectionError, match="cannot connect to MCP at http://127.0.0.1:"):
        McpToolbox(f"http://127.0.0.1:{_free_port()}/mcp", TOKEN).__enter__()


# ---------------------------------------------------------------- the verifier
def test_a_short_token_is_refused_at_startup():
    with pytest.raises(ValueError, match="at least 32"):
        StaticTokenVerifier("short", "http://x/mcp")


@pytest.mark.anyio
async def test_the_verifier_names_the_audience_and_scope():
    access = await StaticTokenVerifier(TOKEN, "http://x/mcp").verify_token(TOKEN)

    assert (access.resource, access.scopes) == ("http://x/mcp", ["notes:read"])
    assert await StaticTokenVerifier(TOKEN, "http://x/mcp").verify_token("t" * 39 + "u") is None


def test_the_mcp_package_does_not_shadow_the_library():
    import mcp

    assert Path(mcp.__file__).parts[-2] == "mcp"
    assert "site-packages" in mcp.__file__


# ---------------------------------------------------------------- startup
def test_the_server_refuses_to_start_without_a_token(monkeypatch):
    from agent_from_scratch.mcp_tools import server as server_module

    monkeypatch.delenv("MCP_TOKEN", raising=False)

    with pytest.raises(SystemExit, match="MCP_TOKEN is not set"):
        server_module.main()


def test_the_server_starts_on_localhost_by_default(monkeypatch, notes):
    from agent_from_scratch.mcp_tools import server as server_module

    started = {}
    monkeypatch.setenv("MCP_TOKEN", TOKEN)
    monkeypatch.setenv("NOTES_DIR", str(notes))
    monkeypatch.delenv("MCP_HOST", raising=False)
    monkeypatch.setattr(
        server_module.MCPServer, "run", lambda self, transport, **kw: started.update(kw)
    )

    server_module.main()

    assert started == {"host": "127.0.0.1", "port": 8765}
