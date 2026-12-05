"""Step 7: turn an MCP server's tools into your Tool registry, so the loop doesn't change.

    with McpToolbox("http://127.0.0.1:8765/mcp", token) as box:
        tools = box.tools()          # tools/list -> {name: Tool(fn, schema)}
        run_agent(question, llm, tools)   # each tool.fn(...) does a tools/call over HTTP

The MCP SDK is async and your loop is sync. A blocking portal (anyio) runs the async client in
a background thread and lets sync code call into it: one connection for all calls, instead of
a new connection per tool call.
"""

from contextlib import ExitStack
from functools import partial

from anyio.from_thread import start_blocking_portal
from mcp import Client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from mcp.server.mcpserver import MCPServer

from agent_from_scratch.shared.tools import Tool


class McpConnectionError(Exception):
    """Could not connect to the MCP server: down, wrong URL, or the token was refused."""


class McpToolError(Exception):
    """The server ran the call and reported an error. The loop's run_tool turns it into an
    error result for the model, exactly like a local tool that raises."""


class McpToolbox:
    def __init__(self, server: str | MCPServer, token: str | None = None):
        """server: a URL (streamable HTTP), or an MCPServer object to connect in-process (tests)."""
        self._server = server
        self._token = token
        self._stack = ExitStack()

    def __enter__(self) -> "McpToolbox":
        portal = self._stack.enter_context(start_blocking_portal())
        self._portal = portal
        try:
            self._client = self._stack.enter_context(
                portal.wrap_async_context_manager(Client(self._transport()))
            )
        except Exception as error:
            self._stack.close()
            where = self._server if isinstance(self._server, str) else "the in-process server"
            # The SDK raises nested ExceptionGroups ("unhandled errors in a TaskGroup"); name
            # the real cause instead, so a wrong token reads as a wrong token.
            raise McpConnectionError(
                f"cannot connect to MCP at {where} (is the server running? is the URL right? "
                f"was the token refused? the server's log shows a 401 for that): {_root(error)}"
            ) from error
        return self

    def __exit__(self, *exc_info) -> None:
        self._stack.close()

    def tools(self) -> dict[str, Tool]:
        """tools/list, as the registry your loop already takes."""
        listing = self._portal.call(self._client.list_tools)
        registry = {}
        for tool in listing.tools:
            schema = {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description or "",
                    "parameters": tool.input_schema,
                },
            }
            registry[tool.name] = Tool(partial(self._call, tool.name), schema)
        return registry

    def _call(self, name: str, **arguments) -> str:
        """tools/call. Returns the text, or raises McpToolError when the server says it failed."""
        result = self._portal.call(partial(self._client.call_tool, name, arguments))
        text = "\n".join(c.text for c in result.content if getattr(c, "text", None))
        if result.is_error:
            raise McpToolError(text)
        return text

    def _transport(self):
        if isinstance(self._server, MCPServer):
            return self._server
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else None
        http = create_mcp_http_client(headers=headers)
        return streamable_http_client(self._server, http_client=http)


def _root(error: BaseException) -> str:
    """The innermost error inside nested exception groups, as 'Type: message'."""
    while isinstance(error, BaseExceptionGroup) and error.exceptions:
        error = error.exceptions[0]
    return f"{type(error).__name__}: {error}"
