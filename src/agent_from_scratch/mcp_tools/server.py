"""Step 7: search_notes as an MCP server, over streamable HTTP, behind a bearer token.

Your in-process registry, moved behind a socket:
    tools/list  = [tool.schema for tool in tools.values()]
    tools/call  = tools[name] + run_tool(...)

The same roles as your AgentCore setup, in miniature:
    Cognito issues the token          -> here: MCP_TOKEN, a shared secret you generate
    the Gateway's JWT authorizer      -> here: StaticTokenVerifier, checked before ANY method runs
    the get_order Lambda              -> here: search_notes
In the cloud, only the verifier changes: one that validates a Cognito JWT (signature, iss, exp,
scope) instead of comparing a static secret.

Run it (from the repo root, with MCP_TOKEN set; see .env.example):
    uv run python -m agent_from_scratch.mcp_tools.server
"""

import os
import secrets
from pathlib import Path
from typing import Annotated

from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from agent_from_scratch.shared import tools as shared_tools

SCOPE = "notes:read"  # what a token must allow; the server refuses tokens without it
MIN_TOKEN_CHARS = 32  # a short shared secret can be guessed
SEARCH_NOTES_DESCRIPTION = (
    "Search the user's personal notes. Returns the lines that contain any of the "
    "query's words, best match first, as 'file: line'."
)


class StaticTokenVerifier:
    """Accepts exactly one token. Fine for one local agent; in the cloud, verify a JWT instead.

    compare_digest takes the same time whether the first character or the last one differs,
    so an attacker can't recover the token by timing many guesses.
    """

    def __init__(self, expected: str, resource: str):
        if len(expected) < MIN_TOKEN_CHARS:
            raise ValueError(f"MCP_TOKEN must be at least {MIN_TOKEN_CHARS} characters")
        self._expected = expected.encode()
        self._resource = resource

    async def verify_token(self, token: str) -> AccessToken | None:
        if not secrets.compare_digest(token.encode(), self._expected):
            return None  # the SDK answers 401 before any MCP method runs
        # resource = the token's audience: which server it was issued FOR. With a JWT this comes
        # from the `aud` claim; here, the one secret is only ever for this server.
        return AccessToken(
            token=token, client_id="local-agent", scopes=[SCOPE], resource=self._resource
        )


def build_server(notes_dir: Path, token: str, base_url: str) -> MCPServer:
    resource = f"{base_url}/mcp"
    server = MCPServer(
        name="notes",
        token_verifier=StaticTokenVerifier(token, resource),
        auth=AuthSettings(
            issuer_url=base_url,  # who issues tokens; locally, nobody: the secret is shared
            resource_server_url=resource,
            required_scopes=[SCOPE],
            # The audience check: refuse a valid token issued for ANOTHER service (your
            # interceptor's client_id check, in agent-evals).
            validate_token_resource=True,
        ),
    )

    @server.tool(description=SEARCH_NOTES_DESCRIPTION)
    def search_notes(
        query: Annotated[str, Field(description="a word or phrase to look for")],
    ) -> str:
        try:
            return shared_tools.search_notes(query, notes_dir)
        except shared_tools.InvalidQueryError as error:
            # An EXPECTED error ("no searchable words"): its message reaches the model, so it
            # can fix its call. Anything else is a bug: the SDK sends only "Error executing
            # tool" and keeps the traceback in this server's log, so internals don't leak.
            # Not `except ValueError`: a UnicodeDecodeError from a broken file IS a ValueError,
            # and its details would have crossed the network (a test caught it).
            raise ToolError(str(error)) from error

    return server


def main() -> None:
    token = os.environ.get("MCP_TOKEN", "").strip()
    if not token:
        raise SystemExit("MCP_TOKEN is not set (see .env.example)")  # fail fast, no default
    host = os.environ.get("MCP_HOST", "127.0.0.1")  # local only unless you choose otherwise
    port = int(os.environ.get("MCP_PORT", "8765"))
    notes = Path(os.environ.get("NOTES_DIR", "notes")).resolve()
    server = build_server(notes, token, f"http://{host}:{port}")
    server.run("streamable-http", host=host, port=port)


if __name__ == "__main__":
    main()
