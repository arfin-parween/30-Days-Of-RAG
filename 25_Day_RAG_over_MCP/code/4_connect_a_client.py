"""Day 25, script 4: the configuration to connect real MCP clients to the Ask My Docs server.

Every client needs the same two things: the command that starts the server, and its
arguments. Clients start servers from their own working directory, so both must be
absolute paths. This script prints them for your machine, in each client's format.
It changes no files: copy what you need.

Run from the repo root:
    python 25_Day_RAG_over_MCP/code/4_connect_a_client.py
"""

import json
import sys
from pathlib import Path

SERVER = Path(__file__).with_name("1_ask_my_docs_server.py").resolve()
PYTHON = Path(sys.executable).resolve()


def block(title: str, where: str, text: str) -> None:
    print(f"\n── {title} " + "─" * max(0, 70 - len(title)))
    print(f"   {where}\n")
    print("\n".join(f"   {line}" for line in text.splitlines()))


def main() -> None:
    stdio = {"command": str(PYTHON), "args": [str(SERVER)]}
    print(f"\nServer:  {SERVER}\nPython:  {PYTHON}  (the one with the course's packages and mcp installed)")

    block("Claude Desktop", "Settings → Developer → Edit Config (claude_desktop_config.json), then restart Claude Desktop",
          json.dumps({"mcpServers": {"ask-my-docs": stdio}}, indent=2))
    block("Claude Code", "in a terminal, then /mcp inside Claude Code to check it's connected",
          f'claude mcp add ask-my-docs -- "{PYTHON}" "{SERVER}"')
    block("VS Code", ".vscode/mcp.json in your workspace, then Start on the server in that file",
          json.dumps({"servers": {"ask-my-docs": {"type": "stdio", **stdio}}}, indent=2))
    block("MCP Inspector", "a web UI to call the tools by hand (needs Node.js)",
          f'npx @modelcontextprotocol/inspector "{PYTHON}" "{SERVER}"')
    block("Over HTTP instead", "start the server yourself, then point clients at its URL",
          f'"{PYTHON}" "{SERVER}" --transport streamable-http\n\n'
          "claude mcp add --transport http ask-my-docs http://127.0.0.1:8000/mcp\n\n"
          + json.dumps({"servers": {"ask-my-docs": {"type": "http", "url": "http://127.0.0.1:8000/mcp"}}}, indent=2))
    print("\nThe server loads the index before it answers the client's first message: expect about 10 seconds.")


if __name__ == "__main__":
    main()
