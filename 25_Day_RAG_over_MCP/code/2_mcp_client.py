"""Day 25, script 2: an MCP client that starts the Ask My Docs server and uses everything it offers.

This is what Claude Desktop, Claude Code or VS Code do when they start an MCP server,
minus the LLM: launch the server, ask what it offers (tools with their JSON schemas,
resources, prompts), then call a tool, read a resource and fetch a prompt. Everything
below goes over stdio as JSON-RPC, exactly as with a real client. No LLM needed.

Run from the repo root (after pip install -r 25_Day_RAG_over_MCP/requirements.txt):
    python 25_Day_RAG_over_MCP/code/2_mcp_client.py
    python 25_Day_RAG_over_MCP/code/2_mcp_client.py "Can I bring my dog to work?"
"""

import argparse
import asyncio
import json
import sys
import textwrap
import time
from pathlib import Path

from mcp import Client, StdioServerParameters

SERVER = Path(__file__).with_name("1_ask_my_docs_server.py")


def wrap(text: str, indent: str = "      ", lines: int = 8) -> str:
    rows = [row for line in text.splitlines() for row in (textwrap.wrap(line, 100) or [""])]
    return "\n".join(indent + row for row in rows[:lines]) + (f"\n{indent}…" if len(rows) > lines else "")


async def main(question: str) -> None:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER)])
    start = time.perf_counter()
    async with Client(params) as client:
        print(f"\n🔌 connected to {client.server_info.name} v{client.server_info.version} over stdio "
              f"in {time.perf_counter() - start:.1f} s (the server loads the index first)")
        print(f"   instructions: {' '.join(client.instructions.split())[:110]}…")

        print("\n🧰 tools (what the client's LLM sees: a name, a description and a JSON schema):")
        for tool in (await client.list_tools()).tools:
            params_ = ", ".join(f"{name}: {spec.get('type', 'string|null')}" + ("" if name in tool.input_schema.get(
                "required", []) else f" = {json.dumps(spec.get('default'))}")
                for name, spec in tool.input_schema["properties"].items())
            read_only = " · read-only" if tool.annotations and tool.annotations.read_only_hint else ""
            print(f"   {tool.name}({params_}){read_only}")
            print(f"      {' '.join(tool.description.split())[:150]}")
        print("\n📄 resources:")
        for resource in (await client.list_resources()).resources:
            print(f"   {resource.uri}  ({resource.mime_type}): {resource.description}")
        for template in (await client.list_resource_templates()).resource_templates:
            print(f"   {template.uri_template}: {template.description}")
        print("\n💬 prompts:")
        for prompt in (await client.list_prompts()).prompts:
            print(f"   {prompt.name}({', '.join(a.name for a in prompt.arguments or [])}): {prompt.description}")

        print(f"\n▶ call_tool search_docs {{\"query\": \"{question}\"}}")
        t0 = time.perf_counter()
        result = await client.call_tool("search_docs", {"query": question})
        ms = (time.perf_counter() - t0) * 1000
        for n, hit in enumerate(result.structured_content["results"], start=1):
            print(f"   [{n}] {hit['score']:>7.3f}  {hit['label']}")
        size = len(json.dumps(result.structured_content, ensure_ascii=False))
        print(f"   {ms:.0f} ms · {size:,} characters of JSON back")

        print("\n▶ call_tool search_docs {\"query\": \"expense deadline\", \"department\": \"it\"}")
        result = await client.call_tool("search_docs", {"query": "expense deadline", "department": "it"})
        for n, hit in enumerate(result.structured_content["results"], start=1):
            print(f"   [{n}] {hit['score']:>7.3f}  {hit['label']}")

        print("\n▶ call_tool lookup_graph {\"name\": \"Marta\"}")
        result = await client.call_tool("lookup_graph", {"name": "Marta"})
        print(f"   {result.structured_content['found']}")
        for fact in result.structured_content["facts"]:
            print(f"   - {fact['fact']}  ({fact['label']})")

        print("\n▶ read_resource docs://section/zentrova_handbook.md/Office%20Pets")
        contents = (await client.read_resource("docs://section/zentrova_handbook.md/Office%20Pets")).contents
        print(wrap(contents[0].text))

        print("\n▶ call_tool search_docs {\"query\": \"dogs\", \"k\": 50}   (a bad argument)")
        result = await client.call_tool("search_docs", {"query": "dogs", "k": 50})
        print(f"   is_error={result.is_error}: {' '.join(result.content[0].text.split())[:140]}")

        print(f"\n▶ get_prompt answer_with_citations {{\"question\": \"{question}\"}}")
        prompt = await client.get_prompt("answer_with_citations", {"question": question})
        print(wrap(prompt.messages[0].content.text, indent="   "))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default="Can I bring my dog to the office?")
    asyncio.run(main(parser.parse_args().question))
