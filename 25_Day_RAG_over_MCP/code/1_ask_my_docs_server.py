"""Day 25, script 1: the Ask My Docs MCP server.

You don't usually run this yourself: an MCP client starts it. Over stdio (the default),
the client launches this script as a subprocess and talks JSON-RPC over its stdin and
stdout. Over Streamable HTTP, you start it, and clients connect to http://127.0.0.1:8000/mcp.

It serves v2's index (hybrid search + reranker + parent sections, Days 10-13) over all
the course documents, plus the Day 23 knowledge graph. See ask_my_docs/mcp_server.py.

Run from the repo root:
    python 25_Day_RAG_over_MCP/code/1_ask_my_docs_server.py                        (stdio: for a client to start)
    python 25_Day_RAG_over_MCP/code/1_ask_my_docs_server.py --transport streamable-http
    npx @modelcontextprotocol/inspector python 25_Day_RAG_over_MCP/code/1_ask_my_docs_server.py
"""

import argparse
import contextlib
import sys
import time

from ask_my_docs.graph import KnowledgeGraph
from ask_my_docs.mcp_server import create_server
from ask_my_docs.rerank import cross_encoder
from ask_my_docs.scorecard import V2, build_index, load_documents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--transport", default="stdio", choices=["stdio", "streamable-http"])
    parser.add_argument("--host", default="127.0.0.1", help="HTTP only. Keep 127.0.0.1 unless you add auth (Day 28)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP only")
    parser.add_argument("--no-graph", action="store_true", help="don't offer lookup_graph")
    args = parser.parse_args()

    # Over stdio, stdout IS the protocol: one stray print() and the client sees broken JSON.
    # Everything that may print while loading goes to stderr, which clients show as logs.
    start = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        documents = load_documents(V2)
        index = build_index(V2, documents)
        cross_encoder()  # load the reranker now, not during the first search
        graph = None if args.no_graph else KnowledgeGraph.load()
    print(f"Ask My Docs MCP server: {len(documents)} documents"
          + (f", graph of {len(graph.entities)} entities" if graph else "")
          + f", ready in {time.perf_counter() - start:.1f} s ({args.transport})", file=sys.stderr)

    server = create_server(index, documents, graph)
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
