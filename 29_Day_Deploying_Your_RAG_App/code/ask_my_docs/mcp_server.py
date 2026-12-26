"""Ask My Docs as an MCP server: any MCP client can search your documents (Day 25).

The Model Context Protocol (MCP) is a standard way for an LLM application (the host:
Claude Desktop, Claude Code, VS Code, your own agent) to discover and call tools and to
read data that live in another program (the server). Write the server once, and every
MCP client can use it, with no code of its own for your documents.

An MCP server offers three kinds of things:

    tools      functions the client's LLM decides to call      search_docs, lookup_graph
    resources  data the application reads by URI              docs://documents, docs://section/{source}/{section}
    prompts    templates the user picks                       answer_with_citations

The server only retrieves. The client's own LLM writes the answer, so the server has no
LLM settings and no LLM costs: it's v2's retriever (Days 10-13) and the Day 23 graph,
behind a protocol.

create_server() builds the server around an index, so tests and the measuring scripts
can talk to it in memory; 1_ask_my_docs_server.py runs it over stdio or HTTP.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from . import __version__
from .graph import TYPE_WORDS, KnowledgeGraph, section_chunks
from .metadata import CURRENT_ONLY, combine

Department = Literal["people", "finance", "it", "engineering", "facilities"]

INSTRUCTIONS = """Ask My Docs searches the internal documents of Zentrova Labs: the employee
handbook, travel policy, IT help, engineering guide, office directory, hardware guide,
training catalogue and a visual guide. Use search_docs for any question about company
rules, people, offices, tools, travel, training or IT, and answer only from what it
returns, citing the "label" of each section you use. Use lookup_graph to list everything
of one kind (every tool, every person) or every fact about one name. Archived documents
are never returned."""

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


class Section(BaseModel):
    label: str = Field(description='Cite this, e.g. "zentrova_handbook.md › Office Pets"')
    source: str
    section: str
    text: str
    score: float = Field(description="the best matching chunk's cosine similarity; results are already "
                                     "in ranked order (by the reranker), so use the order, not this score")


class SearchResults(BaseModel):
    query: str
    results: list[Section]


class Fact(BaseModel):
    fact: str
    label: str = Field(description="the section the fact comes from")


class GraphFacts(BaseModel):
    found: str = Field(description='what was looked up, e.g. "every tool" or "everything about Lisbon"')
    facts: list[Fact]


def create_server(index, documents, graph: KnowledgeGraph | None = None) -> MCPServer:
    """Ask My Docs behind MCP. index: anything with search(query, k, where=...), like v2."""
    sections = section_chunks(documents)
    mcp = MCPServer("ask-my-docs", title="Ask My Docs", version=__version__, instructions=INSTRUCTIONS)

    @mcp.tool(annotations=READ_ONLY)
    def search_docs(
        query: Annotated[str, Field(description="what to look for, in a few words or a question")],
        k: Annotated[int, Field(ge=1, le=10, description="how many sections to return")] = 3,
        department: Annotated[Department | None, Field(description="search only one department's documents")] = None,
    ) -> SearchResults:
        """Search Zentrova's internal documents. Returns the most relevant sections, each with a
        label to cite. Uses hybrid search and a reranker, and skips archived documents."""
        where = combine(CURRENT_ONLY, {"department": department} if department else None)
        hits = index.search(query, k, where=where)
        return SearchResults(query=query, results=[
            Section(label=c.label(), source=c.source, section=c.title, text=c.text, score=round(s, 4))
            for c, s in hits])

    @mcp.tool(annotations=READ_ONLY)
    def lookup_graph(
        name: Annotated[str, Field(description='a person, place, team, tool or policy, or one of: '
                                               + ", ".join(w[0] for w in TYPE_WORDS.values()))],
    ) -> GraphFacts:
        """Every fact the knowledge graph has about one name (e.g. "Lisbon"), or about every
        entity of one kind (e.g. "tools"). Each fact names the section it comes from."""
        if graph is None:
            return GraphFacts(found="no knowledge graph is loaded", facts=[])
        wanted = name.strip().lower()
        for type_, words in TYPE_WORDS.items():
            if wanted in words:
                members = {e for e, info in graph.entities.items() if info["type"] == type_}
                triples = [t for t in graph.triples if t.subject in members or t.object in members]
                return GraphFacts(found=f"every {type_.lower()}",
                                  facts=[Fact(fact=t.text(), label=t.label()) for t in triples])
        linked = graph.link(name) or [e for e in graph.entities if wanted in e.lower()]
        if not linked:
            return GraphFacts(found=f'nothing about "{name}"', facts=[])
        return GraphFacts(found=f"everything about {linked[0]}",
                          facts=[Fact(fact=t.text(), label=t.label()) for t in graph.touching[linked[0]]])

    @mcp.resource("docs://documents", mime_type="application/json")
    def list_documents() -> str:
        """The documents Ask My Docs searches, with department, status and date."""
        import json

        rows = [{"source": d.metadata["source"], "type": d.metadata.get("type"),
                 "department": d.metadata.get("department"), "status": d.metadata.get("status"),
                 "updated": d.metadata.get("updated")} for d in documents]
        return json.dumps(rows, ensure_ascii=False, indent=1)

    @mcp.resource("docs://section/{source}/{section}")
    def read_section(source: str, section: str) -> str:
        """One whole section of a document, by file name and section title."""
        chunk = sections.get((source, section))
        if chunk is None:
            raise ValueError(f"No section {section!r} in {source!r}. Read docs://documents for the file names.")
        return chunk.text

    @mcp.prompt(title="Answer with citations")
    def answer_with_citations(question: str) -> str:
        """Answer a question from Zentrova's documents, citing every fact (prompt v3, Days 15-16)."""
        return (f"Answer this question using only Zentrova's documents: {question}\n\n"
                "1. Call search_docs first. If a section points to another fact (a person, a tool, "
                "another policy), search for that too.\n"
                "2. Use only facts from the sections you got. After every sentence, cite the label "
                "of its section in brackets, like [zentrova_handbook.md › Office Pets].\n"
                "3. Quote the exact sentence that supports each number.\n"
                "4. If the documents don't answer the question, say \"I don't know based on the documents.\"")

    return mcp
