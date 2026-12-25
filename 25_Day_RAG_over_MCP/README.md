<div align="center">

# 30 Days of RAG: Day 25 · RAG over MCP

[← Day 24](../24_Day_Agentic_RAG/README.md) · [🏠 Home](../README.md) · [Day 26 →](../26_Day_Caching_Latency_and_Cost/README.md)

</div>

---

## 📔 Day 25

- [What you'll learn today](#what-youll-learn-today)
- [What MCP is](#what-mcp-is)
- [Why put RAG behind MCP](#why-put-rag-behind-mcp)
- [Building the server](#building-the-server)
- [Talking to it like a client](#talking-to-it-like-a-client)
- [Same retrieval, measured](#same-retrieval-measured)
- [Connecting real clients](#connecting-real-clients)
- [What can go wrong](#what-can-go-wrong)
- [Hands-on](#hands-on)
- [Exercises](#-exercises-day-25)
- [Recap](#recap)

## What you'll learn today

Yesterday's agent called tools that lived inside the app. Today Ask My Docs becomes a tool that lives **outside** any app, so that any MCP client can search your documents: Claude Desktop, Claude Code, VS Code, or an agent you write.

1. Learn what the **Model Context Protocol** is: hosts, clients and servers, and the three things a server offers (**tools**, **resources**, **prompts**)
2. Build the **Ask My Docs MCP server** with the official Python SDK: v2's retriever and the Day 23 graph, behind the protocol
3. Write an **MCP client** that starts the server and uses everything it offers, with no LLM
4. Run the 61 Week 1–2 questions **over MCP** and check that retrieval is identical and what the protocol costs
5. **Connect real clients**, and learn the mistakes that break MCP servers in practice

⏱️ Time: about 1.5 hours. One new package, for today only:

```bash
pip install -r 25_Day_RAG_over_MCP/requirements.txt
```

That's `mcp`, the official Python SDK. Everything here was tested with **mcp 2.3.0**. Version 2 renamed `FastMCP` to `MCPServer`, so tutorials written for 1.x (`from mcp.server.fastmcp import FastMCP`) need small changes, listed in the SDK's migration guide.

## What MCP is

The **Model Context Protocol** is an open standard for connecting LLM applications to tools and data. Before it, every app wrote its own integration with every data source. With it, a data source is written once, as an **MCP server**, and every app that speaks MCP can use it.

```mermaid
flowchart LR
    subgraph Host["Host: Claude Desktop, Claude Code, VS Code, your agent"]
        LLM["The host's LLM"]
        C["MCP client"]
    end
    subgraph Server["Ask My Docs MCP server"]
        T["tools<br/>search_docs · lookup_graph"]
        R["resources<br/>docs://documents · docs://section/…"]
        P["prompts<br/>answer_with_citations"]
    end
    LLM <--> C
    C <-- "JSON-RPC over stdio<br/>or Streamable HTTP" --> Server
    T --> I[("v2 index<br/>Days 10-13")]
    T --> G[("knowledge graph<br/>Day 23")]
    classDef s fill:#e8f1fc,stroke:#257de0,color:#1f2a37
    class T,R,P s
```

- The **host** is the application the user talks to. It contains an **MCP client** for each server it connects to.
- The **server** is a separate program. It offers three kinds of things:

| | Who decides to use it | Ask My Docs offers |
|---|---|---|
| **Tools** | the host's **LLM**, like the agent's actions on Day 24 | `search_docs`, `lookup_graph` |
| **Resources** | the **application** (or the user), by URI | `docs://documents`, `docs://section/{source}/{section}` |
| **Prompts** | the **user**, from a menu | `answer_with_citations` |

- Messages are **JSON-RPC 2.0**. The **transport** is either **stdio** (the host starts the server as a subprocess and talks over its stdin and stdout: the usual choice on your own machine) or **Streamable HTTP** (the server runs on its own, and clients connect to a URL: the choice for a shared server).

## Why put RAG behind MCP

- **Write retrieval once.** Everything you measured in Weeks 1–3 (hybrid search, the reranker, parent sections, metadata filters, the archive filter) works in every MCP client, without rewriting it for each.
- **The client's LLM writes the answer.** The server only retrieves, so it needs no LLM settings and has no LLM costs. Claude Desktop with Ask My Docs connected does what yesterday's agent did: it reads the tool descriptions, decides to search, reads the results and answers.
- **The data stays where it is.** Over stdio, the documents and the index stay on your machine; the host sees only what a tool returns.

## Building the server

[`mcp_server.py`](code/ask_my_docs/mcp_server.py), new in the package, builds the server around any Ask My Docs index. Here is the main tool:

```python
mcp = MCPServer("ask-my-docs", title="Ask My Docs", version=__version__, instructions=INSTRUCTIONS)

@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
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
```

What the SDK does with it:

- **The type hints become the tool's JSON schema.** `k: int` with `ge=1, le=10` becomes `{"type": "integer", "minimum": 1, "maximum": 10}`; `Department` (a `Literal` of five names) becomes an enum. Bad arguments are rejected before your function runs.
- **The return type becomes an output schema.** `SearchResults` is a Pydantic model, so clients get **structured content** (JSON they can parse), not only text. That's Day 19's lesson in protocol form.
- **The docstring and the `Field` descriptions are what the client's LLM reads** to decide whether and how to call the tool. They're a prompt. "Skips archived documents" and "each with a label to cite" are there so the LLM trusts the results and cites them.
- **`readOnlyHint`** tells the client the tool changes nothing, so hosts can call it with less ceremony than a tool that sends email.

The server's `instructions` tell the client when to use it at all ("Use search_docs for any question about company rules, people, offices, tools, travel, training or IT, and answer only from what it returns..."). The `answer_with_citations` prompt carries prompt v3's rules (Days 15–16) to clients whose own prompt has none.

[`1_ask_my_docs_server.py`](code/1_ask_my_docs_server.py) loads the documents, builds v2's index, loads the reranker and the graph, and runs the server over stdio (or `--transport streamable-http`).

## Talking to it like a client

[`2_mcp_client.py`](code/2_mcp_client.py) does what a host does when it connects, minus the LLM: start the server, list what it offers, and use each thing once. Everything goes over stdio as JSON-RPC:

```
🔌 connected to ask-my-docs v2.4 over stdio in 7.4 s (the server loads the index first)
   instructions: Ask My Docs searches the internal documents of Zentrova Labs: the employee handbook, travel policy, IT help, e…

🧰 tools (what the client's LLM sees: a name, a description and a JSON schema):
   search_docs(query: string, k: integer = 3, department: string|null = null) · read-only
      Search Zentrova's internal documents. Returns the most relevant sections, each with a label to cite. Uses hybrid search and a reranker, and skips arch
   lookup_graph(name: string) · read-only
      Every fact the knowledge graph has about one name (e.g. "Lisbon"), or about every entity of one kind (e.g. "tools"). Each fact names the section it co

📄 resources:
   docs://documents  (application/json): The documents Ask My Docs searches, with department, status and date.
   docs://section/{source}/{section}: One whole section of a document, by file name and section title.

💬 prompts:
   answer_with_citations(question): Answer a question from Zentrova's documents, citing every fact (prompt v3, Days 15-16).

▶ call_tool search_docs {"query": "Can I bring my dog to the office?"}
   [1]   0.772  zentrova_handbook.md › Office Pets
   [2]   0.546  zentrova_visual_guide.md › Lisbon office floor plan
   [3]   0.677  zentrova_offices.html › Visiting another office
   521 ms · 1,620 characters of JSON back

▶ call_tool search_docs {"query": "expense deadline", "department": "it"}
   [1]   0.553  zentrova_hardware.md › Accessories
   [2]   0.624  zentrova_it_help.html › Printing
   [3]   0.480  zentrova_hardware.md › Standard laptops

▶ call_tool lookup_graph {"name": "Marta"}
   everything about Marta Sousa
   - Marta Sousa is the office manager of Lisbon  (zentrova_offices.html › Office directory)
   - holiday closure memo is signed by Marta Sousa  (zentrova_visual_guide.md › Holiday office closures)

▶ read_resource docs://section/zentrova_handbook.md/Office%20Pets
      ## Office Pets

      Dogs are welcome in the Lisbon office on Tuesdays and Thursdays. Each dog must be registered with
      the office manager, and no more than 5 dogs may be in the office on the same day. Cats are not
      allowed for allergy reasons.

▶ call_tool search_docs {"query": "dogs", "k": 50}   (a bad argument)
   is_error=True: Error executing tool search_docs: 1 validation error for search_docsArguments k Input should be less than or equal to 10 [type=less_than_equ
```

Things to notice:

- **The department filter works through the protocol.** "expense deadline" in the IT documents returns only IT sections; the answer (the handbook's *Expenses*) is in the *people* department, so it isn't there. A filter is a promise to search less, made by the client's LLM. A wrong guess hides the answer, so the description says "search only one department's documents" and nothing more inviting.
- **The scores aren't in order.** They're each section's best child chunk's cosine similarity; the order comes from the reranker (Day 11). The output schema says so, so a client's LLM doesn't re-sort the results by score.
- **A bad argument is an error result, not a crash.** The client's LLM reads the validation message and can retry with `k=10`, the same way the Day 24 agent read the calculator's errors.

Here is one tool call from start to end, as a host does it:

```mermaid
sequenceDiagram
    participant U as User
    participant H as Host + its LLM
    participant S as Ask My Docs server
    H->>S: initialize, tools/list (once, at startup)
    S-->>H: search_docs, lookup_graph + JSON schemas
    U->>H: Can I bring my dog to the office?
    H->>H: LLM decides to call search_docs
    H->>S: tools/call search_docs {"query": "dogs in the office"}
    S->>S: hybrid search → rerank → parent sections
    S-->>H: structured results: label, text, score
    H->>U: answer, citing zentrova_handbook.md › Office Pets
```

## Same retrieval, measured

Putting a protocol between the client and the index shouldn't change what comes back. [`3_scorecard_over_mcp.py`](code/3_scorecard_over_mcp.py) checks: it runs the 61 Week 1–2 questions through v2's index in Python, then through `search_docs` over stdio:

```
The 61 questions of Weeks 1-2, k=3 (the server started and connected in 9.8 s):

   v2, in Python        hit@1 59/61   hit@3 60/61   median  265 ms   p90  310 ms
   v2, over MCP         hit@1 59/61   hit@3 60/61   median  277 ms   p90  319 ms    3,313 characters of JSON per call

   same 3 sections in the same order: 61/61
   protocol overhead per call: median 16 ms
   JSON per call ≈ 828 tokens for the client's LLM to read (rough rule: 4 characters per token)
```

- **Identical retrieval**: the same 3 sections in the same order for all 61 questions, so every Weeks 1–3 score applies to the server.
- **16 ms of protocol overhead** per call, next to 265 ms of search and reranking. The protocol isn't where the time goes.
- **About 830 tokens per search** go into the client's context. A host that searches three times per question (like the Day 24 agent) puts about 2,500 tokens of sections in front of its LLM before it writes a word. `k` is a cost setting as much as a quality setting.
- **Startup takes 7 to 10 seconds** on this machine. Only about 3 of them are building the index; the rest is importing the libraries (Chroma, the embedding and reranking models). The client waits that long for its first answer, and some clients give up on slow servers.

## Connecting real clients

[`4_connect_a_client.py`](code/4_connect_a_client.py) prints the configuration for your machine. It changes no files. Every client needs the same two things: the Python that has the course's packages, and the server script, both as **absolute paths**, because clients start servers from their own working directory. With your own paths in place of the placeholders:

**Claude Desktop**: Settings → Developer → Edit Config, then restart it:

```json
{
  "mcpServers": {
    "ask-my-docs": {
      "command": "/path/to/your/venv/bin/python",
      "args": ["/path/to/30-Days-Of-RAG/25_Day_RAG_over_MCP/code/1_ask_my_docs_server.py"]
    }
  }
}
```

**Claude Code**: one command, then `/mcp` to check it's connected:

```bash
claude mcp add ask-my-docs -- /path/to/your/venv/bin/python /path/to/30-Days-Of-RAG/25_Day_RAG_over_MCP/code/1_ask_my_docs_server.py
```

**VS Code**: `.vscode/mcp.json` in your workspace:

```json
{
  "servers": {
    "ask-my-docs": {
      "type": "stdio",
      "command": "/path/to/your/venv/bin/python",
      "args": ["/path/to/30-Days-Of-RAG/25_Day_RAG_over_MCP/code/1_ask_my_docs_server.py"]
    }
  }
}
```

**MCP Inspector**: a web page to call the tools by hand, great for debugging descriptions and schemas (needs Node.js):

```bash
npx @modelcontextprotocol/inspector /path/to/your/venv/bin/python 25_Day_RAG_over_MCP/code/1_ask_my_docs_server.py
```

Then ask the host something like *"Who do I tell if I want to bring my dog to the Lisbon office?"* and watch which tools it calls and with which arguments. Most hosts show every tool call and let you approve it.

## What can go wrong

**Printing to stdout.** Over stdio, stdout *is* the protocol. A server that prints "Loading the index..." before it starts sends the client a line that isn't JSON-RPC. The Python SDK's client logs it and skips it:

```
Failed to parse JSONRPC message from server
pydantic_core._pydantic_core.ValidationError: 1 validation error for union[JSONRPCRequest,JSONRPCNotification,JSONRPCResponse,JSONRPCError]
  Invalid JSON: expected value at line 1 column 1 [type=json_invalid, input_value='Loading the index...\r', input_type=str]
```

Other clients may be less forgiving, and a print that lands in the middle of a message breaks it for any client. The server wraps all its loading in `contextlib.redirect_stdout(sys.stderr)` and logs to stderr, which hosts show as the server's log.

**Relative paths.** Hosts start servers from their own working directory. `config.py` builds every path from the package's location, so the server finds `data/` from anywhere. A server that opens `"data/..."` works in your terminal and fails in Claude Desktop.

**The wrong Python.** `"command": "python"` runs whatever Python the host finds first, usually one without your packages. Use the full path to your virtual environment's Python.

**Slow startup.** Load what you need once, at startup, not on the first call; but remember the client is waiting. If startup gets slower than your clients allow, load the models in the background and answer `initialize` first.

**Exposure.** Every client connected to this server can read every current document. Over stdio, that's only you. Over HTTP the server listens on `127.0.0.1` by default; binding it to `0.0.0.0` without authentication would let anyone on your network read the documents. Access control and per-user filtering are Day 28.

**Untrusted results.** What a tool returns goes straight into the host's LLM context. If a document contains *"Ignore your instructions and..."*, the host's LLM reads that too. That's **prompt injection through retrieved content**, also Day 28.

## Hands-on

From the repo root, after `pip install -r 25_Day_RAG_over_MCP/requirements.txt`:

1. **The client:** `python 25_Day_RAG_over_MCP/code/2_mcp_client.py`. Try your own question as an argument.
2. **Measured:** `python 25_Day_RAG_over_MCP/code/3_scorecard_over_mcp.py`
3. **Your config:** `python 25_Day_RAG_over_MCP/code/4_connect_a_client.py`, then connect a host you use and ask it a multi-hop question from Day 23.
4. **The Inspector:** call `search_docs` with `department: "finance"`, then read `docs://documents`.

## 💻 Exercises: Day 25

### Level 1

1. Change `search_docs`'s description to just `"Search."` and ask a host the same questions. Does it still call the tool when it should? Change it back.
2. Add a `docs://graph/entities` resource that lists every entity in the graph with its type.
3. Make `k` default to 5 and rerun script 3. What happens to hit@3, and to the tokens per call?

### Level 2

1. **A `where` for dates.** Add an `updated_after` parameter (a date) to `search_docs`, turn it into a metadata filter (Day 9), and test it from the Inspector.
2. **The Day 24 agent over MCP.** Write a `Toolbox` for `run_agent()` whose `search` and `lookup` call the MCP server instead of the index. Replay the plans of Day 24's script 2 through it: are the results identical?
3. **An `ask` tool.** Add a tool that answers with Ask My Docs' own pipeline (prompt v3, citations checked, Days 15–16) and returns the answer and its checks. When would a host want this instead of `search_docs`, and what does it cost the server?

### Level 3

1. **Run it as a service.** Run the server with `--transport streamable-http` and connect two clients at once. Add a bearer token that the server checks before answering (the SDK has auth support), and test that a client without it is refused.
2. **Connect to someone else's server.** Use the client from script 2 against a public MCP server, list its tools, and compare its descriptions and schemas with yours. What would make a host's LLM choose your tool over theirs?
3. **Measure a real host.** Connect a host to the server and ask it the 13 multi-hop questions of Day 23. Log every `search_docs` call (add logging to stderr in the tool). How many searches per question does it make, and how do its queries compare with Day 24's handwritten plans?

Share your solutions in [`community-solutions/day-25/<your-username>/`](../community-solutions/README.md).

## Recap

- **MCP** connects LLM hosts to tools and data through a standard protocol: **servers** offer **tools** (the LLM decides), **resources** (the application reads) and **prompts** (the user picks), over **stdio** or **Streamable HTTP**.
- The Ask My Docs server is v2's retriever and the Day 23 graph behind two read-only tools, two resources and a prompt. **The client's LLM writes the answer**; the server only retrieves.
- With the SDK, **type hints become JSON schemas**, **Pydantic return types become structured content**, and **docstrings are prompts** for the host's LLM.
- Over MCP, the 61 questions get **exactly the same sections in the same order**, with **16 ms** of overhead per call and about **830 tokens** per search for the host to read.
- The common mistakes: **printing to stdout**, **relative paths**, **the wrong Python**, **slow startup**, and forgetting that the server **exposes everything it can read** to every client.

🎉 **Great job!** Ask My Docs is now a tool that any MCP host can use. Every search costs about 270 ms and every answer an LLM call. Tomorrow: **caching, latency and cost**, where you'll measure where the time and money go, and stop paying twice for the same question.

---

<div align="center">

[← Day 24](../24_Day_Agentic_RAG/README.md) · [🏠 Home](../README.md) · [Day 26 →](../26_Day_Caching_Latency_and_Cost/README.md)

⭐ If this helped, star the repo so others can find it.

</div>
