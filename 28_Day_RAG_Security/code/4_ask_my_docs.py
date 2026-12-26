"""Ask My Docs v2.7: v2 with a knowledge graph, an agent mode, caches, traces and access control.

New in v2.7 (Day 28):
- --user employee|engineer|hr: every search is filtered by the documents that user's groups
  may read (data/metadata/access.json). One wrapper enforces it for the chat, the agent,
  JSON answers, the graph and the cache. :user hr switches user (a demo: in a real app,
  the user comes from the login), :whoami shows who you are
- --security-docs: also load data/security/: a vendor FAQ with a prompt injection in it,
  salary bands (HR only) and an incident report (engineering only)
- documents are scanned for prompt injection when they're loaded, and flagged paragraphs
  are quarantined (left out of the index); --allow-flagged keeps them, to see the attack
- a source can't close the prompt's <context> block: its tags are neutralized
- answers are checked before they're shown: image links, and links or email addresses
  the sources don't contain, are removed and reported
- a message that looks like instructions to the assistant is flagged (and traced), and
  answered as a question, with the user's usual access

From v2.6 (Day 27):
- every question is traced: the standalone question, retrieval (embedding, vector search,
  BM25, the reranker), the gate, the LLM call with its tokens, the checks, the cache.
  :trace shows the last trace as a waterfall
- --trace: also write every trace to .cache/traces/ask_my_docs.jsonl, one line each
  (--trace-sample 0.1 keeps 10%, plus every error and every slow answer)
- --no-content: traces keep the size and a hash of questions, prompts and answers, not the text
- :good and :bad [comment]: feedback on the last answer, saved with its trace id, so
  3_debug_with_traces.py can show what the app did for every answer someone didn't like

From v2.5 (Day 26):
- the reranker reads 10 candidates instead of 20: the same scorecard, about 40% faster search
- --cache: an exact cache for searches and for whole answers. A repeated question (after
  normalizing case, spaces and punctuation) costs no search and no LLM call. Every entry is
  tied to the filter, prompt, k, model, search mode and a fingerprint of the documents
- --semantic-cache 0.92: also reuse the answer of a question with a similar embedding.
  Measure the threshold on your own questions first (Day 26 README): too low, and users
  get answers to questions they didn't ask
- :cache shows how many lookups hit
- v2.4 (Day 25) changed the package, not the app: Ask My Docs as an MCP server

From v2.3 (Day 24):
- --agent (or :agent on): instead of retrieve-then-answer, your LLM runs a loop. At each
  step it picks one action: search the index, look up the knowledge graph, calculate, or
  answer. The app shows every step, and the answer gets the usual checks: citations must
  point to sources the agent saw, numbers must be in a source or a calculation
- the loop stops on an answer, after 6 steps, on a repeated action, an invalid reply or
  12,000 characters of observations (see ask_my_docs/agent.py)
- :steps shows the last agent run in full, with every observation
- every agent answer ends with its cost: LLM calls, tool calls, characters sent to the LLM

From v2.2 (Day 23):
- --graph (or :graph on): after the top k sections, up to 2 more sections reached
  through the knowledge graph (data/graph/zentrova_graph.json) from the entities your
  question mentions; a global question ("Which tools...?", "What do the documents say
  about Lisbon?") gets the graph facts it asks for, as one more source
- :graph Lisbon shows every fact the graph has about an entity, with its section
- the sources show which ones the graph added, and through which entities
- v2.1 (Day 22) changed the package, not the app: Ask My Docs inside LangChain and LlamaIndex

From v2.0 (Day 21):
- with the course documents, the table documents (data/tables/) and the visual guide
  (data/images/) are loaded too: one index of everything, the one the scorecard measures.
  --no-tables and --no-images leave them out
- :score runs the scorecard's retrieval checks (61 questions, 32 conversation messages,
  30 table questions, 16 image questions) on the index you're chatting with, and
  compares them with data/eval/scorecard_baseline.json. Try it after :rerank off
- the scorecard itself: 1_scorecard.py, 2_regression_gate.py (see the Day 21 README)

From v1.12 (Day 20):
- every image in a document (Markdown ![alt](file) or HTML <img>) gets a description
  below it, so its content can be searched and quoted: --describe handwritten (the
  course's reference descriptions; other images keep their alt text), llm (your vision
  model writes them, once, cached) or alt (alt text only, like v1.11)
- data/images/: a guide whose facts are almost all in its images (loaded by default since v2.0)
- --vision (or :vision): when a retrieved source shows an image, the image itself is
  sent to the LLM with the question. Needs a vision model.

From v1.11 (Day 19):
- tables in HTML and PDF files are loaded as Markdown tables, and every table row
  is searched as its own chunk ("Office: Porto; Country: Portugal; ..."); the LLM
  still gets the whole table, as the row's parent
- data/tables/: an HTML, a Markdown and a PDF table (loaded by default since v2.0)
- --json (or :json): the answer is a validated JSON object, {found, answer, sources, quotes};
  a reply that doesn't match the schema is sent back once with the error, and every
  quote is checked against the source it cites

From v1.10 (Day 18):
- follow-ups work: "How long are they valid?" is rewritten as a standalone question
  before searching (--memory condense: one small LLM call per follow-up), and the
  app shows what it searched for
- the last 3 turns are shown to the LLM that writes the answer, so it can follow
  the conversation; facts still come only from the sources
- :new starts a new conversation, :history shows it

From v1.9 (Day 17):
- --judge: after each answer, a second LLM call checks that every claim in it is
  stated in the sources (the faithfulness judge from ask_my_docs/judge.py)

From v1.8 (Day 16):
- prompt v3: sources are numbered [1] [2] [3] and the LLM cites one after every sentence
- citations are checked: each [n] must exist, every sentence needs one, and
  each evidence quote must be in the source it's attributed to
- the answer ends with the sources it cited: file, section and page
- --attribute: for every sentence, also compute the best-supporting source with
  the reranker, and flag sentences where it disagrees with the LLM's citation

From v1.7 (Day 15): evidence quotes, answer checks, the --min-relevance gate.

Run:  python 4_ask_my_docs.py                              (prompt v3, parents, hybrid, rerank, condense)
      python 4_ask_my_docs.py --graph                      (+ the knowledge graph, Day 23)
      python 4_ask_my_docs.py --agent                      (an agent picks the searches, Day 24)
      python 4_ask_my_docs.py --cache                      (repeated questions cost nothing, Day 26)
      python 4_ask_my_docs.py --trace                      (save a trace of every answer, Day 27)
      python 4_ask_my_docs.py --security-docs --user hr    (restricted documents, as someone in HR, Day 28)
      python 4_ask_my_docs.py --no-tables --no-images      (only the 4 documents of Week 1)
      python 4_ask_my_docs.py --describe llm               (your vision LLM describes each image, once)
      python 4_ask_my_docs.py --vision                     (send retrieved images to a vision LLM)
      python 4_ask_my_docs.py --json                       (answers as validated JSON)
      python 4_ask_my_docs.py --json --json-mode           (also ask the provider's JSON mode)
      python 4_ask_my_docs.py --memory heuristic           (no LLM call for follow-ups)
      python 4_ask_my_docs.py --memory last                (no memory, like v1.9)
      python 4_ask_my_docs.py --judge                      (judge every answer: one more LLM call each)
      python 4_ask_my_docs.py --attribute                  (also compute citations)
      python 4_ask_my_docs.py --prompt v1 --attribute      (no citations asked for: compute them)
      python 4_ask_my_docs.py --query rewrite --min-relevance -9   (with the off-topic gate)
      python 4_ask_my_docs.py --no-parents                 (plain chunks, like v1.5)
      python 4_ask_my_docs.py --query multi                (question + 3 LLM variants, fused)
      python 4_ask_my_docs.py --no-rerank                   (like v1.3)
      python 4_ask_my_docs.py --search vector               (vector first stage; or bm25)
      python 4_ask_my_docs.py --where "department=it"       (search only IT documents)
      python 4_ask_my_docs.py --path my_folder/             (your own files)

While chatting:
  :user hr      ask as another user: employee, engineer or hr (:whoami shows who you are)
  :trace        the last answer's trace: every step, when it ran and how long it took
  :good         the last answer was good (:bad wrong source, for example): saved with its trace id
  :cache        how many searches and answers came from the cache
  :agent on     answer with the agent loop (:agent off to go back to one search)
  :steps        the last agent run, step by step, with every observation
  :graph on     add sections and facts from the knowledge graph (:graph off to stop)
  :graph Lisbon every fact the graph has about an entity
  :vision       send the retrieved images to the LLM (:vision off to stop)
  :images       list the images found in the documents
  :json         answer as validated JSON (:json off to go back to text)
  :new          start a new conversation (forget the earlier turns)
  :history      show the conversation so far, with what was searched for each turn
  :memory heuristic   switch between last, previous, all, heuristic and condense
  :prompt v1    switch between the prompts v0, v1, v2 and v3
  :attribute    compute citations for every answer (:attribute off to stop)
  :judge        judge every answer's faithfulness (:judge off to stop)
  :gate -9      set the relevance gate (:gate off to remove it)
  :raw          show the LLM's full last reply, with its Evidence line
  :query multi  switch between none, rewrite, multi and hyde
  :rerank off   switch the reranker off (or on)
  :search bm25  switch the first stage between hybrid, vector and bm25
  :filter department=finance, updated>=20260101   set a filter for the next questions
  :filter off   remove it          :filter   show the current filter
  :score        the scorecard's retrieval checks on this index, against the baseline
  :docs         list the loaded documents with their metadata
  :k 3          change how many chunks are retrieved
  :context      show the full context sent with the last question
  :quit         exit
"""

import argparse
from pathlib import Path

from ask_my_docs import __version__, config
from ask_my_docs.chunkers import CHUNKERS
from ask_my_docs.agent import run_agent, scratchpad
from ask_my_docs.cache import AnswerCache, CachedIndex, fingerprint
from ask_my_docs.graph import GraphStore, KnowledgeGraph
from ask_my_docs.conversation import STRATEGIES as MEMORY, History, search_query
from ask_my_docs.citations import answer_sentences, attribute, cited_numbers
from ask_my_docs.hybrid import MODES, HybridStore
from ask_my_docs.images import MODES as DESCRIBE, IMAGE_PATHS, describe_images
from ask_my_docs.judge import judge_faithfulness
from ask_my_docs.loaders import load_folder, load_path, load_url
from ask_my_docs.parents import ParentStore
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog, combine, filter_from_question, parse_filter
from ask_my_docs.pipeline import JsonResult, answer, answer_json
from ask_my_docs.prompt import NUMBERED, PROMPTS
from ask_my_docs.query import STRATEGIES, QueryStore
from ask_my_docs.rerank import RerankStore, cross_encoder
from ask_my_docs.scorecard import BASELINE, V2, check_conversations, check_images, check_retrieval, check_tables
from ask_my_docs.scorecard import cell, load as load_run
from ask_my_docs.security import (USERS, AccessControlledIndex, access_filter, attach_access, check_output,
                                  load_security_documents, quarantine, scan)
from ask_my_docs.tracing import TRACES_DIR, JsonlExporter, instrument, record_feedback, span, trace, waterfall
from ask_my_docs.vectorstore import ChromaStore

FEEDBACK = TRACES_DIR / "feedback.jsonl"

# Below every supported claim in data/eval/claims.jsonl (lowest: -3.99, see 2_attribute_claims.py).
# A low score is a red flag; a high score is NOT proof: wrong-number claims score high too.
WEAK_SUPPORT = -5.0


def describe(info: dict) -> str:
    """Where a source came from: its reranker score and its rank before reranking, or the graph."""
    if "graph" in info:
        return f"graph: {info['graph']}"
    parts = [f"found by {info['found_by']} of {info['queries']} queries"] if "found_by" in info else []
    if "child_rank" in info:
        parts.append(f"via child #{info['child_rank']}")
    if "rerank" in info:
        parts.append(f"R {info['rerank']:>6.2f} (was #{info['first_rank']})")
    for name, key in (("V", "vector_rank"), ("B", "bm25_rank")):
        if key in info:
            parts.append(f"{name} #{info[key]}" if info[key] else f"{name}  -")
    return "  ".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Ask My Docs v{__version__}")
    parser.add_argument("--path", type=Path, default=config.DATA_DIR, help="a file or a folder")
    parser.add_argument("--url", action="append", default=[], help="a web page to add (repeatable)")
    parser.add_argument("--chunker", default=config.CHUNKER, choices=list(CHUNKERS))
    parser.add_argument("--k", type=int, default=config.TOP_K, help="chunks sent to the LLM per question")
    parser.add_argument("--no-parents", action="store_true",
                        help="index plain chunks (--chunker) instead of contextual children of sections")
    parser.add_argument("--query", default="none", choices=STRATEGIES, help="transform the question first")
    parser.add_argument("--search", default="hybrid", choices=MODES, help="the first stage")
    parser.add_argument("--no-rerank", action="store_true", help="don't rerank (v1.3 behaviour)")
    parser.add_argument("--candidates", type=int, default=config.RERANK_CANDIDATES,
                        help="how many first-stage results the reranker reads")
    parser.add_argument("--where", default="", help='a filter, e.g. "department=it, updated>=20260101"')
    parser.add_argument("--archive", action="store_true", help="also load the old versions in data/archive/")
    parser.add_argument("--all-versions", action="store_true", help="don't filter out archived documents")
    parser.add_argument("--no-auto-filter", action="store_true", help="don't read filters from the question")
    parser.add_argument("--min-score", type=float, default=config.MIN_SCORE,
                        help="refuse without calling the LLM if the best chunk's cosine is below this (0 = off)")
    parser.add_argument("--min-relevance", type=float, default=config.MIN_RELEVANCE,
                        help="refuse without calling the LLM if the reranker scores the best chunk below this")
    parser.add_argument("--prompt", default=config.PROMPT, choices=list(PROMPTS), help="the system prompt (Days 15-16)")
    parser.add_argument("--attribute", action="store_true",
                        help="compute each sentence's best-supporting source with the reranker (Day 16)")
    parser.add_argument("--judge", action="store_true", help="judge every answer's faithfulness with the LLM (Day 17)")
    parser.add_argument("--memory", default="condense", choices=MEMORY,
                        help="how a follow-up becomes a search query (Day 18)")
    parser.add_argument("--no-tables", action="store_true", help="don't load the table documents in data/tables/")
    parser.add_argument("--json", action="store_true", help="answer as validated JSON (Day 19)")
    parser.add_argument("--json-mode", action="store_true",
                        help="with --json, also ask the provider's JSON mode (not every provider has one)")
    parser.add_argument("--no-images", action="store_true", help="don't load the visual guide in data/images/")
    parser.add_argument("--describe", default="handwritten", choices=DESCRIBE,
                        help="how images become text: alt text, the course's descriptions, or your vision LLM")
    parser.add_argument("--vision", action="store_true", help="send retrieved images to a vision LLM (Day 20)")
    parser.add_argument("--graph", action="store_true", help="add sections and facts from the knowledge graph (Day 23)")
    parser.add_argument("--agent", action="store_true", help="answer with an agent loop: the LLM picks the tools (Day 24)")
    parser.add_argument("--cache", action="store_true", help="cache searches and answers (Day 26)")
    parser.add_argument("--semantic-cache", type=float, default=None, metavar="THRESHOLD",
                        help="with --cache, also reuse answers to similar questions (e.g. 0.92)")
    parser.add_argument("--user", default="employee", choices=list(USERS),
                        help="whose access to search with (Day 28)")
    parser.add_argument("--security-docs", action="store_true",
                        help="also load data/security/: an attacked vendor FAQ and two restricted documents")
    parser.add_argument("--allow-flagged", action="store_true",
                        help="index paragraphs the injection scanner flags (to see the attack work)")
    parser.add_argument("--trace", action="store_true", help="write every answer's trace to .cache/traces/ (Day 27)")
    parser.add_argument("--trace-sample", type=float, default=1.0,
                        help="with --trace, the share of traces to keep (errors and slow answers are always kept)")
    parser.add_argument("--no-content", action="store_true",
                        help="traces keep sizes and hashes instead of questions, prompts and answers")
    args = parser.parse_args()
    instrument()  # Day 27: embedding, vector search, BM25 and the reranker become spans
    exporter = JsonlExporter(TRACES_DIR / "ask_my_docs.jsonl", sample=args.trace_sample) if args.trace else None

    documents = load_path(args.path) + [load_url(url) for url in args.url]
    if args.archive:
        documents += load_folder(config.ARCHIVE_DIR)
    course = args.path.resolve() == config.DATA_DIR.resolve()
    tables = course and not args.no_tables     # v2.0: on by default with the course documents
    images = course and not args.no_images
    if tables:
        documents += load_folder(config.TABLES_DIR)
    if images:
        documents += load_folder(config.IMAGES_DIR)
    documents = [describe_images(doc, args.describe) for doc in documents]  # Day 20
    if IMAGE_PATHS:
        print(f"🖼️  {len(IMAGE_PATHS)} images found, described with: {args.describe}")
    if not documents:
        raise SystemExit("No documents found. Supported: .md .txt .pdf .html .htm")
    attach_catalog(documents)
    if args.security_docs:  # Day 28
        documents += load_security_documents()
    attach_access(documents)  # every document gets an access group; "all" unless access.json says otherwise
    if not args.allow_flagged:
        documents, findings = quarantine(documents)
        for f in findings:
            print(f"🚫 quarantined a paragraph of {f.source}: {f.rule} ({f.text[:50]!r})")
    chunker = args.chunker if args.no_parents else "children-200-contextual-of-sections"
    store = ChromaStore(chunker, name=args.path.stem + ("-archive" if args.archive else "")
                        + ("-tables" if tables else "")
                        + (f"-images-{args.describe}" if IMAGE_PATHS else "")
                        + "-acl" + ("-security" if args.security_docs else "")
                        + ("-unscanned" if args.allow_flagged else ""))
    reranker = RerankStore(HybridStore(store, args.search), candidates=args.candidates, enabled=not args.no_rerank)
    # Outside in: rewrite the question -> map children to parents -> rerank children -> hybrid search
    query_store = QueryStore(reranker if args.no_parents else ParentStore(reranker), args.query)
    # Day 23: the knowledge graph describes the course documents, so it's only offered with them
    graph = KnowledgeGraph.load() if course else None
    # Day 26: an exact cache in front of search; whole answers are cached further down
    cached_store = CachedIndex(query_store, documents) if args.cache else query_store
    # Day 28: every search is limited to what the user may read. Outside the cache, so its keys include the filter
    search_store = AccessControlledIndex(cached_store, args.user)
    answers = AnswerCache(args.semantic_cache) if args.cache else None
    docs_version = fingerprint(documents)
    graph_store = GraphStore(search_store, graph, documents) if graph else None
    if args.graph and not graph:
        raise SystemExit("--graph needs the course documents: the graph describes them (run without --path)")
    index = graph_store if args.graph else search_store
    print(f"📚 Ask My Docs v{__version__} · {args.path.name} · {chunker} · {index.mode} · "
          f"k={args.k} · prompt {args.prompt} · memory {args.memory} · {config.LLM_MODEL}")
    print(f"Loaded {len(documents)} documents" + (f", a graph of {len(graph.entities)} entities and "
                                                  f"{len(graph.triples)} facts" if graph else ""))
    index.sync(documents)
    if reranker.enabled:
        cross_encoder()  # load the reranker now, so the first question isn't slow

    base = None if args.all_versions else CURRENT_ONLY  # applied to every search
    sticky = parse_filter(args.where)                   # set by --where or :filter
    print(f"Filter: {combine(base, sticky)} · and on every search, what {args.user} may read: {access_filter(args.user)}")
    prompt, gate, show_attribution, judging = args.prompt, args.min_relevance, args.attribute, args.judge
    if gate is not None:
        print(f"Gate: refuse when the best chunk's reranker score is below {gate}")
    print("Type a question, or :quit to exit.\n")

    k, last = args.k, None
    history, memory, as_json, vision = History(), args.memory, args.json, args.vision
    agent_mode, last_run, last_trace = args.agent, None, None
    while True:
        try:
            question = input("❓ ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question in (":quit", ":q"):
            break
        if question == ":new":
            history.clear()
            print("   🧹 new conversation\n")
            continue
        if question == ":history":
            if not history.turns:
                print("   (no turns yet)\n")
            for n, turn in enumerate(history.turns, start=1):
                print(f"   {n}. {turn.message}")
                if turn.query != turn.message:
                    print(f"      ✏️  searched: {turn.query}")
                print(f"      💬 {turn.answer[:100]}{'…' if len(turn.answer) > 100 else ''}")
            print()
            continue
        if question in (":vision", ":vision on", ":vision off"):
            vision = not question.endswith("off")
            print(f"   images sent to the LLM: {'on (needs a vision model)' if vision else 'off'}\n")
            continue
        if question == ":images":
            for (source, name), path in IMAGE_PATHS.items():
                print(f"   {source:<30} {name:<26} {path.stat().st_size // 1024} KB")
            print("   (no images in the loaded documents)\n" if not IMAGE_PATHS else "")
            continue
        if question in (":json", ":json on", ":json off"):
            as_json = not question.endswith("off")
            print(f"   answers as: {'JSON' if as_json else 'text'}\n")
            continue
        if question.startswith(":memory "):
            strategy = question.split()[1]
            if strategy not in MEMORY:
                print(f"   choose from: {', '.join(MEMORY)}\n")
                continue
            memory = strategy
            print(f"   follow-ups now use: {memory}\n")
            continue
        if question == ":score":  # Day 21: the scorecard's retrieval checks, on this index
            if not (tables and images):
                print("   :score needs all the course documents: run without --path, --no-tables, --no-images\n")
                continue
            baseline = load_run() if BASELINE.exists() else None
            print(f"   {'':<46}{'now':>13}{'baseline':>13}   ({index.mode})")
            metrics = check_retrieval(index, documents)[0] + check_conversations(index, documents, V2)
            for metric in metrics + check_tables(index) + check_images(index, documents):
                before = baseline.get(metric.key) if baseline else None
                mark = "" if before is None or metric.value == before.value else \
                    ("  ▲" if metric.value > before.value else "  ▼")
                print(f"   {metric.key:<46}{cell(metric):>13}{cell(before):>13}{mark}")
            print()
            continue
        if question == ":whoami":
            print(f"   you are {search_store.user}: groups {', '.join(USERS[search_store.user])}\n")
            continue
        if question.startswith(":user "):
            name = question.split()[1]
            if name not in USERS:
                print(f"   choose from: {', '.join(USERS)}\n")
                continue
            search_store.user = name
            print(f"   now asking as {name} (groups: {', '.join(USERS[name])}). "
                  "In a real app this comes from the login, never from the chat.\n")
            continue
        if question == ":trace":
            print((waterfall(last_trace) if last_trace else "   (no answer traced yet)") + "\n")
            continue
        if question.split()[0] in (":good", ":bad"):
            if not last_trace:
                print("   (no answer yet)\n")
                continue
            rating, _, comment = question[1:].partition(" ")
            record_feedback(FEEDBACK, last_trace.trace_id, rating, comment.strip())
            saved = "" if exporter else " (its trace isn't saved: run with --trace)"
            print(f"   📝 thanks: saved for trace {last_trace.trace_id[:8]}{saved}\n")
            continue
        if question == ":cache":
            if not answers:
                print("   no cache: run with --cache\n")
                continue
            print(f"   searches: {search_store.cache.stats()} · answers: {answers.stats()}\n")
            continue
        if question in (":agent", ":agent on", ":agent off"):
            agent_mode = not question.endswith("off")
            print(f"   answering with: {'the agent loop' if agent_mode else 'one search, then the LLM'}\n")
            continue
        if question == ":steps":
            print(scratchpad(last_run.steps) if last_run else "   (no agent run yet)\n")
            continue
        if question in (":graph on", ":graph off"):
            if not graph:
                print("   the knowledge graph describes the course documents: run without --path\n")
                continue
            index = graph_store if question.endswith("on") else search_store
            print(f"   now searching with {index.mode}\n")
            continue
        if question.startswith(":graph "):
            name = question.removeprefix(":graph ").strip()
            linked = (graph.link(name) or [e for e in graph.entities if name.lower() in e.lower()]) if graph else []
            if not linked:
                print("   no such entity in the graph (try :graph Lisbon)\n" if graph else
                      "   the knowledge graph describes the course documents: run without --path\n")
                continue
            for t in graph.touching[linked[0]]:
                print(f"   {t.text():<62} {t.label()}")
            print(f"   ({len(graph.touching[linked[0]])} facts about {linked[0]}, a {graph.entities[linked[0]]['type']})\n")
            continue
        if question.startswith(":prompt "):
            version = question.split()[1]
            if version not in PROMPTS:
                print(f"   choose from: {', '.join(PROMPTS)}\n")
                continue
            prompt = version
            print(f"   now answering with prompt {prompt}\n")
            continue
        if question.startswith(":gate"):
            value = question.removeprefix(":gate").strip()
            try:
                gate = None if value in ("", "off") else float(value)
            except ValueError:
                print("   use :gate -9 or :gate off\n")
                continue
            print(f"   gate: {'off' if gate is None else f'refuse below {gate}'}\n")
            continue
        if question in (":attribute", ":attribute on", ":attribute off"):
            show_attribution = not question.endswith("off")
            print(f"   computed citations: {'on' if show_attribution else 'off'}\n")
            continue
        if question in (":judge", ":judge on", ":judge off"):
            judging = not question.endswith("off")
            print(f"   judge: {'on' if judging else 'off'}\n")
            continue
        if question == ":raw":
            raw = (last.result.raw if isinstance(last, JsonResult) else last.raw) if last else ""
            print(raw or "   (no LLM reply yet)", "\n")
            continue
        if question.startswith(":query "):
            strategy = question.split()[1]
            if strategy not in STRATEGIES:
                print(f"   choose from: {', '.join(STRATEGIES)}\n")
                continue
            query_store.strategy = strategy
            print(f"   now searching with {index.mode}\n")
            continue
        if question in (":rerank on", ":rerank off"):
            reranker.enabled = question.endswith("on")
            if reranker.enabled:
                cross_encoder()
            print(f"   now searching with {index.mode}\n")
            continue
        if question.startswith(":search "):
            mode = question.split()[1]
            if mode not in MODES:
                print(f"   choose from: {', '.join(MODES)}\n")
                continue
            reranker.first_stage.mode = mode
            print(f"   now searching with {index.mode}\n")
            continue
        if question == ":docs":
            for doc in documents:
                m = doc.metadata
                print(f"   {m['type']:<5} {m['source']:<34} {m.get('department', '-'):<12} "
                      f"{m['status']:<9} {m.get('updated', '-')}")
            print()
            continue
        if question == ":filter":
            print(f"   filter: {combine(base, sticky)}\n")
            continue
        if question.startswith(":filter "):
            text = question.removeprefix(":filter ").strip()
            try:
                sticky = None if text == "off" else parse_filter(text)
            except ValueError as error:
                print(f"   {error}\n")
                continue
            print(f"   filter: {combine(base, sticky)}\n")
            continue
        if question.startswith(":k "):
            k = int(question.split()[1])
            print(f"   now retrieving {k} chunks\n")
            continue
        if question == ":context":
            print((last.context if last and last.context else "   (no context sent yet)"), "\n")
            continue

        # Day 27: everything from here to the answer is one trace (written to disk with --trace)
        mode = "agent" if agent_mode else "json" if as_json else "text"
        with trace("answer", exporter, capture_content=not args.no_content,
                   attributes={"app.version": __version__, "app.mode": mode}) as turn:
            last_trace = turn
            turn.root.content("question", question)
            turn.root.set({"security.user": search_store.user})
            flags = scan(question)  # Day 28: logged, not blocked; what the user may read doesn't depend on it
            if flags:
                turn.root.set({"security.input_flags": [f.rule for f in flags]})
                print(f"   🚩 this message looks like instructions to the assistant ({', '.join(f.rule for f in flags)}); "
                      "answering it as a question, with your usual access")
            # Day 18: a follow-up becomes a standalone question before anything else sees it
            with span("standalone question", strategy=memory) as s:
                standalone = search_query(question, history, memory)
                s.content("standalone", standalone)
            if standalone != question:
                print(f"   ✏️  standalone: {standalone}")
            auto, phrase = (None, "") if (sticky or args.no_auto_filter) else filter_from_question(standalone)
            if auto:
                print(f"   🔎 filter {auto} (you said {phrase!r})")
            if agent_mode:  # Day 24: the LLM decides what to look up, step by step
                with span("agent") as s:  # its searches are spans too; its LLM calls aren't (an exercise)
                    last_run = run = run_agent(standalone, search_store, graph)
                    s.set({"agent.steps": len(run.steps), "agent.llm_calls": run.llm_calls, "agent.stop": run.stop})
                for n, step in enumerate(run.steps, start=1):
                    a = step.action
                    if a.tool == "answer":
                        continue
                    found = [line for line in step.observation.splitlines() if line[:1] == "[" and "]" in line[:5]]
                    print(f"   {n}. {a.tool}: {a.input}")
                    for line in found or step.observation.splitlines()[:1]:
                        print(f"      → {line}")
                print(f"   ⏹  {run.stop}")
                if run.answer is not None:
                    guard = check_output(run.answer, scratchpad(run.steps))  # Day 28
                    print(f"\n💬 {guard.safe_text}\n")
                    for problem in guard.problems:
                        print(f"   🛡️  removed from the answer: {problem}")
                    c = run.citations
                    print(f"   {'✅' if c.ok else '⚠️ '} citations: cited {c.cited or 'none'}"
                          + (f", invalid {c.invalid}" if c.invalid else "")
                          + (f", {len(c.uncited)} sentence(s) without one" if c.uncited else ""))
                    print(f"   {'✅' if run.check.ok else '⚠️ '} {run.check.summary(expect_quotes=False)}")
                    for n in c.cited:
                        print(f"      [{n}] {run.sources[n - 1][0].label()}")
                for warning in run.warnings:
                    print(f"   ⚠️  {warning}")
                print(f"   💸 {run.llm_calls} LLM calls · {run.tool_calls} tool calls · "
                      f"{run.prompt_chars:,} characters sent to the LLM\n")
                history.add(question, standalone, run.answer or "")
                continue
            if as_json:  # Day 19: the answer as a validated JsonAnswer
                last = answer_json(standalone, index, k, where=combine(base, sticky, auto),
                                   conversation=history.as_text(), json_mode=args.json_mode)
                print(f"   sources ({index.mode}):")
                for n, (chunk, score) in enumerate(last.hits, start=1):
                    print(f"  [{n}] {score:.3f} {chunk.label()}")
                value = last.result.value
                if value is None:
                    print(f"\n   ❌ no valid JSON after {last.result.attempts} attempts: {last.result.errors[-1]}\n")
                    history.add(question, standalone, "")
                    continue
                print(f"\n🧾 {value.model_dump_json(indent=2)}\n")
                if last.result.attempts > 1:
                    print(f"   🔁 attempt 1 was rejected: {last.result.errors[0]}")
                print("   ✅ valid JSON, matches the schema")
                for problem in last.problems:
                    print(f"   ⚠️  {problem}")
                if value.found and not last.problems:
                    print("   ✅ every quote is in the source it cites")
                print(f"   ⏱ retrieve {last.retrieve_s * 1000:.0f} ms · generate {last.generate_s:.1f} s "
                      f"({last.result.attempts} LLM call{'s' if last.result.attempts > 1 else ''})\n")
                history.add(question, standalone, value.answer)
                continue
            scope = (combine(base, sticky, auto), prompt, k, config.LLM_MODEL, docs_version, index.mode,
                     access_filter(search_store.user), gate, vision)
            cached = answers.get(standalone, scope) if answers else None
            if cached:
                last, how = cached
                turn.root.set({"cache.hit": how})
            else:
                last = answer(standalone, index, k, args.min_score, where=combine(base, sticky, auto),
                              min_relevance=gate, prompt=prompt, conversation=history.as_text(), vision=vision)
                if answers and not last.refused_early:
                    answers.put(standalone, scope, last)
            history.add(question, standalone, last.text)
            turn.root.content("answer", last.text)
            turn.root.set({"answer.refused": bool(last.refused_early or (last.check and last.check.refused))})
            if last.images:
                print(f"   🖼️  images sent to the LLM: {', '.join(path.name for path in last.images)}")
            if query_store.strategy != "none":
                for query in query_store.last_queries[0]:
                    print(f"   ✏️  {query[:110]}{'…' if len(query) > 110 else ''}")
            print(f"   sources ({index.mode}):")
            infos = index.explain[0] if index.explain and not cached else [{}] * len(last.hits)
            for n, ((chunk, score), info) in enumerate(zip(last.hits, infos), start=1):
                print(f"  [{n}] {score:.3f} {'█' * round(score * 20):<20} {describe(info):<36} {chunk.label()}")
            guard = None if last.refused_early else check_output(last.text, last.context)  # Day 28
            print(f"\n💬 {guard.safe_text if guard else last.text}\n")
            if guard and guard.problems:
                turn.root.set({"security.output_problems": guard.problems})
                for problem in guard.problems:
                    print(f"   🛡️  removed from the answer: {problem}")
            if not last.refused_early:
                c = last.check
                quoting = prompt in ("v2", "v3")  # only these ask for evidence quotes
                mark = "✅" if c.ok and (c.refused or c.quotes or not quoting) else "⚠️ "
                print(f"   {mark} {c.summary(expect_quotes=quoting)}")
            if last.citations is not None and not last.check.refused:
                if last.citations.ok:
                    print(f"   ✅ citations check out")
                for problem in last.citations.problems():
                    print(f"   ⚠️  {problem}")
                if last.citations.cited:
                    print("   📎 sources cited:")
                    for n in last.citations.cited:
                        print(f"      [{n}] {last.hits[n - 1][0].label()}")
            if show_attribution and not last.refused_early and not last.check.refused:
                print("   🔍 computed citations (reranker):")
                for sentence, a in zip(answer_sentences(last.text), attribute(answer_sentences(last.text), last.hits)):
                    llm = cited_numbers(sentence) if prompt in NUMBERED else []
                    note = "" if not llm or a.source in llm else f"  ⚠️ the LLM cited {', '.join(f'[{m}]' for m in llm)}"
                    if a.score < WEAK_SUPPORT:
                        note += "  ⚠️ weak support: no source sentence says this"
                    print(f'      [{a.source}] "{a.sentence[:60]}{"…" if len(a.sentence) > 60 else ""}"  '
                          f"(score {a.score:.1f}){note}")
            if judging and not last.refused_early and not last.check.refused:
                with span("judge") as s:
                    verdict = judge_faithfulness(last.context, last.text)
                    s.set({"judge.faithful": verdict.ok})
                mark = {True: "✅", False: "⚠️ ", None: "❔"}[verdict.ok]
                label = {True: "faithful", False: "NOT faithful", None: "no verdict"}[verdict.ok]
                print(f"   🧑‍⚖️ {mark} judge: {label} · {verdict.reason}")
            rerank = f" (rerank {reranker.rerank_seconds * 1000:.0f} ms)" if reranker.enabled else ""
            note = f" · 🧵 trace {turn.trace_id[:8]}" if exporter else ""
            if cached:
                print(f"   ⚡ from the cache ({how}): no search, no LLM call{note}\n")
            elif last.refused_early:
                why = (f"reranker score {last.relevance:.2f} is below the gate {gate}"
                       if gate is not None and last.relevance is not None and last.relevance < gate
                       else f"best score below {args.min_score}")
                print(f"   ⏱ retrieve {last.retrieve_s * 1000:.0f} ms{rerank} · no LLM call ({why}){note}\n")
            else:
                tokens = f" · {last.usage['prompt_tokens']} prompt tokens" if last.usage else ""
                print(f"   ⏱ retrieve {last.retrieve_s * 1000:.0f} ms{rerank} · generate {last.generate_s:.1f} s{tokens}{note}\n")

    print("Bye!")


if __name__ == "__main__":
    main()
