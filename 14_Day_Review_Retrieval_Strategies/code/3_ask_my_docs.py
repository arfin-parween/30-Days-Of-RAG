"""Ask My Docs v1.6: search small contextual chunks, give the LLM their parent sections.

Run:  python 3_ask_my_docs.py                              (parents + contextual children, hybrid, rerank)
      python 3_ask_my_docs.py --no-parents                 (plain chunks, like v1.5)
      python 3_ask_my_docs.py --query rewrite              (LLM rewrites each question first)
      python 3_ask_my_docs.py --query multi                (question + 3 LLM variants, fused)
      python 3_ask_my_docs.py --query hyde                 (search with an LLM-written passage)
      python 3_ask_my_docs.py --no-rerank                   (like v1.3)
      python 3_ask_my_docs.py --candidates 10               (rerank fewer candidates: faster)
      python 3_ask_my_docs.py --search vector               (vector first stage; or bm25)
      python 3_ask_my_docs.py --where "department=it"       (search only IT documents)
      python 3_ask_my_docs.py --archive                     (also load data/archive/; still filtered out)
      python 3_ask_my_docs.py --path my_folder/             (your own files)

While chatting:
  :query multi  switch between none, rewrite, multi and hyde
  :rerank off   switch the reranker off (or on)
  :search bm25  switch the first stage between hybrid, vector and bm25
  :filter department=finance, updated>=20260101   set a filter for the next questions
  :filter off   remove it          :filter   show the current filter
  :eval         score retrieval on both course eval sets (course data only)
  :docs         list the loaded documents with their metadata
  :k 3          change how many chunks are retrieved
  :context      show the full context sent with the last question
  :quit         exit
"""

import argparse
from pathlib import Path

from ask_my_docs import __version__, config
from ask_my_docs.chunkers import CHUNKERS
from ask_my_docs.evaluate import hit_rate, load_eval_set, mrr, run_retrieval_eval
from ask_my_docs.hybrid import MODES, HybridStore
from ask_my_docs.loaders import load_folder, load_path, load_url
from ask_my_docs.parents import ParentStore
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog, combine, filter_from_question, parse_filter
from ask_my_docs.pipeline import answer
from ask_my_docs.query import STRATEGIES, QueryStore
from ask_my_docs.rerank import RerankStore, cross_encoder
from ask_my_docs.vectorstore import ChromaStore


def describe(info: dict) -> str:
    """Where a source came from: its reranker score and its rank before reranking."""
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
    args = parser.parse_args()

    documents = load_path(args.path) + [load_url(url) for url in args.url]
    if args.archive:
        documents += load_folder(config.ARCHIVE_DIR)
    if not documents:
        raise SystemExit("No documents found. Supported: .md .txt .pdf .html .htm")
    attach_catalog(documents)
    chunker = args.chunker if args.no_parents else "children-200-contextual-of-sections"
    store = ChromaStore(chunker, name=args.path.stem + ("-archive" if args.archive else ""))
    reranker = RerankStore(HybridStore(store, args.search), candidates=args.candidates, enabled=not args.no_rerank)
    # Outside in: rewrite the question -> map children to parents -> rerank children -> hybrid search
    index = QueryStore(reranker if args.no_parents else ParentStore(reranker), args.query)
    print(f"📚 Ask My Docs v{__version__} · {args.path.name} · {chunker} · {index.mode} · "
          f"k={args.k} · {config.LLM_MODEL}")
    print(f"Loaded {len(documents)} documents")
    index.sync(documents)
    if reranker.enabled:
        cross_encoder()  # load the reranker now, so the first question isn't slow

    base = None if args.all_versions else CURRENT_ONLY  # applied to every search
    sticky = parse_filter(args.where)                   # set by --where or :filter
    print(f"Filter: {combine(base, sticky)}")
    print("Type a question, or :quit to exit.\n")

    k, last = args.k, None
    while True:
        try:
            question = input("❓ ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question in (":quit", ":q"):
            break
        if question == ":eval":
            for path in (config.EVAL_DIR / "ask_my_docs_eval.jsonl", config.EVAL_DIR / "exact_terms.jsonl"):
                results = run_retrieval_eval(load_eval_set(documents, path), index, where=combine(base, sticky))
                print(f"   {path.stem:<18} hit@1 {hit_rate(results, 1):.0%} · hit@{k} {hit_rate(results, k):.0%} · "
                      f"MRR {mrr(results):.2f}")
            print()
            continue
        if question.startswith(":query "):
            strategy = question.split()[1]
            if strategy not in STRATEGIES:
                print(f"   choose from: {', '.join(STRATEGIES)}\n")
                continue
            index.strategy = strategy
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

        auto, phrase = (None, "") if (sticky or args.no_auto_filter) else filter_from_question(question)
        if auto:
            print(f"   🔎 filter {auto} (you said {phrase!r})")
        last = answer(question, index, k, args.min_score, where=combine(base, sticky, auto))
        if index.strategy != "none":
            for query in index.last_queries[0]:
                print(f"   ✏️  {query[:110]}{'…' if len(query) > 110 else ''}")
        print(f"   sources ({index.mode}):")
        for (chunk, score), info in zip(last.hits, index.explain[0] if index.explain else [{}] * len(last.hits)):
            print(f"     {score:.3f} {'█' * round(score * 20):<20} {describe(info):<36} {chunk.label()}")
        print(f"\n💬 {last.text}\n")
        rerank = f" (rerank {reranker.rerank_seconds * 1000:.0f} ms)" if reranker.enabled else ""
        if last.refused_early:
            print(f"   ⏱ retrieve {last.retrieve_s * 1000:.0f} ms{rerank} · no LLM call "
                  f"(best score below {args.min_score})\n")
        else:
            tokens = f" · {last.usage['prompt_tokens']} prompt tokens" if last.usage else ""
            print(f"   ⏱ retrieve {last.retrieve_s * 1000:.0f} ms{rerank} · generate {last.generate_s:.1f} s{tokens}\n")

    print("Bye!")


if __name__ == "__main__":
    main()
