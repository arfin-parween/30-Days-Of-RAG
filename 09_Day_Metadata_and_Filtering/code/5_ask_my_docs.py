"""Ask My Docs v1.2: chat with your documents, with metadata filters.

Run:  python 5_ask_my_docs.py                              (everything in data/)
      python 5_ask_my_docs.py --where "department=it"       (search only IT documents)
      python 5_ask_my_docs.py --archive                     (also load data/archive/; still filtered out)
      python 5_ask_my_docs.py --archive --all-versions      (search old versions too)
      python 5_ask_my_docs.py --no-auto-filter              (don't read filters from questions)
      python 5_ask_my_docs.py --path my_folder/             (your own files)

While chatting:
  :filter department=finance, updated>=20260101   set a filter for the next questions
  :filter off   remove it          :filter   show the current filter
  :eval         score retrieval on the course eval set (course data only)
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
from ask_my_docs.loaders import load_folder, load_path, load_url
from ask_my_docs.metadata import CURRENT_ONLY, attach_catalog, combine, filter_from_question, parse_filter
from ask_my_docs.pipeline import answer
from ask_my_docs.vectorstore import ChromaStore


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Ask My Docs v{__version__}")
    parser.add_argument("--path", type=Path, default=config.DATA_DIR, help="a file or a folder")
    parser.add_argument("--url", action="append", default=[], help="a web page to add (repeatable)")
    parser.add_argument("--chunker", default=config.CHUNKER, choices=list(CHUNKERS))
    parser.add_argument("--k", type=int, default=config.TOP_K, help="chunks to retrieve per question")
    parser.add_argument("--where", default="", help='a filter, e.g. "department=it, updated>=20260101"')
    parser.add_argument("--archive", action="store_true", help="also load the old versions in data/archive/")
    parser.add_argument("--all-versions", action="store_true", help="don't filter out archived documents")
    parser.add_argument("--no-auto-filter", action="store_true", help="don't read filters from the question")
    parser.add_argument("--min-score", type=float, default=config.MIN_SCORE,
                        help="refuse without calling the LLM if the best chunk scores below this (0 = off)")
    args = parser.parse_args()

    print(f"📚 Ask My Docs v{__version__} · {args.path.name} · {args.chunker} · k={args.k} · {config.LLM_MODEL}")
    documents = load_path(args.path) + [load_url(url) for url in args.url]
    if args.archive:
        documents += load_folder(config.ARCHIVE_DIR)
    if not documents:
        raise SystemExit("No documents found. Supported: .md .txt .pdf .html .htm")
    attach_catalog(documents)
    print(f"Loaded {len(documents)} documents")
    index = ChromaStore(args.chunker, name=args.path.stem + ("-archive" if args.archive else ""))
    index.sync(documents)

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
            results = run_retrieval_eval(load_eval_set(documents), index, where=combine(base, sticky))
            print(f"   hit@1 {hit_rate(results, 1):.0%} · hit@{k} {hit_rate(results, k):.0%} · MRR {mrr(results):.2f}\n")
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
        print("   sources:")
        for chunk, score in last.hits:
            print(f"     {score:.3f} {'█' * round(score * 20):<20} {chunk.label()}")
        print(f"\n💬 {last.text}\n")
        if last.refused_early:
            print(f"   ⏱ retrieve {last.retrieve_s * 1000:.0f} ms · no LLM call (best score below {args.min_score})\n")
        else:
            tokens = f" · {last.usage['prompt_tokens']} prompt tokens" if last.usage else ""
            print(f"   ⏱ retrieve {last.retrieve_s * 1000:.0f} ms · generate {last.generate_s:.1f} s{tokens}\n")

    print("Bye!")


if __name__ == "__main__":
    main()
