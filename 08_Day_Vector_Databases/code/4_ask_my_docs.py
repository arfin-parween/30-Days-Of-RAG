"""Ask My Docs v1.1: chat with your documents, now stored in a vector database.

Run:  python 4_ask_my_docs.py                          (everything in data/)
      python 4_ask_my_docs.py --path my_folder/         (your own files)
      python 4_ask_my_docs.py --url https://example.com (add web pages; repeatable)
      python 4_ask_my_docs.py --chunker sections --k 5  (other settings)
      python 4_ask_my_docs.py --store numpy             (the Week 1 index instead of Chroma)

While chatting:
  :eval       score retrieval on the course eval set (course data only)
  :docs       list the loaded documents
  :k 3        change how many chunks are retrieved
  :context    show the full context sent with the last question
  :quit       exit
"""

import argparse
from pathlib import Path

from ask_my_docs import __version__, config
from ask_my_docs.chunkers import CHUNKERS
from ask_my_docs.evaluate import hit_rate, load_eval_set, mrr, run_retrieval_eval
from ask_my_docs.index import Index
from ask_my_docs.vectorstore import ChromaStore
from ask_my_docs.loaders import load_path, load_url
from ask_my_docs.pipeline import answer


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Ask My Docs v{__version__}")
    parser.add_argument("--path", type=Path, default=config.DATA_DIR, help="a file or a folder")
    parser.add_argument("--url", action="append", default=[], help="a web page to add (repeatable)")
    parser.add_argument("--chunker", default=config.CHUNKER, choices=list(CHUNKERS))
    parser.add_argument("--k", type=int, default=config.TOP_K, help="chunks to retrieve per question")
    parser.add_argument("--store", choices=["chroma", "numpy"], default="chroma",
                        help="chroma: the vector database (Day 8); numpy: the Week 1 .npy index")
    parser.add_argument("--min-score", type=float, default=config.MIN_SCORE,
                        help="refuse without calling the LLM if the best chunk scores below this (0 = off)")
    args = parser.parse_args()

    print(f"📚 Ask My Docs v{__version__} · {args.path.name} · {args.chunker} · k={args.k} · {config.LLM_MODEL}")
    documents = load_path(args.path) + [load_url(url) for url in args.url]
    if not documents:
        raise SystemExit("No documents found. Supported: .md .txt .pdf .html .htm")
    print(f"Loaded {len(documents)} documents")
    if args.store == "chroma":
        index = ChromaStore(args.chunker, name=args.path.stem)
        index.sync(documents)  # embeds only new or changed chunks
    else:
        index = Index.build(documents, args.chunker, name=args.path.stem)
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
            results = run_retrieval_eval(load_eval_set(documents), index)
            print(f"   hit@1 {hit_rate(results, 1):.0%} · hit@{k} {hit_rate(results, k):.0%} · MRR {mrr(results):.2f}\n")
            continue
        if question == ":docs":
            for doc in documents:
                print(f"   {doc.metadata['type']:<5} {doc.metadata['source']}  ({len(doc.text)} chars)")
            print()
            continue
        if question.startswith(":k "):
            k = int(question.split()[1])
            print(f"   now retrieving {k} chunks\n")
            continue
        if question == ":context":
            print((last.context if last and last.context else "   (no context sent yet)"), "\n")
            continue

        last = answer(question, index, k, args.min_score)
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
