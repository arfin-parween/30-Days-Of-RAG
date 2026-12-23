"""Ask My Docs v0.5: chat with a folder of PDFs, web pages and Markdown files.

Run:  python 4_ask_my_docs.py                              (everything in data/)
      python 4_ask_my_docs.py --path my_folder/            (your own files)
      python 4_ask_my_docs.py --path report.pdf            (a single file)
      python 4_ask_my_docs.py --url https://example.com    (add web pages; repeatable)

While chatting:
  :docs       list the loaded documents
  :k 3        change how many chunks are retrieved
  :context    show the full context sent with the last question
  :quit       exit
"""

import argparse
import time
from pathlib import Path

from index import REPO_ROOT, build_index, search
from llm import MODEL, ask_with_usage
from loaders import load_path, load_url
from rag_prompt import RAG_SYSTEM_PROMPT, build_rag_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask My Docs v0.5")
    parser.add_argument("--path", type=Path, default=REPO_ROOT / "data", help="a file or a folder")
    parser.add_argument("--url", action="append", default=[], help="a web page to add (repeatable)")
    parser.add_argument("--k", type=int, default=3, help="chunks to retrieve per question")
    args = parser.parse_args()

    print(f"📚 Ask My Docs v0.5 · {args.path.name} · model: {MODEL}")
    documents = load_path(args.path) + [load_url(url) for url in args.url]
    if not documents:
        raise SystemExit("No documents found. Supported: .md .txt .pdf .html .htm")
    types = sorted({d.metadata["type"] for d in documents})
    print(f"Loaded {len(documents)} documents ({', '.join(types)})")
    chunks, matrix = build_index(documents, name=args.path.stem)
    print("Type a question, or :quit to exit.\n")

    k, last_context = args.k, ""
    while True:
        try:
            question = input("❓ ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question in (":quit", ":q"):
            break
        if question == ":docs":
            for doc in documents:
                m = doc.metadata
                print(f"   {m['type']:<5} {m['source']}  ({len(doc.text)} chars)")
            print()
            continue
        if question.startswith(":k "):
            k = int(question.split()[1])
            print(f"   now retrieving {k} chunks\n")
            continue
        if question == ":context":
            print(last_context or "   (no question asked yet)", "\n")
            continue

        # R: retrieve
        t0 = time.perf_counter()
        hits = search(question, chunks, matrix, k)
        t_retrieve = time.perf_counter() - t0

        # A: augment. Each chunk is labelled with its source, so the LLM
        # (and you, with :context) can see where every piece came from.
        last_context = "\n\n".join(f"[{chunk.label()}]\n{chunk.text}" for chunk, _ in hits)
        prompt = build_rag_prompt(last_context, question)

        # G: generate
        t0 = time.perf_counter()
        answer, usage = ask_with_usage(prompt, system=RAG_SYSTEM_PROMPT)
        t_generate = time.perf_counter() - t0

        print("   sources:")
        for chunk, score in hits:
            print(f"     {score:.3f} {'█' * round(score * 20):<20} {chunk.label()}")
        print(f"\n💬 {answer}\n")
        tokens = f" · {usage['prompt_tokens']} prompt tokens" if usage else ""
        print(f"   ⏱ retrieve {t_retrieve * 1000:.0f} ms · generate {t_generate:.1f} s{tokens}\n")

    print("Bye!")


if __name__ == "__main__":
    main()
