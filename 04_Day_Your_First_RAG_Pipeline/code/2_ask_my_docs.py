"""Ask My Docs v0.4: chat with a document from your terminal.

Run:  python 2_ask_my_docs.py                        (the Zentrova handbook)
      python 2_ask_my_docs.py --doc path/to/notes.md (your own file)
      python 2_ask_my_docs.py --k 3                  (send 3 chunks instead of 2)

While chatting:
  :k 3        change how many chunks are retrieved
  :context    show the full context sent with the last question
  :quit       exit
"""

import argparse
import time
from pathlib import Path

from index import REPO_ROOT, build_index, search
from llm import MODEL, ask_with_usage
from rag_prompt import RAG_SYSTEM_PROMPT, build_rag_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask My Docs v0.4")
    parser.add_argument("--doc", type=Path, default=REPO_ROOT / "data" / "zentrova_handbook.md")
    parser.add_argument("--k", type=int, default=2, help="chunks to retrieve per question")
    args = parser.parse_args()

    print(f"📄 Ask My Docs v0.4 · {args.doc.name} · model: {MODEL}")
    chunks, matrix = build_index(args.doc)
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

        # A: augment
        last_context = "\n\n".join(chunk.text for chunk, _ in hits)
        prompt = build_rag_prompt(last_context, question)

        # G: generate
        t0 = time.perf_counter()
        answer, usage = ask_with_usage(prompt, system=RAG_SYSTEM_PROMPT)
        t_generate = time.perf_counter() - t0

        print("   sources:")
        for chunk, score in hits:
            print(f"     {score:.3f} {'█' * round(score * 20):<20} {chunk.title}")
        print(f"\n💬 {answer}\n")
        tokens = f" · {usage['prompt_tokens']} prompt tokens" if usage else ""
        print(f"   ⏱ retrieve {t_retrieve * 1000:.0f} ms · generate {t_generate:.1f} s{tokens}\n")

    print("Bye!")


if __name__ == "__main__":
    main()
