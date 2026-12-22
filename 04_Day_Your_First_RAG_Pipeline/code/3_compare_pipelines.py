"""Step 3: no RAG vs keyword RAG vs semantic RAG, side by side.

Same questions, same LLM, same prompt template. Only the retrieval changes.
"""

import re

from index import REPO_ROOT, build_index, search
from llm import ask
from rag_prompt import RAG_SYSTEM_PROMPT, build_rag_prompt

QUESTIONS = [
    "Can I bring my kitten?",
    "Can I bring my dog to work?",
    "How long do I have to file my expenses?",
    "Who is the CEO of Zentrova Labs?",  # not in the handbook: should say "I don't know"
]


def words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2}


def keyword_context(question, chunks, k=2) -> str:
    ranked = sorted(chunks, key=lambda c: len(words(question) & words(c.text)), reverse=True)
    return "\n\n".join(c.text for c in ranked[:k])


def main() -> None:
    chunks, matrix = build_index(REPO_ROOT / "data" / "zentrova_handbook.md")

    for q in QUESTIONS:
        semantic = "\n\n".join(c.text for c, _ in search(q, chunks, matrix, k=2))
        keyword = keyword_context(q, chunks)

        print(f"\n=== {q}")
        print(f"  no RAG:   {ask(q)}")
        print(f"  keyword:  {ask(build_rag_prompt(keyword, q), system=RAG_SYSTEM_PROMPT)}")
        print(f"  semantic: {ask(build_rag_prompt(semantic, q), system=RAG_SYSTEM_PROMPT)}")


if __name__ == "__main__":
    main()
