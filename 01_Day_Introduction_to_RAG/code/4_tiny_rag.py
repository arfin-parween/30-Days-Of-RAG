"""Step 4: your first (tiny) RAG.

Instead of sending the whole handbook, we:
  R - Retrieve the one section that best matches the question (keyword overlap)
  A - Augment the prompt with only that section
  G - Generate the answer

Run:  python 4_tiny_rag.py "Can I bring my dog to the office?"
"""

import re
import sys

from llm import REPO_ROOT, ask

STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "i", "my", "me", "can", "do", "does",
    "how", "many", "much", "what", "when", "where", "who", "which", "to", "of",
    "in", "on", "at", "for", "from", "and", "or", "it", "be", "per", "year",
    "zentrova", "labs",
}


def words(text: str) -> set[str]:
    """Lowercase, split into words, drop stopwords, strip a plural 's'."""
    tokens = re.findall(r"[a-z]+", text.lower())
    return {t.rstrip("s") if len(t) > 3 else t for t in tokens if t not in STOPWORDS}


def load_sections() -> list[tuple[str, str]]:
    """Split the handbook into (title, text) pairs, one per '## ' heading."""
    text = (REPO_ROOT / "data" / "zentrova_handbook.md").read_text(encoding="utf-8")
    sections = []
    for block in text.split("\n## ")[1:]:
        title, _, body = block.partition("\n")
        sections.append((title.strip(), body.strip()))
    return sections


def retrieve(question: str, sections: list[tuple[str, str]]) -> tuple[str, str, int]:
    """Return the section sharing the most words with the question."""
    q = words(question)
    scored = [(len(q & words(title + " " + body)), title, body) for title, body in sections]
    score, title, body = max(scored, key=lambda s: s[0])  # ties: first section wins
    return title, body, score


def main() -> None:
    question = " ".join(sys.argv[1:]) or input("Ask a question about Zentrova Labs: ")
    sections = load_sections()

    # R: retrieve
    title, body, score = retrieve(question, sections)
    print(f"\n[R] Retrieved section: '{title}' (matched {score} words)")

    # A: augment
    prompt = f"Context:\n## {title}\n{body}\n\nQuestion: {question}"
    print(f"[A] Prompt size: {len(prompt):,} characters")

    # G: generate
    system = (
        "Answer using only the context provided. "
        "If the answer is not in the context, say you don't know."
    )
    print(f"[G] Answer: {ask(prompt, system=system)}\n")


if __name__ == "__main__":
    main()
