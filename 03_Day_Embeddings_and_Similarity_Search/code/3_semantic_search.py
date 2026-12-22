"""Step 3: semantic search over the handbook.

We embed every handbook section once, then for each question:
  1. embed the question
  2. score it against every section with cosine similarity
  3. return the best matches

We compare with Day 1's keyword retriever on the questions that broke it.

Run:  python 3_semantic_search.py                       (built-in questions)
      python 3_semantic_search.py "Who pays for my books?"
"""

import re
import sys

import numpy as np

from embeddings import REPO_ROOT, embed


def load_sections() -> list[tuple[str, str]]:
    text = (REPO_ROOT / "data" / "zentrova_handbook.md").read_text(encoding="utf-8")
    sections = []
    for block in text.split("\n## ")[1:]:
        title, _, body = block.partition("\n")
        sections.append((title.strip(), body.strip()))
    return sections


def keyword_search(question: str, sections: list[tuple[str, str]]) -> str:
    """Day 1's retriever, simplified: most shared words wins."""
    def words(t: str) -> set[str]:
        return {w.rstrip("s") for w in re.findall(r"[a-z]+", t.lower()) if len(w) > 2}
    scores = [len(words(question) & words(t + " " + b)) for t, b in sections]
    return sections[int(np.argmax(scores))][0]


def semantic_search(question: str, titles: list[str], matrix: np.ndarray, k: int = 3):
    """Return the top-k (title, score) pairs by cosine similarity."""
    q = embed([question])[0]
    # Cosine similarity against every section at once:
    scores = matrix @ q / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(q))
    best = np.argsort(scores)[::-1][:k]
    return [(titles[i], float(scores[i])) for i in best]


def main() -> None:
    sections = load_sections()
    titles = [t for t, _ in sections]

    # Index once: one vector per section. (Day 8 stores these in a vector database.)
    matrix = embed([f"{t}\n{b}" for t, b in sections])
    print(f"Indexed {len(sections)} sections -> matrix of shape {matrix.shape}\n")

    questions = [" ".join(sys.argv[1:])] if sys.argv[1:] else [
        "Can I bring my kitten?",
        "Can I bring my dog to work?",
        "How long do I have to submit expenses?",
        "What happens if my laptop gets stolen?",
        "Can I work from Spain for a month?",
    ]

    for q in questions:
        print(f"Q: {q}")
        print(f"   keyword  -> {keyword_search(q, sections)}")
        for rank, (title, score) in enumerate(semantic_search(q, titles, matrix), 1):
            print(f"   semantic #{rank} -> {title:<18} {score:.3f} {'█' * round(score * 20)}")
        print()


if __name__ == "__main__":
    main()
