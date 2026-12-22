"""Your first real RAG pipeline, in about 50 lines.

Run:  python 1_rag_in_50_lines.py "Can I bring my kitten?"
"""

import sys

import numpy as np

from embeddings import REPO_ROOT, embed
from llm import ask
from rag_prompt import RAG_SYSTEM_PROMPT, build_rag_prompt

# ---------- INDEX: runs once ----------

# 1. Load the document
text = (REPO_ROOT / "data" / "zentrova_handbook.md").read_text(encoding="utf-8")

# 2. Split it into chunks: one per "## " section (Day 6 does this properly)
chunks = ["## " + block.strip() for block in text.split("\n## ")[1:]]

# 3. Embed every chunk, and scale each vector to length 1
matrix = embed(chunks)
matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


# ---------- QUERY: runs for every question ----------

def retrieve(question: str, k: int = 2) -> list[tuple[str, float]]:
    q = embed([question])[0]
    q = q / np.linalg.norm(q)
    scores = matrix @ q  # cosine similarity with every chunk at once
    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in top]


def answer(question: str, k: int = 2) -> tuple[str, list[tuple[str, float]]]:
    hits = retrieve(question, k)  # R: retrieve
    context = "\n\n".join(chunk for chunk, _ in hits)
    prompt = build_rag_prompt(context, question)  # A: augment
    return ask(prompt, system=RAG_SYSTEM_PROMPT), hits  # G: generate


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Can I bring my kitten?"
    reply, hits = answer(question)
    print(f"Q: {question}\n")
    for chunk, score in hits:
        print(f"  [{score:.3f}] {chunk.splitlines()[0]}")
    print(f"\nA: {reply}")
