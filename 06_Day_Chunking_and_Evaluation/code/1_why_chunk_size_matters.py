"""Two reasons a whole section can be a bad chunk.

1. Truncation: embedding models read a limited number of tokens (512 for the
   default model) and silently ignore the rest.
2. Dilution: one vector has to summarize the whole chunk, so a fact that is
   a small part of a big chunk barely moves it.
"""

import numpy as np
import tiktoken

from chunkers import sections
from embeddings import EMBED_MODEL, REPO_ROOT, cosine_similarity, embed
from loaders import load_text

encoder = tiktoken.get_encoding("o200k_base")
doc = load_text(REPO_ROOT / "data" / "zentrova_engineering_guide.md")
workflow = next(c for c in sections(doc) if c.title == "Development Workflow")
first_paragraph = workflow.text.split("\n\n")[1]
extra = "\n\nThe office cafeteria serves free pancakes every Friday morning."

print(f"Embedding model: {EMBED_MODEL}\n")

# 1. Truncation
print("=== 1. Truncation ===")
print(f"'Development Workflow' section: {len(encoder.encode(workflow.text))} tokens (tiktoken count)\n")
for name, text in [("short paragraph", first_paragraph), ("whole section", workflow.text)]:
    before, after = embed([text, text + extra])
    print(f"Add a sentence about pancakes to the {name}:")
    print(f"   similarity before vs after = {cosine_similarity(before, after):.4f}")
print(
    "\nIf the whole section scores 1.0000, the model never read the end of it:\n"
    "anything written there is invisible to search."
)

# 2. Dilution
print("\n=== 2. Dilution ===")
question = "Can I deploy over the Christmas holidays?"
freeze = workflow.text.split("\n\n")[-1]  # the last paragraph: the production freeze
paragraphs = workflow.text.split("\n\n")[1:]

q, whole, part = embed([question, workflow.text, freeze])
print(f"Q: {question}")
print(f"   vs the whole section ({len(paragraphs)} paragraphs): {cosine_similarity(q, whole):.3f}")
print(f"   vs only the freeze paragraph:          {cosine_similarity(q, part):.3f}")

# Which paragraph of the section does the question match best?
vectors = embed(paragraphs)
scores = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
print("\nThe question against each paragraph of the section:")
for score, paragraph in sorted(zip(scores, paragraphs), reverse=True)[:3]:
    print(f"   {score:.3f}  {paragraph[:70]}...")
