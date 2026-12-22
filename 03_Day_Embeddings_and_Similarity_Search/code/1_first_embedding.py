"""Step 1: look at an embedding.

An embedding is a list of numbers that captures what a text *means*.
Every text gets a vector of the same length, however long the text is.
"""

from embeddings import EMBED_MODEL, embed

texts = [
    "Dogs are welcome in the office.",
    "Zentrova Labs pays a home office allowance of 640 euros, claimable during your first 90 days.",
]

vectors = embed(texts)

print(f"Model: {EMBED_MODEL}\n")
for text, vector in zip(texts, vectors):
    preview = ", ".join(f"{x:+.3f}" for x in vector[:6])
    print(f"{text!r}")
    print(f"  {len(vector)} numbers: [{preview}, ...]\n")

print("Short sentence or long one: same number of dimensions.")
