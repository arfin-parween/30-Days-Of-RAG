"""BM25 keyword search, written by hand (Day 10).

BM25 scores a chunk by the question's words that appear in it:

    score = sum over question words w of   idf(w) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))

- tf:   how often w appears in the chunk (more is better, with diminishing returns: k1)
- idf:  how rare w is across all chunks (rare words like "Toggler" count much more than "time")
- len:  chunk length; long chunks are penalised a little, because they match more words by chance (b)

No embeddings, no model: just counting words. That's why it's fast, and why it
finds exact names and codes that an embedding model has never seen.
"""

import math
import re
from collections import Counter

from .chunkers import Chunk

# Words too common to say anything about a chunk.
STOPWORDS = set("""
a an and are as at be by can do does for from has have how i if in is it its my of on or
should that the their there this to was what when where which who why will with you your
""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase words; keeps codes like zl-1423 and emails like itdesk@zentrova.example together."""
    words = re.findall(r"[a-z0-9]+(?:[-@.][a-z0-9]+)*", text.lower())
    return [w for w in words if w not in STOPWORDS]


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.docs), 1)
        df = Counter(word for d in self.docs for word in d)  # in how many chunks each word appears
        n = len(self.docs)
        self.idf = {w: math.log((n - f + 0.5) / (f + 0.5) + 1) for w, f in df.items()}

    def score(self, question: str) -> list[float]:
        words = tokenize(question)
        scores = []
        for doc, length in zip(self.docs, self.lengths):
            s = 0.0
            for w in words:
                tf = doc.get(w, 0)
                if tf:
                    s += self.idf[w] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg_len))
            scores.append(s)
        return scores

    def search(self, question: str, k: int, allowed: list[bool] | None = None) -> list[tuple[int, float]]:
        """Top-k (chunk position, score), skipping chunks that score 0 or aren't allowed by a filter."""
        scores = self.score(question)
        ranked = sorted((i for i, s in enumerate(scores) if s > 0 and (allowed is None or allowed[i])),
                        key=lambda i: -scores[i])
        return [(i, scores[i]) for i in ranked[:k]]
