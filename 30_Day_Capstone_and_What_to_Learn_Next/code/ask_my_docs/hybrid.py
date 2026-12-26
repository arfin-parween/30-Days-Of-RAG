"""Hybrid search: vectors + BM25, fused with Reciprocal Rank Fusion (Day 10).

    vector search (Chroma)  ─┐
                             ├─ RRF ─> top k
    keyword search (BM25)   ─┘

RRF only looks at ranks, never at scores, so it doesn't matter that a cosine
similarity of 0.8 and a BM25 score of 12.3 are on completely different scales:

    rrf(chunk) = sum over lists of 1 / (RRF_K + rank of the chunk in that list)

HybridStore has the same sync(), search() and search_many() as ChromaStore, so
the pipeline and the scorecard work with it unchanged. mode="vector" or
mode="bm25" turns it into one retriever only, for comparisons.
"""

import numpy as np

from . import config
from .bm25 import BM25
from .embeddings import embed, normalize
from .metadata import matches
from .vectorstore import ChromaStore

RRF_K = 60        # the constant from the original RRF paper; rarely worth tuning
CANDIDATES = 20   # how many results each retriever contributes before fusing
BM25_WEIGHT = 1.0  # how much a BM25 rank counts compared with a vector rank
MODES = ("hybrid", "vector", "bm25")


def rrf(rankings: list[list[str]], weights: list[float] | None = None, k: int = RRF_K) -> dict[str, float]:
    """Fuse several ranked lists of ids into one score per id. Weights let one list count more."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    return scores


class HybridStore:
    def __init__(self, store: ChromaStore, mode: str = "hybrid", candidates: int = CANDIDATES,
                 bm25_weight: float = BM25_WEIGHT):
        if mode not in MODES:
            raise SystemExit(f"Unknown search mode {mode!r}. Choose from: {', '.join(MODES)}")
        self.store, self.mode, self.candidates, self.bm25_weight = store, mode, candidates, bm25_weight
        self.explain: list[list[dict]] = []  # per question, per result: where it came from
        self._load()

    def sync(self, documents, quiet: bool = False) -> dict:
        stats = self.store.sync(documents, quiet)
        self._load()  # BM25 is rebuilt from what's in the database: cheap, it's just counting
        return stats

    def _load(self) -> None:
        self.ids, self.chunks, self.metas, vectors = self.store.all_chunks()
        self.position = {i: n for n, i in enumerate(self.ids)}
        dim = len(vectors[0]) if len(self.ids) else 0  # the collection is empty before the first sync
        self.vectors = np.array(vectors, dtype="float32").reshape(len(self.ids), dim)
        self.bm25 = BM25(self.chunks)

    def count(self) -> int:
        return len(self.ids)

    def search(self, question: str, k: int = config.TOP_K, where: dict | None = None):
        return self.search_many([question], k, where)[0]

    def search_many(self, questions: list[str], k: int = config.TOP_K, where: dict | None = None):
        """Top-k (chunk, cosine similarity) for each question, ranked by the chosen mode.

        The score shown is always the cosine similarity, also for chunks only BM25
        found, so min_score and the score bars mean the same thing as before.
        """
        if not self.ids:
            return [[] for _ in questions]
        q_vectors = normalize(embed(questions))
        allowed = [matches(m, where) for m in self.metas] if where else None
        vector_lists = (self.store.query(q_vectors, self.candidates, where)
                        if self.mode != "bm25" else [[] for _ in questions])

        results, self.explain = [], []
        for question, q_vec, vector_hits in zip(questions, q_vectors, vector_lists):
            vector_ids = [i for i, _, _ in vector_hits]
            bm25_ids = ([self.ids[n] for n, _ in self.bm25.search(question, self.candidates, allowed)]
                        if self.mode != "vector" else [])
            fused = rrf([vector_ids, bm25_ids], [1.0, self.bm25_weight])
            top = sorted(fused, key=lambda i: -fused[i])[:k]
            results.append([(self.chunks[self.position[i]], float(self.vectors[self.position[i]] @ q_vec))
                            for i in top])
            self.explain.append([{
                "vector_rank": vector_ids.index(i) + 1 if i in vector_ids else None,
                "bm25_rank": bm25_ids.index(i) + 1 if i in bm25_ids else None,
                "rrf": fused[i],
            } for i in top])
        return results
