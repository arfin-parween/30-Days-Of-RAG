"""Rerank candidates with a cross-encoder (Day 11).

Two-stage retrieval:

    question ─> first stage (hybrid, vector or bm25): fast, finds ~20 candidates
            ─> reranker (cross-encoder): slow, reads question + each candidate together
            ─> top k

An embedding model (a bi-encoder) turns the question and each chunk into
vectors SEPARATELY, so the chunk vectors can be computed once, ahead of time.
A cross-encoder reads the question and one chunk TOGETHER and outputs one
relevance score. It sees how the words relate, which makes it more accurate,
but it has to run again for every (question, chunk) pair. So we only run it on
a short list.

RerankStore has the same sync(), search() and search_many() as the stores
before it, so the pipeline and the scorecard work with it unchanged.
"""

import os
import time

from . import config

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
_models: dict = {}


def cross_encoder(model: str = config.RERANK_MODEL):
    """Load a fastembed cross-encoder once (downloaded on first use, about 80 MB for the default)."""
    if model not in _models:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        _models[model] = TextCrossEncoder(model_name=model, cache_dir=str(config.CACHE_DIR / "fastembed"))
    return _models[model]


def rerank_scores(question: str, texts: list[str], model: str = config.RERANK_MODEL) -> list[float]:
    """One relevance score per text. Higher = more relevant; the scale depends on the model."""
    return [float(s) for s in cross_encoder(model).rerank(question, texts)] if texts else []


class RerankStore:
    def __init__(self, first_stage, model: str = config.RERANK_MODEL,
                 candidates: int = config.RERANK_CANDIDATES, enabled: bool = True):
        self.first_stage, self.model, self.candidates, self.enabled = first_stage, model, candidates, enabled
        self.explain: list[list[dict]] = []
        self.rerank_seconds = 0.0  # time spent reranking in the last call

    @property
    def mode(self) -> str:
        return getattr(self.first_stage, "mode", "vector") + (" + rerank" if self.enabled else "")

    def sync(self, documents, quiet: bool = False) -> dict:
        return self.first_stage.sync(documents, quiet)

    def count(self) -> int:
        return self.first_stage.count()

    def search(self, question: str, k: int = config.TOP_K, where: dict | None = None):
        return self.search_many([question], k, where)[0]

    def search_many(self, questions: list[str], k: int = config.TOP_K, where: dict | None = None):
        """Top-k (chunk, cosine similarity) per question, ordered by the reranker.

        The score returned is still the cosine similarity, so --min-score keeps its
        meaning; the reranker's own score is in self.explain.
        """
        if not self.enabled:
            hits = self.first_stage.search_many(questions, k, where)
            self.explain = getattr(self.first_stage, "explain", [])
            return hits

        candidates = self.first_stage.search_many(questions, self.candidates, where)
        first_explain = getattr(self.first_stage, "explain", None) or [[{}] * len(c) for c in candidates]
        start = time.perf_counter()
        results, self.explain = [], []
        for question, hits, infos in zip(questions, candidates, first_explain):
            scores = rerank_scores(question, [chunk.text for chunk, _ in hits], self.model)
            order = sorted(range(len(hits)), key=lambda i: -scores[i])[:k]
            results.append([hits[i] for i in order])
            self.explain.append([{**infos[i], "first_rank": i + 1, "rerank": scores[i]} for i in order])
        self.rerank_seconds = time.perf_counter() - start
        return results
