"""Caching, latency and cost: measure where the time goes, then stop paying twice (Day 26).

    stage_timer()      times each retrieval stage by wrapping the functions that do the work
                       (embedding, vector search, BM25, reranking): what a tracer does (Day 27)
    tokens()           how many tokens a text is, for an LLM that uses OpenAI's cl100k encoding
    ExactCache         a dictionary with a size limit and hit statistics
    CachedIndex        any Ask My Docs index, with an exact cache in front of search()
    fingerprint()      a hash of the documents: change one, and every cached result is stale
    SemanticCache      reuse an answer when a new question means the same as an old one
                       (by embedding similarity): faster than an exact cache, and riskier

A cache is only correct while what it remembers is still true. Every key here includes
what the result depends on: the question, k, the filter and the documents' fingerprint.
"""

import hashlib
import json
import re
import time
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from . import config

# ------------------------------------------------------------------ latency: time every stage


@contextmanager
def stage_timer():
    """Inside this block, every call to a retrieval stage adds its duration to timings[stage].

    It wraps the functions where the work happens (each layer of Ask My Docs calls them),
    and restores them afterwards. Nothing in the pipeline has to know it's being timed.
    """
    from . import hybrid, rerank
    from .bm25 import BM25
    from .vectorstore import ChromaStore

    timings: dict[str, float] = defaultdict(float)
    patched = [(hybrid, "embed", "embed the question"), (ChromaStore, "query", "vector search"),
               (BM25, "search", "BM25 search"), (rerank, "rerank_scores", "rerank")]
    originals = [(owner, name, getattr(owner, name)) for owner, name, _ in patched]

    def timed(function, stage):
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                return function(*args, **kwargs)
            finally:
                timings[stage] += time.perf_counter() - start
        return wrapper

    for (owner, name, original), (_, _, stage) in zip(originals, patched):
        setattr(owner, name, timed(original, stage))
    try:
        yield timings
    finally:
        for owner, name, original in originals:
            setattr(owner, name, original)


# ------------------------------------------------------------------ cost: count tokens

_encoding = None


def tokens(text: str) -> int:
    """Token count with OpenAI's cl100k_base encoding. Other models count differently
    (often within 10-20%), so treat this as an estimate unless it's your model's tokenizer."""
    global _encoding
    if _encoding is None:
        import tiktoken

        _encoding = tiktoken.get_encoding("cl100k_base")
    return len(_encoding.encode(text))


# ------------------------------------------------------------------ exact caching


def normalize_question(question: str) -> str:
    """'  How many vacation days?? ' and 'how many vacation days' are the same question."""
    return re.sub(r"\s+", " ", re.sub(r"[?!.,;:]+(\s|$)", r"\1", question.lower())).strip()


def cache_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def fingerprint(documents) -> str:
    """One hash for all the documents' text: if any document changes, so does this."""
    return cache_key(sorted((d.metadata.get("source", ""), d.text) for d in documents))[:16]


@dataclass
class ExactCache:
    max_items: int = 10_000
    items: OrderedDict = field(default_factory=OrderedDict)
    hits: int = 0
    misses: int = 0

    def get(self, key: str):
        if key in self.items:
            self.items.move_to_end(key)  # least recently used goes first when we're full
            self.hits += 1
            return self.items[key]
        self.misses += 1
        return None

    def put(self, key: str, value) -> None:
        self.items[key] = value
        self.items.move_to_end(key)
        while len(self.items) > self.max_items:
            self.items.popitem(last=False)

    def stats(self) -> str:
        total = self.hits + self.misses
        return f"{self.hits}/{total} hits ({self.hits / total:.0%})" if total else "no lookups yet"


class CachedIndex:
    """An exact cache in front of any index's search(). The key: the normalized question,
    k, the filter and the documents' fingerprint, so a changed document can't serve stale hits."""

    def __init__(self, base, documents, cache: ExactCache | None = None):
        self.base, self.cache = base, cache or ExactCache()
        self.version = fingerprint(documents)
        self.explain: list[list[dict]] = []

    @property
    def mode(self) -> str:
        return f"{getattr(self.base, 'mode', 'vector')} + cache"

    def sync(self, documents, quiet: bool = False):
        self.version = fingerprint(documents)  # new documents: old entries can never match again
        return self.base.sync(documents, quiet)

    def count(self) -> int:
        return self.base.count()

    def search(self, question: str, k: int = config.TOP_K, where: dict | None = None):
        key = cache_key(normalize_question(question), k, where, self.version, getattr(self.base, "mode", ""))
        cached = self.cache.get(key)
        if cached is not None:
            hits, self.explain = cached
            return hits
        hits = self.base.search(question, k, where=where) if where else self.base.search(question, k)
        self.explain = getattr(self.base, "explain", [])
        self.cache.put(key, (hits, self.explain))
        return hits


# ------------------------------------------------------------------ semantic caching


@dataclass
class SemanticHit:
    value: object
    question: str        # the cached question that matched
    similarity: float


class SemanticCache:
    """Reuse a stored answer when a new question's embedding is close enough to a stored one.

    "How many vacation days do I get?" and "What's my annual leave allowance?" share an
    answer. "Can I deploy to production on a Friday?" and "What's the latest time of day I
    can deploy?" are just as close by embedding (0.85), and have different answers. The
    threshold decides which mistakes you make; 3_caches.py measures it.
    """

    def __init__(self, threshold: float, version: str = ""):
        from .embeddings import embed, normalize

        self._embed = lambda texts: normalize(embed(texts))
        self.threshold, self.version = threshold, version
        self.questions: list[str] = []
        self.values: list = []
        self.vectors = np.zeros((0, 0), dtype="float32")
        self.hits = self.misses = 0

    def nearest(self, question: str, vector=None) -> SemanticHit | None:
        if not self.questions:
            return None
        vector = self._embed([question])[0] if vector is None else vector
        scores = self.vectors @ vector
        best = int(np.argmax(scores))
        return SemanticHit(self.values[best], self.questions[best], float(scores[best]))

    def get(self, question: str) -> SemanticHit | None:
        hit = self.nearest(question)
        if hit and hit.similarity >= self.threshold:
            self.hits += 1
            return hit
        self.misses += 1
        return None

    def put(self, question: str, value, vector=None) -> None:
        vector = self._embed([question])[0] if vector is None else vector
        self.vectors = np.vstack([self.vectors, vector[None, :]]) if self.questions else vector[None, :].copy()
        self.questions.append(question)
        self.values.append(value)

    def clear(self) -> None:
        self.questions, self.values, self.vectors = [], [], np.zeros((0, 0), dtype="float32")


class AnswerCache:
    """Whole answers, so a repeated question costs no LLM call: exact first, then (optionally) semantic.

    scope: everything else the answer depends on (filter, prompt, k, model, documents'
    fingerprint, search mode). An entry is only reused within the same scope.
    """

    def __init__(self, semantic_threshold: float | None = None):
        self.exact = ExactCache()
        self.semantic = SemanticCache(semantic_threshold) if semantic_threshold else None
        self.semantic_hits = 0

    def get(self, question: str, scope) -> tuple[object, str] | None:
        value = self.exact.get(cache_key(normalize_question(question), scope))
        if value is not None:
            return value, "exact"
        if self.semantic:
            hit = self.semantic.nearest(question)
            if hit and hit.similarity >= self.semantic.threshold and hit.value[0] == cache_key(scope):
                self.semantic_hits += 1
                return hit.value[1], f"similar to {hit.question!r} ({hit.similarity:.2f})"
        return None

    def put(self, question: str, scope, value) -> None:
        self.exact.put(cache_key(normalize_question(question), scope), value)
        if self.semantic:
            self.semantic.put(question, (cache_key(scope), value))

    def stats(self) -> str:
        text = f"exact {self.exact.stats()}"
        if self.semantic:
            text += f" · semantic {self.semantic_hits} more at threshold {self.semantic.threshold}"
        return text
