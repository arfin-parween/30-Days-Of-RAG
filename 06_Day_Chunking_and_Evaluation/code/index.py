"""Embed chunks, cache the vectors, and search them.

Since Day 6 the index takes ready-made chunks, so any chunker can be plugged in.
"""

import hashlib
import time

import numpy as np

from chunkers import Chunk
from embeddings import EMBED_MODEL, REPO_ROOT, embed

CACHE = REPO_ROOT / ".cache" / "indexes"


def _normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def build_index(chunks: list[Chunk], name: str = "docs", quiet: bool = False) -> np.ndarray:
    """Return the normalized vectors of the chunks, using the cache when possible."""
    fingerprint = EMBED_MODEL + "".join(f"\n{c.source}\n{c.text}" for c in chunks)
    key = hashlib.sha256(fingerprint.encode()).hexdigest()[:16]
    cache_file = CACHE / f"{name}-{key}.npy"

    if cache_file.exists():
        embed(["warm-up"])  # load the model now, so the first question isn't slow
        if not quiet:
            print(f"Loaded index from cache ({len(chunks)} chunks)")
        return np.load(cache_file)

    start = time.perf_counter()
    matrix = _normalize(embed([c.text for c in chunks]))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cache_file, matrix)
    if not quiet:
        print(f"Indexed {len(chunks)} chunks in {time.perf_counter() - start:.1f}s (saved to cache)")
    return matrix


def search(question: str, chunks: list[Chunk], matrix: np.ndarray, k: int = 3):
    """Return the top-k (chunk, score) pairs by cosine similarity."""
    q = _normalize(embed([question])[0])
    scores = matrix @ q
    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in top]
