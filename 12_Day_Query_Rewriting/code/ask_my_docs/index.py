"""Embed chunks, cache the vectors on disk, and search them (Days 3-4)."""

import hashlib
import time
from dataclasses import dataclass

import numpy as np

from . import config
from .chunkers import CHUNKERS, Chunk, chunk_all
from .embeddings import embed, normalize
from .loaders import Document


@dataclass
class Index:
    chunks: list[Chunk]
    matrix: np.ndarray  # one normalized vector per chunk

    @classmethod
    def build(cls, documents: list[Document], chunker: str = config.CHUNKER, name: str = "docs",
              quiet: bool = False) -> "Index":
        """Chunk the documents and embed them, or load the vectors from the cache."""
        if chunker not in CHUNKERS:
            raise SystemExit(f"Unknown chunker {chunker!r}. Choose from: {', '.join(CHUNKERS)}")
        chunks = chunk_all(documents, chunker)

        # The key changes if any chunk, any source name or the embedding model changes.
        fingerprint = config.EMBED_MODEL + "".join(f"\n{c.source}\n{c.text}" for c in chunks)
        key = hashlib.sha256(fingerprint.encode()).hexdigest()[:16]
        cache_file = config.CACHE_DIR / "indexes" / f"{name}-{chunker}-{key}.npy"

        if cache_file.exists():
            embed(["warm-up"])  # load the model now, so the first question isn't slow
            matrix = np.load(cache_file)
            if not quiet:
                print(f"Loaded index from cache ({len(chunks)} chunks)")
        else:
            start = time.perf_counter()
            matrix = normalize(embed([c.text for c in chunks]))
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_file, matrix)
            if not quiet:
                print(f"Indexed {len(chunks)} chunks in {time.perf_counter() - start:.1f}s (saved to cache)")
        return cls(chunks, matrix)

    def search(self, question: str, k: int = config.TOP_K) -> list[tuple[Chunk, float]]:
        """The top-k (chunk, cosine similarity) pairs for one question."""
        return self.search_many([question], k)[0]

    def search_many(self, questions: list[str], k: int = config.TOP_K) -> list[list[tuple[Chunk, float]]]:
        """Search several questions at once (one embedding call: much faster for evals)."""
        scores = normalize(embed(questions)) @ self.matrix.T
        results = []
        for row in scores:
            top = np.argsort(row)[::-1][:k]
            results.append([(self.chunks[i], float(row[i])) for i in top])
        return results
