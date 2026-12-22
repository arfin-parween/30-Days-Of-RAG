"""Build, save and search an index for Ask My Docs.

Embedding is the slow part of indexing, so we save the vectors to disk and
only re-embed when the document (or the embedding model) changes.
"""

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from embeddings import EMBED_MODEL, REPO_ROOT, embed

CACHE = REPO_ROOT / ".cache" / "indexes"


@dataclass
class Chunk:
    title: str
    text: str


def split_into_chunks(text: str) -> list[Chunk]:
    """One chunk per '## ' section. Files without headings fall back to paragraphs."""
    if "\n## " in text:
        chunks = []
        for block in text.split("\n## ")[1:]:
            title, _, body = block.partition("\n")
            chunks.append(Chunk(title.strip(), f"## {title.strip()}\n{body.strip()}"))
        return chunks
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    return [Chunk(p.splitlines()[0][:50], p) for p in paragraphs]


def _normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def build_index(path: Path) -> tuple[list[Chunk], np.ndarray]:
    """Return the chunks and their (normalized) vectors, using the cache when possible."""
    text = path.read_text(encoding="utf-8")
    chunks = split_into_chunks(text)

    # The cache key changes if the text or the embedding model changes.
    key = hashlib.sha256(f"{EMBED_MODEL}\n{text}".encode()).hexdigest()[:16]
    cache_file = CACHE / f"{path.stem}-{key}.npy"

    if cache_file.exists():
        embed(["warm-up"])  # load the model now, so the first question isn't slow
        print(f"Loaded index from cache ({len(chunks)} chunks)")
        return chunks, np.load(cache_file)

    start = time.perf_counter()
    matrix = _normalize(embed([c.text for c in chunks]))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(cache_file, matrix)
    print(f"Indexed {len(chunks)} chunks in {time.perf_counter() - start:.1f}s (saved to cache)")
    return chunks, matrix


def search(question: str, chunks: list[Chunk], matrix: np.ndarray, k: int = 2):
    """Return the top-k (chunk, score) pairs by cosine similarity."""
    q = _normalize(embed([question])[0])
    scores = matrix @ q
    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in top]
