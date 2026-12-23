"""Build, save and search an index over many Documents.

Same idea as Day 4, with two changes:
- the input is a list of Documents from any loader, not one Markdown file
- every chunk remembers where it came from: file, section and page
"""

import hashlib
import re
import time
from dataclasses import dataclass

import numpy as np

from embeddings import EMBED_MODEL, REPO_ROOT, embed
from loaders import Document

CACHE = REPO_ROOT / ".cache" / "indexes"
SECTION = re.compile(r"^## (.+)$", re.MULTILINE)


@dataclass
class Chunk:
    source: str
    title: str
    text: str
    pages: tuple[int, int] | None = None  # first and last page, for PDFs

    def label(self) -> str:
        """Short citation, e.g. 'zentrova_travel_policy.pdf › Hotels · p. 1-2'."""
        where = f"{self.source} › {self.title}"
        if self.pages:
            first, last = self.pages
            where += f" · p. {first}" if first == last else f" · p. {first}-{last}"
        return where


def split_document(doc: Document) -> list[Chunk]:
    """One chunk per '## ' section (text before the first one becomes 'Introduction').

    Documents without '## ' headings are split into paragraphs instead.
    Day 6 is all about doing this better.
    """
    text, source = doc.text, doc.metadata["source"]
    spans = []  # (title, start, end) in the document text

    starts = [m.start() for m in SECTION.finditer(text)]
    if starts:
        if text[: starts[0]].strip():
            spans.append(("Introduction", 0, starts[0]))
        for start, end in zip(starts, starts[1:] + [len(text)]):
            spans.append((text[start:end].splitlines()[0][3:].strip(), start, end))
    else:
        for m in re.finditer(r"\S(?:.|\n(?!\s*\n))*", text):  # runs of non-blank lines
            spans.append((m.group().splitlines()[0][:50], m.start(), m.end()))

    chunks = []
    for title, start, end in spans:
        body = text[start:end].strip()
        if body:
            pages = None
            if doc.page_at(start):
                pages = (doc.page_at(start), doc.page_at(end - 1))
            chunks.append(Chunk(source, title, body, pages))
    return chunks


def _normalize(vectors: np.ndarray) -> np.ndarray:
    return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def build_index(documents: list[Document], name: str = "docs") -> tuple[list[Chunk], np.ndarray]:
    """Return all chunks and their normalized vectors, using the cache when possible."""
    chunks = [chunk for doc in documents for chunk in split_document(doc)]

    # The key changes if any chunk, any source name or the embedding model changes.
    fingerprint = EMBED_MODEL + "".join(f"\n{c.source}\n{c.text}" for c in chunks)
    key = hashlib.sha256(fingerprint.encode()).hexdigest()[:16]
    cache_file = CACHE / f"{name}-{key}.npy"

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
