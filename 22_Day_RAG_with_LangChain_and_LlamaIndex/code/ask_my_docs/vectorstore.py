"""A vector database for Ask My Docs: Chroma, running inside your Python process (Day 8).

ChromaStore has the same search() and search_many() as the Week 1 Index, so
the pipeline and the scorecard work with either. On top of that it:

- keeps the vectors in a real database on disk (.cache/chroma/)
- updates incrementally: sync() only embeds chunks that are new or changed,
  and deletes chunks whose text disappeared
- stores metadata with every chunk, which Day 9 uses for filtering
"""

import hashlib
import json
import re
import time

import chromadb

from . import config
from .chunkers import CHUNKERS, Chunk, chunk_all
from .embeddings import embed, normalize
from .loaders import Document

BATCH = 500  # chunks per write; Chroma rejects very large batches


def chunk_id(chunk: Chunk) -> str:
    """Same source + metadata + text = same id. That is what makes updates incremental.

    The metadata is part of the id since Day 9: if a document is marked as
    archived, its chunks get new ids, so sync() replaces them.
    """
    meta = json.dumps(chunk.meta, sort_keys=True)
    return hashlib.sha256(f"{chunk.source}\n{meta}\n{chunk.text}".encode()).hexdigest()[:24]


CORE_KEYS = ("source", "title", "page_first", "page_last", "position")


def _metadata(chunk: Chunk, position: int) -> dict:
    first, last = chunk.pages or (0, 0)  # Chroma metadata can't hold None
    return {**chunk.meta, "source": chunk.source, "title": chunk.title,
            "page_first": first, "page_last": last, "position": position}


def _chunk(text: str, meta: dict) -> Chunk:
    pages = (meta["page_first"], meta["page_last"]) if meta["page_first"] else None
    extra = {k: v for k, v in meta.items() if k not in CORE_KEYS}
    return Chunk(meta["source"], meta["title"], text, pages, extra)


class ChromaStore:
    def __init__(self, chunker: str = config.CHUNKER, name: str = "docs", path=None):
        if chunker not in CHUNKERS:
            raise SystemExit(f"Unknown chunker {chunker!r}. Choose from: {', '.join(CHUNKERS)}")
        self.chunker = chunker
        self.client = chromadb.PersistentClient(path=str(path or config.CHROMA_DIR))
        # One collection per (document set, chunker, embedding model): sync() makes a
        # collection match exactly the documents it's given, and vectors from
        # different models must never be mixed.
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "-", name).strip("-._") or "docs"
        model_tag = hashlib.sha256(config.EMBED_MODEL.encode()).hexdigest()[:8]
        self.collection = self.client.get_or_create_collection(
            f"{safe_name}-{chunker}-{model_tag}",
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,  # we always pass our own vectors
        )

    def count(self) -> int:
        return self.collection.count()

    def sync(self, documents: list[Document], quiet: bool = False) -> dict:
        """Make the database match these documents, embedding only what changed."""
        start = time.perf_counter()
        wanted = {}
        for position, chunk in enumerate(chunk_all(documents, self.chunker)):
            wanted.setdefault(chunk_id(chunk), (chunk, position))

        existing = set(self.collection.get(include=[])["ids"])
        new_ids = [i for i in wanted if i not in existing]
        old_ids = [i for i in existing if i not in wanted]

        for i in range(0, len(new_ids), BATCH):
            ids = new_ids[i : i + BATCH]
            chunks = [wanted[x][0] for x in ids]
            self.collection.add(
                ids=ids,
                embeddings=normalize(embed([c.text for c in chunks])).tolist(),
                documents=[c.text for c in chunks],
                metadatas=[_metadata(*wanted[x]) for x in ids],
            )
        for i in range(0, len(old_ids), BATCH):
            self.collection.delete(ids=old_ids[i : i + BATCH])

        stats = {"added": len(new_ids), "removed": len(old_ids),
                 "unchanged": len(wanted) - len(new_ids), "seconds": time.perf_counter() - start}
        if not quiet:
            print(f"Synced {len(wanted)} chunks: {stats['added']} added, {stats['removed']} removed, "
                  f"{stats['unchanged']} unchanged ({stats['seconds']:.1f}s)")
        if not new_ids:
            embed(["warm-up"])  # load the model now, so the first question isn't slow
        return stats

    def search(self, question: str, k: int = config.TOP_K, where: dict | None = None):
        return self.search_many([question], k, where)[0]

    def search_many(self, questions: list[str], k: int = config.TOP_K, where: dict | None = None):
        """Top-k (chunk, cosine similarity) pairs for each question."""
        return [[(chunk, score) for _, chunk, score in hits]
                for hits in self.query(normalize(embed(questions)), k, where)]

    def query(self, vectors, k: int, where: dict | None = None):
        """Top-k (id, chunk, cosine similarity) for each question vector (Day 10: hybrid search needs the ids)."""
        result = self.collection.query(
            query_embeddings=vectors.tolist(),
            n_results=min(k, max(self.count(), 1)),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            [(i, _chunk(text, meta), 1.0 - dist) for i, text, meta, dist in zip(ids, texts, metas, dists)]
            for ids, texts, metas, dists in zip(result["ids"], result["documents"], result["metadatas"], result["distances"])
        ]

    def all_chunks(self):
        """Every chunk in the collection: (ids, chunks, full metadata dicts, vectors)."""
        got = self.collection.get(include=["documents", "metadatas", "embeddings"])
        chunks = [_chunk(text, meta) for text, meta in zip(got["documents"], got["metadatas"])]
        return got["ids"], chunks, got["metadatas"], got["embeddings"]
