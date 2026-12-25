"""Contextual retrieval with an LLM (Day 13).

The cheap version (chunker "recursive-500-contextual") puts the document title
and section heading in front of every chunk. The LLM version reads the WHOLE
document and writes one or two sentences that place the chunk in it, for
example "This is from the On-call section of the engineering guide; it covers
the pay for being on call." That sentence goes in front of the chunk before it
is embedded and indexed for BM25.

Cost: one LLM call per chunk, each sending the whole document. Results are
cached in .cache/contextual/, so re-indexing unchanged chunks is free. With a
hosted LLM, prompt caching makes the repeated document much cheaper.
"""

import hashlib
import json

from . import config
from .chunkers import CHUNKERS, Chunk, doc_title
from .loaders import Document

CONTEXT_PROMPT = """<document>
{document}
</document>

Here is one chunk from that document:
<chunk>
{chunk}
</chunk>

Write one or two short sentences that say where this chunk fits in the document
(which document, which topic or section, what it is about), so that a search
engine can find it. Reply with those sentences only."""

MAX_CONTEXT_CHARS = 400
CACHE = config.CACHE_DIR / "contextual"


def _cache_path(doc: Document, chunk: Chunk):
    key = f"{config.LLM_MODEL}\n{doc.text}\n{chunk.text}"
    return CACHE / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"


def chunk_context(doc: Document, chunk: Chunk) -> str:
    """The LLM's context sentences for one chunk (cached). Falls back to the cheap prefix."""
    path = _cache_path(doc, chunk)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["context"]
    from .llm import ask_with_usage

    reply, _ = ask_with_usage(CONTEXT_PROMPT.format(document=doc.text, chunk=chunk.text))
    context = " ".join(reply.split())
    if not context or len(context) > MAX_CONTEXT_CHARS:
        context = f"{doc_title(doc)} › {chunk.title}."  # unusable reply: use the cheap prefix
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"context": context}), encoding="utf-8")
    return context


def llm_contextual(doc: Document, chunker: str = "recursive-500") -> list[Chunk]:
    chunks = CHUNKERS[chunker](doc)
    for chunk in chunks:
        chunk.text = f"[{chunk_context(doc, chunk)}]\n{chunk.text}"
    return chunks
