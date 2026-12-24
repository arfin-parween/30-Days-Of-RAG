"""Five ways to split a Document into chunks.

Every chunker returns a list of Chunks, so they can be swapped and compared.
Sizes are in characters (about 4 characters per token in English).
"""

import bisect
import re
from dataclasses import dataclass, field

from .loaders import Document

SECTION = re.compile(r"^## (.+)$", re.MULTILINE)


@dataclass
class Chunk:
    source: str
    title: str
    text: str
    pages: tuple[int, int] | None = None
    meta: dict = field(default_factory=dict)  # document metadata for filtering (Day 9)

    def label(self) -> str:
        where = f"{self.source} › {self.title}"
        if self.pages:
            first, last = self.pages
            where += f" · p. {first}" if first == last else f" · p. {first}-{last}"
        return where


# ------------------------------------------------------------------ helpers


def _headings(doc: Document) -> list[tuple[int, str]]:
    return [(m.start(), m.group(1).strip()) for m in SECTION.finditer(doc.text)]


def _make_chunk(doc: Document, start: int, end: int, title: str | None = None, prefix: str = "") -> Chunk:
    """Turn a span of the document into a Chunk with a title and page numbers."""
    if title is None:  # use the nearest heading above the span
        headings = _headings(doc)
        i = bisect.bisect_right([pos for pos, _ in headings], start) - 1
        title = headings[i][1] if i >= 0 else "Introduction"
    pages = None
    if doc.page_at(start):
        pages = (doc.page_at(start), doc.page_at(end - 1))
    return Chunk(doc.metadata["source"], title, prefix + doc.text[start:end], pages)


def _strip(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink a span so it doesn't start or end with whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


# --------------------------------------------------------- 1. fixed size


def fixed_size(doc: Document, size: int = 400, overlap: int = 0) -> list[Chunk]:
    """Cut every `size` characters, ignoring words and sentences.

    With overlap, each chunk repeats the last `overlap` characters of the one before,
    so a sentence cut at a boundary still appears whole in one of the two chunks.
    """
    step = size - overlap
    chunks = []
    for start in range(0, len(doc.text), step):
        s, e = _strip(doc.text, start, min(start + size, len(doc.text)))
        if e > s:
            chunks.append(_make_chunk(doc, s, e))
        if start + size >= len(doc.text):
            break
    return chunks


# ---------------------------------------------------------- 2. recursive

# Try to cut at headings first, then paragraphs, lines, sentences and finally words.
SEPARATORS = [r"\n(?=## )", r"\n\n", r"\n", r"(?<=[.!?]) ", r" "]


def _recursive_spans(text: str, start: int, end: int, size: int, seps: list[str]) -> list[tuple[int, int]]:
    if end - start <= size:
        return [(start, end)]
    if not seps:  # nothing left to cut at: fall back to a hard cut
        return [(i, min(i + size, end)) for i in range(start, end, size)]

    # Cut points: just after every match of the first separator.
    cuts = [m.end() for m in re.compile(seps[0]).finditer(text, start, end)]
    bounds = [start] + [c for c in cuts if start < c < end] + [end]
    pieces = list(zip(bounds, bounds[1:]))

    # Merge neighbouring pieces while they fit; split pieces that are too big
    # with the next separator.
    spans, current = [], None
    for a, b in pieces:
        if b - a > size:
            if current:
                spans.append(current)
                current = None
            spans.extend(_recursive_spans(text, a, b, size, seps[1:]))
        elif current and b - current[0] <= size:
            current = (current[0], b)
        else:
            if current:
                spans.append(current)
            current = (a, b)
    if current:
        spans.append(current)
    return spans


def recursive(doc: Document, size: int = 400) -> list[Chunk]:
    """Cut at the most natural boundary that keeps chunks under `size` characters."""
    chunks = []
    for a, b in _recursive_spans(doc.text, 0, len(doc.text), size, SEPARATORS):
        s, e = _strip(doc.text, a, b)
        if e > s:
            chunks.append(_make_chunk(doc, s, e))
    return chunks


# ----------------------------------------------------------- 3. sections


def _section_spans(doc: Document) -> list[tuple[str, int, int]]:
    text = doc.text
    starts = [pos for pos, _ in _headings(doc)]
    if not starts:
        return [("Introduction", 0, len(text))]
    spans = [("Introduction", 0, starts[0])] if text[: starts[0]].strip() else []
    for start, end in zip(starts, starts[1:] + [len(text)]):
        spans.append((text[start:end].splitlines()[0][3:].strip(), start, end))
    return spans


def sections(doc: Document) -> list[Chunk]:
    """One chunk per '## ' section, however long it is (what Days 4 and 5 did)."""
    chunks = []
    for title, a, b in _section_spans(doc):
        s, e = _strip(doc.text, a, b)
        if e > s:
            chunks.append(_make_chunk(doc, s, e, title))
    return chunks


# ------------------------------------------------- 4. sections with a size cap


def sections_capped(doc: Document, size: int = 1000) -> list[Chunk]:
    """One chunk per section, but long sections are split recursively.

    Each piece of a split section starts with the section heading, so a chunk
    like "...within 5 working days" still says it is about On-call.
    """
    chunks = []
    for title, a, b in _section_spans(doc):
        a, b = _strip(doc.text, a, b)
        if b - a <= size:
            chunks.append(_make_chunk(doc, a, b, title))
            continue
        heading = f"## {title}\n"
        pieces = _recursive_spans(doc.text, a, b, size - len(heading), SEPARATORS[1:])
        for n, (pa, pb) in enumerate(pieces, start=1):
            s, e = _strip(doc.text, pa, pb)
            if e <= s:
                continue
            prefix = "" if doc.text.startswith("## ", s) else heading
            chunks.append(_make_chunk(doc, s, e, f"{title} ({n}/{len(pieces)})", prefix))
    return chunks


# ------------------------------------------------------------ all of them

CHUNKERS = {
    "fixed-300": lambda d: fixed_size(d, 300),
    "fixed-300-overlap-75": lambda d: fixed_size(d, 300, overlap=75),
    "fixed-1200": lambda d: fixed_size(d, 1200),
    "recursive-500": lambda d: recursive(d, 500),
    "sections": sections,
    "sections-capped-1000": lambda d: sections_capped(d, 1000),
}


FILTER_KEYS = ("type", "department", "status", "updated")


def chunk_all(documents: list[Document], chunker: str) -> list[Chunk]:
    """Chunk every document; each chunk inherits its document's filterable metadata."""
    chunks = []
    for doc in documents:
        meta = {k: doc.metadata[k] for k in FILTER_KEYS if k in doc.metadata}
        for chunk in CHUNKERS[chunker](doc):
            chunk.meta = dict(meta)
            chunks.append(chunk)
    return chunks
