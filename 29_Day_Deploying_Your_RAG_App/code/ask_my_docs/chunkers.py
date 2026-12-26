"""Ways to split a Document into chunks (Day 6), contextual and parent/child chunks (Day 13), table rows (Day 19).

Every chunker returns a list of Chunks, so they can be swapped and compared.
Sizes are in characters (about 4 characters per token in English).
"""

import bisect
import re
from dataclasses import dataclass, field

from .loaders import Document
from .tables import find_tables, row_text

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


# ------------------------------------------- 5. contextual prefixes (Day 13)


def doc_title(doc: Document) -> str:
    """The document's '# ' heading, or its file name."""
    m = re.search(r"^# (.+)$", doc.text, re.MULTILINE)
    return m.group(1).strip() if m else doc.metadata["source"]


def contextual(doc: Document, chunker: str = "recursive-500") -> list[Chunk]:
    """Any chunker's chunks, each starting with "[document title › section]".

    A chunk like "Being on call is paid..." no longer has to stand on its own:
    the prefix tells the embedding model and BM25 which document and section
    it came from. The cheap, no-LLM version of contextual retrieval.
    """
    title = doc_title(doc)
    chunks = CHUNKERS[chunker](doc)
    for chunk in chunks:
        chunk.text = f"[{title} › {chunk.title}]\n{chunk.text}"
    return chunks


# ---------------------------------------- 6. children of a parent (Day 13)


def parent_id(source: str, n: int) -> str:
    return f"{source}#{n}"


def children(doc: Document, parent_chunker: str = "sections", size: int = 200,
             with_context: bool = False, rows: bool = True) -> list[Chunk]:
    """Small chunks cut from each parent chunk; each remembers its parent in meta["parent"].

    Search these (small = precise), then hand the LLM the parent (big = complete).
    with_context=True starts every child with "[document title › section]", like contextual().
    rows=True (Day 19): each row of a Markdown table becomes one child, "column: value; ...",
    instead of being cut every 200 characters, away from the header that names its columns.
    """
    title = doc_title(doc)
    out = []
    for n, parent in enumerate(CHUNKERS[parent_chunker](doc)):
        prefix = f"[{title} › {parent.title}]\n" if with_context else ""
        meta = {"parent": parent_id(parent.source, n)}
        text = parent.text
        tables = find_tables(text) if rows else []
        # The prose around the tables is cut as before; each table row becomes a child of its own.
        bounds = [0] + [x for t in tables for x in (t.start, t.end)] + [len(text)]
        prose = list(zip(bounds[::2], bounds[1::2]))
        pieces = [(a, b, None) for start, end in prose for a, b in _recursive_spans(text, start, end, size, SEPARATORS[1:])]
        pieces += [(t.start, t.end, t) for t in tables]
        for a, b, table in sorted(pieces, key=lambda piece: piece[0]):
            if table:
                for row in table.rows:
                    out.append(Chunk(parent.source, parent.title, prefix + row_text(table.header, row), parent.pages,
                                     dict(meta, row=True)))
                continue
            a, b = _strip(text, a, b)
            if b > a and not SECTION.fullmatch(text[a:b]):  # skip a child that is only "## Heading"
                out.append(Chunk(parent.source, parent.title, prefix + text[a:b], parent.pages, dict(meta)))
    return out


# ------------------------------------------------------------ all of them

CHUNKERS = {
    "fixed-300": lambda d: fixed_size(d, 300),
    "fixed-300-overlap-75": lambda d: fixed_size(d, 300, overlap=75),
    "fixed-1200": lambda d: fixed_size(d, 1200),
    "recursive-500": lambda d: recursive(d, 500),
    "sections": sections,
    "sections-capped-1000": lambda d: sections_capped(d, 1000),
    "recursive-500-contextual": lambda d: contextual(d, "recursive-500"),   # Day 13
    "children-200-of-sections": lambda d: children(d, "sections", 200),     # Day 13
    "children-200-contextual-of-sections": lambda d: children(d, "sections", 200, with_context=True),
    "recursive-500-llm-context": lambda d: _llm_contextual(d),             # Day 13, needs an LLM
}


def _llm_contextual(doc: Document) -> list[Chunk]:
    from .contextual import llm_contextual  # imported here: it needs the LLM, the others don't

    return llm_contextual(doc, "recursive-500")


FILTER_KEYS = ("type", "department", "status", "updated", "access")  # access: Day 28


def chunk_all(documents: list[Document], chunker: str) -> list[Chunk]:
    """Chunk every document; each chunk inherits its document's filterable metadata."""
    chunks = []
    for doc in documents:
        meta = {k: doc.metadata[k] for k in FILTER_KEYS if k in doc.metadata}
        for chunk in CHUNKERS[chunker](doc):
            chunk.meta = {**meta, **chunk.meta}  # keep what the chunker added (Day 13: "parent")
            chunks.append(chunk)
    return chunks
