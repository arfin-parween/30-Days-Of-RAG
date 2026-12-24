"""Citations: which source does each sentence of an answer come from? (Day 16)

Two ways to get them:

- ASK for them: number the sources in the context ([1], [2], [3]) and have the
  LLM put a number after every sentence (prompt v3). Cheap, but the model can
  cite the wrong source, a source that doesn't exist, or nothing at all, so
  check_citations() verifies what it can.
- COMPUTE them: attribute() finds, for any sentence, the source sentence that
  supports it best, using the reranker from Day 11. Works with any prompt and
  any model, and can double-check the LLM's own citations.
"""

import re
from dataclasses import dataclass, field

from .grounding import _norm, is_refusal, says_missing
from .rerank import rerank_scores

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
EVIDENCE_QUOTE = re.compile(r"(?:\[(\d+)\]\s*)?[\"“]([^\"”]+)[\"”]")


def split_sentences(text: str) -> list[str]:
    """Sentences of a document chunk: headings dropped, PDF line breaks joined."""
    text = " ".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) > 3]


def answer_sentences(answer: str) -> list[str]:
    """Sentences of an answer, keeping each sentence's citations with it: "...190 euros [1]." or "...190 euros. [1]"."""
    return [s.strip() for s in re.split(r"(?<=[.!?\]])\s+(?=[A-Z\"“])", answer.strip()) if s.strip()]


def cited_numbers(sentence: str) -> list[int]:
    return [int(n) for group in CITATION.findall(sentence) for n in group.split(",")]


def strip_citations(text: str) -> str:
    return re.sub(r"\s*" + CITATION.pattern, "", text).strip()


def parse_evidence(raw: str) -> list[tuple[int | None, str]]:
    """(source number, quote) pairs from a reply's Evidence line. The number is None if the quote has none."""
    match = re.search(r"^\s*\**evidence\**\s*:(.*?)(?=^\s*\**answer\**\s*:|\Z)", raw, re.I | re.M | re.S)
    if not match:
        return []
    return [(int(n) if n else None, quote) for n, quote in EVIDENCE_QUOTE.findall(match.group(1))]


@dataclass
class CitationReport:
    cited: list[int] = field(default_factory=list)          # source numbers the answer uses
    invalid: list[int] = field(default_factory=list)        # numbers with no such source
    uncited: list[str] = field(default_factory=list)        # sentences that need a citation and have none
    misplaced: list[tuple[int, str, int | None]] = field(default_factory=list)  # (cited as, quote, really in)

    @property
    def ok(self) -> bool:
        return not (self.invalid or self.uncited or self.misplaced)

    def problems(self) -> list[str]:
        out = [f"[{n}] doesn't exist" for n in self.invalid]
        out += [f'no citation: "{s[:60]}{"…" if len(s) > 60 else ""}"' for s in self.uncited]
        for n, quote, real in self.misplaced:
            where = f"it's in [{real}]" if real else "it's in no source"
            out.append(f'quote cited as [{n}], but {where}: "{quote[:40]}…"')
        return out


def check_citations(answer: str, evidence: list[tuple[int | None, str]], hits) -> CitationReport:
    """Verify an answer's citations against the numbered sources it was given."""
    report = CitationReport()
    if is_refusal(answer) and not says_missing(answer):
        return report
    texts = [_norm(chunk.text) for chunk, _ in hits]
    numbers = set()
    for sentence in answer_sentences(answer):
        cites = cited_numbers(sentence)
        numbers.update(cites)
        if not cites and not (says_missing(sentence) or is_refusal(sentence)):
            report.uncited.append(strip_citations(sentence))
    report.cited = sorted(n for n in numbers if 1 <= n <= len(hits))
    report.invalid = sorted(n for n in numbers if not 1 <= n <= len(hits))
    for n, quote in evidence:  # is each quote in the source it was attributed to?
        q = _norm(quote).strip(" .")
        if n is None or not 1 <= n <= len(hits) or q in texts[n - 1]:
            continue
        real = next((i for i, t in enumerate(texts, start=1) if q in t), None)
        report.misplaced.append((n, quote, real))
    return report


@dataclass
class Attribution:
    sentence: str        # the answer sentence
    source: int          # number of the best-supporting source (1-based)
    support: str         # the source sentence that supports it best
    score: float         # the reranker's score for that pair


def attribute(sentences: list[str], hits) -> list[Attribution]:
    """For each answer sentence, the source sentence that supports it best (reranker, no LLM)."""
    candidates = [(n, s) for n, (chunk, _) in enumerate(hits, start=1) for s in split_sentences(chunk.text)]
    if not candidates:
        return []
    out = []
    for sentence in sentences:
        clean = strip_citations(sentence)
        scores = rerank_scores(clean, [s for _, s in candidates])
        best = max(range(len(scores)), key=scores.__getitem__)
        out.append(Attribution(clean, candidates[best][0], candidates[best][1], scores[best]))
    return out
