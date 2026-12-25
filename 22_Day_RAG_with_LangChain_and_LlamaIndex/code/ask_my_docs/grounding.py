"""Should we answer at all, and is the answer backed by the context? (Day 15)

Two cheap defences around the LLM, neither needs another model call:

- BEFORE: relevance(index) reads the reranker's score for the best chunk. If it is
  very low, the question is off-topic and we refuse without calling the LLM.
- AFTER: check() verifies what it can in the reply: every evidence quote must be
  in the context word for word, and every number in the answer must appear in the
  context (or in the question). It catches invented facts. It can't catch a real
  fact applied to the wrong question (Lisbon's printer for a Berlin question):
  that's the prompt's job, and Day 17's judge.
"""

import re
from dataclasses import dataclass, field

from .prompt import MISSING, REFUSAL


def _norm(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


def relevance(index) -> float | None:
    """The reranker's score for the best hit of the last search, or None if there's no reranker."""
    explain = getattr(index, "explain", None)
    if not explain or not explain[0]:
        return None
    return explain[0][0].get("rerank")


NUMBER = re.compile(r"\d[\d,.]*\d|\d")


def numbers(text: str) -> set[str]:
    """Numbers in a text, without thousands separators or trailing dots: "1,150" -> "1150"."""
    return {n.replace(",", "").rstrip(".") for n in NUMBER.findall(text)}


def is_refusal(answer: str) -> bool:
    return _norm(REFUSAL).rstrip(".") in _norm(answer)


def says_missing(answer: str) -> bool:
    """True if the answer says that part of the question isn't covered."""
    text = _norm(answer)
    return any(p in text for p in (_norm(MISSING), "do not say", "don't mention", "do not mention",
                                   "not mentioned", "doesn't say", "does not say"))


@dataclass
class Check:
    refused: bool
    quotes: list[str] | None                                  # None = the reply had no Evidence line
    missing_quotes: list[str] = field(default_factory=list)   # quoted, but not in the context
    unsupported_numbers: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.missing_quotes and not self.unsupported_numbers

    def summary(self, expect_quotes: bool = True) -> str:
        if self.refused:
            return "refused"
        problems = [f'quote not in the sources: "{q[:60].strip()}{"…" if len(q) > 60 else ""}"' for q in self.missing_quotes]
        problems += [f"{n} is not in the sources" for n in self.unsupported_numbers]
        if expect_quotes and self.quotes is None:
            problems.append("no evidence quoted")
        elif expect_quotes and not self.quotes:
            problems.append("answered with Evidence: none")
        if problems:
            return "; ".join(problems)
        if not self.quotes:
            return "no unsupported numbers"
        return f"{len(self.quotes)} quote{'s' if len(self.quotes) != 1 else ''} found in the sources"


def check(answer: str, quotes: list[str] | None, context: str, question: str = "") -> Check:
    """Verify a parsed reply against the context it was given."""
    if is_refusal(answer) and not says_missing(answer):
        return Check(True, quotes)
    ctx = _norm(context)
    missing = [q for q in quotes or [] if _norm(q).strip(" .") not in ctx]
    allowed = numbers(context) | numbers(question)  # a false premise may repeat the question's number
    unsupported = sorted(numbers(answer) - allowed, key=lambda n: answer.find(n))
    return Check(False, quotes, missing, unsupported)
