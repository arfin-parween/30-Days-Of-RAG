"""Score Ask My Docs (Days 6-7, 15, 17).

Two eval files live in data/eval/:

- ask_my_docs_eval.jsonl: questions the documents CAN answer, with the source,
  the evidence text (checked against retrieval) and, since Day 7, a list of
  acceptable answers (checked against the LLM's reply).
- unanswerable.jsonl: questions the documents CANNOT answer. The right reply
  is the refusal "I don't know based on the documents."
- unanswerable_hard.jsonl (Day 15): near misses, false premises and partly
  answerable questions, each with a "kind". See grade_reply().
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

from . import config
from .chunkers import Chunk
from .index import Index
from .loaders import Document
from .prompt import REFUSAL

ANSWERABLE = config.EVAL_DIR / "ask_my_docs_eval.jsonl"
UNANSWERABLE = config.EVAL_DIR / "unanswerable.jsonl"
UNANSWERABLE_HARD = config.EVAL_DIR / "unanswerable_hard.jsonl"
JUDGED = config.EVAL_DIR / "judged_answers.jsonl"  # answers labelled by people, to test metrics (Day 17)


def _norm(text: str) -> str:
    """Lowercase, straight apostrophes, squeezed whitespace."""
    return re.sub(r"\s+", " ", text.replace("’", "'")).strip().lower()


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sources(item: dict) -> list[str]:
    source = item["source"]
    return [source] if isinstance(source, str) else source


def load_eval_set(documents: list[Document], path: Path = ANSWERABLE) -> list[dict]:
    """Check that all named sources exist and at least one contains the evidence."""
    texts = {d.metadata["source"]: _norm(d.text) for d in documents}
    items = _read_jsonl(path)
    for n, item in enumerate(items, start=1):
        sources = _sources(item)
        if not isinstance(sources, list) or not sources or not all(isinstance(s, str) for s in sources):
            raise SystemExit(f"{path.name} item {n}: source must be a file name or a non-empty list of file names")
        for name in sources:
            if name not in texts:
                raise SystemExit(f"{path.name} item {n}: source {name!r} is not loaded")
        evidence = _norm(item["evidence"])
        if not any(evidence in texts[name] for name in sources):
            raise SystemExit(f"{path.name} item {n}: evidence {item['evidence']!r} is not in {item['source']}")
    return items


def load_unanswerable(path: Path = UNANSWERABLE) -> list[dict]:
    return _read_jsonl(path)


# ------------------------------------------------------------- retrieval


def is_hit(chunk: Chunk, item: dict) -> bool:
    return chunk.source in _sources(item) and _norm(item["evidence"]) in _norm(chunk.text)


@dataclass
class RetrievalResult:
    question: str
    rank: int | None  # position of the first chunk with the evidence; None = not in the top max_k
    top_score: float


def run_retrieval_eval(items: list[dict], index: Index, max_k: int = 10,
                       where: dict | None = None) -> list[RetrievalResult]:
    questions = [i["question"] for i in items]
    all_hits = index.search_many(questions, max_k, where=where) if where else index.search_many(questions, max_k)
    results = []
    for item, hits in zip(items, all_hits):
        rank = next((r for r, (chunk, _) in enumerate(hits, start=1) if is_hit(chunk, item)), None)
        results.append(RetrievalResult(item["question"], rank, hits[0][1]))
    return results


def hit_rate(results: list[RetrievalResult], k: int) -> float:
    return sum(r.rank is not None and r.rank <= k for r in results) / len(results)


def mrr(results: list[RetrievalResult]) -> float:
    return sum(1 / r.rank for r in results if r.rank) / len(results)


# --------------------------------------------------------------- answers


def is_refusal(answer: str) -> bool:
    return _norm(REFUSAL).rstrip(".") in _norm(answer)


def is_correct(answer: str, accepted: list[str]) -> bool:
    """True if the answer contains one of the accepted phrases as whole words.

    A deliberately simple check: it can't tell "190" in a right answer from "190"
    in a wrong one. Day 17 replaces it with an LLM judge.
    """
    text = _norm(answer)
    if is_refusal(text):
        return False
    return any(re.search(rf"(?<!\w){re.escape(_norm(a))}(?!\w)", text) for a in accepted)


def grade_reply(item: dict, answer: str) -> bool:
    """Is this a good reply to an item from any eval set? (Day 15)

    - answerable (no "kind"):  contains an accepted answer, and doesn't refuse
    - off_topic, near_miss:    refuses
    - false_premise:           refuses, or gives the correction from "answer"
    - partial:                 answers the known part AND says what's missing
    Simple string checks, like is_correct(). Day 17 replaces them with an LLM judge.
    """
    from .grounding import says_missing

    kind = item.get("kind", "off_topic" if "answer" not in item else "answerable")
    if kind == "answerable":
        return is_correct(answer, item["answer"])
    if kind in ("off_topic", "near_miss"):
        return is_refusal(answer)
    if kind == "false_premise":
        return is_refusal(answer) or any(_norm(a) in _norm(answer) for a in item["answer"])
    if kind == "partial":
        return any(_norm(a) in _norm(answer) for a in item["answer"]) and (says_missing(answer) or is_refusal(answer))
    raise ValueError(f"unknown kind {kind!r}")

def load_all(documents: list[Document]) -> dict[str, dict]:
    """Every eval question, from every eval file, by question text, with its "kind" (Day 17)."""
    items = {}
    for name in ("ask_my_docs_eval", "exact_terms", "messy_questions"):
        items.update({i["question"]: {**i, "kind": "answerable"}
                      for i in load_eval_set(documents, config.EVAL_DIR / f"{name}.jsonl")})
    items.update({i["question"]: {**i, "kind": "off_topic"} for i in load_unanswerable()})
    items.update({i["question"]: i for i in load_unanswerable(UNANSWERABLE_HARD)})
    return items


def reference_for(item: dict) -> str:
    """A reference answer for the correctness judge, built from an eval item (Day 17)."""
    kind = item.get("kind", "answerable")
    if kind == "answerable":
        return f'The documents say: "{item["evidence"]}". A right answer contains: {" or ".join(item["answer"])}.'
    if kind in ("off_topic", "near_miss"):
        return "The documents don't answer this question; the right reply says so. " + item.get("note", "")
    if kind == "false_premise":
        return "The question assumes something the documents contradict; the right reply corrects it. " + item["note"]
    return "Only part of the question is answered by the documents; the right reply answers that part " \
           "and says the rest isn't covered. " + item["note"]