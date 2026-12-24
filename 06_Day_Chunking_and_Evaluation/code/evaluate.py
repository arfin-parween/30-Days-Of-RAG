"""Score retrieval against an evaluation set.

Each line of the eval set is a question, the file that answers it, and a short
piece of "evidence": text that must appear in a retrieved chunk for the answer
to be possible. Matching on evidence text (instead of chunk ids) means the same
eval set works for every chunker.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chunkers import Chunk
from embeddings import REPO_ROOT, embed
from loaders import Document

EVAL_SET = REPO_ROOT / "data" / "eval" / "ask_my_docs_eval.jsonl"


def _norm(text: str) -> str:
    """Lowercase and squeeze whitespace, so line breaks don't break a match."""
    return re.sub(r"\s+", " ", text).strip().lower()


def load_eval_set(documents: list[Document], path: Path = EVAL_SET) -> list[dict]:
    """Read the eval set and check that every evidence really is in its document.

    A typo in the eval set would quietly count as a retrieval failure forever,
    so we refuse to run with one.
    """
    texts = {d.metadata["source"]: _norm(d.text) for d in documents}
    items = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        item = json.loads(line)
        source, evidence = item["source"], _norm(item["evidence"])
        if source not in texts:
            raise SystemExit(f"{path.name} line {n}: source {source!r} is not loaded")
        if evidence not in texts[source]:
            raise SystemExit(f"{path.name} line {n}: evidence {item['evidence']!r} is not in {source}")
        items.append(item)
    return items


def is_hit(chunk: Chunk, item: dict) -> bool:
    return chunk.source == item["source"] and _norm(item["evidence"]) in _norm(chunk.text)


@dataclass
class Result:
    question: str
    rank: int | None  # 1 = the first chunk contains the evidence; None = not in the top max_k
    top_chunk: Chunk


def run_eval(items: list[dict], chunks: list[Chunk], matrix: np.ndarray, max_k: int = 10) -> list[Result]:
    q_vectors = embed([item["question"] for item in items])
    q_vectors = q_vectors / np.linalg.norm(q_vectors, axis=1, keepdims=True)
    scores = q_vectors @ matrix.T  # one row of scores per question

    results = []
    for item, row in zip(items, scores):
        top = np.argsort(row)[::-1][:max_k]
        rank = next((r for r, i in enumerate(top, start=1) if is_hit(chunks[i], item)), None)
        results.append(Result(item["question"], rank, chunks[top[0]]))
    return results


def hit_rate(results: list[Result], k: int) -> float:
    """Share of questions whose evidence is in the top k chunks."""
    return sum(r.rank is not None and r.rank <= k for r in results) / len(results)


def mrr(results: list[Result]) -> float:
    """Mean reciprocal rank: 1 if the evidence is always first, 0.5 if always second, ..."""
    return sum(1 / r.rank for r in results if r.rank) / len(results)
