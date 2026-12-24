"""The RAG pipeline: retrieve -> (gate) -> augment -> generate -> (check) (Days 4, 15).

The chat app and the scorecards all call answer(), so what you measure is
exactly what users get.
"""

import time
from dataclasses import dataclass, field

from . import config
from .chunkers import Chunk
from .grounding import Check, check, relevance
from .index import Index
from .llm import ask_with_usage
from .prompt import PROMPTS, REFUSAL, build_context, build_prompt, parse_reply


@dataclass
class Answer:
    text: str                                # the answer, without the Evidence line
    hits: list[tuple[Chunk, float]]
    context: str = ""
    usage: dict = field(default_factory=dict)
    retrieve_s: float = 0.0
    generate_s: float = 0.0
    refused_early: bool = False  # True if a gate stopped us before calling the LLM
    raw: str = ""                # the LLM's full reply
    quotes: list[str] | None = None
    check: Check | None = None
    relevance: float | None = None  # the reranker's score for the best hit (Day 15)


def answer(question: str, index: Index, k: int = config.TOP_K, min_score: float = config.MIN_SCORE,
           where: dict | None = None, min_relevance: float | None = config.MIN_RELEVANCE,
           prompt: str = config.PROMPT) -> Answer:
    # R: retrieve (with a metadata filter, if there is one: Day 9)
    t0 = time.perf_counter()
    hits = index.search(question, k, where=where) if where else index.search(question, k)
    retrieve_s = time.perf_counter() - t0
    score = relevance(index)

    # Gates: refuse without asking the LLM if even the best chunk is a poor match.
    # min_score uses cosine similarity (Day 7); min_relevance the reranker's score (Day 15).
    too_far = min_score and (not hits or hits[0][1] < min_score)
    off_topic = min_relevance is not None and score is not None and score < min_relevance
    if not hits or too_far or off_topic:
        return Answer(REFUSAL, hits, retrieve_s=retrieve_s, refused_early=True, relevance=score,
                      check=Check(True, []))

    # A: augment
    context = build_context(hits)

    # G: generate
    t0 = time.perf_counter()
    raw, usage = ask_with_usage(build_prompt(context, question), system=PROMPTS[prompt])
    generate_s = time.perf_counter() - t0

    # Check what can be checked without another model
    text, quotes = parse_reply(raw)
    return Answer(text, hits, context, usage, retrieve_s, generate_s, raw=raw, quotes=quotes,
                  check=check(text, quotes, context, question), relevance=score)
