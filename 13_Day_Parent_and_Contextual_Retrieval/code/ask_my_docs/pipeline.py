"""The RAG pipeline: retrieve -> augment -> generate (Day 4).

The chat app and the scorecard both call answer(), so what you measure is
exactly what users get.
"""

import time
from dataclasses import dataclass, field

from . import config
from .chunkers import Chunk
from .index import Index
from .llm import ask_with_usage
from .prompt import REFUSAL, SYSTEM_PROMPT, build_context, build_prompt


@dataclass
class Answer:
    text: str
    hits: list[tuple[Chunk, float]]
    context: str = ""
    usage: dict = field(default_factory=dict)
    retrieve_s: float = 0.0
    generate_s: float = 0.0
    refused_early: bool = False  # True if min_score stopped us before calling the LLM


def answer(question: str, index: Index, k: int = config.TOP_K, min_score: float = config.MIN_SCORE,
           where: dict | None = None) -> Answer:
    # R: retrieve (with a metadata filter, if there is one: Day 9)
    t0 = time.perf_counter()
    hits = index.search(question, k, where=where) if where else index.search(question, k)
    retrieve_s = time.perf_counter() - t0

    # Optional early refusal: if even the best chunk is a poor match, don't ask the LLM.
    if min_score and (not hits or hits[0][1] < min_score):
        return Answer(REFUSAL, hits, retrieve_s=retrieve_s, refused_early=True)

    # A: augment
    context = build_context(hits)
    prompt = build_prompt(context, question)

    # G: generate
    t0 = time.perf_counter()
    text, usage = ask_with_usage(prompt, system=SYSTEM_PROMPT)
    return Answer(text, hits, context, usage, retrieve_s, time.perf_counter() - t0)
