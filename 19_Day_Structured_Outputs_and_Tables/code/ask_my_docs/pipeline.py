"""The RAG pipeline: retrieve -> (gate) -> augment -> generate -> (check) (Days 4, 15, 16, 18, 19).

The chat app and the scorecards all call answer(), so what you measure is
exactly what users get.
"""

import time
from dataclasses import dataclass, field

from . import config
from .chunkers import Chunk
from .citations import CitationReport, check_citations, parse_evidence, strip_citations
from .grounding import Check, check, relevance
from .index import Index
from .llm import ask_with_usage
from .prompt import NUMBERED, PROMPTS, REFUSAL, build_context, build_prompt, parse_reply
from .structured import JSON_ANSWER_PROMPT, JsonAnswer, Structured, ask_structured, check_json_answer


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
    citations: CitationReport | None = None  # only for prompts with numbered sources (Day 16)


def answer(question: str, index: Index, k: int = config.TOP_K, min_score: float = config.MIN_SCORE,
           where: dict | None = None, min_relevance: float | None = config.MIN_RELEVANCE,
           prompt: str = config.PROMPT, conversation: str = "") -> Answer:
    """Answer one question. For a follow-up, pass the standalone question and the conversation (Day 18)."""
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
    context = build_context(hits, numbered=prompt in NUMBERED)

    # G: generate
    t0 = time.perf_counter()
    raw, usage = ask_with_usage(build_prompt(context, question, conversation), system=PROMPTS[prompt])
    generate_s = time.perf_counter() - t0

    # Check what can be checked without another model
    text, quotes = parse_reply(raw)
    citations = check_citations(text, parse_evidence(raw), hits) if prompt in NUMBERED else None
    return Answer(text, hits, context, usage, retrieve_s, generate_s, raw=raw, quotes=quotes,
                  check=check(strip_citations(text), quotes, context, question),  # "[1]" is not a number to check
                  relevance=score, citations=citations)


@dataclass
class JsonResult:
    hits: list[tuple[Chunk, float]]
    context: str
    result: Structured                       # result.value is a JsonAnswer, or None if every attempt failed
    problems: list[str] = field(default_factory=list)
    retrieve_s: float = 0.0
    generate_s: float = 0.0


def answer_json(question: str, index: Index, k: int = config.TOP_K, where: dict | None = None,
                conversation: str = "", json_mode: bool = False) -> JsonResult:
    """Answer as a validated JsonAnswer: found, answer, sources, quotes (Day 19).

    The reply must match the schema (one retry with the error if it doesn't), then
    check_json_answer() checks the source numbers and that every quote is in its source.
    """
    t0 = time.perf_counter()
    hits = index.search(question, k, where=where) if where else index.search(question, k)
    retrieve_s = time.perf_counter() - t0
    context = build_context(hits, numbered=True)
    t0 = time.perf_counter()
    result = ask_structured(build_prompt(context, question, conversation), JsonAnswer,
                            system=JSON_ANSWER_PROMPT, json_mode=json_mode)
    generate_s = time.perf_counter() - t0
    problems = check_json_answer(result.value, hits) if result.value else []
    return JsonResult(hits, context, result, problems, retrieve_s, generate_s)
