"""The RAG pipeline: retrieve -> (gate) -> augment -> generate -> (check) (Days 4, 15, 16, 18, 19, 20).

The chat app and the scorecards all call answer(), so what you measure is
exactly what users get. Each step is a span (Day 27): inside a trace, it records
what it did; outside one, span() does nothing.
"""

import time
from dataclasses import dataclass, field

from . import config
from .chunkers import Chunk
from .citations import CitationReport, check_citations, parse_evidence, strip_citations
from .grounding import Check, check, relevance
from .images import images_in
from .index import Index
from .llm import ask_with_usage
from .prompt import NUMBERED, PROMPTS, REFUSAL, build_context, build_prompt, parse_reply
from .structured import JSON_ANSWER_PROMPT, JsonAnswer, Structured, ask_structured, check_json_answer
from .tracing import span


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
    images: list = field(default_factory=list)  # image files sent to a vision LLM (Day 20)


def answer(question: str, index: Index, k: int = config.TOP_K, min_score: float = config.MIN_SCORE,
           where: dict | None = None, min_relevance: float | None = config.MIN_RELEVANCE,
           prompt: str = config.PROMPT, conversation: str = "", vision: bool = False) -> Answer:
    """Answer one question. For a follow-up, pass the standalone question and the conversation (Day 18).

    vision=True (Day 20): the images shown in the retrieved sources are sent too, so a
    vision LLM can read them itself instead of relying on their descriptions.
    """
    # R: retrieve (with a metadata filter, if there is one: Day 9)
    with span("retrieve", {"retrieval.k": k, "retrieval.filter": where}) as s:
        t0 = time.perf_counter()
        hits = index.search(question, k, where=where) if where else index.search(question, k)
        retrieve_s = time.perf_counter() - t0
        score = relevance(index)

        # Gates: refuse without asking the LLM if even the best chunk is a poor match.
        # min_score uses cosine similarity (Day 7); min_relevance the reranker's score (Day 15).
        too_far = min_score and (not hits or hits[0][1] < min_score)
        off_topic = min_relevance is not None and score is not None and score < min_relevance
        s.set({"retrieval.sources": [chunk.label() for chunk, _ in hits],
               "retrieval.scores": [round(similarity, 4) for _, similarity in hits],
               "retrieval.top_relevance": None if score is None else round(score, 3),
               "gate.refused": bool(not hits or too_far or off_topic)})
    if not hits or too_far or off_topic:
        return Answer(REFUSAL, hits, retrieve_s=retrieve_s, refused_early=True, relevance=score,
                      check=Check(True, []))

    # A: augment
    context = build_context(hits, numbered=prompt in NUMBERED)

    # G: generate
    user = build_prompt(context, question, conversation)
    images = []
    if vision:
        for n, (chunk, _) in enumerate(hits, start=1):
            images += [(n, path) for path in images_in(chunk) if path not in [p for _, p in images]]
        if images:
            listing = "\n".join(f"Image {i}: {path.name}, shown in source [{n}]"
                                for i, (n, path) in enumerate(images, start=1))
            user += f"\n\n<images>\nThe images are attached in this order. They are part of the sources.\n{listing}\n</images>"
    with span("generate", {"gen_ai.operation.name": "chat", "gen_ai.request.model": config.LLM_MODEL,
                           "prompt.version": prompt, "images": len(images)}) as s:
        s.content("gen_ai.prompt", user)
        t0 = time.perf_counter()
        raw, usage = ask_with_usage(user, system=PROMPTS[prompt], images=[path for _, path in images])
        generate_s = time.perf_counter() - t0
        s.set({"gen_ai.usage.input_tokens": usage.get("prompt_tokens"),
               "gen_ai.usage.output_tokens": usage.get("completion_tokens")})
        s.content("gen_ai.completion", raw)

    # Check what can be checked without another model
    with span("check") as s:
        text, quotes = parse_reply(raw)
        citations = check_citations(text, parse_evidence(raw), hits) if prompt in NUMBERED else None
        checked = check(strip_citations(text), quotes, context, question)  # "[1]" is not a number to check
        problems = ([f"quote not in the sources: {q}" for q in checked.missing_quotes]
                    + [f"number not in the sources: {n}" for n in checked.unsupported_numbers])
        if citations:
            problems += ([f"no such source: [{n}]" for n in citations.invalid]
                         + [f"no citation: {sentence}" for sentence in citations.uncited])
        s.set({"check.refused": checked.refused, "check.problems": problems})
    return Answer(text, hits, context, usage, retrieve_s, generate_s, raw=raw, quotes=quotes,
                  check=checked, relevance=score, citations=citations, images=[path for _, path in images])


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
    with span("retrieve", {"retrieval.k": k, "retrieval.filter": where}) as s:
        t0 = time.perf_counter()
        hits = index.search(question, k, where=where) if where else index.search(question, k)
        retrieve_s = time.perf_counter() - t0
        s.set({"retrieval.sources": [chunk.label() for chunk, _ in hits],
               "retrieval.scores": [round(similarity, 4) for _, similarity in hits]})
    context = build_context(hits, numbered=True)
    with span("generate", {"gen_ai.operation.name": "chat", "gen_ai.request.model": config.LLM_MODEL,
                           "output": "json"}) as s:
        t0 = time.perf_counter()
        result = ask_structured(build_prompt(context, question, conversation), JsonAnswer,
                                system=JSON_ANSWER_PROMPT, json_mode=json_mode)
        generate_s = time.perf_counter() - t0
        s.set({"attempts": result.attempts, "valid": result.value is not None})
    with span("check") as s:
        problems = check_json_answer(result.value, hits) if result.value else []
        s.set({"check.problems": problems})
    return JsonResult(hits, context, result, problems, retrieve_s, generate_s)
