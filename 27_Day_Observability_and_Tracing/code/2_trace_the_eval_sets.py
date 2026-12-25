"""Day 27, script 2: trace 90 searches, then read the traces like a dashboard. No LLM.

In production you can't run an eval set: you have traffic. This script plays the
traffic: the 61 answerable questions of Weeks 1-2, plus 29 the documents can't answer
(Day 15's off-topic questions, near misses, false premises and partial answers). Each
search is traced and written to .cache/traces/day27_eval.jsonl. Then, from the traces alone:

1. what tracing costs: time per span, and bytes per trace
2. latency per step: p50, p90 and the slowest request
3. a quality signal that needs no labels: the reranker's score for the best source.
   Questions the documents can't answer get lower scores, so watching this number over
   time shows when users start asking about things your documents don't cover

Run from the repo root:
    python 27_Day_Observability_and_Tracing/code/2_trace_the_eval_sets.py
"""

import json
import statistics
import time

from ask_my_docs import config
from ask_my_docs.evaluate import UNANSWERABLE_HARD, load_eval_set, load_unanswerable
from ask_my_docs.grounding import relevance
from ask_my_docs.scorecard import V2, build_index, load_documents, search
from ask_my_docs.tracing import TRACES_DIR, JsonlExporter, instrument, load_traces, percentile, span, trace

OUT = TRACES_DIR / "day27_eval.jsonl"
SIGNALS = config.CACHE_DIR / "day27_signals.json"  # for the chart
SETS = ("ask_my_docs_eval", "exact_terms", "messy_questions")
GROUPS = ["answerable", "off-topic", "near miss", "false premise", "partial"]


def traced_search(index, question: str, group: str, exporter, capture_content: bool = True):
    """One search as one trace: the retrieve span records what an answer's would (pipeline.py)."""
    with trace("search", exporter, capture_content, attributes={"eval.group": group}) as t:
        t.root.content("question", question)
        with span("retrieve", {"retrieval.k": config.TOP_K}) as s:
            hits = search(index, question)
            score = relevance(index)
            s.set({"retrieval.sources": [chunk.label() for chunk, _ in hits],
                   "retrieval.scores": [round(similarity, 4) for _, similarity in hits],
                   "retrieval.top_relevance": None if score is None else round(score, 3)})
    return hits


def main() -> None:
    documents = load_documents(V2)
    index = build_index(V2, documents)
    instrument()
    search(index, "warm up")

    traffic = [(item["question"], "answerable") for f in SETS
               for item in load_eval_set(documents, config.EVAL_DIR / f"{f}.jsonl")]
    traffic += [(item["question"], "off-topic") for item in load_unanswerable() if "kind" not in item]
    kinds = {"near_miss": "near miss", "false_premise": "false premise", "partial": "partial"}
    traffic += [(item["question"], kinds[item["kind"]]) for item in load_unanswerable(UNANSWERABLE_HARD)]

    # 1. what tracing costs
    n = 20_000
    start = time.perf_counter()
    for _ in range(n // 4):
        with trace("x"):
            with span("a"):
                pass
            with span("b"):
                with span("c"):
                    pass
    per_span_us = (time.perf_counter() - start) / n * 1e6
    start = time.perf_counter()
    for _ in range(n):
        with span("outside a trace"):
            pass
    untraced_us = (time.perf_counter() - start) / n * 1e6

    OUT.unlink(missing_ok=True)
    exporter = JsonlExporter(OUT)
    for question, group in traffic:
        traced_search(index, question, group, exporter)
    traces = load_traces(OUT)
    sizes = [len(json.dumps(t, ensure_ascii=False)) for t in traces]

    print(f"\n{len(traces)} searches traced → {OUT.relative_to(config.REPO_ROOT).as_posix()}")
    print("\n1. What tracing costs")
    print(f"   one span inside a trace       {per_span_us:6.1f} µs   (a search takes ~150,000 µs)")
    print(f"   one span outside a trace      {untraced_us:6.1f} µs   (instrumented code, tracing off)")
    print(f"   one search's trace on disk    {statistics.median(sizes):6,.0f} bytes (median) → "
          f"{statistics.median(sizes) * 100_000 / 1e6:,.0f} MB per 100,000 searches")

    print("\n2. Latency per step, from the traces")
    durations: dict[str, list[float]] = {}
    for t in traces:
        for s in t["spans"]:
            durations.setdefault(s["name"], []).append(s["duration_ms"])
    print(f"   {'span':<16}{'count':>7}{'p50':>10}{'p90':>10}{'max':>10}   (ms)")
    for name in ("retrieve", "embed", "vector search", "bm25 search", "rerank"):
        values = durations[name]
        print(f"   {name:<16}{len(values):>7}" + "".join(f"{v:>10.1f}" for v in
              (percentile(values, 50), percentile(values, 90), max(values))))
    slowest = max(traces, key=lambda t: t["duration_ms"])
    print(f"   slowest: {slowest['duration_ms']:,.0f} ms for {slowest['spans'][0]['attributes']['question']!r}")

    print("\n3. The best source's reranker score, by kind of question (higher = a better match)")
    scores: dict[str, list[float]] = {g: [] for g in GROUPS}
    for t in traces:
        root, retrieve = t["spans"][0], next(s for s in t["spans"] if s["name"] == "retrieve")
        scores[root["attributes"]["eval.group"]].append(retrieve["attributes"]["retrieval.top_relevance"])
    print(f"   {'questions':<16}{'count':>6}{'median':>9}{'min':>8}{'max':>8}{'below 0':>11}{'below -5':>11}")
    for group in GROUPS:
        v = scores[group]
        below = [sum(x < cut for x in v) for cut in (0, -5)]
        print(f"   {group:<16}{len(v):>6}{statistics.median(v):>9.2f}{min(v):>8.2f}{max(v):>8.2f}"
              + "".join(f"{f'{b}/{len(v)}':>11}" for b in below))
    SIGNALS.write_text(json.dumps(scores, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
