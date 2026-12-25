"""Day 27, script 3: use the traces to answer "why?". No LLM.

1. Why was this request slow? The slowest searches from script 2, as waterfalls, with
   the step that took longer than usual
2. What are users asking that the documents don't answer? The searches whose best source
   scored lowest: a list of content gaps, found without any labels
3. Why was this answer bad? Every :bad from the app (4_ask_my_docs.py --trace), joined
   with its trace, and a first guess at which step went wrong

Run from the repo root, after 2_trace_the_eval_sets.py (and a chat with --trace for part 3):
    python 27_Day_Observability_and_Tracing/code/3_debug_with_traces.py
"""

import statistics

from ask_my_docs.tracing import TRACES_DIR, load_traces, waterfall

EVAL = TRACES_DIR / "day27_eval.jsonl"
APP = TRACES_DIR / "ask_my_docs.jsonl"
FEEDBACK = TRACES_DIR / "feedback.jsonl"
WEAK = 0.0  # a best-source reranker score below this is a weak match (see script 2)


def spans(t: dict, name: str) -> list[dict]:
    return [s for s in t["spans"] if s["name"] == name]


def attribute(t: dict, key: str, default=None):
    """The first span in the trace that has this attribute."""
    return next((s["attributes"][key] for s in t["spans"] if key in s["attributes"]), default)


def diagnose(t: dict) -> str:
    """A first guess at which step to look at. It points you at the right part of the trace;
    it doesn't replace reading it."""
    failed = [s for s in t["spans"] if s["status"] == "error"]
    if failed:
        return f"an error in {failed[-1]['name']}: {failed[-1]['error'][:80]}"
    if attribute(t, "cache.hit"):
        return (f"served from the cache ({attribute(t, 'cache.hit')}): find the trace of the answer "
                "it reused; if that one was wrong too, the cache is spreading it")
    if attribute(t, "gate.refused"):
        return "refused by the relevance gate before the LLM: the gate, or a content gap"
    score = attribute(t, "retrieval.top_relevance")
    if score is not None and score < WEAK:
        return f"retrieval: the best source is a weak match (reranker score {score:.2f}): a content gap, or a search problem"
    problems = attribute(t, "check.problems", [])
    if problems:
        return f"generation: the answer failed {len(problems)} check(s), e.g. {problems[0][:70]}"
    return "retrieval and the checks look fine: read the answer against its sources"


def main() -> None:
    traces = load_traces(EVAL)
    if not traces:
        raise SystemExit(f"No traces in {EVAL}: run 2_trace_the_eval_sets.py first")

    print("\n1. Why was this request slow?")
    medians = {name: statistics.median(s["duration_ms"] for t in traces for s in spans(t, name))
               for name in ("embed", "vector search", "bm25 search", "rerank")}
    for t in sorted(traces, key=lambda t: -t["duration_ms"])[:2]:
        print(f"\n   {t['spans'][0]['attributes']['question']!r}")
        print("   " + waterfall(t).replace("\n", "\n   "))
        worst = max(medians, key=lambda name: sum(s["duration_ms"] for s in spans(t, name)) / medians[name])
        took = sum(s["duration_ms"] for s in spans(t, worst))
        print(f"   → {worst} took {took:,.0f} ms, {took / medians[worst]:.0f}× its median of {medians[worst]:,.1f} ms")

    print(f"\n2. What are users asking that the documents don't answer? The 8 weakest matches of {len(traces)}:")
    by_score = sorted(traces, key=lambda t: attribute(t, "retrieval.top_relevance"))
    for t in by_score[:8]:
        print(f"   {attribute(t, 'retrieval.top_relevance'):7.2f}  {t['spans'][0]['attributes']['question']:<52} "
              f"[{t['spans'][0]['attributes']['eval.group']}]")
    weak = [t for t in traces if attribute(t, "retrieval.top_relevance") < WEAK]
    unanswerable = sum(t["spans"][0]["attributes"]["eval.group"] != "answerable" for t in weak)
    print(f"   (the label in brackets is what a production log wouldn't have: of the {len(weak)} searches "
          f"below {WEAK}, {unanswerable} can't be answered from the documents)")

    print("\n3. Why was this answer bad? Feedback from the app, joined with its trace")
    app = {t["trace_id"]: t for t in load_traces(APP)}
    feedback = [f for f in load_traces(FEEDBACK) if f["rating"] == "bad"]
    if not feedback:
        print("   no :bad feedback yet: chat with 4_ask_my_docs.py --trace and type :bad after an answer")
    for f in feedback:
        t = app.get(f["trace_id"])
        if t is None:
            print(f"\n   👎 {f['time']} trace {f['trace_id'][:8]}: not saved (the app ran without --trace, or it was sampled out)")
            continue
        root = t["spans"][0]["attributes"]
        print(f"\n   👎 {f['time']} trace {f['trace_id'][:8]}: {f['comment'] or '(no comment)'}")
        print(f"      question   {root.get('question')!r}")
        print(f"      answer     {str(root.get('answer'))[:90]!r}")
        for n, (label, score) in enumerate(zip(attribute(t, "retrieval.sources", []),
                                               attribute(t, "retrieval.scores", [])), start=1):
            print(f"      source [{n}] {score:.3f}  {label}")
        for problem in attribute(t, "check.problems", []):
            print(f"      check      ⚠️  {problem[:90]}")
        print(f"      → {diagnose(t)}")


if __name__ == "__main__":
    main()
