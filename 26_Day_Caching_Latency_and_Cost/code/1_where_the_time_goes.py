"""Day 26, script 1: where an Ask My Docs answer spends its time, stage by stage.

Before optimizing anything, measure. This script times:
1. the cold start: loading documents, the embedding model, the index and the reranker
2. every retrieval stage, for the 61 questions of Weeks 1-2: embedding the question,
   vector search, BM25, reranking, and everything else (fusion, parent sections, Python)
3. the size of the prompt each answer sends: tokens are what an LLM charges for
4. with --llm: the LLM call itself, on 10 questions

Run from the repo root:
    python 26_Day_Caching_Latency_and_Cost/code/1_where_the_time_goes.py
    python 26_Day_Caching_Latency_and_Cost/code/1_where_the_time_goes.py --llm
"""

import argparse
import statistics
import time

T0 = time.perf_counter()
from ask_my_docs import config  # noqa: E402  (imports are part of the cold start)
from ask_my_docs.cache import stage_timer, tokens  # noqa: E402
from ask_my_docs.embeddings import embed  # noqa: E402
from ask_my_docs.evaluate import load_eval_set  # noqa: E402
from ask_my_docs.prompt import PROMPTS, build_context, build_prompt  # noqa: E402
from ask_my_docs.rerank import cross_encoder  # noqa: E402
from ask_my_docs.scorecard import V2, build_index, load_documents, search  # noqa: E402

IMPORTS = time.perf_counter() - T0
SETS = ("ask_my_docs_eval", "exact_terms", "messy_questions")
STAGES = ["embed the question", "vector search", "BM25 search", "rerank"]


def ms(seconds: float) -> str:
    return f"{seconds * 1000:,.1f} ms" if seconds < 0.01 else f"{seconds * 1000:,.0f} ms"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="also time the LLM call on 10 questions")
    args = parser.parse_args()

    print("\nCold start (once per process):")
    steps = [("import the libraries", IMPORTS)]
    t = time.perf_counter()
    documents = load_documents(V2)
    steps.append(("load and describe 8 documents", time.perf_counter() - t))
    t = time.perf_counter()
    embed(["warm up"])
    steps.append(("load the embedding model", time.perf_counter() - t))
    t = time.perf_counter()
    index = build_index(V2, documents)
    steps.append(("open the index (Chroma, BM25)", time.perf_counter() - t))
    t = time.perf_counter()
    cross_encoder()
    steps.append(("load the reranker", time.perf_counter() - t))
    for name, seconds in steps:
        print(f"   {name:<34}{ms(seconds):>10}")
    print(f"   {'total':<34}{ms(sum(s for _, s in steps)):>10}")

    items = [i for f in SETS for i in load_eval_set(documents, config.EVAL_DIR / f"{f}.jsonl")]
    search(index, items[0]["question"])  # first search is slower (lazy setup); don't count it
    per_stage, totals, prompt_tokens, context_tokens, system_tokens = {s: [] for s in STAGES}, [], [], [], 0
    for item in items:
        with stage_timer() as timings:
            start = time.perf_counter()
            hits = search(index, item["question"])
            totals.append(time.perf_counter() - start)
        for stage in STAGES:
            per_stage[stage].append(timings.get(stage, 0.0))
        context = build_context(hits, numbered=True)
        system_tokens = tokens(PROMPTS["v3"])
        context_tokens.append(tokens(context))
        prompt_tokens.append(system_tokens + tokens(build_prompt(context, item["question"])))

    print(f"\nOne search, median of the {len(items)} questions of Weeks 1-2:")
    median_total = statistics.median(totals)
    accounted = 0.0
    for stage in STAGES:
        value = statistics.median(per_stage[stage])
        accounted += value
        print(f"   {stage:<34}{ms(value):>10}  {'█' * round(value / median_total * 40)}")
    other = max(median_total - accounted, 0.0)
    print(f"   {'everything else':<34}{ms(other):>10}  {'█' * round(other / median_total * 40)}"
          "   (fusion, parent sections, Python)")
    print(f"   {'total':<34}{ms(median_total):>10}   (p90 {ms(sorted(totals)[int(len(totals) * 0.9)])})")

    print("\nWhat each answer sends to the LLM (prompt v3, k=3), in tokens (cl100k estimate):")
    print(f"   system prompt                     {system_tokens:>6,}   the same for every question")
    print(f"   sources (context)                 {round(statistics.median(context_tokens)):>6,}   median")
    print(f"   whole prompt                      {round(statistics.median(prompt_tokens)):>6,}   median "
          f"(min {min(prompt_tokens):,}, max {max(prompt_tokens):,})")

    if args.llm:
        from ask_my_docs.pipeline import answer

        print(f"\nThe LLM call ({config.LLM_MODEL}), 10 questions:")
        generate = []
        for item in items[:10]:
            result = answer(item["question"], index)
            generate.append(result.generate_s)
        print(f"   generate (median)                 {ms(statistics.median(generate)):>10}   "
              f"(min {ms(min(generate))}, max {ms(max(generate))})")
        print(f"   retrieval was {median_total / statistics.median(generate):.0%} of the LLM call's time")


if __name__ == "__main__":
    main()
