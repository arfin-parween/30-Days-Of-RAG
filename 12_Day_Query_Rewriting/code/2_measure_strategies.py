"""Does rewriting the question help retrieval? Measured on 12 messy questions.

To keep the numbers reproducible (and runnable without an LLM), the rewrites,
variants and HyDE passages come from data/eval/messy_questions.jsonl, where
they were WRITTEN BY HAND in the style an LLM would produce them. The search
code is exactly the one Ask My Docs uses with a real LLM: only the generator
is swapped. 1_query_tour.py shows the LLM version.

Run:  python 2_measure_strategies.py
"""

import statistics
import time

from ask_my_docs import config
from ask_my_docs.evaluate import is_hit, load_eval_set
from ask_my_docs.hybrid import HybridStore
from ask_my_docs.loaders import load_folder
from ask_my_docs.metadata import attach_catalog
from ask_my_docs.query import STRATEGIES, QueryStore
from ask_my_docs.rerank import RerankStore, cross_encoder
from ask_my_docs.vectorstore import ChromaStore

documents = attach_catalog(load_folder(config.DATA_DIR))
store = ChromaStore(name="data-day12")
store.sync(documents)
items = load_eval_set(documents, config.EVAL_DIR / "messy_questions.jsonl")
by_question = {item["question"]: item for item in items}
cross_encoder()


def hand_written(question: str, strategy: str) -> list[str]:
    item = by_question[question]
    return {"rewrite": [item["rewrite"]], "multi": [question] + item["variants"], "hyde": [item["hyde"]]}[strategy]


def ranks_for(retriever):
    ranks, times = [], []
    for item in items:
        start = time.perf_counter()
        hits = retriever.search(item["question"], 10)
        times.append(time.perf_counter() - start)
        ranks.append(next((r for r, (c, _) in enumerate(hits, start=1) if is_hit(c, item)), None))
    return ranks, statistics.median(times) * 1000


def at(ranks, k):
    return sum(1 for r in ranks if r and r <= k) / len(ranks)


setups = {
    "hybrid": lambda s: QueryStore(HybridStore(store, "hybrid"), s, hand_written),
    "rerank(transform(...))": lambda s: RerankStore(QueryStore(HybridStore(store, "hybrid"), s, hand_written)),
    "transform(rerank(...))": lambda s: QueryStore(RerankStore(HybridStore(store, "hybrid")), s, hand_written),
}

ranks = {}
print(f"\n{len(items)} messy questions. Queries written by hand (see the docstring).")
print("Times exclude the LLM call that would write the queries.\n")
print(f"{'':<10}" + "".join(f"{name:>26}" for name in setups))
print(f"{'strategy':<10}" + f"{'hit@1 hit@3    ms':>26}" * len(setups))
for strategy in STRATEGIES:
    row = f"{strategy:<10}"
    for name, make in setups.items():
        r, ms = ranks_for(make(strategy))
        ranks[strategy, name] = r
        row += f"{'':>8}{at(r, 1):>5.0%} {at(r, 3):>5.0%} {ms:>5.0f}"
    print(row)

print("\nRank of the right chunk per question (hybrid, no reranker; - = not in top 10)")
print(f"   {'none':>5} {'rewrite':>8} {'multi':>6} {'hyde':>5}  question")
for n, item in enumerate(items):
    cells = [ranks[s, "hybrid"][n] for s in STRATEGIES]
    print("   " + " ".join(f"{('#' + str(r)) if r else '-':>{w}}" for r, w in zip(cells, (5, 8, 6, 5)))
          + f"  {item['question']}")
